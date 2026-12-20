"""Full-logit Llama 3.1 8B prefill through Pearl on one Hopper GPU."""

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from pouw.upstream.attention_dynamic import HopperRuntime, build_local_receipt
from pouw.upstream.job_header import JobHeader, WeightsKey
from pouw.upstream.target import Target
from pouw.verifier.packed_qk import CAUSAL_QK

from .capture import _local_provenance, _token_ids
from .causality import study
from .dense_basis import rotate
from .fidelity import compare_logits
from .fold_ab import Fold, apply_maps
from .noise_regression import A_HEADER, B_HEADER
from .packed_pv import BALANCE_TIME, Attention, replay_product
from .parallel_audit import PolicyRejection, shutdown
from .rotation import REVISION

BATCH = 16
TOKENS = 128
ROWS = BATCH * TOKENS
LAYERS = 32
VOCAB = 128256
CHUNK = 16384
TOTAL = 15_404_168_642_560
RETAIN_PLANES = True
ROTATE_DENSE = True


@dataclass(frozen=True)
class Product:
    layer: int
    name: str
    n: int
    k: int
    m: int = ROWS

    @property
    def useful(self):
        return BATCH * CAUSAL_QK.useful if self.name in ("qk", "pv") else self.m * self.n * self.k


def plan():
    for layer in range(LAYERS):
        yield Product(layer, "qkv", 6144, 4096)
        yield Product(layer, "qk", 128, 1024, 512)
        yield Product(layer, "pv", 128, 1024, 512)
        yield Product(layer, "o", 4096, 4096)
        yield Product(layer, "gate_up", 28672, 4096)
        yield Product(layer, "down", 4096, 14336)
    for start in range(0, VOCAB, CHUNK):
        yield Product(start, "head", min(CHUNK, VOCAB - start), 4096)


EXPECTED = tuple(plan())
DENSE = tuple(p for p in EXPECTED if p.name not in ("qk", "pv"))


def coverage(seen):
    if tuple(seen) != EXPECTED:
        raise RuntimeError("missing, reordered, repeated or malformed model multiplication")
    counts = Counter()
    for p in seen:
        counts[p.name] += p.useful
    if sum(counts.values()) != TOTAL:
        raise RuntimeError("wrong useful MAC count")
    return dict(counts)


def diagnostic_job():
    # Aim for many candidate hits even in the narrowest projection. One
    # independent signal per launch keeps the first activation snapshot.
    target = Target.for_win_probability(0.004, 4096)
    key = WeightsKey(bytes.fromhex(B_HEADER))
    header = JobHeader(bytes.fromhex(A_HEADER)[:-4] + target.bits.to_bytes(4, "little"))
    if header.upstream().nbits != target.bits:
        raise RuntimeError("target encoding mismatch")
    job = SimpleNamespace(incomplete_header_bytes=header.raw, parent_header=key.raw, target=target.value)
    return job, (key, header)


def weights(model, fold):
    for i, layer in enumerate(model.model.layers):
        att, mlp = layer.self_attn, layer.mlp
        q, k = fold.projections[att.q_proj], fold.projections[att.k_proj]
        yield i, "qkv", torch.cat((q, k, att.v_proj.weight))
        yield i, "o", att.o_proj.weight
        yield i, "gate_up", torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight))
        yield i, "down", mlp.down_proj.weight
    for j, w in enumerate(model.lm_head.weight.split(CHUNK)):
        yield j * CHUNK, "head", w


class Dense:
    def __init__(self, p, w, job, tag, *, rotate_dense=None):
        from miner_base.protocol import Device
        from vllm_miner.mining_config import effective_work_per_matmul

        if w.shape != (p.n, p.k) or w.dtype != torch.bfloat16 or not w.is_contiguous() or not w.is_cuda:
            raise ValueError(f"invalid weights for {p}")
        if effective_work_per_matmul(p.m, p.n, p.k, device=Device.HOPPER) != p.useful:
            raise ValueError(f"incomplete tile domain for {p}")
        self.p, self.tag = p, tag
        self.runtime = HopperRuntime(max_m=p.m, max_n=p.n, max_k=p.k)
        self.rotate_dense = ROTATE_DENSE if rotate_dense is None else rotate_dense
        weight = rotate(w.detach(), weight=True) if self.rotate_dense else w.detach()
        self.prepared = self.runtime.prepare(job, weight)
        if RETAIN_PLANES:
            from pearl_gemm import HitSignal, HitSignalConfig

            # Header-only signal. This invocation owns the original planes until collection.
            self.signal = HitSignal(HitSignalConfig(1, 64), device=w.device)

    def __call__(self, x):
        p = self.p
        if x.shape != (BATCH, TOKENS, p.k) or x.dtype != torch.bfloat16 or x.device != self.prepared.codes.device:
            raise ValueError(f"wrong input to {p}")
        # Call the authenticated stages directly. There is no scheduler or unprotected dispatch.
        operand = x.reshape(ROWS, p.k).contiguous()
        if self.rotate_dense:
            operand = rotate(operand, weight=False)
        if RETAIN_PLANES:
            from vllm_miner.pipeline import _launch_stages

            codes, scales, keys, result = _launch_stages(
                self.prepared.buffers, self.prepared.config, operand, self.signal, layer_id=self.tag, record_hits=True
            )
            launch = SimpleNamespace(output=result, keys=keys, signal=self.signal, codes=codes, scales=scales)
        else:
            launch = self.runtime.launch(self.prepared, operand, self.tag)
        out = launch.output
        if out.shape != (p.m, p.n) or out.dtype != x.dtype or out.device != x.device:
            raise RuntimeError(f"wrong output from {p}")
        return out.view(BATCH, TOKENS, p.n), launch

    def collect(self, launch, owner):
        p, b = self.p, self.prepared
        hit = launch.signal.take_owned_hit(owner)
        if RETAIN_PLANES and hit is not None and hit.valid:
            if hit.codes is not None or hit.scales is not None or launch.signal is not self.signal:
                raise RuntimeError("unexpected plane source")
            if launch.codes.shape != (p.m, p.k) or launch.scales.shape != (p.m, p.k // 8):
                raise RuntimeError("incomplete source planes")
            hit = replace(hit, codes=launch.codes, scales=launch.scales)
        if hit is None or not hit.valid or hit.codes is None or hit.scales is None:
            raise RuntimeError(f"missing owned activation snapshot for {p}")
        actual = (hit.m, hit.n, hit.k, hit.ltile_rows, hit.ltile_cols, hit.layer_id, hit.commitment_hash_B)
        expected = (p.m, p.n, p.k, b.config.tile_rows, b.config.tile_cols, self.tag, b.seed_b)
        if actual != expected or hit.commitment_hash_A != owner or hit.target != self.threshold:
            raise RuntimeError(f"wrong snapshot identity for {p}")
        return hit

    @property
    def threshold(self):
        from vllm_miner.mining_config import threshold_bytes_for

        b = self.prepared
        return threshold_bytes_for(b.job, self.p.k, self.p.n, device=b.config.device)


class Prefill:
    def __init__(self, model, log):
        self.model = model
        config = model.config
        expected = (LAYERS, 32, 8, 4096, 14336, VOCAB, "silu", "sdpa")
        actual = (
            len(model.model.layers),
            config.num_attention_heads,
            config.num_key_value_heads,
            config.hidden_size,
            config.intermediate_size,
            config.vocab_size,
            config.hidden_act,
            config._attn_implementation,
        )
        if (
            actual != expected
            or model.training
            or any(m.bias is not None for m in model.modules() if isinstance(m, torch.nn.Linear))
        ):
            raise RuntimeError("expected bias-free Llama 3.1 8B in eval mode")
        job, pair = diagnostic_job()
        self.fold = Fold(model, log)
        self.attention = Attention(model.lm_head.weight.device, pair)
        self.blocks = {}
        start = perf_counter()
        for tag, (p, (i, name, w)) in enumerate(zip(DENSE, weights(model, self.fold), strict=True)):
            if (p.layer, p.name) != (i, name):
                raise RuntimeError("weight plan mismatch")
            self.blocks[i, name] = Dense(p, w, job, tag)
            if tag % 32 == 0:
                log({"event": "prepared_weight", "index": tag, "elapsed": perf_counter() - start})
        torch.cuda.synchronize()
        log(
            {
                "event": "prepared",
                "retained": RETAIN_PLANES,
                "rotate_dense": ROTATE_DENSE,
                "balance_time": BALANCE_TIME,
                "seconds": perf_counter() - start,
                "matrices": len(self.blocks),
                "job": pair[1].raw.hex(),
                "peak_bytes": torch.cuda.max_memory_allocated(),
            }
        )

    def forward(self, ids):
        return self._forward(ids, dense_control=False)

    def _forward(self, ids, *, dense_control):
        if ids.shape != (BATCH, TOKENS):
            raise ValueError("only 16 unpadded 128-token sequences")
        seen, launches, records = [], [], {}

        def dense(i, name, x):
            block = self.blocks[i, name]
            y, launch = block(x)
            seen.append(block.p)
            launches.append((block, launch))
            return y

        model = self.model.model
        x = model.embed_tokens(ids)
        for i, layer in enumerate(model.layers):
            h = dense(i, "qkv", layer.input_layernorm(x))
            q, k, v = (t.unflatten(-1, (-1, 128)) for t in h.split((4096, 1024, 1024), -1))
            q, k = (apply_maps(t.transpose(1, 2), self.fold.table).transpose(1, 2) for t in (q, k))
            if dense_control:
                from .benchmark import native_qk, readout, softmax

                y = readout(softmax(native_qk(q, k)), v).transpose(1, 2).contiguous()
                products = ()
            else:
                y, qk, pv = self.attention(q, k, v)
                products = (("qk", qk), ("pv", pv))
            for name, record in products:
                a, b, keys, total, hashes = record[:5]
                if (a.shape, b.shape, keys.shape, total.shape, hashes.shape) != (
                    (16, 512, 1024),
                    (16, 128, 1024),
                    (16, 32),
                    (16, 512, 128),
                    (16, 128, 2, 32),
                ):
                    raise RuntimeError(f"missing packed {name} work")
                seen.append(Product(i, name, b.size(1), a.size(2), a.size(1)))
                records[i, name] = record
            x = x + dense(i, "o", y.flatten(2))
            gate, up = dense(i, "gate_up", layer.post_attention_layernorm(x)).chunk(2, -1)
            x = x + dense(i, "down", F.silu(gate) * up)
        x = model.norm(x)
        logits = torch.cat([dense(j, "head", x) for j in range(0, VOCAB, CHUNK)], -1)
        if dense_control:
            if tuple(seen) != DENSE or records:
                raise RuntimeError("incomplete diagnostic dense control")
        else:
            self.last_coverage = coverage(seen)
        if logits.shape != (BATCH, TOKENS, VOCAB):
            raise RuntimeError("incomplete logits")
        return logits, launches, records


def collect(launches):
    if tuple(block.p for block, _ in launches) != DENSE:
        raise RuntimeError("incomplete dense handoff")
    keys = torch.stack([launch.keys[64:96] for _, launch in launches]).cpu().numpy()
    hits = [block.collect(launch, key.tobytes()) for (block, launch), key in zip(launches, keys, strict=True)]
    if RETAIN_PLANES:
        # Each hit keeps ownership of both host buffers through proof construction.
        # Queue the transfers together and fence before the CPU sees either plane.
        def host(x):
            return torch.empty_like(x, device="cpu", pin_memory=True).copy_(x, non_blocking=True)

        hits = [replace(hit, codes=host(hit.codes), scales=host(hit.scales)) for hit in hits]
        torch.cuda.current_stream().synchronize()
    return hits, keys.tobytes()


def audit_dense(blocks, hits, *, diagnostic=None):
    from pearl_mining import diagnose_jackpot_policy_v4

    start = perf_counter()
    count = 0
    failed = Counter()
    for p, hit in zip(DENSE, hits, strict=True):
        block = blocks[p.layer, p.name]
        receipt = build_local_receipt(p, block.prepared, hit)
        if not receipt.upstream_wins and diagnostic is not None:
            header = JobHeader(block.prepared.job.incomplete_header_bytes)
            try:
                detail = diagnose_jackpot_policy_v4(header.upstream(), receipt.proof.plain)
            except ValueError as err:
                detail = str(err)
            diagnostic(
                {
                    "event": "invalid_dense",
                    "layer": p.layer,
                    "name": p.name,
                    "corner": receipt.proof.corner,
                    "reason": receipt.reason,
                    "detail": detail,
                }
            )
            failed[p.name] += 1
            continue
        if not receipt.upstream_wins or receipt.proof.shape != (p.m, p.n, p.k):
            raise RuntimeError(f"invalid dense proof {p}: {receipt.reason}")
        count += 1
    return {"dense_openings": count, "dense_failures": dict(failed), "dense_replay_s": perf_counter() - start}


def audit_attention(attention, records, log):
    start = perf_counter()
    counts = Counter()
    try:
        for i in range(LAYERS):
            for kind in ("qk", "pv"):
                pipe = getattr(attention, kind)
                try:
                    counts[kind] += replay_product(pipe, kind, records[i, kind])
                except PolicyRejection as error:
                    counts[kind] += error.report["admitted"]
                    log({"event": "attention_rejection", "kind": kind, "layer": i, **error.report})
            log({"event": "audited_layer", "layer": i, "elapsed": perf_counter() - start, **counts})
    finally:
        shutdown()
    if counts != {"qk": 98304, "pv": 131072} or len(records) != 64:
        raise RuntimeError(f"incomplete attention replay {dict(counts)}")
    return {"qk_tiles": counts["qk"], "pv_tiles": counts["pv"], "attention_replay_s": perf_counter() - start}


def signature(records):
    items = [records[i, name] for i in range(LAYERS) for name in ("qk", "pv")]
    return torch.cat([t.flatten() for item in items for t in (item[2], item[4])])


def summarize(pairs):
    if not pairs or len(pairs) % 2:
        raise ValueError("balanced paired samples required")
    result = {"pairs": len(pairs)}
    for key in ("native_ms", "protected_ms", "with_dense_handoff_ms"):
        times = [row[key] for row in pairs]
        if any(not 0 < t < float("inf") for t in times):
            raise ValueError("invalid timing")
        result[key] = median(times)
        if key != "native_ms":
            result[key.removesuffix("_ms") + "_overhead_pct"] = 100 * (
                median(row[key] / row["native_ms"] for row in pairs) - 1
            )
    return result


def measure(model, bench, tokens, log, repeats):
    ids = tokens[:, :TOKENS]

    def native(input_ids=ids):
        return model(input_ids=input_ids, use_cache=False).logits

    ref = native()
    first, launches, records = bench.forward(ids)
    hits, owners = collect(launches)
    expected_signature = signature(records)
    accuracy = compare_logits(ref, first, tokens)
    last_token = compare_logits(ref[:, -1:], first[:, -1:], tokens[:, -2:])
    log({"event": "accuracy", "last_token": last_token, **accuracy})
    log(
        {
            "event": "execution",
            "routed_macs": bench.last_coverage,
            "routed_fraction": sum(bench.last_coverage.values()) / TOTAL,
            "valid_for_credit": False,
        }
    )

    def full(changed):
        other, calls, _ = bench.forward(changed)
        collect(calls)
        return other

    def dense_only(changed):
        other, calls, _ = bench._forward(changed, dense_control=True)
        collect(calls)
        return other

    prefix = study(model, ids, ref, first, native, full, bench.attention, log, dense_only, tokens)

    # Record a separate breakdown without adding events to the paired runs.
    from contextlib import ExitStack
    from unittest.mock import patch

    intervals = []

    def traced(block, name):
        def invoke(*args):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            result = block(*args)
            end.record()
            intervals.append((name, start, end))
            return result

        return invoke

    class Traced:
        def __init__(self, block):
            self.p = block.p
            self.invoke = traced(block, self.p.name)

        def __call__(self, x):
            return self.invoke(x)

    start = perf_counter()
    with ExitStack() as stack:
        stack.enter_context(patch.object(bench, "blocks", {k: Traced(b) for k, b in bench.blocks.items()}))
        stack.enter_context(patch.object(bench, "attention", traced(bench.attention, "attention")))
        out, calls, trace_records = bench.forward(ids)
    torch.cuda.synchronize()
    elapsed = (perf_counter() - start) * 1e3
    collect([(bench.blocks[b.p.layer, b.p.name], launch) for b, launch in calls])
    breakdown = Counter()
    for name, begin, end in intervals:
        breakdown[name] += begin.elapsed_time(end)
    if not torch.equal(out, first) or not torch.equal(signature(trace_records), expected_signature):
        raise RuntimeError("profile differs from protected pass")
    log({"event": "profile", "elapsed_ms": elapsed, "gpu_ms": dict(breakdown)})
    del out, calls, trace_records

    def timed(protect):
        torch.cuda.synchronize()
        start = perf_counter()
        if protect:
            out, launches, records = bench.forward(ids)
        else:
            out = native()
        torch.cuda.synchronize()
        forward_ms = (perf_counter() - start) * 1000
        if not protect:
            if not torch.equal(out, ref):
                raise RuntimeError("unstable native logits")
            return {"native_ms": forward_ms}
        hits, current = collect(launches)
        torch.cuda.synchronize()
        handoff_ms = (perf_counter() - start) * 1000
        if current != owners or not torch.equal(signature(records), expected_signature):
            raise RuntimeError("timed commitments or attention digests differ from audited run")
        if not torch.equal(out, first):
            raise RuntimeError("timed logits differ from audited run")
        return {"protected_ms": forward_ms, "with_dense_handoff_ms": handoff_ms}, hits

    # Preserve explicitly provisional timings if any independent audit later fails.
    provisional = []
    for i in range(6):
        if i % 2:
            control = timed(False)
            protected, _ = timed(True)
        else:
            protected, _ = timed(True)
            control = timed(False)
        del _
        provisional.append({**control, **protected})
    log(
        {
            "event": "unaudited",
            "valid_for_credit": False,
            "retained": RETAIN_PLANES,
            "samples": provisional,
            **summarize(provisional),
        }
    )
    dense = audit_dense(bench.blocks, hits, diagnostic=log)
    log({"event": "dense_replay", **dense})
    del hits, launches
    tiles = audit_attention(bench.attention, records, log)
    del records
    log({"event": "attention_replay", **tiles})
    if dense["dense_failures"] or dense["dense_openings"] != len(DENSE):
        raise RuntimeError("incomplete dense replay, no accepted results")
    samples = []
    for i in range(-2, repeats + repeats % 2):
        if i % 2:
            control = timed(False)
            protected, hits = timed(True)
        else:
            protected, hits = timed(True)
            control = timed(False)
        if i >= 0:
            row = {**control, **protected, **audit_dense(bench.blocks, hits)}
            samples.append(row)
            log({"event": "pair", "pair": i, "native_first": bool(i % 2), **row})
        del hits
    log(
        {
            "event": "complete",
            "batch": BATCH,
            "tokens_per_sequence": TOKENS,
            "useful_model_macs": TOTAL,
            "routed_macs": bench.last_coverage,
            "routed_fraction": sum(bench.last_coverage.values()) / TOTAL,
            "last_token": last_token,
            "prefix_check": prefix,
            "dense_audit": "one GPU-selected opening per projection or head chunk per measured forward",
            "attention_audit": "all packed digests replayed once, identical commitments and digests on repeats",
            "scope": "forward includes GPU proof snapshots, handoff adds dense host copies, CPU replay separate",
            "remote_accepted_macs": 0,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            **summarize(samples),
            **tiles,
            **dense,
            **accuracy,
        }
    )


@torch.no_grad()
def run(path, log, repeats, *, experiment=measure):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    info = _local_provenance(Path(path))
    if info.get("download_commit") != REVISION:
        raise RuntimeError("wrong checkpoint revision")
    opts = {"local_files_only": True, "trust_remote_code": False, "token": False}
    tok = AutoTokenizer.from_pretrained(path, **opts)
    tokens, prompts = _token_ids(tok, BATCH, TOKENS + 1)
    log({"event": "prompts", "checkpoint": info, "prompts": prompts})
    model, detail = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        use_safetensors=True,
        output_loading_info=True,
        **opts,
    )
    if any(detail.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("incomplete checkpoint")
    model.eval()
    bench = Prefill(model, log)
    experiment(model, bench, tokens.cuda(), log, repeats)
