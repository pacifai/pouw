"""H100 full-model A/B for sealed KV preparation and fused 128-token readout."""

import gc
import json
import os
import time
import unittest
from contextlib import nullcontext
from pathlib import Path

import torch

from .benchmark import native_qk, readout, relative, softmax
from .capture import _CAPTURE_LOCK, _local_provenance, _token_ids
from .device_prep import DevicePrep, Replay
from .fidelity import compare_logits
from .incremental import PAGE, Split, fused_product
from .parallel_audit import audit
from .prep_ab import compare_prepared, fork_cache, new_job, same, time_calls
from .rotation import REVISION

CASES = [(b, t, n) for t, n in ((1, 2048), (1, 128), (128, 128)) for b in (1, 2, 4, 8)]
COUNTS = (
    "useful_causal_qk_macs",
    "eligible_causal_qk_macs",
    "matched_causal_qk_macs",
    "tiles_checked",
    "matched_admissible",
    "rejected",
    "mismatched_tiles",
    "cpu_audit_seconds",
)


def compare_products(ref, got):
    for idx, (a, b) in enumerate(zip(ref, got, strict=True)):
        try:
            compare_prepared(a[0], b[0], f"product{idx}")
        except RuntimeError:
            for field, x in vars(a[0].ready).items():
                y = getattr(b[0].ready, field)
                changed = x.contiguous().view(torch.uint8) != y.contiguous().view(torch.uint8)
                if changed.any():
                    xf, yf = x.float(), y.float()
                    print(
                        "changed",
                        idx,
                        field,
                        int(changed.sum()),
                        "bytes, max abs",
                        float((xf - yf).abs().max()),
                        "samples",
                        [(i, float(xf[tuple(i)]), float(yf[tuple(i)])) for i in (xf != yf).nonzero()[:4].tolist()],
                        flush=True,
                    )
            raise
        for name, x, y in zip(("score", "total", "hash"), a[1:], b[1:], strict=True):
            if name == "score" and y is None:
                continue
            same(x, y, name)


def coverage(parts, required):
    summed = {key: sum(p[key] for p in parts) for key in COUNTS}
    if summed["useful_causal_qk_macs"] != required:
        raise RuntimeError("useful causal QK work missing")
    if summed["tiles_checked"] != sum(summed[k] for k in ("matched_admissible", "rejected", "mismatched_tiles")):
        raise RuntimeError("unclassified work")
    return summed


def check_outputs(q, k, v, actual, scores):
    ref = readout(softmax(native_qk(q.float(), k.float())), v.float())
    if not all(bool(torch.isfinite(x).all()) for x in (ref, actual, scores)):
        raise FloatingPointError("non-finite attention result")
    plain = readout(softmax(scores), v)
    extra = relative(actual, plain.float())
    if extra > 0.005:
        raise RuntimeError(f"readout disagrees with unfused on identical inputs by {extra}")
    return {
        "vs_fp32": relative(actual, ref),
        "vs_unfused": extra,
        "max_abs_vs_unfused": float((actual.float() - plain.float()).abs().max()),
    }


class Experiment:
    def __init__(self, q, k, v, job, prefixes, *, exact=True, rotate=True):
        self.whole = DevicePrep(k.shape[1], q.device, job, q.shape[0], exact=exact, rotate=rotate)
        self.whole.diagnose_mismatch = True
        self.base = Replay(self.whole, (q, k, v), True, attention=True)
        self.split = self.fused = None
        if q.shape[1] == 1:
            self.split = Split(q, k, v, prefixes, job, exact=exact)
        else:
            pipe = self.whole
            self.fused = Replay(pipe, (q, k, v), True, execute_fn=lambda a, b, c: fused_product(pipe, a, b, c))

    def launch(self, name, layer, q, k, v, check=False):
        if name == "whole":
            p, scores, total, hashes, output = self.base(q, k, v)
            return ((p, scores, total, hashes),), output
        if name == "fused":
            return self.fused(q, k, v)
        if name in ("cached", "rebuilt"):
            return self.split.run(layer, q, k, v, cached=name == "cached", check=check)
        raise ValueError(name)

    def checked(self, name, layer, q, k, v):
        products, output = self.launch(name, layer, q, k, v, check=True)
        if name == "cached":
            ref, out = self.launch("rebuilt", layer, q, k, v)
            compare_products(ref, products)
            same(out, output, "split.output")
            pipes = (self.split.prefix, self.split.tail)
            scores = torch.cat([p[1] for p in products], dim=-1)[..., : k.shape[1]]
        elif name in ("fused", "direct"):
            ref, _ = self.launch("whole", layer, q, k, v)
            compare_products(ref, products)
            scores = ref[0][1]
            pipes = (self.whole,)
        elif name == "whole":
            scores = products[0][1]
            pipes = (self.whole,)
        else:
            raise ValueError(name)
        # Check the actual tensors each arm consumed, not a shared baseline forward.
        metrics = check_outputs(q, k, v, output, scores)
        parts = []
        offset = 0
        for pipe, (p, _, total, hashes) in zip(pipes, products, strict=True):
            valid = min(pipe.n, k.shape[1] - offset)
            # Untimed prefill A/B only. A previous CPU replay is valid only for
            # byte-identical operands, opening planes, keys, product and digests.
            store = getattr(self, "audit_store", None) if name in ("whole", "fused") else None
            stats = None
            if store is not None:
                key = (name, layer, bytes(pipe.header.raw), bytes(pipe.key.raw), q.shape[1], pipe.n, valid)
                tensors = (p.a, p.b, p.ready.x, p.ready.y, p.ready.keys, total, hashes)
                tensors += tuple(t for proof in p.proofs for t in proof)
                if pipe.exact:
                    saved, result = store.pop(key)
                    if all(
                        x.shape == y.shape
                        and x.dtype == y.dtype
                        and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
                        for x, y in zip(tensors, saved, strict=True)
                    ):
                        stats = dict(result, cpu_audit_seconds=0.0, identical_replay=True)
            if stats is None:
                stats = audit(pipe, p, total, hashes, q.shape[1], pipe.n, valid_length=valid)
                if store is not None and not pipe.exact:
                    store[key] = tuple(t.clone() for t in tensors), stats.copy()
            parts.append(dict(start=offset, valid=valid, width=pipe.n, **stats))
            offset += valid
        if offset != k.shape[1]:
            raise RuntimeError("incomplete key range")
        return output, {"parts": parts, "accuracy": metrics}


def run_case(model, tok, case, job, emit, *, study=None, fold=None, sequence_cache=None):
    from transformers.models.llama import modeling_llama

    batch, t, n = case
    decode = t == 1
    tokens, prompts = _token_ids(tok, batch, n + 1)
    tokens = tokens.cuda()
    prefix = None
    if decode:
        prefix = model(input_ids=tokens[:, : n - 1], use_cache=True, logits_to_keep=1).past_key_values
        if prefix.get_seq_length() != n - 1 or len(prefix.layers) != 32:
            raise RuntimeError("incomplete BF16 prefix")
    arms = ("sdpa", "whole", "rebuilt", "cached") if decode else ("sdpa", "whole", "fused")
    layers = {id(layer.self_attn): i for i, layer in enumerate(model.model.layers)}
    if len(layers) != 32 or model.config._attn_implementation != "sdpa":
        raise RuntimeError("unexpected model or attention backend")
    original = modeling_llama.ALL_ATTENTION_FUNCTIONS
    sdpa = original["sdpa"]
    experiment = None
    active = None
    check = False
    live = n
    seen = []
    audits = []
    rolling = False

    def hook(module, query, key, value, *args, **kwargs):
        nonlocal experiment
        index = layers[id(module)]
        if index != len(seen):
            raise RuntimeError("skipped or duplicated layer")
        seen.append(index)
        if active in ("sdpa", "fold_sdpa"):
            return sdpa(module, query, key, value, *args, **kwargs)
        q, k, v = (x.transpose(1, 2) for x in (query, key, value))
        if q.shape != (batch, t, 32, 128) or k.shape != (batch, live, 8, 128) or k.shape != v.shape:
            raise RuntimeError(f"unexpected shapes {q.shape} {k.shape} {v.shape}")
        if kwargs.get("dropout", 0) or abs(kwargs.get("scaling", 128**-0.5) - 128**-0.5) > 1e-8:
            raise RuntimeError("incorrect scaling/dropout")
        if experiment is None:
            start = time.monotonic()
            prefixes = [layer.keys[:, :, : n - PAGE].transpose(1, 2) for layer in prefix.layers] if decode else []
            opts = {} if sequence_cache is None else {"cache": sequence_cache}
            experiment = (Experiment if study is None else study)(q, k, v, job, prefixes, **opts)
            torch.cuda.synchronize()
            info = {"event": "capture_ready", "setup_s": time.monotonic() - start}
            if decode:
                split = experiment.split
                info.update(
                    prefix_bytes=split.cache_bytes,
                    first_build_ms=split.first_build_ms,
                    rebuild_ms=split.rebuild_ms,
                    prefix_keys=n - PAGE,
                )
            emit(info)
        if check:
            if hasattr(experiment, "regression"):
                experiment.regression(active, index, q, k, v, 4 if rolling else 1, emit)
            output, result = experiment.checked(active, index, q, k, v)
            if active == getattr(experiment, "profile_arm", None):
                experiment.profile_layer(index, q, k, v, emit)
            audits.extend(result["parts"])
            emit(dict(event="cache_layer", layer=index, arm=active, rolling=rolling, live=live, **result))
        else:
            _, output = experiment.launch(active, index, q, k, v)
        return output.transpose(1, 2).contiguous(), None

    def forward(name, verify=False, steps=1):
        nonlocal active, check, live, rolling
        active, check, rolling = name, verify, steps > 1
        if verify:
            audits.clear()
        past = fork_cache(prefix) if decode else None
        if rolling:
            past.crop(n - steps)
            if past.get_seq_length() != n - steps:
                raise RuntimeError("bad initial rolling cache")
        outputs = []
        for live in range(n - steps + 1, n + 1):
            seen.clear()
            cache = {"past_key_values": past} if decode else {}
            if fold is not None:
                fold.start(name, verify)
            result = model(input_ids=tokens[:, live - t : live], use_cache=decode, **cache)
            if fold is not None:
                fold.finish()
            if len(seen) != 32 or result.logits.shape[:2] != (batch, t):
                raise RuntimeError("incomplete model result")
            outputs.append(result.logits)
            if decode:
                past = result.past_key_values
                if past.get_seq_length() != live or prefix.get_seq_length() != n - 1:
                    raise RuntimeError("invalid KV cache lifetime")
        return torch.cat(outputs, dim=1) if rolling else outputs[0]

    def paired(steps):
        chosen = ("sdpa", "rebuilt", "cached") if steps > 1 else arms
        if study is not None:
            chosen = study.arms(decode, steps)
        reference = forward("sdpa", steps=steps)
        ids = tokens[:, n - t - steps + 1 : n + 1]
        required = batch * 32 * 4096 * sum(range(n - t - steps + 2, n + 1))
        for name in chosen:
            if name in ("sdpa", "rebuilt", "cluster"):
                continue
            logits = forward(name, verify=True, steps=steps)
            if name == "fold_sdpa":
                if audits or fold is None:
                    raise RuntimeError("clean folded control used proof path")
                emit({"event": "clean_control", "arm": name, "accuracy": compare_logits(reference, logits, ids)})
                del logits
                continue
            stats = coverage(audits, required)
            same(logits, forward(name, steps=steps), name + ".logits")
            if name == "cached":
                same(logits, forward("rebuilt", steps=steps), "split.logits")
            if name == "direct":
                same(logits, forward("cluster", steps=steps), "cluster.logits")
            emit(
                {
                    "event": "cache_accuracy",
                    "arm": name,
                    "steps": steps,
                    "coverage": stats,
                    "accuracy": compare_logits(reference, logits, ids),
                }
            )
            del logits
        del reference
        times = time_calls(
            {name: (lambda name=name: forward(name, steps=steps)) for name in chosen}, 13 if steps == 1 else 5
        )
        if hasattr(experiment, "trace_forwards"):
            experiment.trace_forwards(dispatch, hook, forward, emit)
        emit(
            {
                "event": "cache_model",
                "arms": chosen,
                "steps": steps,
                "times": times,
                "prompt_hashes": prompts,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            }
        )

    with _CAPTURE_LOCK, fold.install(modeling_llama) if fold is not None else nullcontext():
        try:
            dispatch = type(original)()
            dispatch["sdpa"] = hook
            modeling_llama.ALL_ATTENTION_FUNCTIONS = dispatch
            paired(1)
            if decode and batch == 1:
                paired(4)
        finally:
            modeling_llama.ALL_ATTENTION_FUNCTIONS = original


def preflight(job, log):
    os.environ["PACKED_FUSED_GPU_TEST"] = "1"
    os.environ["PACKED_SEED_GPU_TEST"] = "1"
    from .test_fused_readout import CudaReadout
    from .test_gpu_seed import CudaSeed

    for cls in (CudaSeed, CudaReadout):
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(cls)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if result.testsRun < 2 or result.skipped or not result.wasSuccessful():
            raise RuntimeError("required GPU tests did not pass")
    log({"event": "cuda_tests_ok"})
    for size, n in ((2, 128), (1, 2048)):

        def rnd(t, heads, size=size):
            return torch.randn(size, heads, t, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)

        q, k, v = rnd(1, 32), rnd(n, 8), rnd(n, 8)
        fixed = k[:, :-PAGE].clone()
        exp = Experiment(q, k, v, job, [fixed])
        a = exp.split
        p0, out0 = a.run(0, q, k, v, cached=True, check=True)
        key0 = [x[0].ready.keys.clone() for x in p0]
        out0 = out0.clone()
        for live in (n - PAGE + 1, n - 1, n):
            k2 = torch.cat((fixed, rnd(live - n + PAGE, 8)), 1)
            p2, _ = a.run(0, q, k2, v[:, :live], cached=True, check=True)
            same(key0[0], p2[0][0].ready.keys, "sealed.key")
            if torch.equal(key0[1], p2[1][0].ready.keys):
                raise RuntimeError("tail input change did not reach transcript")
            q2 = rnd(1, 32)
            exp.checked("cached", 0, q2, k2, v[:, :live])
            if torch.equal(key0[0], p2[0][0].ready.keys):
                raise RuntimeError("query change did not reach prefix transcript")
        again, out = a.run(0, q, k, v, cached=True, check=True)
        same(out, out0, "restored output")
        # Compare directly with the original GPU path on the sealed block.
        baseline = a.prefix.batched(q, fixed)
        compare_products(((baseline, *a.prefix.compute(baseline)),), (again[0],))
        try:
            a.run(0, q, -k, v, cached=True, check=True)
        except RuntimeError as err:
            if "different request" not in str(err):
                raise
        else:
            raise RuntimeError("stale context accepted")
        log({"event": "append_preflight", "batch": size, "length": n})


@torch.no_grad()
def run(path, log, out):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pouw.upstream.job_header import JobHeader, WeightsKey

    info = _local_provenance(Path(path))
    if info.get("download_commit") != REVISION:
        raise ValueError("checkpoint changed")
    earlier = [
        r
        for f in sorted(out.glob("*.jsonl"))
        for r in map(json.loads, f.read_text().splitlines())
        if r["event"] == "cache_design"
    ]
    if earlier:
        first = earlier[0]
        job = WeightsKey(bytes.fromhex(first["b_header"])), JobHeader(bytes.fromhex(first["a_header"]))
    else:
        job = new_job()
    log(
        {
            "event": "cache_design",
            "checkpoint": info,
            "cases": CASES,
            "seeds": [111, 112],
            "page": PAGE,
            "b_header": job[0].raw.hex(),
            "a_header": job[1].raw.hex(),
        }
    )
    preflight(job, log)
    opts = {"local_files_only": True, "trust_remote_code": False, "token": False}
    tok = AutoTokenizer.from_pretrained(path, **opts)
    model, loading = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        use_safetensors=True,
        output_loading_info=True,
        **opts,
    )
    if any(loading.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("model loading failed")
    model.eval()
    for case in CASES:

        def emit(event, case=case):
            log(dict(batch=case[0], queries=case[1], length=case[2], **event))

        torch.cuda.reset_peak_memory_stats()
        emit({"event": "case_start"})
        run_case(model, tok, case, job, emit)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
    log({"event": "complete", "models": len(CASES), "rolling": 2})
