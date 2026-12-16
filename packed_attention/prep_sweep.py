"""Full-model prefill comparison with strict per-layer proof and output equivalence.

The first proof arm is the oracle. Newly computed opening records for the
nested larger prompts are joined to the independent local CPU replay by the analyzer.
Batch 1 and 2 may have different activations and are freshly audited on the host.
"""

import gc
import hashlib
import os
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

from .cache_ab import compare_products, coverage
from .capture import _CAPTURE_LOCK, _local_provenance, _token_ids
from .device_prep import Replay
from .factorial import FactorialPrep, FactorialVariant, balanced_orders, check_products, graph_times
from .factorial import variants as factorial_variants
from .fidelity import compare_logits
from .fold_ab import Fold
from .fusion_ab import required
from .graph_io import ARMS, DirectFold, GraphVariant
from .incremental import fused_product
from .noise_regression import A_HEADER, B_HEADER
from .optimized import BASE, OptimizedPrep, variants
from .parallel_audit import audit
from .prep_ab import same, time_calls
from .rotation import REVISION
from .scale_capture import opening_records

CASES = {"streams": (32, 16), "kernels": (32, 16, 8, 4, 2, 1)}
GRAPH_CASES = {"graph": CASES["kernels"]}
FACTORIAL_CASES = {"factorial": (16,)}
CONTROLS = ("sdpa", "fold_sdpa")


def selection(phase, batch):
    if phase == "factorial" and batch in FACTORIAL_CASES[phase]:
        return tuple(factorial_variants())
    if phase == "graph" and batch in GRAPH_CASES[phase]:
        return ARMS
    if batch not in CASES.get(phase, ()):
        raise ValueError("unplanned shape")
    return [v for v in variants(batch) if v == BASE or (v.name.startswith("streams") == (phase == "streams"))]


def gates(phase):
    # Each class reads its opt-in variable at import time.
    if phase == "factorial":
        os.environ["PACKED_MASKED_GPU_TEST"] = "1"
        from .test_masked_qk import GpuMasked

        return (*gates("graph"), GpuMasked)
    if phase == "streams":
        os.environ["PACKED_EXACT_TEST"] = "1"
        os.environ["PACKED_SEED_GPU_TEST"] = "1"
        os.environ["PACKED_FUSED_GPU_TEST"] = "1"
        from .test_exact_stats import GpuStats
        from .test_fused_readout import CudaReadout
        from .test_gpu_seed import CudaSeed

        return GpuStats, CudaSeed, CudaReadout
    if phase == "kernels":
        os.environ["PACKED_FUSED_PACK_GPU_TEST"] = "1"
        os.environ["PACKED_COMMIT_GPU_TEST"] = "1"
        os.environ["PACKED_BATCH_NOISE_TEST"] = "1"
        from .test_batch_commit import CudaCommit
        from .test_batch_noise import GpuNoise
        from .test_fused_pack import GpuPack

        return GpuPack, CudaCommit, GpuNoise
    if phase == "graph":
        os.environ["PACKED_PROJECTIONS_GPU_TEST"] = "1"
        from .test_fused_projections import GpuProjections

        return (*gates("kernels"), GpuProjections)
    raise ValueError("unknown phase")


def equivalent(ref, actual, variant=None):
    """Match all noised tensors and openings, the aggregate, hashes, and actual PV."""
    retained = None
    if isinstance(variant, FactorialVariant):
        retained = check_products(ref[0], actual[0], variant)
    else:
        compare_products(ref[0], actual[0])
    same(ref[1], actual[1], "attention")
    if len(ref) != len(actual):
        raise RuntimeError("missing correction factors")
    if len(ref) == 3:
        same(ref[2][0], actual[2][0], "left correction")
        same(ref[2][1], actual[2][1], "right correction")
    return retained


class Graphs:
    def __init__(self, q, k, v, job, choices, emit):
        self.reference = choices[0].name
        self.arms = {}
        self.pipes = {}
        self.audit = []
        self.checked = []
        batch = len(q)
        for choice in choices:
            start = time.monotonic()
            factorial = isinstance(choice, FactorialVariant)
            pipe = (FactorialPrep if factorial else OptimizedPrep)(q.device, job, batch, choice)
            expected = 0 if choice.batch_noise or batch == 1 else min(choice.stream_limit, batch)
            if len(pipe.streams) != expected or len({s.cuda_stream for s in pipe.streams}) != expected:
                raise RuntimeError(f"{choice.name} requires {expected} distinct worker streams")
            options = {}
            if isinstance(choice, GraphVariant):
                options = dict(
                    token_major=choice.direct_output, fuse_projections=choice.fuse_projections, retain_factors=True
                )
            extra = {}
            if factorial:
                options["correction_stream"] = pipe.correction_stream
                extra["correction_streams"] = int(pipe.correction_stream is not None)
            graph = Replay(
                pipe,
                (q, k, v),
                True,
                execute_fn=lambda x, y, z, pipe=pipe, options=options: fused_product(pipe, x, y, z, **options),
            )
            if (
                isinstance(choice, GraphVariant)
                and graph.outputs[1].transpose(1, 2).is_contiguous() != choice.direct_output
            ):
                raise RuntimeError("wrong graph output layout")
            self.pipes[choice.name] = pipe
            self.arms[choice.name] = graph
            if choice.name == self.reference:
                self.oracle = graph
                if factorial:
                    # The timed reference itself uses direct writes. Compare it
                    # against separate storage to avoid replaying into its slots.
                    self.oracle = Replay(
                        pipe,
                        (q, k, v),
                        True,
                        execute_fn=lambda x, y, z, pipe=pipe, options=options: fused_product(pipe, x, y, z, **options),
                    )
            torch.cuda.synchronize()
            emit(
                event="captured",
                arm=choice.name,
                config=asdict(choice),
                streams=len(pipe.streams),
                seconds=time.monotonic() - start,
                **extra,
            )

    def check_layer(self, index, q, k, v, emit):
        if index != len(self.checked):
            raise RuntimeError("nonsequential checked forward")
        pipe = self.pipes[self.reference]
        ref = self.oracle(q, k, v)
        ((prep, _, total, hashes),) = ref[0]
        retained = {}
        for name, graph in self.arms.items():
            if graph is not self.oracle:
                try:
                    tiles = equivalent(ref, graph(q, k, v), self.pipes[name].variant)
                    if tiles is not None:
                        retained[name] = tiles
                except Exception as exc:
                    emit(event="failed_equivalence", arm=name, layer=index, reason=str(exc)[:500])
                    raise
        if not bool(torch.isfinite(ref[1]).all()):
            raise FloatingPointError("nonfinite attention")
        if len(q) <= 2:
            result = audit(pipe, prep, total, hashes, 128, 128)
            self.audit.append(result)
            record = {"audit": result}
        else:
            records = opening_records(prep, total, hashes, len(q))
            record = {"opening_sha256": [hashlib.sha256(row).hexdigest() for row in records]}
        self.checked.append(index)
        if retained:
            record["retained_tiles"] = retained
            if index in (0, 15, 31):
                timing = graph_times(self.arms)
                for name, graph in self.arms.items():
                    equivalent(ref, graph.outputs, self.pipes[name].variant)
                emit(event="graph_timings", layer=index, **timing)
        emit(event="checked", layer=index, arms=list(self.arms), **record)
        return ref[1]


def run_case(model, tok, job, fold, phase, batch, log):
    from transformers.models.llama import modeling_llama as ll

    def emit(**event):
        log({"batch": batch, "phase": phase, **event})

    choices = selection(phase, batch)
    reference = choices[0].name
    direct_inputs = {c.name for c in choices if isinstance(c, GraphVariant) and c.direct_inputs}
    direct_outputs = {c.name for c in choices if isinstance(c, GraphVariant) and c.direct_output}
    names = (*CONTROLS, *(v.name for v in choices))
    layers = {id(layer.self_attn): idx for idx, layer in enumerate(model.model.layers)}
    if len(layers) != 32 or model.config._attn_implementation != "sdpa":
        raise RuntimeError("unexpected model or backend")
    tokens, prompts = _token_ids(tok, batch, 129)
    tokens = tokens.cuda()
    native = ll.ALL_ATTENTION_FUNCTIONS["sdpa"]
    seen = []
    graphs = None
    active = None
    checking = False
    verifying = False
    emit(event="case", arms=names, prompts=prompts)

    def hook(module, q, k, v, *args, **kwargs):
        nonlocal graphs
        index = layers[id(module)]
        if index != len(seen):
            raise RuntimeError("skipped layer")
        seen.append(index)
        if active in CONTROLS:
            return native(module, q, k, v, *args, **kwargs)
        if kwargs.get("dropout", 0) or abs(kwargs.get("scaling", 128**-0.5) - 128**-0.5) > 1e-8:
            raise ValueError("unexpected attention settings")
        x, y, z = (t.transpose(1, 2) for t in (q, k, v))
        if x.shape != (batch, 128, 32, 128) or y.shape != (batch, 128, 8, 128) or z.shape != y.shape:
            raise ValueError("invalid QKV geometry")
        if graphs is None:
            if not checking or index:
                raise RuntimeError("missing reference capture")
            graphs = Graphs(x, y, z, job, choices, emit)
        if checking:
            out = graphs.check_layer(index, x, y, z, emit)
        else:
            graph = graphs.arms[active]
            if active in direct_inputs:
                product = fold.replay(index, graph, (x, y, z))
                if verifying:
                    equivalent(graphs.oracle(x, y, z), product, graphs.pipes[active].variant)
            else:
                product = graph(x, y, z)
            out = product[1]
        out = out.transpose(1, 2)
        if active in direct_outputs:
            if not out.is_contiguous():
                raise RuntimeError("direct output would require a copy")
            return out, None
        return out.contiguous(), None

    def forward(name, check=False, verify=False):
        nonlocal active, checking, verifying
        if name not in names or (check and name != reference):
            raise ValueError(name)
        seen.clear()
        active, checking, verifying = name, check, verify
        if phase in ("graph", "factorial"):
            fold.bind(graphs.arms[name] if not check and name in direct_inputs else None)
        fold.start(name if name in CONTROLS else "fold", check or verify)
        result = model(input_ids=tokens[:, :128], use_cache=False).logits
        fold.finish()
        if len(seen) != 32 or result.shape[:2] != (batch, 128):
            raise RuntimeError("incomplete model forward")
        return result

    dispatch = type(ll.ALL_ATTENTION_FUNCTIONS)()
    dispatch["sdpa"] = hook
    with _CAPTURE_LOCK, fold.install(ll), patch.object(ll, "ALL_ATTENTION_FUNCTIONS", dispatch):
        ref = forward("sdpa")
        bf = compare_logits(ref, forward("fold_sdpa"), tokens)
        proof = forward(reference, True)
        predicted = compare_logits(ref, proof, tokens)
        del ref
        if graphs.checked != list(range(32)) or list(graphs.arms) != list(names[2:]):
            raise RuntimeError("incomplete checked forward")
        for name in graphs.arms:
            same(proof, forward(name, verify=name in direct_inputs), name + ".logits")
        del proof
        result = coverage(graphs.audit, batch * 32 * 4096 * 8256) if batch <= 2 else None
        emit(
            event="accuracy",
            clean=bf,
            proof=predicted,
            checked=list(graphs.arms),
            fresh_audit=result,
            direct_verified=sorted(direct_inputs),
        )
        # Full rotations of the order so every method occupies every position equally often.
        trials = len(names) * (5 if phase in ("streams", "graph") else 3)
        timing = dict(orders=balanced_orders(names)) if phase == "factorial" else {}
        times = time_calls({name: (lambda name=name: forward(name)) for name in names}, trials, **timing)
        emit(
            event="timings",
            arms=names,
            rounds=trials,
            times=times,
            peak_bytes=torch.cuda.max_memory_allocated(),
            **timing,
        )


@torch.no_grad()
def run(path, log, *, graph_ab=False, factorial=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pouw.upstream.job_header import JobHeader, WeightsKey

    info = _local_provenance(Path(path))
    if info.get("download_commit") != REVISION:
        raise RuntimeError("wrong model revision")
    job = WeightsKey(bytes.fromhex(B_HEADER)), JobHeader(bytes.fromhex(A_HEADER))
    cases = FACTORIAL_CASES if factorial else GRAPH_CASES if graph_ab else CASES
    log(
        {
            "event": "sweep_design",
            "checkpoint": info,
            "cases": cases,
            "a_header": A_HEADER,
            "b_header": B_HEADER,
        }
    )
    for test in gates("streams"):
        required(test)
        log({"event": "preflight", "name": test.__name__})
    opts = {"local_files_only": True, "trust_remote_code": False, "token": False}
    tok = AutoTokenizer.from_pretrained(path, **opts)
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
    fold = (DirectFold if graph_ab or factorial else Fold)(model, log)
    for phase, batches in cases.items():
        if phase in ("kernels", "graph", "factorial"):
            for test in gates(phase):
                required(test)
                log({"event": "preflight", "name": test.__name__})
        for batch in batches:
            torch.cuda.reset_peak_memory_stats()
            run_case(model, tok, job, fold, phase, batch, log)
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
    log({"event": "complete", "cases": sum(map(len, cases.values()))})
