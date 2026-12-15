"""Full-model prefill comparison with strict per-layer proof and output equivalence.

The 8-stream implementation is the oracle. Newly computed opening records for the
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
from .fidelity import compare_logits
from .fold_ab import Fold
from .fusion_ab import required
from .incremental import fused_product
from .noise_regression import A_HEADER, B_HEADER
from .optimized import BASE, OptimizedPrep, variants
from .parallel_audit import audit
from .prep_ab import same, time_calls
from .rotation import REVISION
from .scale_capture import opening_records

CASES = {"streams": (32, 16), "kernels": (32, 16, 8, 4, 2, 1)}
CONTROLS = ("sdpa", "fold_sdpa")


def selection(phase, batch):
    if batch not in CASES[phase]:
        raise ValueError("unplanned shape")
    return [v for v in variants(batch) if v == BASE or (v.name.startswith("streams") == (phase == "streams"))]


def gates(phase):
    # Each class reads its opt-in variable at import time.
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
    raise ValueError("unknown phase")


def equivalent(ref, actual):
    """Match all noised tensors and openings, the aggregate, hashes, and actual PV."""
    compare_products(ref[0], actual[0])
    same(ref[1], actual[1], "attention")


class Graphs:
    def __init__(self, q, k, v, job, choices, emit):
        self.arms = {}
        self.pipes = {}
        self.audit = []
        self.checked = []
        batch = len(q)
        for choice in choices:
            start = time.monotonic()
            pipe = OptimizedPrep(q.device, job, batch, choice)
            expected = 0 if choice.batch_noise or batch == 1 else min(choice.stream_limit, batch)
            if len(pipe.streams) != expected or len({s.cuda_stream for s in pipe.streams}) != expected:
                raise RuntimeError(f"{choice.name} requires {expected} distinct worker streams")
            graph = Replay(pipe, (q, k, v), True, execute_fn=lambda x, y, z, pipe=pipe: fused_product(pipe, x, y, z))
            self.pipes[choice.name] = pipe
            self.arms[choice.name] = graph
            torch.cuda.synchronize()
            emit(
                event="captured",
                arm=choice.name,
                config=asdict(choice),
                streams=len(pipe.streams),
                seconds=time.monotonic() - start,
            )

    def check_layer(self, index, q, k, v, emit):
        if index != len(self.checked):
            raise RuntimeError("nonsequential checked forward")
        pipe = self.pipes[BASE.name]
        ref = self.arms[BASE.name](q, k, v)
        ((prep, _, total, hashes),) = ref[0]
        for name, graph in self.arms.items():
            if name != BASE.name:
                try:
                    equivalent(ref, graph(q, k, v))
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
        emit(event="checked", layer=index, arms=list(self.arms), **record)
        return ref[1]


def run_case(model, tok, job, fold, phase, batch, log):
    from transformers.models.llama import modeling_llama as ll

    def emit(**event):
        log({"batch": batch, "phase": phase, **event})

    choices = selection(phase, batch)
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
            _, out = graphs.arms[active](x, y, z)
        return out.transpose(1, 2).contiguous(), None

    def forward(name, check=False):
        nonlocal active, checking
        if name not in names or (check and name != BASE.name):
            raise ValueError(name)
        seen.clear()
        active, checking = name, check
        fold.start(name if name in CONTROLS else "fold", check)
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
        proof = forward(BASE.name, True)
        predicted = compare_logits(ref, proof, tokens)
        del ref
        if graphs.checked != list(range(32)) or list(graphs.arms) != list(names[2:]):
            raise RuntimeError("incomplete checked forward")
        for name in graphs.arms:
            same(proof, forward(name), name + ".logits")
        del proof
        result = coverage(graphs.audit, batch * 32 * 4096 * 8256) if batch <= 2 else None
        emit(event="accuracy", clean=bf, proof=predicted, checked=list(graphs.arms), fresh_audit=result)
        # Full rotations of the order so every method occupies every position equally often.
        trials = len(names) * (5 if phase == "streams" else 3)
        times = time_calls({name: (lambda name=name: forward(name)) for name in names}, trials)
        emit(
            event="timings",
            arms=names,
            rounds=trials,
            times=times,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )


@torch.no_grad()
def run(path, log):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pouw.upstream.job_header import JobHeader, WeightsKey

    info = _local_provenance(Path(path))
    if info.get("download_commit") != REVISION:
        raise RuntimeError("wrong model revision")
    job = WeightsKey(bytes.fromhex(B_HEADER)), JobHeader(bytes.fromhex(A_HEADER))
    log(
        {
            "event": "sweep_design",
            "checkpoint": info,
            "cases": CASES,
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
    fold = Fold(model, log)
    for phase, batches in CASES.items():
        if phase == "kernels":
            for test in gates(phase):
                required(test)
                log({"event": "preflight", "name": test.__name__})
        for batch in batches:
            torch.cuda.reset_peak_memory_stats()
            run_case(model, tok, job, fold, phase, batch, log)
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
    log({"event": "complete", "cases": sum(map(len, CASES.values()))})
