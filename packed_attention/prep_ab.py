"""Paired Llama model forwards for GPU seed derivation and batched preparation."""

import copy
import gc
import json
import statistics
import time
from pathlib import Path

import torch

from .benchmark import accuracy, native_qk, readout, softmax
from .capture import _CAPTURE_LOCK, _local_provenance, _token_ids
from .device_prep import DevicePrep, Replay
from .fidelity import compare_logits
from .hopper import Pipeline
from .parallel_audit import audit
from .rotation import REVISION

PACKED = ("legacy", "device", "serial_graph", "batch_graph", "attention_graph")
ARMS = ("sdpa", "explicit", *PACKED)
CASES = [(b, t, n) for b in (1, 2, 4, 8) for t, n in ((128, 128), (1, 128), (1, 2048))]


def same(a, b, tag):
    if (
        a.shape != b.shape
        or a.dtype != b.dtype
        or not torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    ):
        raise RuntimeError(f"bitwise disagreement in {tag}")


def compare_prepared(ref, candidate, arm, *, lean=False):
    if lean and (candidate.a is not None or candidate.b is not None):
        raise RuntimeError("diagnostic BF16 copies unexpectedly present")
    for field in ("sa", "sb") if lean else ("a", "b", "sa", "sb"):
        same(getattr(ref, field), getattr(candidate, field), arm + "." + field)
    for field in vars(ref.ready):
        same(getattr(ref.ready, field), getattr(candidate.ready, field), arm + "." + field)
    for ri, ci in zip(ref.proofs, candidate.proofs, strict=True):
        for r, c in zip(ri, ci, strict=True):
            same(r, c, arm + ".opening")


def time_calls(calls, repeats, *, orders=None):
    for f in calls.values():
        for _ in range(2):
            f()
    torch.cuda.synchronize()
    names = list(calls)
    results = {n: {"wall_us": [], "gpu_us": []} for n in names}
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i in range(repeats):
        order = orders[i] if orders is not None else names[i % len(names) :] + names[: i % len(names)]
        for name in order:
            start = time.perf_counter_ns()
            begin.record()
            value = calls[name]()
            end.record()
            end.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1000
            del value
            results[name]["wall_us"].append(elapsed)
            results[name]["gpu_us"].append(begin.elapsed_time(end) * 1000)
    for entry in results.values():
        for key in ("wall_us", "gpu_us"):
            entry[key + "_median"] = statistics.median(entry[key])
    return results


class Arms:
    def __init__(self, q, k, v, job):
        self.legacy = Pipeline(k.shape[1], q.device, rotate=True, center=True, job=job)
        self.legacy.diagnose_mismatch = True
        self.device = DevicePrep(k.shape[1], q.device, job, q.shape[0], exact=False)
        self.device.prepare(q, k)
        self.prep = {
            "legacy": self.legacy.prepare,
            "device": self.device.prepare,
            "serial_graph": Replay(self.device, (q, k), False),
            "batch_graph": Replay(self.device, (q, k), True),
        }
        self.full = Replay(self.device, (q, k, v), True, True)

    def run(self, arm, q, k, v):
        if arm == "attention_graph":
            return self.full(q, k, v)
        p = self.prep[arm](q, k)
        scores, total, hashes = self.device.compute(p)
        return p, scores, total, hashes, readout(softmax(scores), v)

    def check(self, q, k, v):
        ref = self.run("legacy", q, k, v)
        for name in PACKED[1:]:
            candidate = self.run(name, q, k, v)
            compare_prepared(ref[0], candidate[0], name)
            for a, b, field in zip(ref[1:], candidate[1:], ("scores", "total", "digest", "output"), strict=True):
                same(a, b, name + "." + field)
        return ref


def new_job():
    from pouw.upstream.job_header import JobHeader, WeightsKey

    key = WeightsKey.new(None, 0x207FFFFF, time.time())
    return key, JobHeader.new(key, 0x207FFFFF, time.time())


def fork_cache(cache):
    """Dynamic cache appends by assigning new tensors. Keep the BF16 prefix fixed."""
    instance = copy.copy(cache)
    instance.layers = [copy.copy(layer) for layer in cache.layers]
    return instance


def run_case(model, tok, case, job, emit):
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
    inputs = tokens[:, n - t : n]
    layers = {id(layer.self_attn): i for i, layer in enumerate(model.model.layers)}
    if len(layers) != 32 or model.config._attn_implementation != "sdpa":
        raise RuntimeError("wrong checkpoint or attention backend")
    original = modeling_llama.ALL_ATTENTION_FUNCTIONS
    sdpa = original["sdpa"]
    arms = None
    active = None
    seen = []
    audits = []

    def hook(module, query, key, value, *args, **kwargs):
        nonlocal arms
        index = layers[id(module)]
        if index != len(seen):
            raise RuntimeError("skipped or duplicated layer")
        seen.append(index)
        if active == "sdpa":
            return sdpa(module, query, key, value, *args, **kwargs)
        q, k, v = (x.transpose(1, 2) for x in (query, key, value))
        if q.shape != (batch, t, 32, 128) or k.shape != (batch, n, 8, 128) or k.shape != v.shape:
            raise RuntimeError(f"unexpected attention shapes {q.shape} {k.shape} {v.shape}")
        if kwargs.get("dropout", 0) or abs(kwargs.get("scaling", 128**-0.5) - 128**-0.5) > 1e-8:
            raise RuntimeError("incorrect scaling/dropout")
        if active == "explicit":
            output = readout(softmax(native_qk(q, k)), v)
        elif active == "check":
            if arms is None:
                start = time.monotonic()
                arms = Arms(q, k, v, job)
                torch.cuda.synchronize()
                emit({"event": "capture_ready", "setup_s": time.monotonic() - start})
            p, scores, total, hashes, output = arms.check(q, k, v)
            result = audit(arms.legacy, p, total, hashes, t, n)
            result["accuracy"] = accuracy(q, k, v, scores)
            audits.append(result)
            emit(dict(event="layer_ab", layer=index, **result))
            if index == 0:
                calls = {name: (lambda f=f: f(q, k)) for name, f in arms.prep.items()}
                emit({"event": "preparation", "layer": 0, "times": time_calls(calls, 11)})
        elif active in PACKED:
            output = arms.run(active, q, k, v)[-1]
        else:
            raise ValueError(active)
        return output.transpose(1, 2).contiguous(), None

    def forward(arm):
        nonlocal active
        active = arm
        seen.clear()
        cache = {"past_key_values": fork_cache(prefix)} if decode else {}
        logits = model(input_ids=inputs, use_cache=decode, **cache).logits
        if len(seen) != 32 or logits.shape[:2] != (batch, t):
            raise RuntimeError("missing model outputs")
        if decode and prefix.get_seq_length() != n - 1:
            raise RuntimeError("reference cache was changed")
        return logits

    with _CAPTURE_LOCK:
        try:
            dispatch = type(original)()
            dispatch["sdpa"] = hook
            modeling_llama.ALL_ATTENTION_FUNCTIONS = dispatch
            reference = forward("sdpa")
            explicit = forward("explicit")
            actual = forward("check")
            if len(audits) != 32:
                raise RuntimeError("incomplete paired forward")
            for arm in PACKED:
                same(actual, forward(arm), arm + ".logits")
            metrics = compare_logits(reference, actual, tokens[:, n - t : n + 1])
            explicit_metrics = compare_logits(reference, explicit, tokens[:, n - t : n + 1])
            del actual, reference, explicit
            times = time_calls({name: (lambda name=name: forward(name)) for name in ARMS}, 7)
            summary = {
                key: sum(x[key] for x in audits)
                for key in (
                    "useful_causal_qk_macs",
                    "eligible_causal_qk_macs",
                    "matched_causal_qk_macs",
                    "tiles_checked",
                    "rejected",
                    "mismatched_tiles",
                    "matched_admissible",
                )
            }
            emit(
                {
                    "event": "model_ab",
                    "prompt_hashes": prompts,
                    "layers": len(audits),
                    "times": times,
                    "accuracy": metrics,
                    "explicit_accuracy": explicit_metrics,
                    "coverage": summary,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "exact_equivalence": True,
                }
            )
        finally:
            modeling_llama.ALL_ATTENTION_FUNCTIONS = original


@torch.no_grad()
def run(path, log, out):
    import os
    import unittest

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pouw.upstream.job_header import JobHeader, WeightsKey

    os.environ["PACKED_SEED_GPU_TEST"] = "1"
    from .test_gpu_seed import CudaSeed

    tests = unittest.defaultTestLoader.loadTestsFromTestCase(CudaSeed)
    tested = unittest.TextTestRunner(verbosity=2).run(tests)
    if tested.testsRun != 2 or tested.skipped or not tested.wasSuccessful():
        raise RuntimeError("CUDA seed tests did not pass")
    log({"event": "gpu_seed_ok"})
    info = _local_provenance(Path(path))
    if info.get("download_commit") != REVISION:
        raise ValueError("checkpoint changed")
    earlier = [
        r
        for f in sorted(out.glob("*.jsonl"))
        for r in map(json.loads, f.read_text().splitlines())
        if r["event"] == "prep_design"
    ]
    if earlier:
        first = earlier[0]
        job = WeightsKey(bytes.fromhex(first["b_header"])), JobHeader(bytes.fromhex(first["a_header"]))
    else:
        job = new_job()
    log(
        {
            "event": "prep_design",
            "checkpoint": info,
            "cases": CASES,
            "arms": ARMS,
            "b_header": job[0].raw.hex(),
            "a_header": job[1].raw.hex(),
            "seeds": [111, 112],
        }
    )
    for batch, t, n in ((2, 1, 128), (2, 128, 128), (1, 1, 2048)):
        log({"event": "preflight", "batch": batch, "queries": t, "length": n})

        def rnd(heads, length, batch=batch):
            return torch.randn(batch, length, heads, 128, device="cuda", dtype=torch.bfloat16)

        q, k, v = rnd(32, t), rnd(8, n), rnd(8, n)
        a = Arms(q, k, v, job)
        a.check(q, k, v)
        a.check(rnd(32, t), rnd(8, n), rnd(8, n))
        a.check(q, k, v)
        del a
    log({"event": "changed_inputs_ok"})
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
    log({"event": "complete", "models": len(CASES), "layers": len(CASES) * 32})
