"""Full-model noising regression and direct attention fusion, fixed diagnostic job."""

import gc
import hashlib
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from .cache_ab import CASES, Experiment, compare_products, preflight, run_case
from .capture import _local_provenance
from .device_prep import Replay
from .hopper import projections
from .noise_regression import A_HEADER, B_HEADER, TARGETS
from .prep_ab import same
from .rotation import REVISION


def integrated(pipe, launch, q, k, v):
    p = pipe.batched(q, k)
    left, right = projections(p.ready)
    inv_a = p.ready.alpha.float().reciprocal()[:, None, :] * p.sa
    inv_b = p.ready.gamma.float().reciprocal()[:, None, :] * p.sb
    output, total, hashes = launch(p.ready.x, p.ready.y, p.ready.keys, left, right, inv_a, inv_b, v)
    return ((p, None, total, hashes),), output


def diagnose(target, old, new, pipe):
    from pouw.upstream import CommittedProduct, EncodedMatrix

    from .reconcile import compare_tile

    *_, seq, query, key, expected_a, expected_b = target
    i, j = 4 * query, key - target[7]
    before, _, old_total, old_hashes = old
    after, _, new_total, new_hashes = new
    for x, y in zip(before.proofs[seq], after.proofs[seq], strict=True):
        same(x, y, "fixed regression opening")
    same(before.ready.keys, after.ready.keys, "fixed regression keys")
    a, b = (EncodedMatrix.encode(x[seq].cpu().contiguous()) for x in (before.a, before.b))
    product = CommittedProduct(pipe.header, (pipe.key,), a, b)
    digest, error = product.proof(i, j).tile_hash(pipe.header)
    if error or digest is None:
        raise RuntimeError(f"prior regression point ineligible {target} {error}")

    def matches(hashes):
        return hashes[seq, query, j // 64].cpu().numpy().tobytes() == bytes(digest)

    prior = compare_tile(pipe, before, old_total, seq, i, j, 0, digest)
    fixed = compare_tile(pipe, after, new_total, seq, i, j, 0, digest)
    if not matches(new_hashes) or fixed["a_noise"]["count"] or fixed["b_noise"]["count"]:
        raise RuntimeError(f"noising regression failed {target} {fixed}")
    return {
        "event": "regression",
        "target": target,
        "old_matches": matches(old_hashes),
        "new_matches": matches(new_hashes),
        "reproduced_counts": (prior["a_noise"]["count"], prior["b_noise"]["count"]) == (expected_a, expected_b),
        "old_a": prior["a_noise"]["count"],
        "old_b": prior["b_noise"]["count"],
        "new_a": fixed["a_noise"]["count"],
        "new_b": fixed["b_noise"]["count"],
    }


class Fusion(Experiment):
    def __init__(self, q, k, v, job, prefixes):
        super().__init__(q, k, v, job, prefixes, exact=True)
        self.old = Experiment(q, k, v, job, prefixes, exact=False)
        self.direct = {}
        if q.shape[1] > 1:
            from . import clustered, fused_wgmma

            self.old.audit_store = self.audit_store = {}
            pipe = self.whole
            for name, module in (("direct", fused_wgmma), ("cluster", clustered)):
                self.direct[name] = Replay(
                    pipe,
                    (q, k, v),
                    True,
                    execute_fn=lambda x, y, z, fn=module.launch: integrated(pipe, fn, x, y, z),
                )

    @staticmethod
    def arms(decode, steps):
        if steps > 1:
            return ("sdpa", "old_cached", "rebuilt", "cached")
        if decode:
            return ("sdpa", "old_whole", "whole", "old_cached", "rebuilt", "cached")
        return ("sdpa", "old_whole", "whole", "old_fused", "fused", "direct", "cluster")

    def launch(self, name, layer, q, k, v, check=False):
        if name in self.direct:
            return self.direct[name](q, k, v)
        if name.startswith("old_"):
            return self.old.launch(name[4:], layer, q, k, v, check)
        return super().launch(name, layer, q, k, v, check)

    def checked(self, name, layer, q, k, v):
        if name.startswith("old_"):
            return self.old.checked(name[4:], layer, q, k, v)
        if name == "direct":
            direct, a = self.launch("direct", layer, q, k, v)
            cluster, b = self.launch("cluster", layer, q, k, v)
            compare_products(direct, cluster)
            same(a, b, "cluster.output")
        return super().checked(name, layer, q, k, v)

    def regression(self, name, layer, q, k, v, steps, emit):
        if not name.startswith("old_"):
            return
        arm = name[4:]
        signature = (q.shape[0], q.shape[1], self.whole.n, steps, arm, k.shape[1], layer)
        targets = [x for x in TARGETS if x[:7] == signature]
        if not targets:
            return
        before, _ = self.launch(name, layer, q, k, v, True)
        after, _ = self.launch(arm, layer, q, k, v, True)
        for target in targets:
            i = int(target[7] != 0)
            pipe = (self.split.prefix, self.split.tail)[i] if arm == "cached" else self.whole
            emit(diagnose(target, before[i], after[i], pipe))


class LongDecode(Fusion):
    """Synchronize the two audited launches separately. Never instrument timings."""

    def checked(self, name, layer, q, k, v):
        diagnose = name == "cached" and layer >= 29
        self.diagnostic_layer = layer if diagnose else None
        if diagnose:
            torch.cuda.synchronize()
            maxima = [float(z.abs().max()) for z in (q, k, v)]
            print("cached decode inputs", layer, maxima, flush=True)
            if not all(torch.isfinite(z).all().item() for z in (q, k, v)):
                raise FloatingPointError(f"invalid inputs at layer {layer}")
        try:
            return super().checked(name, layer, q, k, v)
        finally:
            self.diagnostic_layer = None

    def launch(self, name, layer, q, k, v, check=False):
        inspect = getattr(self, "diagnostic_layer", None) == layer
        if inspect:
            print("starting graph", layer, name, flush=True)
        result = super().launch(name, layer, q, k, v, check)
        if inspect:
            torch.cuda.synchronize()
            print("graph completed", layer, name, flush=True)
        return result


def resume_cases(out, log, info):
    """Allow only inspected, same-pod checkpoints. Never splice a partial case."""
    allowed = {
        "1797268136226301761.jsonl": "82302f994a237cd81d3b7a4d7dca9fd3dd831a75380d4e9c79ea8365892a0037",
    }
    completed = set()
    for filename, digest in allowed.items():
        src = out / filename
        if not src.exists():
            continue
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError("unexpected resume file contents")
        events = [json.loads(s) for s in data.splitlines()]
        design = next(e for e in events if e["event"] == "fusion_design")
        if (design["a_header"], design["b_header"], design["checkpoint"]) != (A_HEADER, B_HEADER, info):
            raise RuntimeError("different job or checkpoint")
        block = []
        for event in events:
            if event["event"] == "case_start":
                block = [event]
            elif block:
                block.append(event)
                if event["event"] == "case_complete":
                    case = (event["batch"], event["queries"], event["length"])
                    if case not in completed:
                        log({"event": "resumed", "case": case, "source": filename, "sha256": digest})
                        for record in block:
                            log(record)
                        completed.add(case)
                    block = []
    return completed


def required(test_class):
    tests = unittest.defaultTestLoader.loadTestsFromTestCase(test_class)
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    if result.testsRun < 1 or result.skipped or not result.wasSuccessful():
        raise RuntimeError("mandatory GPU preflight failed")


@torch.no_grad()
def run(path, log, out, *, long_only=False, profile=False, fold=False, scale=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pouw.upstream.job_header import JobHeader, WeightsKey

    os.environ["PACKED_EXACT_TEST"] = "1"
    from .test_exact_stats import GpuStats

    job = WeightsKey(bytes.fromhex(B_HEADER)), JobHeader(bytes.fromhex(A_HEADER))
    cases = [(8, 1, 2048)] if long_only else CASES
    study = LongDecode if long_only else Fusion
    if profile:
        from .profile_prefill import Profile

        if long_only:
            raise ValueError("profile requires prefill")
        study = Profile
        cases = [c for c in CASES if c[1] == 128]
    if fold:
        from .fold_ab import Fold, FoldStudy

        if not profile:
            raise ValueError("fold requires prefill profile")
        study = FoldStudy
    if scale:
        from .fold_ab import ScaleStudy

        if not fold:
            raise ValueError("large batch study requires folded prefill")
        study = ScaleStudy
        cases = [(b, 128, 128) for b in study.batches]
    info = _local_provenance(Path(path))
    if info.get("download_commit") != REVISION:
        raise RuntimeError("checkpoint changed")
    log(
        {
            "event": "scale_design"
            if scale
            else "fold_design"
            if fold
            else "profile_design"
            if profile
            else "fusion_design",
            "a_header": A_HEADER,
            "b_header": B_HEADER,
            "seeds": [111, 112],
            "checkpoint": info,
            "cases": cases,
            "regressions": 0 if profile else sum(t[:3] in cases for t in TARGETS),
        }
    )
    # Decorators on the test classes are evaluated at module import.
    required(GpuStats)
    log({"event": "exact_stats_ok"})
    preflight(job, log)
    if not long_only and not profile:  # Only the direct and clustered arms need these.
        os.environ["PACKED_FUSED_WGMMA_GPU_TEST"] = "1"
        from . import clustered, fused_wgmma
        from .test_fused_wgmma import CudaFused

        log({"event": "direct_test"})
        required(CudaFused)
        log({"event": "direct_ok"})
        with patch.object(fused_wgmma, "launch", clustered.launch):
            required(CudaFused)
        log({"event": "cluster_ok"})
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
        raise RuntimeError("incomplete model")
    model.eval()
    switches = {"fold": Fold(model, log), "sequence_cache": {}} if fold else {}
    completed = set() if long_only or profile else resume_cases(out, log, info)
    for case in sorted(cases, key=lambda c: c == (8, 1, 2048)):
        if case in completed:
            continue

        def emit(event, case=case):
            log(dict(batch=case[0], queries=case[1], length=case[2], **event))

        torch.cuda.reset_peak_memory_stats()
        emit({"event": "case_start"})
        run_case(model, tok, case, job, emit, study=study, **switches)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        emit({"event": "case_complete"})
    log({"event": "complete", "models": len(cases), "rolling": 0 if long_only or profile else 2})
