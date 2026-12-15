"""Paired 32-layer test of attention input representations, with unchanged Pearl policy."""

import gc
import hashlib
import json
import time
from pathlib import Path

import torch

from .benchmark import accuracy, native_qk, readout, softmax, timing
from .capture import _local_provenance, capture
from .fidelity import evaluate
from .hopper import Pipeline, hadamard_pair
from .parallel_audit import audit

ARMS = ("balanced", "rotated", "centered_rotated")
PAIRS = ((111, 112), (113, 114), (115, 116), (117, 118))
REVISION = "a2856192dd7c25b842431f39c179a6c2c2f627d1"
TRIALS = 3


def build(arm, n, job):
    if arm not in ARMS:
        raise ValueError(arm)
    pipe = Pipeline(
        n, torch.device("cuda:0"), balance=True, rotate=arm != "balanced", center=arm == "centered_rotated", job=job
    )
    pipe.diagnose_mismatch = True
    return pipe


def rank_one(device):
    """Dense, perfectly aligned and antialigned rows, independent of all signs and jobs."""
    q = torch.ones(1, 16, 32, 128, dtype=torch.bfloat16, device=device)
    k = torch.ones(1, 128, 8, 128, dtype=q.dtype, device=device)
    k[:, 1::2] *= -1
    return q, k


def audit_inputs(pipe, q, k, v=None):
    prepared = pipe.prepare(q, k)
    scores, total, hashes = pipe.compute(prepared)
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite scores")
    stats = audit(pipe, prepared, total, hashes, q.shape[1], k.shape[1])
    if v is not None:
        stats["accuracy"] = accuracy(q, k, v, scores)
    return stats


def controls(jobs, log):
    q, k = rank_one("cuda")
    generator = torch.Generator().manual_seed(20261214)
    uq, uk = [torch.randn(x.shape, generator=generator).bfloat16().cuda() for x in (q, k)]
    for trial, job in enumerate(jobs):
        for kind, a, b in (("iid", uq, uk), ("rank_one", q, k)):
            pipe = build("balanced", 128, job)
            for pair in (None, *PAIRS):
                pipe.rotation = None if pair is None else hadamard_pair(*pair).bfloat16().cuda()
                stats = audit_inputs(pipe, a, b)
                log(dict(event="control", trial=trial, kind=kind, pair=pair, **stats))


@torch.no_grad()
def run(model, log, out):
    from pouw.upstream.job_header import JobHeader, WeightsKey

    checkpoint = _local_provenance(Path(model))
    if checkpoint.get("download_commit") != REVISION:
        raise RuntimeError(f"expected model revision {REVISION}, got {checkpoint}")
    jobs = []
    existing = [
        r
        for file in sorted(out.glob("*.jsonl"))
        for r in map(json.loads, file.read_text().splitlines())
        if r["event"] == "design"
    ]
    if existing:
        for entry in existing[0]["public_jobs"]:
            jobs.append((WeightsKey(bytes.fromhex(entry["b_header"])), JobHeader(bytes.fromhex(entry["a_header"]))))
        if len(jobs) != TRIALS:
            raise ValueError("wrong number of diagnostic jobs")
    else:
        for _ in range(TRIALS):
            key = WeightsKey.new(None, 0x207FFFFF, time.time())
            jobs.append((key, JobHeader.new(key, 0x207FFFFF, time.time())))
    log(
        dict(
            event="design",
            checkpoint=checkpoint,
            arms=ARMS,
            pairs=PAIRS,
            sign_hashes=[hashlib.sha256(hadamard_pair(*p).numpy().tobytes()).hexdigest() for p in PAIRS],
            public_jobs=[dict(b_header=k.raw.hex(), a_header=h.raw.hex()) for k, h in jobs],
        )
    )
    controls(jobs, log)
    # Forward through recovered QK at every layer. Counterbalance execution order.
    for trial, job in enumerate(jobs):
        for arm in ARMS[trial:] + ARMS[:trial]:

            def emit(data, trial=trial, arm=arm):
                log(dict(trial=trial, arm=arm, **data))

            emit({"event": "model_start"})
            result = evaluate(
                model, emit, timing, native_qk, readout, softmax, pipeline=build(arm, 128, job), metrics=accuracy
            )
            emit(result)
            gc.collect()
            torch.cuda.empty_cache()

    # Isolate representation changes from propagated activation changes.
    data, metadata = capture(model, list(range(32)), 2, 2048)
    log(dict(event="capture", metadata=metadata))
    for batch, queries, n in ((1, 1, 128), (1, 1, 2048), (2, 128, 128)):
        for arm in ARMS:
            pipe = build(arm, n, jobs[0])
            for layer in range(32):
                q, k, v = data[layer]
                q = q[:batch, n - queries : n].contiguous()
                k, v = k[:batch, :n].contiguous(), v[:batch, :n].contiguous()
                stats = audit_inputs(pipe, q, k, v)
                times = timing({"bf16_qk": lambda: native_qk(q, k), "fresh_qk": lambda: pipe(q, k)}, 11)
                log(
                    dict(
                        event="fixed",
                        layer=layer,
                        arm=arm,
                        trial=0,
                        batch=batch,
                        queries=queries,
                        length=n,
                        timings=times,
                        **stats,
                    )
                )
    log(
        dict(
            event="complete",
            trials=TRIALS,
            models=len(ARMS) * TRIALS,
            controls=2 * (len(PAIRS) + 1) * TRIALS,
            fixed=32 * len(ARMS) * 3,
        )
    )
