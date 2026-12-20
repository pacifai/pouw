"""Batch-16 vLLM comparison of three Hadamard choices on the same proof path."""

import gc
import hashlib
import secrets
from statistics import median

import torch

from .capture import _token_ids
from .request_audit import replay
from .request_five import REPEATS, predictions, score
from .request_ops import ROTATIONS, STEPS, TOKENS, B, Products
from .request_profile import Experiments, byte_check, match_native
from .request_routes import coverage, custom_steps
from .request_vllm import Serving, build, engine


def require_full(sample):
    work = coverage(custom_steps(sample.frames, False))
    if any(v["routed_macs"] != v["useful_macs"] for v in work.values()):
        raise RuntimeError("incomplete multiplication coverage")
    return work


def fingerprint(sample):
    h = hashlib.sha256()
    for logits, frame in zip(sample.logits, sample.frames, strict=True):
        h.update(logits.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        for attr in ("owners", "hashes"):
            data = torch.cat([getattr(r, attr).reshape(-1) for r in frame.values()])
            h.update(data.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def summarize(measured):
    result = {}
    for arm in ("native", "eager", "graph"):
        rows = measured[arm]
        if len(rows) != REPEATS:
            raise RuntimeError("incomplete timings")
        result[arm] = {}
        for key in ("prefill_ms", "decode_ms", "generate_ms"):
            ms = median(r[key] for r in rows)
            result[arm][key] = {"ms": ms, "ratio": 1.0 if arm == "native" else ms / result["native"][key]["ms"]}
    return result


def measure(serving, tokens, log, teacher_native):
    native = serving.measure(tokens, "native")
    ref = serving.measure(tokens, "eager")
    work = require_full(ref)
    byte_check(ref, serving.measure(tokens, "graph"))
    digest = fingerprint(ref)
    log(dict(event="reference", sha256=digest, coverage=work))
    order = ("native", "graph", "eager")
    measured = {arm: [] for arm in order}
    for rep in range(REPEATS):
        for arm in order if rep % 2 == 0 else order[::-1]:
            sample = serving.measure(tokens, arm)
            timing = sample.timings()
            if arm == "native":
                match_native(native, sample)
            else:
                if require_full(sample) != work:
                    raise RuntimeError("coverage changed")
                byte_check(ref, sample)
            measured[arm].append(timing)
            log(dict(event="timed", mode=arm, rep=rep, timing=timing))
            del sample
    del ref
    a = predictions(serving.measure(tokens, "native", teacher=True))
    if not torch.equal(teacher_native, a):
        raise RuntimeError("native baseline changed across variants")
    teacher = serving.measure(tokens, "eager", teacher=True)
    graph = serving.measure(tokens, "graph", teacher=True)
    byte_check(teacher, graph)
    if require_full(graph) != work:
        raise RuntimeError("missing teacher proof records")
    score("graph", a, predictions(graph), tokens, log)
    log(dict(event="medians", timings=summarize(measured)))
    return digest


def variant(base, tokens, rotation, emit, *, expected=None, seed=None, teacher_native=None):
    def log(row):
        emit(dict(row, rotation=rotation))

    log(dict(event="variant", rotated=sorted(ROTATIONS[rotation]), stage="audit" if expected else "timing"))
    serving = Experiments(base)
    serving.prover = Products(serving.model, log, rotation=rotation)
    try:
        if expected is None:
            return measure(serving, tokens, log, teacher_native)
        ref = serving.measure(tokens, "eager")
        require_full(ref)
        if fingerprint(ref) != expected:
            raise RuntimeError("commitments, digests or logits changed before replay")
        report = replay(serving.prover, ref.frames, log, report_rejections=True, sample_seed=seed)
        log(dict(event="audit_complete", sha256=expected, report=report))
        return report
    finally:
        serving.release()


@torch.no_grad()
def study(base, tokens, log):
    base.generate(tokens, False, teacher=True)
    native = predictions(base.generate(tokens, False, teacher=True))
    score("native", native, native, tokens, log)
    digests, reports = {}, {}
    for rotation in ROTATIONS:
        digests[rotation] = variant(base, tokens, rotation, log, teacher_native=native)
        gc.collect()
        torch.cuda.empty_cache()
    seed = secrets.token_hex(32)
    log(dict(event="audit_seed", seed=seed))
    for rotation in ("down", "all", "down_attention"):
        reports[rotation] = variant(base, tokens, rotation, log, expected=digests[rotation], seed=seed)
        gc.collect()
        torch.cuda.empty_cache()
    if set(reports) != set(ROTATIONS):
        raise RuntimeError("missing replay")
    log(
        dict(
            event="complete",
            audits=reports,
            checked_passed={k: not r["rejected"] for k, r in reports.items()},
            remote_accepted_macs=0,
        )
    )


def run(path, log):
    def build_log(row):
        if row["event"] == "build":
            row["decode_pv"] = "per_variant"
        log(row)

    build(path, build_log)
    llm = engine(path)
    tokens, prompts = _token_ids(llm.get_tokenizer(), B, TOKENS + STEPS)
    log(dict(event="prompts", hashes=prompts))
    study(Serving(llm, log, make_products=False), tokens.cuda(), log)
