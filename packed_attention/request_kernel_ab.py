"""Factorial benchmark with exactly one upstream replay for identical evidence."""

import secrets
from statistics import median

import torch

from .capture import _token_ids
from .request_audit import replay
from .request_five import REPEATS, predictions, score
from .request_ops import DENSE, STEPS, TOKENS, B, check_same
from .request_profile import Experiments, byte_check, match_native
from .request_rotation import fingerprint, require_full
from .request_sm90 import DenseGemm
from .request_vllm import Serving, build, engine

ARMS = {"original": (False, False), "attention": (False, True), "pearl": (True, False), "both": (True, True)}
SHAPES = {(m, p.n, p.k) for p in DENSE for m in ((64,) if p.name == "head" else (64, 2048))}
FIELDS = ("prefill_ms", "decode_ms", "generate_ms")


def statistics(timed):
    if set(timed) != set(ARMS):
        raise RuntimeError("missing kernel arm")

    def med(rows):
        return {k: median(r[k] for r in rows) for k in FIELDS}

    results = {}
    controls = []
    for arm, pairs in timed.items():
        if len(pairs) != REPEATS or any(set(pair) != {"native", "graph"} for pair in pairs):
            raise RuntimeError("incomplete timed pairs")
        native = [pair["native"] for pair in pairs]
        controls.extend(native)
        results[arm] = dict(graph=med([pair["graph"] for pair in pairs]), native=med(native))
    base = med(controls)
    for r in results.values():
        r["ratio"] = {k: r["graph"][k] / base[k] for k in FIELDS}
        r["relative_to_original"] = {k: r["graph"][k] / results["original"]["graph"][k] for k in FIELDS}
    return dict(common_native=base, arms=results)


def check(ref, sample, work):
    if require_full(sample) != work:
        raise RuntimeError("multiplication coverage changed")
    byte_check(ref, sample)
    for t, (a, b) in enumerate(zip(ref.logits, sample.logits, strict=True)):
        check_same(b, a, ("logits", t))


def trial(base, gemm, arm, tokens, native, target, ref, teacher, work, log):
    exp = Experiments(base)
    prod = exp.prover
    dense, attention = ARMS[arm]
    prod.dense_gemm = gemm if dense else None
    prod.fused_attention = attention
    if (
        prod.dense_only
        or prod.rotate is None
        or prod.time is None
        or not all(b.rotate_dense for b in prod.blocks.values())
    ):
        raise RuntimeError("all products and rotations are mandatory")
    log(dict(event="variant", arm=arm, dense=dense, attention=attention))
    try:
        # Compare every dense result and hash, and every QK/PV operand and
        # recovered output, before graph capture. No duplicate work in timings.
        prod.check_kernels = True
        check(ref, exp.measure(tokens, "eager"), work)
        prod.check_kernels = False
        log(dict(event="kernel_check", arm=arm, compiled=len(gemm.cache)))
        check(ref, exp.measure(tokens, "graph"), work)
        other = exp.measure(tokens, "graph", teacher=True)
        check(teacher, other, work)
        score(arm, target, predictions(other), tokens, log)
        del other
        check(ref, exp.measure(tokens, "graph"), work)
        measured = []
        for rep in range(REPEATS):
            order = ("native", "graph") if rep % 2 == 0 else ("graph", "native")
            pair = {}
            for mode in order:
                sample = exp.measure(tokens, mode)
                pair[mode] = sample.timings()
                if mode == "native":
                    match_native(native, sample)
                else:
                    check(ref, sample, work)
                del sample
            measured.append(pair)
            log(dict(event="timed", arm=arm, rep=rep, times=pair))
        if len(exp.graphs) != 2 * STEPS:
            raise RuntimeError("missing captures")
        log(dict(event="matched", arm=arm, reps=REPEATS, graphs=len(exp.graphs), coverage=work))
        return measured
    finally:
        prod.check_kernels = False
        prod.dense_gemm = None
        prod.fused_attention = False
        exp.release()


@torch.no_grad()
def study(base, tokens, log):
    exp = Experiments(base)
    native = exp.measure(tokens, "native")
    target = predictions(exp.measure(tokens, "native", teacher=True))
    score("native", target, target, tokens, log)
    ref = exp.measure(tokens, "eager")
    work = require_full(ref)
    teacher = exp.measure(tokens, "eager", teacher=True)
    if require_full(teacher) != work:
        raise RuntimeError("incorrect teacher coverage")
    digest = fingerprint(ref)
    log(dict(event="reference", sha256=digest, coverage=work))
    gemm = DenseGemm()
    timed = {}
    for arm in ARMS:
        timed[arm] = trial(base, gemm, arm, tokens, native, target, ref, teacher, work, log)
    summary = statistics(timed)
    log(dict(event="medians", summary=summary))
    if fingerprint(ref) != digest or {key[1:] for key in gemm.cache} != SHAPES:
        raise RuntimeError("wrong reference or missing dense shapes")
    del teacher
    seed = secrets.token_hex(32)
    log(dict(event="audit_seed", seed=seed, shared_by=list(ARMS)))
    report = replay(base.prover, ref.frames, log, sample_seed=seed, report_rejections=True)
    log(
        dict(
            event="complete",
            audit=report,
            checked_passed=not report["rejected"],
            sha256=digest,
            shared_by=list(ARMS),
            summary=summary,
            remote_accepted_macs=0,
        )
    )
    if not report["rejected"]:
        from .request_partial import sweep

        del ref
        sweep(base, gemm, tokens, log, target)


def run(path, log):
    from . import fused_pack
    from .request_sm90 import PINS, kernel_class

    build(path, log)
    kernel_class()
    fused_pack._extension()
    log(dict(event="extensions", source_hashes=PINS, decode_left_projection="torch_bf16_original_order"))
    llm = engine(path)
    tokens, hashes = _token_ids(llm.get_tokenizer(), B, TOKENS + STEPS)
    log(dict(event="prompts", hashes=hashes))
    study(Serving(llm, log), tokens.cuda(), log)
