"""Measure actual plugin launches independently of the configured mining policy."""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

from .request_ops import DENSE, STEPS, TOKENS, VOCAB, B, counts, guard

SUFFIXES = dict(qkv="self_attn.qkv_proj", o="self_attn.o_proj", gate_up="mlp.gate_up_proj", down="mlp.down_proj")


def layout(step, head):
    if step not in range(STEPS):
        raise ValueError("unexpected step")
    m = B if step else B * TOKENS
    calls = [(f"model.layers.{p.layer}.{SUFFIXES[p.name]}", m, p.n, p.k) for p in DENSE if p.name != "head"]
    if head:
        calls.append(("lm_head", B, VOCAB, 4096))
    return calls


def coverage(steps):
    if len(steps) != STEPS:
        raise RuntimeError("incomplete generation")
    result = {}
    for phase, ids in (("prefill", [0]), ("decode", range(1, STEPS)), ("total", range(STEPS))):
        work, routed, reasons = Counter(), Counter(), Counter()
        launches = 0
        for t in ids:
            live = counts(t)
            seen = steps[t]["routed"]
            if any(v < 0 or v > live[k] for k, v in seen.items()):
                raise RuntimeError("impossible work count")
            work.update(live)
            routed.update(seen)
            reasons.update(steps[t].get("uncovered", {}))
            launches += steps[t]["launches"]
        result[phase] = dict(
            useful_macs=sum(work.values()),
            routed_macs=sum(routed.values()),
            fraction=sum(routed.values()) / sum(work.values()),
            by_group=dict(routed),
            launches=launches,
            uncovered_plugin_calls=dict(reasons),
        )
    return result


def custom_steps(frames, dense_only):
    if len(frames) != STEPS:
        raise RuntimeError("missing proof records")
    return [dict(routed=guard(t, frame, dense_only), launches=len(frame)) for t, frame in enumerate(frames)]


def plugin_steps(calls, arm, threshold):
    """One row per actual apply_linear, including all declined attempts."""
    if arm not in ("off", "stock", "strict"):
        raise ValueError(arm)
    strict = arm == "strict"
    steps, offset = [], 0
    for t in range(STEPS):
        expected = layout(t, strict)
        observed = calls[offset : offset + len(expected)]
        if [r[:4] for r in observed] != expected:
            gap = next(
                (i for i, (r, e) in enumerate(zip(observed, expected, strict=False)) if r[:4] != e), len(observed)
            )
            raise RuntimeError(
                f"unexpected plugin calls in step {t}, position {gap}: "
                f"{observed[gap : gap + 1]} expected {expected[gap : gap + 1]}"
            )
        offset += len(observed)
        routed, uncovered, padded = Counter(), Counter(), Counter()
        evidence = []
        for name, m, n, k, returned, bucket, recorded in observed:
            if bucket and bucket < m:
                raise RuntimeError("short mining launch")
            if returned and not bucket:
                raise RuntimeError("missing launch trace")
            if not returned:
                reason = "disabled" if arm == "off" else ("below_threshold" if m < threshold else "declined")
                uncovered[reason] += 1
                evidence.append("-")
            elif not recorded:
                uncovered["hits_disabled"] += 1
                evidence.append("x")
            else:
                routed["head" if name == "lm_head" else "projections"] += m * n * k
                padded[bucket] += 1
                evidence.append("+")
        if strict and uncovered:
            raise RuntimeError(f"strict mode missed dense work in step {t}: {uncovered}")
        if arm == "off" and any(row[4] or row[5] for row in observed):
            raise RuntimeError("mining enabled in control")
        steps.append(
            dict(
                routed=dict(routed),
                launches=sum(padded.values()),
                buckets=dict(padded),
                uncovered=dict(uncovered),
                evidence="".join(evidence),
            )
        )
    if offset != len(calls):
        raise RuntimeError("extra plugin calls")
    return steps


@contextmanager
def observe(arm):
    from vllm_miner import linear_op, pipeline
    from vllm_miner.settings import miner_settings

    launch = pipeline._launch_stages
    attempt = linear_op._try_mine
    stages = []
    calls = []

    def record(*args, **kwargs):
        out = launch(*args, **kwargs)
        a = args[2] if len(args) > 2 else kwargs["a_launch"]
        stages.append((a.shape[0], bool(kwargs["record_hits"])))
        return out

    def mine(state, x2d, bias):
        i = len(stages)
        out = attempt(state, x2d, bias)
        if len(stages) > i + 1:
            raise RuntimeError("multiple successful launches for one attempt")
        bucket, hits = stages[i] if i < len(stages) else (0, False)
        calls.append((state.layer_name, x2d.shape[0], state.n, state.k, out is not None, bucket, hits))
        return out

    with (
        patch.object(miner_settings(), "no_mining", arm == "off"),
        patch.object(linear_op, "_try_mine", mine),
        patch.object(pipeline, "_launch_stages", record),
    ):
        yield calls
    if sum(bool(row[5]) for row in calls) != len(stages):
        raise RuntimeError("unattributed mining launches")
