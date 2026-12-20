"""End-to-end prefill measurements, with fail-closed replay outside the forward timer."""

from statistics import median
from time import perf_counter

import torch

from .causality import drift, interventions
from .fidelity import compare_logits
from .integrated import EXPECTED, TOKENS, TOTAL, audit_attention, audit_dense, collect, coverage, signature
from .isolated import PART, TAGS, Isolated, check_all, check_dense, source, verify_parts


def assert_transcript(reference, other, batch=16, tokens=128):
    if tuple(reference) != tuple(other):
        raise RuntimeError("missing transcripts")
    # Compare every jackpot key and every digest, including the four-row dense products.
    checks = []
    for tag, proof in reference.items():
        for a, b in zip(proof[-2:], other[tag][-2:], strict=True):
            if a.shape != b.shape or a.shape[0] != 2048:
                raise RuntimeError("wrong proof dimensions")
            x, y = (v.view(16, 128, -1)[:batch, :tokens] for v in (a, b))
            checks.append((x == y).all())
    if not torch.stack(checks).all():
        raise RuntimeError("prefix transcript changed")


def timings(rows):
    if not rows or any(min(row.values()) <= 0 for row in rows):
        raise RuntimeError("missing timings")
    ms = {k: median(row[k] for row in rows) for k in rows[0]}
    ratio = {
        f"{a}_over_{b}": median(row[a] / row[b] for row in rows)
        for a, b in (("A", "native"), ("B", "native"), ("B", "A"))
    }
    return dict(samples=len(rows), median_ms=ms, ratios=ratio)


def precheck(engine, captures, proofs, log):
    from concurrent.futures import ThreadPoolExecutor

    data = source(*captures[0])
    with ThreadPoolExecutor(1) as pool:
        jobs = verify_parts(engine, 0, slice(0, PART), data, proofs, pool)
        for name, task in jobs:
            n, bad = task.result()
            if bad:
                log(dict(event="policy_warning", kind=name, examples=bad[:3]))
    log(dict(event="prefix_precheck", sequences=PART // TOKENS))


def study(model, bench, tokens, log, repeats, *, fixed_padding=False):
    ids = tokens[:, :TOKENS]

    def native(x):
        return model(input_ids=x, use_cache=False).logits

    engine = Isolated(bench, fixed_padding=fixed_padding)
    log(dict(event="padding", qk="public_signs" if fixed_padding else "cyclic_prefix"))
    expected = coverage(EXPECTED)
    log(dict(event="schedule", jobs=engine.ka.shape[0] * engine.ka.shape[1], part=PART))
    ref = native(ids)
    first, launches, records = bench.forward(ids)
    hits, owners = collect(launches)
    del launches
    sig = signature(records)
    log(dict(event="baseline_loaded", bytes=torch.cuda.memory_allocated()))
    alt, proofs, captures = engine.forward(ids)
    torch.cuda.synchronize()
    log(dict(event="prefix_loaded", bytes=torch.cuda.memory_allocated(), peak=torch.cuda.max_memory_allocated()))
    if bench.last_coverage != expected or tuple(proofs) != tuple(TAGS.values()):
        raise RuntimeError("wrong routed domain")
    log(
        dict(
            event="routes",
            macs=expected,
            total=TOTAL,
            remote_accepted_macs=0,
            dense_replicas_per_token=4,
            credit_per_token=1,
        )
    )
    for name, out in (("A", first), ("B", alt)):
        log(
            dict(
                event="accuracy",
                arm=name,
                **compare_logits(ref, out, tokens),
                last_token=compare_logits(ref[:, -1:], out[:, -1:], tokens[:, -2:]),
            )
        )
    precheck(engine, captures, proofs, log)

    def measure(arm):
        torch.cuda.synchronize()
        start = perf_counter()
        if arm == "native":
            logits = native(ids)
        elif arm == "A":
            logits, launches, snapshots = bench.forward(ids)
        elif arm == "B":
            logits, receipts, _ = engine.forward(ids)
        else:
            raise ValueError(arm)
        torch.cuda.synchronize()
        ms = (perf_counter() - start) * 1000
        if arm == "A":
            _, keys = collect(launches)
            if keys != owners or not torch.equal(sig, signature(snapshots)) or bench.last_coverage != expected:
                raise RuntimeError("inconsistent baseline")
        if arm == "B":
            assert_transcript(proofs, receipts)
        if not torch.equal(logits, {"native": ref, "A": first, "B": alt}[arm]):
            raise RuntimeError("unstable logits")
        return ms

    rows = []
    orders = (
        ("native", "A", "B"),
        ("B", "A", "native"),
        ("A", "B", "native"),
        ("native", "B", "A"),
        ("B", "native", "A"),
        ("A", "native", "B"),
    )
    for i in range(repeats):
        order = orders[i % len(orders)]
        row = {arm: measure(arm) for arm in order}
        rows.append(row)
        log(dict(event="pair", pair=i, order=order, ms=row))
    result = timings(rows)
    log(dict(event="timing_before_replay", **result))

    for change, modified, b, t in interventions(ids):
        for arm, base in (("native", ref), ("A", first), ("B", alt)):
            if arm == "native":
                other = native(modified)
            elif arm == "A":
                other, launches, views = bench.forward(modified)
                collect(launches)
                del launches, views
                if bench.last_coverage != expected:
                    raise RuntimeError("incomplete baseline intervention")
            else:
                other, changed, inputs = engine.forward(modified)
                assert_transcript(proofs, changed, b, t)
                del changed, inputs
            stats = drift(base[:b, :t], other[:b, :t])
            exact = torch.equal(base[:b, :t], other[:b, :t])
            log(
                dict(
                    event="causality",
                    arm=arm,
                    intervention=change,
                    identical=exact,
                    same_transcript=True if arm == "B" else None,
                    **stats,
                )
            )
            if arm in ("native", "B") and not exact:
                raise RuntimeError("prefix instability")
            del other
    del measure
    log(dict(event="replay_begin", peak=torch.cuda.max_memory_allocated()))
    if fixed_padding:
        from concurrent.futures import ThreadPoolExecutor

        # Use the budget for a full audit of the modified arm. The original
        # integrated baseline was audited separately under its own suite.
        with ThreadPoolExecutor(1) as pool:
            dense_task = pool.submit(check_dense, engine, proofs, log)
            bt = check_all(engine, captures, proofs, log)
            bd = dense_task.result()
        log(
            dict(
                event="complete",
                A="timing control, no new CPU audit",
                B=dict(dense=bd, attention=bt),
                routed_fraction=sum(expected.values()) / TOTAL,
                remote_accepted_macs=0,
                **result,
            )
        )
        return
    bd = check_dense(engine, proofs, log)
    ad = audit_dense(bench.blocks, hits)
    log(dict(event="baseline_dense", **ad))
    del hits
    bt = check_all(engine, captures, proofs, log)
    del captures
    at = audit_attention(bench.attention, records, log)
    log(
        dict(
            event="complete",
            A=dict(**ad, **at),
            B=dict(dense=bd, attention=bt),
            routed_fraction=sum(expected.values()) / TOTAL,
            remote_accepted_macs=0,
            **result,
        )
    )
