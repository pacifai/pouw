import math

import pytest
from bench import BATCHES
from hopper import PERIODS
from report import render, report
from serving import INTERVALS, STEPS, WIDTHS


def fixture():
    yield dict(event="checked", tiles=sum((m + 3) // 4 * 2 for m in (1, 2, 4, 8, 16, 24, 65)) * len(PERIODS))
    yield dict(
        event="serving_start",
        intervals=list(INTERVALS),
        batches=list(BATCHES),
        repeats=3,
        decode_steps=STEPS - 1,
        projections_per_step=129,
        checkpoint_scope="dense+head",
    )
    check = {"mismatches": [0] * STEPS}
    for p in INTERVALS:
        for op in (*WIDTHS, "head", "isolated_qk", "isolated_pv"):
            for m in (1, 128) if op.startswith("isolated") else (*BATCHES, 128):
                yield dict(
                    event="isolated",
                    operation=op,
                    rows=m,
                    k=4096,
                    interval=p,
                    checkpoints=math.ceil(4096 / p) if p else 0,
                )
        for b in BATCHES:
            against = {
                a: dict(layers=[dict(mismatches=0)] * STEPS, logits=check)
                for a in (["A", "B"] if p else ["A"] if p == 0 else [])
            }
            yield dict(event="serving_audit", batch=b, interval=p, digests=129 * STEPS if p else 0, against=against)
            for i in range(3):
                yield dict(
                    event="serving_trial",
                    batch=b,
                    interval=p,
                    repeat=i,
                    prefill_ms=2 if p is None else 3,
                    decode_ms=1,
                    generate_ms=20,
                    against_a=check,
                    against_b=check,
                    against_warmup=check,
                )
    for event in ("isolated_complete", "serving_complete", "complete"):
        yield dict(event=event)


def test_report():
    rows = report(list(fixture()))
    assert len(rows) == 40
    assert rows[-1][2]["prefill_ms"] == {"median": 3, "A": 50, "B": 0}
    assert "16 C512" in list(render(rows))[-1]


def test_reject_missing_trial():
    data = list(fixture())
    data.pop(-4)
    with pytest.raises(ValueError, match="serving_trial"):
        report(data)
