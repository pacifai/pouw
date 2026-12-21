"""Exercise the split prover, live ledger and independent reader together."""

import json
import sys
import time
from collections import Counter
from unittest.mock import Mock

import pytest
import torch

from . import full_run, run_pod
from .full_attention import batches
from .full_engine import layout
from .full_layout import DENSE, DYNAMIC, HEADS, PICKS, SPLIT_DOMAIN, Batch, child, child_prefix
from .full_ledger import Ledger, Submission
from .full_split import partition
from .test_split_audit import check, split_records


def submission(b):
    return Submission(
        b,
        torch.zeros(b.size, 128 if b.dynamic else 64, dtype=torch.uint8),
        torch.zeros(b.grid, dtype=torch.uint8),
        b"" if b.dynamic else bytes(64),
        None,
    )


def test_mixed_head_preserves_child_indices_and_separates_roots():
    raw, session = bytes(76), bytes(32)
    coords = ((0, 256, 1, 0, 1), (1, 255, 1, 0, 1), (2, 256, 1, 0, 1))
    b = Batch(3, 0, "head", coords, 256)
    head = submission(b)
    head.source = (torch.zeros(3, 4, 4096, dtype=torch.int8), torch.ones(3, 4, 512, dtype=torch.bfloat16))
    live = [head, submission(Batch(3, 0, "pv", ((0, 256, 1, 0, 3),), 256))]

    def seal(seq=0):
        return partition(raw, session, seq, (3, 0), (3, 31), live)

    envelope, roots, groups = seal()
    assert set(groups) == {"prefill/dense", "decode/dense", "decode/pv"}
    for key, expected in (("decode/dense", {0, 2}), ("prefill/dense", {1})):
        picks = groups[key].picks(bytes.fromhex(roots[key]), live)[0]
        assert sum(sum(c.values()) for c in picks.values()) == PICKS
        assert {i for i, _, _ in picks} == expected
        first = next(iter(picks))
        job = next(head.open(raw, [first], SPLIT_DOMAIN))[0]
        assert job == child(raw, child_prefix(raw, b, SPLIT_DOMAIN), first[0])
    for evidence, row, key in (
        (head.hashes, 1, "prefill/dense"),
        (head.roots, 2, "decode/dense"),
        (live[1].hashes, 0, "decode/pv"),
    ):
        evidence[row].view(-1)[0] = 1
        changed, new, _ = seal()
        assert changed != envelope and {k for k in roots if new[k] != roots[k]} == {key}
        evidence[row].view(-1)[0] = 0
    assert seal()[1] == roots
    assert all(seal(1)[1][k] != v for k, v in roots.items())


def test_six_verdicts_through_live_ledger(monkeypatch):
    # Use the real smoke schedule, GPU-shaped digest grids and full sampling.
    # Only operand regeneration and CPU answers are stand-ins.
    events = []
    ledger = Ledger(events.append, time.monotonic() + 300, batch=4, length=256, outputs=5, split=True)
    ledger.session, ledger.raw = bytes(32), bytes(76)
    ledger.first, ledger.last = (0, 0), (len(ledger.plan.plan) - 1, 31)
    ledger.cpu = ledger.gpu = 0
    ledger.executing_step = None
    ledger.timing = Mock()
    ledger.window = []

    def add(i, op, coords, padded):
        ledger.window.append(submission(ledger.plan.take(i, op, coords, padded)))

    for index, entries in enumerate(ledger.plan.plan):
        ledger.step(index, entries)
        slots = layout(entries, 256)
        for i in range(32):
            ledger.plan.next_layer(index, i)
            for op in DENSE:
                for coords in (slots.prompt, slots.decode):
                    if coords:
                        add(i, op, coords, len(coords))
            for coords, _, _, _, padded in batches(entries, 256):
                for op in DYNAMIC:
                    add(i, op, coords, padded)
        for i in HEADS:
            add(i, "head", slots.head, len(slots.head))
        ledger.end_step(index)

    def opened(self, raw, indices, domain):
        assert domain == SPLIT_DOMAIN
        for tags in indices.values():
            yield next(iter(tags))

    class Answers:
        def check(self, raw, tasks, *, diagnose, submit_first):
            assert submit_first and not diagnose
            self.cpu_seconds = [0.01] * len(tasks)
            checks = [("match", "", time.time(), 123)] * len(tasks)
            checks[tasks.index("prefill/pv")] = ("policy", "numerical rejection", time.time(), 123)
            checks[tasks.index("decode/qk")] = ("mismatch", "digest mismatch", time.time(), 123)
            return checks

    monkeypatch.setattr(Submission, "open", opened)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    ledger.workers = Answers()
    ledger.issued = time.time()
    ledger.finish()
    seal, verdict, credit = events
    assert len(seal["commitments"]) == 6 and verdict["picks"] == 6 * PICKS
    assert not verdict["complete"] and 0 < credit["credited_fraction"] < 1
    assert sum((r["work"] for r in verdict["commitments"].values()), Counter()) == ledger.plan.expected
    rows = split_records()
    rows[3:6] = [dict(row, mode="smoke", commitment_mode="phase_product") for row in events]
    result = check(json.loads(json.dumps(rows)))
    groups = result["commitment_groups"]
    assert groups["total"]["completed"] == 4
    for key, r in verdict["commitments"].items():
        assert groups[key]["credited_macs"] == pytest.approx(r["credited"])
        assert (r["credited"] == 0) == (key in {"prefill/pv", "decode/qk"})
    assert groups["decode"]["credited_macs"] == pytest.approx(
        groups["decode/dense"]["credited_macs"] + groups["decode/pv"]["credited_macs"]
    )


def test_split_plans_and_budget(monkeypatch, capsys):
    args = [
        "run_pod.py",
        "plan",
        "--benchmark-arg=--suite=full-long",
        "--max-hours=3.5",
        "--max-gpu-price=4.40",
        "--split-commitments",
    ]
    monkeypatch.setattr(sys, "argv", args)
    run_pod.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["commitment_mode"] == "phase_product" and plan["gpu_upper_bound_usd"] == pytest.approx(15.40)
    assert plan["commands"]["benchmark"].endswith("--split-commitments")
    for bad in (args[:-1], args + ["--max-hours=3.51"], args + ["--max-gpu-price=4.41"]):
        monkeypatch.setattr(sys, "argv", bad)
        with pytest.raises(SystemExit):
            run_pod.main()
    monkeypatch.setattr(sys, "argv", ["full_run", "--plan", "--split-commitments"])
    full_run.main()
    assert json.loads(capsys.readouterr().out)["commitment_mode"] == "phase_product"


@pytest.mark.parametrize(
    "suite,hours,price",
    [("full-long", 1.5, 4.40), ("pv-diagnostic", 0.75, 4.40), ("request-long", 2.5, 5), ("pearl-repro", 0.5, 5)],
)
def test_other_suite_time_limits(monkeypatch, capsys, suite, hours, price):
    args = ["run_pod.py", "plan", f"--benchmark-arg=--suite={suite}", f"--max-gpu-price={price}"]
    monkeypatch.setattr(sys, "argv", args + [f"--max-hours={hours}"])
    run_pod.main()
    assert json.loads(capsys.readouterr().out)["max_hours"] == hours
    monkeypatch.setattr(sys, "argv", args + [f"--max-hours={hours + 0.01}"])
    with pytest.raises(SystemExit):
        run_pod.main()
