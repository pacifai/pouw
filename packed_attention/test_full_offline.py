"""Selected work, sparse windows and BF16 checks in the independent ledger reader."""

import json
from collections import Counter

import pytest

from scripts.long_verification.tradeoffs import report, timing_names, window
from scripts.long_verification.verify import PICKS, VOCAB, Audit, Schedule, credited_share

from .full_policy import Policy, required


@pytest.mark.parametrize(
    "policy",
    [
        Policy(),
        Policy.parse("dense", "head"),
        Policy.parse("qk", "o,pv", "bf16-shadow"),
        Policy.parse("none", "attention"),
    ],
)
def test_reconstruction(policy):
    plan = Schedule("smoke", policy.as_dict())
    assert plan.expected == required(4, 256, 5)
    assert plan.selected == policy.select(plan.expected)
    assert sum((work for work, _ in plan.layers), Counter()) == plan.selected
    assert all(bool(macs) == bool(launches) for macs, launches in plan.layers)
    if policy.shadow:
        assert plan.graphs == {"decode_16": 256, "decode_attention_32": 256, "prefill_attention_16": 160}
        assert "pv" not in timing_names(plan, "prefill")
        assert {"pv", "qk", "attention", "attention_shared"} <= timing_names(plan, "mixed")


@pytest.mark.parametrize("prefill", [["head", "head"], ["down", "attention"], ["qk", "down"], []])
def test_bad_policy(prefill):
    with pytest.raises(ValueError):
        Schedule("smoke", dict(prefill=prefill, decode=[], output="pouw"))


def head_records():
    # The four first predictions occur on steps 0, 2, 3 and 4. The last
    # four steps run ordinary inference without any new commitments.
    policy = Policy.parse("head", "none", "bf16-shadow").as_dict()
    plan = Schedule("smoke", policy)
    geometry = dict(mode="smoke", policy=policy, **plan.geometry)
    ledger = dict(mode="smoke", policy=policy, schedule=plan.digest, expected=dict(plan.expected))
    step_times = dict.fromkeys(plan.steps, 1.0)
    device = {kind: dict.fromkeys(("qkv", "o", "gate_up", "down", "attention", "head"), 0.1) for kind in plan.steps}
    same = dict(
        schedule=plan.digest,
        rows=dict(plan.rows),
        steps=dict(plan.steps),
        step_seconds=step_times,
        device_seconds=device,
        prefill=dict(n=4, correct=4, nll=0.2, agree_bf16=4),
        decode=dict(n=16, correct=14, nll=0.3, agree_bf16=16),
    )
    generation = dict(
        **geometry,
        **same,
        projection_calls=9 * 32 * 4,
        attention_calls=9 * 32,
        head_rows=20,
        graph_replays={"head_16": 32},
        generation_seconds=6.0,
        bf16=dict(**same, projection_calls=0, seconds=3.0, trials_s=[2, 3, 4]),
        logit_check=dict(
            method="sha256",
            dtype="torch.float32",
            matched=True,
            steps=9,
            rows=20,
            values=20 * VOCAB,
            bytes=80 * VOCAB,
            check_seconds=0.5,
        ),
    )
    seal = dict(mode="smoke", window=0, first=[0, 31], last=[4, 31], root="01" * 32)
    credit = sum(plan.selected.values()) * credited_share(0)
    verdict = dict(
        **seal,
        credited=credit,
        work=dict(plan.selected),
        commit_age_s=3.0,
        max_open_age_s=4.0,
        assemble_s=0.2,
        wall_s=5.0,
        statuses={"match": 1},
        draws={"prefill/head": {"match": PICKS}},
        distinct=1,
        picks=PICKS,
        accepted=True,
        complete=True,
        unresolved=0,
        bad_draws=0,
        flush_in_step=None,
        flush_s=2.0,
    )
    summary = dict(
        **ledger,
        windows=1,
        completed=1,
        credited=credit,
        credited_fraction=credit / sum(plan.expected.values()),
        selected=dict(plan.selected),
        audited=dict(plan.selected),
        steps=9,
        products=32,
        distinct=1,
        unresolved=0,
        proportional_credit={"prefill/head": credit},
    )
    return [
        dict(event="start", **geometry),
        dict(event="ledger_ready", **ledger, picks=PICKS, layout="pouw/experimental/long-live/v1/"),
        dict(event="full_generation", **generation),
        dict(event="sealed", **seal, batches=32, seconds=3.0, selected=1),
        dict(event="verdict", **verdict),
        dict(event="full_credit", **summary),
        dict(event="full_execution", **generation, end_to_end_seconds=8.5),
        dict(event="complete", **geometry),
    ]


def test_sparse_ledger(tmp_path):
    rows = head_records()
    path = tmp_path / "head.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = report(path)
    summary = report(path, markdown=True)
    assert "2.83×" in summary and "14/16" in summary and "16/16" in summary
    assert "Native BF16 products earn zero" in summary and "20 prediction positions" in summary
    assert "Decode proofs — none" in summary and "0.0000%" in summary
    assert result["output_accounting"]["audited_output_macs"] == 0
    assert result["output_accounting"]["credited_shadow_macs"] == result["window_totals"]["credited_macs"] > 0
    full = result["workload"]["macs"]
    assert result["coverage"]["coverage_points"] == pytest.approx(100 * 4 * 4096 * VOCAB / full)
    assert result["by_step_kind"]["decode_tail"]["coverage"]["macs"] == 0
    assert result["credited_fraction"] == rows[4]["credited"] / full
    assert result["estimated_eligible_fraction"] == 1.0
    assert result["logit_check"]["matched"]
    assert result["cuda"]["attention"]["pouw_components_s"]["native_attention"] == pytest.approx(0.3)
    audit = Audit(rows[0])
    for row in rows[1:]:
        audit.consume(row)
    assert audit.result(False)["coverage"]["decode"]["estimated_eligible_fraction"] is None


@pytest.mark.parametrize(
    ("event", "field", "value"),
    [
        ("ledger_ready", "policy", Policy().as_dict()),
        ("full_generation", "graph_replays", {"head_16": 72}),
        ("full_generation", "logit_check", {"dtype": "torch.float32", "matched": False, "method": "sha256"}),
        ("sealed", "first", [0, 0]),
        ("sealed", "first", [2, 31]),
        ("sealed", "last", [8, 31]),
        ("verdict", "draws", {"decode/head": {"match": PICKS}}),
        ("full_credit", "selected", {}),
        ("full_credit", "credited_fraction", credited_share(0)),
        ("complete", "policy", Policy().as_dict()),
    ],
)
def test_sparse_ledger_rejects_changes(event, field, value):
    rows = head_records()
    row = next(r for r in rows if r["event"] == event)
    row[field] = value
    audit = Audit(rows[0])
    with pytest.raises((ValueError, KeyError)):
        for row in rows[1:]:
            audit.consume(row)


def test_flush_can_cross_only_unselected_layers():
    plan = Schedule("smoke", Policy.parse("head", "none").as_dict())
    first = dict(head_records()[4], last=[0, 31])
    for step in [1, 2]:
        assert window(dict(first, flush_in_step=step), plan)["flush_in_step"] == step
    for step in [0, 3, None]:
        with pytest.raises(ValueError, match="flush"):
            window(dict(first, flush_in_step=step), plan)


@pytest.mark.parametrize("failure", ["policy", "roots"])
def test_policy_failure_is_distinct_from_missing_numerical_evidence(failure):
    rows = head_records()
    rows[4].update(
        credited=0.0,
        complete=False,
        distinct=2,
        unresolved=1,
        statuses={"match": 1, failure: 1},
        draws={"prefill/head": {"match": PICKS - 3, failure: 3}},
    )
    rows[5].update(
        credited=0.0,
        credited_fraction=0.0,
        completed=0,
        distinct=2,
        unresolved=1,
        proportional_credit={"prefill/head": 0.0},
    )
    audit = Audit(rows[0])
    for row in rows[1:]:
        audit.consume(row)
    total = audit.result(False)["coverage"]["total"]
    assert total["minimum_fraction"] == 0.0
    assert total["estimated_eligible_fraction"] == (1 - 3 / PICKS if failure == "policy" else None)
