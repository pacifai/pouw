"""Independent accounting checks for a local ledger with phase/product commitments."""

import hashlib
import json
from collections import Counter, defaultdict

import pytest

from scripts.long_verification.tradeoffs import timing_names
from scripts.long_verification.verify import PICKS, Audit, Schedule, credited_share

from .full_policy import Policy
from .test_full_offline import head_records


def split_records(policy=Policy(), failure="prefill/pv", reason="policy"):
    """One window with independent decisions and both phases of the smoke workload."""
    rows = head_records()
    plan = Schedule("smoke", policy.as_dict())
    for row in rows:
        if "policy" in row:
            row.update(policy=policy.as_dict(), commitment_mode="phase_product")
        if row["event"] in ("full_generation", "full_execution"):
            if not policy.shadow:
                del row["logit_check"]
            row["device_seconds"] = {k: dict.fromkeys(timing_names(plan, k), 0.1) for k in plan.steps}
            row["graph_replays"] = dict(plan.graphs)
    rows[1]["layout"] = "pouw/experimental/long-live/v2/"
    subsets = defaultdict(dict)
    for tag, macs in plan.selected.items():
        phase, op = tag.split("/")
        group = op if op in {"qk", "pv"} else "dense"
        subsets[f"{phase}/{group}"][tag] = macs
    scopes = {}
    for i, (key, work) in enumerate(sorted(subsets.items()), 1):
        counts, draws = {"match": 1}, {"match": PICKS}
        status = reason if key == failure else "match"
        if status != "match":
            counts[status] = 1
            draws = {"match": PICKS - 3, status: 3}
        complete = status in ("match", "zero")
        scopes[key] = dict(
            work=work,
            root=f"{i:064x}",
            statuses=counts,
            draws={min(work): draws},
            distinct=sum(counts.values()),
            picks=PICKS,
            accepted=True,
            complete=complete,
            unresolved=int(not complete),
            bad_draws=draws.get("zero", 0),
            credited=sum(work.values()) * credited_share(draws.get("zero", 0)) if complete else 0.0,
            commit_age_s=3.0,
            max_open_age_s=4.0,
            proof_bytes=1024 * sum(counts.values()),
        )
    seal, verdict, summary = rows[3:6]
    active = [i for i, (work, _) in enumerate(plan.layers) if work]
    first, last = [list(divmod(i, 32)) for i in (active[0], active[-1])]
    roots = {key: c["root"] for key, c in scopes.items()}
    data = json.dumps([0, first, last, sorted(roots.items())], separators=(",", ":")).encode()
    root = hashlib.sha256(b"pouw/experimental/long-live/v2/envelope" + data).hexdigest()
    seal.update(
        first=first,
        last=last,
        root=root,
        selected=len(scopes),
        commitments=roots,
        batches=sum(n for _, n in plan.layers),
    )
    credit = sum(c["credited"] for c in scopes.values())
    statuses = sum((Counter(c["statuses"]) for c in scopes.values()), Counter())
    verdict.update(
        first=first,
        last=last,
        root=root,
        commitments=scopes,
        work=dict(plan.selected),
        statuses=dict(statuses),
        draws={tag: d for c in scopes.values() for tag, d in c["draws"].items()},
        credited=credit,
        complete=all(c["complete"] for c in scopes.values()),
        **{
            k: sum(c[k] for c in scopes.values())
            for k in ("picks", "distinct", "unresolved", "bad_draws", "proof_bytes")
        },
    )
    summary.update(
        completed=int(verdict["complete"]),
        credited=credit,
        credited_fraction=credit / sum(plan.expected.values()),
        selected=dict(plan.selected),
        audited=dict(plan.selected),
        products=plan.products[-1],
        distinct=verdict["distinct"],
        unresolved=verdict["unresolved"],
        proportional_credit={
            tag: n * c["credited"] / sum(c["work"].values()) for c in scopes.values() for tag, n in c["work"].items()
        },
    )
    return json.loads(json.dumps(rows))


def check(rows, partial=False):
    audit = Audit(rows[0])
    for row in rows[1:]:
        audit.consume(row)
    return audit.result(partial)


def test_mixed_credit_is_measured_by_commitment():
    rows = split_records()
    report = check(rows)
    groups = report["commitment_groups"]
    assert report["completed_windows"] == 0
    assert groups["total"]["completed"] == 5 and groups["total"]["commitments"] == 6
    assert groups["prefill/pv"]["credited_macs"] == 0
    assert groups["prefill/pv"]["estimated_eligible_fraction"] == 1 - 3 / PICKS
    assert groups["decode/pv"]["credited_fraction"] == pytest.approx(credited_share(0))
    assert groups["decode"]["credited_fraction"] == pytest.approx(credited_share(0))
    assert groups["pv"]["credited_macs"] == groups["decode/pv"]["credited_macs"]
    total = groups["total"]["expected_macs"]
    prefill_pv = groups["prefill/pv"]["expected_macs"]
    assert groups["total"]["estimated_eligible_fraction"] == pytest.approx(1 - 3 / PICKS * prefill_pv / total)
    assert groups["total"]["credited_macs"] == pytest.approx((total - prefill_pv) * credited_share(0))
    assert groups["total"]["credited_fraction"] == pytest.approx(rows[5]["credited_fraction"])
    assert groups["decode"]["credited_macs"] == pytest.approx(report["coverage"]["decode"]["minimum_credit"])
    assert groups["decode"]["credited_macs"] > rows[5]["credited_fraction"] * groups["decode"]["expected_macs"]


def test_sparse_policy_and_deduction():
    policy = Policy.parse("none", "head,qk", "bf16-shadow")
    report = check(split_records(policy, "decode/dense", "zero"))
    groups = report["commitment_groups"]
    assert groups["prefill"]["commitments"] == groups["pv"]["selected_macs"] == 0
    assert groups["pv"]["estimated_eligible_fraction"] is None
    assert groups["total"]["completed"] == groups["total"]["commitments"] == 2
    assert groups["decode/qk"]["credited_fraction"] == pytest.approx(credited_share(0))
    dense = groups["dense"]
    assert dense["audited_macs"] == report["coverage"]["decode/head"]["audited"]
    assert dense["credited_macs"] == pytest.approx(dense["audited_macs"] * credited_share(3))
    assert dense["credited_fraction"] == pytest.approx(dense["credited_macs"] / dense["expected_macs"])
    assert report["output_accounting"]["credited_output_macs"] == 0
    assert report["output_accounting"]["credited_shadow_macs"] == pytest.approx(groups["total"]["credited_macs"])


def test_unknown_and_incomplete():
    rows = split_records(reason="mismatch")
    groups = check(rows[:4], partial=True)["commitment_groups"]
    assert groups["total"]["credited_macs"] == groups["total"]["audited_macs"] == 0
    groups = check(rows, partial=True)["commitment_groups"]
    assert groups["total"]["estimated_eligible_fraction"] is None
    assert groups["decode"]["estimated_eligible_fraction"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        lambda seal, verdict, group: seal["commitments"].pop("decode/qk"),
        lambda seal, verdict, group: seal["commitments"].update({"prefill/pv": "ab" * 32}),
        lambda seal, verdict, group: seal["commitments"].update({"decode/qk": group["root"]}),
        lambda seal, verdict, group: verdict["commitments"].pop("decode/qk"),
        lambda seal, verdict, group: group.update(root="12" * 32),
        lambda seal, verdict, group: group.update(work={"decode/pv": 1}),
        lambda seal, verdict, group: group.update(credited=100),
        lambda seal, verdict, group: group.update(picks=PICKS - 1),
        lambda seal, verdict, group: group.update(draws={"decode/pv": {"match": PICKS}}),
        lambda seal, verdict, group: group.update(commit_age_s=1.0),
        lambda seal, verdict, group: group.update(max_open_age_s=61.0),
        lambda seal, verdict, group: group.update(proof_bytes=-1),
        lambda seal, verdict, group: verdict.update(credited=0.0),
        lambda seal, verdict, group: verdict.update(complete=True),
        lambda seal, verdict, group: verdict.update(picks=PICKS),
        lambda seal, verdict, group: verdict.update(draws=group["draws"]),
        lambda seal, verdict, group: verdict.update(proof_bytes=group["proof_bytes"]),
        lambda seal, verdict, group: verdict.update(statuses=group["statuses"]),
    ],
)
def test_tampered_summary_or_group(bad):
    rows = split_records()
    bad(rows[3], rows[4], rows[4]["commitments"]["prefill/pv"])
    with pytest.raises(ValueError):
        check(rows)


def test_no_downgrade():
    rows = split_records()
    del rows[-1]["commitment_mode"]
    with pytest.raises(ValueError):
        check(rows)
    rows = head_records()
    rows[4]["commitments"] = {}
    with pytest.raises(ValueError):
        check(rows)
    assert "commitment_groups" not in check(head_records())


def test_zero_disclosure_requires_static_weights():
    with pytest.raises(ValueError, match="attention"):
        check(split_records(reason="zero"))
