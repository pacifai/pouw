"""Fixed-trace comparisons keep the official verdict and reject missing evidence."""

import json

import pytest

from scripts.long_verification.deadlines import report
from scripts.long_verification.verify import PICKS, credited_share

from .test_split_audit import split_records


def sample(state="match", scope="decode/dense", age=90.0):
    rows = split_records(failure=scope, reason="late")
    verdict = rows[4]
    verdict.update(max_open_age_s=age, wall_s=age + 1)
    for key, part in verdict["commitments"].items():
        part.update(late_outcomes={}, late_draws={})
        if key == scope:
            tag = next(iter(part["draws"]))
            part.update(max_open_age_s=age, late_outcomes={state: 1}, late_draws={tag: {state: 3}})
    return rows


def run(tmp_path, rows):
    path = tmp_path / "fixture.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return report(path)["groups"]


@pytest.mark.parametrize("state", ["match", "zero", "policy", "roots", "mismatch", "invalid"])
def test_late_worker_outcome(tmp_path, state):
    group = run(tmp_path, sample(state))["decode/dense"]
    limits = group["by_opening_limit_s"]
    assert limits["60"]["macs"] == limits["75"]["macs"] == 0
    assert limits["90"] == limits["120"]
    expected = {"match": credited_share(0), "zero": credited_share(3)}.get(state, 0)
    assert limits["90"]["fraction"] == pytest.approx(expected)
    eligible = {"match": 1.0, "policy": 1 - 3 / PICKS, "zero": 1 - 3 / PICKS}.get(state)
    assert group["estimated_numerical_eligibility_ignoring_time"] == eligible


def test_later_limits_are_inclusive(tmp_path):
    group = run(tmp_path, sample(age=90.01))["decode/dense"]["by_opening_limit_s"]
    assert group["90"]["passing"] == 0
    assert group["105"]["passing"] == 1


def test_reject_unavailable_or_inconsistent_diagnostics(tmp_path):
    with pytest.raises(ValueError, match="missing pre-deadline"):
        run(tmp_path, split_records())
    with pytest.raises(ValueError, match="attention zero"):
        run(tmp_path, sample("zero", "decode/pv"))
    rows = sample()
    rows[4]["commitments"]["decode/dense"]["late_outcomes"] = {"match": 2}
    with pytest.raises(ValueError, match="bad late outcomes"):
        run(tmp_path, rows)
    rows = sample()
    rows[4]["commitments"]["decode/dense"]["late_draws"] = {}
    with pytest.raises(ValueError, match="late draw group"):
        run(tmp_path, rows)
