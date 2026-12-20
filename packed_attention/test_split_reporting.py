"""Report actual phase credit, including successful groups in incomplete windows."""

import json

import pytest

from scripts.long_verification.tradeoffs import report

from .full_policy import Policy
from .test_split_audit import split_records


def test_split_report(tmp_path):
    rows = split_records()
    path = tmp_path / "split.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = report(path)
    text = report(path, markdown=True)
    verdict = next(row for row in rows if row["event"] == "verdict")
    assert result["commitment_mode"] == "phase_product"
    assert result["window_totals"]["count"] == 1 and result["window_totals"]["complete"] == 0
    assert result["window_totals"]["wall_s"] == verdict["wall_s"]
    window = result["windows"][0]
    groups = result["commitment_groups"]
    assert groups["total"]["completed"] == 5 and groups["total"]["commitments"] == 6
    assert groups["prefill/pv"]["credited_macs"] == 0 < groups["decode/pv"]["credited_macs"]
    assert groups["prefill/pv"]["distinct_statuses"]["policy"] == 1
    assert sum(groups[phase]["credited_macs"] for phase in ("prefill", "decode")) == pytest.approx(verdict["credited"])
    for scope, part in verdict["commitments"].items():
        assert window["commitments"][scope]["credited_macs"] == part["credited"]
        group = groups[scope]
        assert group["credited_macs"] == pytest.approx(part["credited"])
        assert group["credited_fraction"] == pytest.approx(part["credited"] / sum(part["work"].values()))
        assert group["credited_workload_fraction"] == pytest.approx(part["credited"] / result["workload"]["macs"])
    for key in ("dense", "qk", "pv"):
        credit = sum(groups[f"{phase}/{key}"]["credited_macs"] for phase in ("prefill", "decode"))
        assert groups[key]["credited_macs"] == pytest.approx(credit)
    assert "whole windows only" not in result["interpretation"]
    assert "| Dense + head | Decode | 1/1 |" in text
    assert "| PV | Prefill | 0/1 |" in text
    assert "| PV | Decode | 1/1 |" in text
    assert "| All | Both | 5/6 |" in text
    assert "PV, prefill — `policy` × 1" in text
    assert "Estimated numerical eligibility of audited work — >99.999%" in text


def test_shadow_report_distinguishes_missing_evidence_from_skipped_work(tmp_path):
    policy = Policy.parse("none", "head,qk", "bf16-shadow")
    rows = split_records(policy, "decode/qk", "roots")
    path = tmp_path / "shadow.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = report(path)
    groups = result["commitment_groups"]
    text = report(path, markdown=True)
    assert groups["decode/qk"]["estimated_eligible_fraction"] is None
    assert groups["decode/dense"]["credited_macs"] == result["output_accounting"]["credited_shadow_macs"] > 0
    assert groups["decode/dense"]["audited_macs"] < groups["decode/dense"]["expected_macs"]
    assert result["output_accounting"]["credited_output_macs"] == 0
    assert "Independent shadow commitments" in text
    assert "| QK | Decode | 0/1 | unknown |" in text and "QK, decode — `roots` × 1" in text
    assert "| All | Prefill | — | — |" in text
