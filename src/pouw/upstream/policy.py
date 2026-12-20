"""Explain an upstream V4 numerical policy rejection without changing the verdict."""

from pearl_mining import diagnose_jackpot_policy_v4

from .job_header import JobHeader
from .proofs import Proof

_LABELS = (
    "liveness (A)",
    "liveness (B)",
    "noise floor (A)",
    "noise floor (B)",
    "unpredictable summands",
    "noise coverage (A)",
    "noise coverage (B)",
)


def _failures(report: str) -> list[str]:
    lines = report.splitlines() if isinstance(report, str) else []
    if len(lines) != 1 + len(_LABELS):
        raise RuntimeError("incomplete V4 policy report")
    failures = []
    for label, line in zip(_LABELS, lines[1:], strict=True):
        name, _, result = line.strip().partition(": ")
        state, _, values = result.partition(" ")
        if name != label or state not in ("pass", "fail") or not values:
            raise RuntimeError(f"unexpected V4 policy report for {label}")
        if state == "fail":
            failures.append(name)
    if not failures or lines[0] != f"jackpot policy rejected ({failures[0]})":
        raise RuntimeError("V4 diagnostic disagrees with numerical policy rejection")
    return failures


def policy_rejection(proof: Proof, header: JobHeader) -> dict:
    """Only call after tile_hash has returned (None, "") on this same proof."""
    try:
        report = Proof._guarded(diagnose_jackpot_policy_v4, header.upstream(), proof.plain)
    except Exception as exc:
        # Never classify a broken diagnostic as an invalid opening.
        raise RuntimeError("V4 policy diagnostic failed") from exc
    return {"checks": _failures(report), "report": report}
