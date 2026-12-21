"""Replay only the opening cutoff against fixed, completed split verdicts.

No new proof is checked. These estimates keep the original groups, receipt
times, commitment decisions and numerical results. They are never payable.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .verify import PICKS, STATUSES, Audit, close, counts, credited_share, require, unique
else:
    from verify import PICKS, STATUSES, Audit, close, counts, credited_share, require, unique

LIMITS = (60, 75, 90, 105, 120)


def outcomes(part):
    """Recover the recorded worker results before the 60-second rule was applied."""
    states = Counter(part["statuses"])
    late = states.pop("late", 0)
    require("late_outcomes" in part and "late_draws" in part, "missing pre-deadline diagnostics")
    hidden = counts(part["late_outcomes"])
    require(sum(hidden.values()) == late and hidden.keys() <= STATUSES - {"late"}, "bad late outcomes")
    require(isinstance(part["late_draws"], dict), "invalid late draws")
    affected = {tag: table["late"] for tag, table in part["draws"].items() if "late" in table}
    require(affected.keys() == part["late_draws"].keys(), "missing or extra late draw group")
    recovered = Counter()
    for tag, n in affected.items():
        draws = counts(part["late_draws"][tag])
        require(sum(draws.values()) == n, "bad late draw count")
        require(tag.split("/")[1] not in ("qk", "pv") or not draws["zero"], "unexpected attention zero")
        recovered.update(draws)
    require(recovered.keys() == hidden.keys() and recovered >= hidden, "inconsistent late draws")
    states.update(hidden)
    all_draws = sum((Counter(table) for table in part["draws"].values()), Counter())
    all_draws.pop("late", None)
    all_draws.update(recovered)
    return states, all_draws


def summarize(checked, parts):
    require(checked["complete_run"] and "commitment_groups" in checked, "expected completed split run")
    groups = checked["commitment_groups"]
    results = {}
    stats = defaultdict(Counter)
    credits = defaultdict(list)
    for scope, part in parts:
        phase, family = scope.split("/")
        states, draws = outcomes(part)
        work = sum(part["work"].values())
        valid = part["accepted"] and states.keys() <= {"match", "zero"}
        possible = work * credited_share(draws["zero"]) if valid else 0.0
        for key in (scope, phase, family, "total"):
            s = stats[key]
            s["work"] += work
            s["unknown"] += int(bool(states.keys() - {"match", "zero", "policy"}))
            s["ineligible"] += work * (draws["policy"] + draws["zero"]) / PICKS
            for limit in LIMITS:
                if valid and part["max_open_age_s"] <= limit:
                    credits[key, limit].append(possible)
    for key, group in groups.items():
        s = stats[key]
        require(s["work"] == group["audited_macs"], "work differs from audited verdicts")
        totals = {t: math.fsum(credits[key, t]) for t in LIMITS}
        require(close(totals[60], group["credited_macs"]), "60-second credit differs from ledger")
        require(len(credits[key, 60]) == group["completed"], "60-second count differs from ledger")
        eligible = None if not s["work"] or s["unknown"] else 1 - s["ineligible"] / s["work"]
        results[key] = dict(
            expected_macs=group["expected_macs"],
            commitments=group["commitments"],
            estimated_numerical_eligibility_ignoring_time=eligible,
            by_opening_limit_s={
                str(limit): dict(
                    passing=len(credits[key, limit]),
                    macs=totals[limit],
                    fraction=totals[limit] / group["expected_macs"],
                )
                for limit in LIMITS
            },
        )
    return dict(
        interpretation="Only 60 s is official. Other rows are fixed-trace estimates with no change to execution.",
        mode=checked["mode"],
        schedule=checked["schedule"],
        groups=results,
    )


def report(ledger):
    with ledger.open(encoding="utf-8") as src:
        audit = Audit(json.loads(next(src, ""), object_pairs_hook=unique))
        require(audit.split, "a split ledger is required")
        parts = []
        for line in src:
            row = json.loads(line, object_pairs_hook=unique)
            audit.consume(row)
            if row["event"] == "verdict":
                parts.extend(row["commitments"].items())
    return summarize(audit.result(False), parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.ledger), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as error:
        parser.exit(1, f"{args.ledger}: {error}\n")
