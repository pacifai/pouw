"""Weight diagnostic outcomes by the live MACs represented by each draw."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from analyze import read, reconcile, report


def measure(ledger):
    report(ledger)
    v = [r for r in read(ledger) if r["event"] == "verdict"]
    obs = read(ledger.with_suffix(".observations.ndjson"))
    by_group = defaultdict(Counter)
    targets = Counter()
    terms = defaultdict(Counter)
    for x, window in zip(v, obs, strict=True):
        unit = sum(x["work"].values()) / x["picks"]
        for tag, macs in x["work"].items():
            phase, op = tag.split("/")
            for name in ("total", phase, op, tag):
                targets[name] += macs
        for tag, counts in x["draws"].items():
            phase, op = tag.split("/")
            for name in ("total", phase, op, tag):
                for state, n in counts.items():
                    terms[name][state] += n * unit
        for r in reconcile(x, window):
            if not r["tag"].endswith("/pv") or r["status"] not in ("match", "policy"):
                continue
            phase = r["tag"].split("/")[0]
            for kind in (
                "low" if r["relative_mass"] < 0.1 else "other_mass",
                "final_layer" if r["layer"] == 31 else "other_layers",
            ):
                by_group[phase + "/" + kind][r["status"]] += unit * r["draws"]
    eligibility = {}
    for key, macs in targets.items():
        ct = terms[key]
        unknown = sum(ct[s] for s in ct if s not in ("zero", "policy", "match"))
        failed = ct["policy"] + ct["zero"]
        eligibility[key] = {
            "scheduled_macs": macs,
            "unknown_macs_estimate": unknown,
            "ineligible_macs_estimate": failed,
            "eligible_fraction_estimate": 1 - failed / macs if unknown == 0 else None,
        }

    # The subgroups by probability mass have no known MAC totals. Use the
    # ratio of weighted counts of failed and classified draws in each group.
    def rate(c):
        return c["policy"] / sum(c.values()) if c else None

    return dict(
        eligibility=eligibility,
        pv_weighted_rejection_rates={k: rate(c) for k, c in by_group.items()},
        cache_recycles=sum(r["event"] == "cache_recycle" for r in read(ledger)),
        wall_s=sum(x["wall_s"] for x in v),
        proof_bytes=sum(x["proof_bytes"] for x in v),
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("ledger", type=Path)
    print(json.dumps(measure(args.parse_args().ledger), indent=2, sort_keys=True, allow_nan=False))
