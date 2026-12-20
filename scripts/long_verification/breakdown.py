"""Additional descriptive checks on already reconciled PV observations.

Usage: python3 -B breakdown.py pv96.jsonl
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from analyze import contrast, rate, read, reconcile, report
from verify import require

NAMES = (
    "liveness (A)",
    "liveness (B)",
    "noise floor (A)",
    "noise floor (B)",
    "unpredictable summands",
    "noise coverage (A)",
    "noise coverage (B)",
)


def class_name(r):
    ratio = r["context"] / r["live_keys"]
    if r["max_mass"] * ratio < 0.1:
        return "all_heads_low"
    if r["relative_mass"] < 0.1:
        return "low_average_mixed"
    if r["min_mass"] * ratio < 0.1:
        return "one_or_more_low"
    return "no_low_heads"


def compare(rows):
    """Compute a conditional comparison only where both groups occur."""
    by = defaultdict(lambda: ([], []))
    for r in rows:
        age = (r["context"] - 1) // 128 - r["bank"]
        group = (r["layer"], (r["context"] - 1) // 2048, age < 4, r["live_keys"] == 128)
        by[group][int(r["relative_mass"] < 0.1)].append(r)
    ref = []
    low = []
    strata = 0
    for a, b in by.values():
        if a and b:
            ref.extend(a)
            low.extend(b)
            strata += 1
    return dict(
        strata=strata,
        matched_low=rate(low),
        matched_reference=rate(ref),
        **contrast(rows, lambda r: r["relative_mass"] < 0.1),
    )


def summarize(group):
    rows = [r for r in group if r["status"] in ("match", "policy")]
    parts = {}
    for label, cond in (
        ("all", lambda r: True),
        ("excluding_bank0", lambda r: r["bank"] != 0),
        ("excluding_last_layer", lambda r: r["layer"] != 31),
        ("full_banks", lambda r: r["live_keys"] == 128),
        ("partial_banks", lambda r: r["live_keys"] < 128),
    ):
        parts[label] = compare([r for r in rows if cond(r)])
    classes = ("all_heads_low", "low_average_mixed", "one_or_more_low", "no_low_heads")
    segments = {k: rate([r for r in rows if class_name(r) == k]) for k in classes}
    cuts = [0, 0.01, 0.1, 0.5, 1, 2, 10, float("inf")]
    bins = {
        f"{lo:g} to {hi:g}": rate([r for r in rows if lo <= r["relative_mass"] < hi]) for lo, hi in zip(cuts, cuts[1:])
    }
    packed = {}
    for status in ("match", "policy"):
        subset = [r for r in rows if r["status"] == status]
        if not subset:
            continue
        packed[status] = dict(
            count=len(subset),
            layers=len(set(r["layer"] for r in subset)),
            distinct_queries=len(set((r["step"], r["request"], r["position"], r["layer"]) for r in subset)),
            floor=sum(r["floor_heads"] > 0 for r in subset),
            exactly_zero=sum(r["zero_heads"] > 0 for r in subset),
            smallest_min_rms=min(r["min_rms"] for r in subset),
            smallest_packed_min_rms=min(r["packed_min_rms"] for r in subset),
            median_packed_min_rms=median(r["packed_min_rms"] for r in subset),
            largest_packed_max_rms=max(r["packed_max_rms"] for r in subset),
            median_relative_mass=median(r["relative_mass"] for r in subset),
            mean_mass_below_tenth=sum(r["relative_mass"] < 0.1 for r in subset),
            median_coefficient_of_variation=median(r["mass_cv"] for r in subset),
            median_rms=median(r["min_rms"] for r in subset),
            median_min_relative_mass=median(r["min_mass"] * r["context"] / r["live_keys"] for r in subset),
        )
    return dict(
        all=rate(rows),
        contrasts=parts,
        mass_groups=segments,
        mass_bins=bins,
        packed=packed,
        layer={k: rate([r for r in rows if r["layer"] == k]) for k in range(32)},
    )


def run(ledger):
    result = report(ledger)
    side = read(ledger.with_suffix(".observations.ndjson"))
    main = read(ledger)
    pv = defaultdict(list)
    reason_counts = defaultdict(Counter)
    census = defaultdict(list)
    failures = []
    for v in main:
        if v["event"] != "verdict":
            continue
        w = v["window"]
        for r in reconcile(v, next(side)):
            tag = r["tag"]
            if r["status"] in ("policy", "zero"):
                diag = r["reason"]
                lines = diag["report"].splitlines()[1:]
                details = [line.strip().partition(": ") for line in lines]
                require(tuple(s[0] for s in details) == NAMES, "unexpected check order")
                require(all(s[2].startswith(("pass ", "fail ")) for s in details), "unknown diagnostic state")
                failed = [s[0] for s in details if s[2].startswith("fail ")]
                require(failed and failed == diag["checks"], "failure count does not agree with report")
                if "unpredictable summands" in failed:
                    raw = dict((s[0], s[2]) for s in details)["unpredictable summands"]
                    m = re.fullmatch(r"fail skippable=(\d+) budget=(\d+)", raw)
                    require(m is not None, "bad term-count diagnostic")
                    count, limit = map(int, m.groups())
                    k = 14336 if tag.endswith("/down") else 1024 if tag.endswith(("/pv", "/qk")) else 4096
                    require(limit == 4 * 64 * k // 20 and limit < count <= 4 * 64 * k, "wrong term count")
                    census[tag].append(count / (4 * 64 * k))
                reason_counts[tag][" + ".join(failed)] += 1
                failures.append(
                    dict(
                        window=w,
                        tag=tag,
                        step=r["step"],
                        layer=r["layer"],
                        request=r["request"],
                        position=r["position"],
                        bank=r.get("bank"),
                        batch=r["batch"],
                        coord=str(r["coord"]),
                        draws=r["draws"],
                        checks=" + ".join(failed),
                        **{s[0]: s[2] for s in details},
                    )
                )
            if tag.endswith("/pv"):
                pv[tag].append(r)
    if failures:
        with ledger.with_suffix(".failures.csv").open("w", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=list(failures[0]))
            out.writeheader()
            out.writerows(failures)
    stats = {tag: dict(count=len(x), minimum=min(x), median=median(x), maximum=max(x)) for tag, x in census.items()}
    data = dict(
        failure_sets=reason_counts,
        unique_diagnoses=len(failures),
        numerical_rejections=result["failed_checks"],
        rejected_term_fractions=stats,
        pv={phase: summarize(rows) for phase, rows in pv.items()},
    )
    if {"prefill/pv", "decode/pv"} <= data["pv"].keys():
        with ledger.with_suffix(".layers.csv").open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(
                [
                    "layer",
                    "prefill_rejections",
                    "prefill_samples",
                    "prefill_rate",
                    "decode_rejections",
                    "decode_samples",
                    "decode_rate",
                ]
            )
            for k in range(32):
                pair = [data["pv"][p + "/pv"]["layer"][k] for p in ("prefill", "decode")]
                out.writerow([k, *[v[x] for v in pair for x in ("rejected", "unique", "rate")]])
    return data


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("ledger", type=Path)
    print(json.dumps(run(args.parse_args().ledger), indent=2, sort_keys=True, allow_nan=False))
