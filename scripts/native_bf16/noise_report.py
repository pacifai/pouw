"""Summarize matched BF16 trials by pooling counts and pairing times within each repeat."""

import argparse
import json
import math
import statistics
from pathlib import Path


def accuracy(rows):
    def total(key):
        return sum(r[key] for r in rows)

    n = total("predictions")
    return {
        "comparisons": n,
        "changed": total("top1_changes"),
        "top1_change_pct": 100 * total("top1_changes") / n,
        "top5_overlap_pct": 100 * total("top5_overlap") / (5 * n),
        "logit_bit_diff_pct": 100 * total("bit_mismatches") / total("logit_values"),
        "relative_l2_pct": 100 * math.sqrt(total("squared_error") / total("reference_energy")),
        "mean_kl": total("kl_sum") / n,
        **{a + "_accuracy_pct": 100 * total(a + "_correct") / n for a in ("clean", "noisy")},
        **{a + "_perplexity": math.exp(total(a + "_ce_sum") / n) for a in ("clean", "noisy")},
    }


def projections(rows):
    tests = [test for row in rows for test in row["tests"]]
    if any(len(row["tests"]) != 3 or len(row["pairs_us"]) != 8 for row in rows):
        raise ValueError("incomplete projection trials")
    count = sum(row["values"] for row in rows) * 3
    energy = sum(row["reference_energy"] for row in rows) * 3
    result = {"comparisons": count}
    for arm in ("uncorrected", "corrected"):
        result[arm] = dict(
            bit_diff_pct=100 * sum(t[arm]["bit_mismatches"] for t in tests) / count,
            relative_l2_pct=100 * math.sqrt(sum(t[arm]["squared_error"] for t in tests) / energy),
        )
    result["timing"] = [
        dict(
            operation=r["operation"],
            rows=r["rows"],
            clean_us=r["clean_us"],
            noisy_us=r["noisy_us"],
            overhead_pct=100 * (r["ratio"] - 1),
        )
        for r in rows
    ]
    return result


def report(records):
    if not records or records[-1]["event"] != "complete":
        raise ValueError("incomplete run")
    isolated = [r for r in records if r["event"] == "projection"]
    results = {}
    if isolated:
        results["projections"] = {
            m: projections([r for r in isolated if r["mode"] == m]) for m in sorted({r["mode"] for r in isolated})
        }
        if records[0].get("device") == "cpu":
            return results
    trials = [r for r in records if r["event"] == "noise_serving_trial"]
    batches = (1, 2, 4, 8, 16)
    if sorted((r["batch"], r["repeat"]) for r in trials) != [(b, i) for b in batches for i in range(3)]:
        raise ValueError("wrong batch or repeat")
    if len({t["seed"] for t in trials}) != len(trials):
        raise ValueError("duplicate activation seed")
    for trial in trials:
        if trial["prefill"]["predictions"] != trial["batch"] or trial["decode"]["predictions"] != 8 * trial["batch"]:
            raise ValueError("incomplete predictions")
    metrics = {k: accuracy([t[k] for t in trials]) for k in ("prefill", "decode")}
    metrics["combined"] = accuracy([t[k] for t in trials for k in ("prefill", "decode")])
    times = []
    for b in batches:
        group = [t for t in trials if t["batch"] == b]
        med = statistics.median
        row = {"batch": b}
        for k in ("prefill_ms", "decode_ms", "generate_ms"):
            row[k] = dict(
                clean=med(t["clean"][k] for t in group),
                noisy=med(t["noisy"][k] for t in group),
                overhead_pct=100 * (med(t["noisy"][k] / t["clean"][k] for t in group) - 1),
            )
        times.append(row)
    return dict(positions=sum(batches) * 9, accuracy=metrics, timing=times, **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            report([json.loads(line) for line in args.measurements.read_text().splitlines()]), indent=2, allow_nan=False
        )
    )
