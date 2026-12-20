"""Check the PV observation stream against the recorded ledger and summarize policy failures."""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from verify import Audit, require, unique


def read(path):
    with path.open() as src:
        for line in src:
            yield json.loads(line, object_pairs_hook=unique)


def reconcile(verdict, obs):
    require(obs["window"] == verdict["window"] and obs["root"] == verdict["root"], "wrong window")
    expected = Counter(
        {
            (tag, state): n
            for tag, table in verdict["draws"].items()
            for state, n in table.items()
            if state != "match" or tag.endswith("/pv")
        }
    )
    counts = Counter()
    seen = set()
    for r in obs["observations"]:
        key = (r["batch"], tuple(r["coord"]))
        require(key not in seen and r["draws"] > 0, "duplicate or empty observation")
        seen.add(key)
        status = r["status"] if r["on_time"] else "late"
        counts[r["tag"], status] += r["draws"]
        if r["status"] in ("policy", "zero"):
            require(r["reason"]["checks"] and r["reason"]["report"], "no numerical report")
        if r["tag"].endswith("/pv"):
            require(0 <= r["mass"] <= 1.0001 and 0 < r["live_keys"] <= 128, "bad bank")
            require(abs(r["mass"] * r["context"] / r["live_keys"] - r["relative_mass"]) < 1e-6, "bad mass ratio")
    require(counts == expected, "missing or changed observation")
    return obs["observations"]


def rate(rows):
    n = len(rows)
    rejected = sum(r["status"] == "policy" for r in rows)
    return dict(unique=n, rejected=rejected, rate=rejected / n if n else None)


def contrast(rows, label):
    # Standardize within layer, context length, recent vs older banks and live width.
    groups = defaultdict(lambda: ([], []))
    arms = ([], [])
    for r in rows:
        arm = int(label(r))
        age = (r["context"] - 1) // 128 - r["bank"]
        key = (r["layer"], (r["context"] - 1) // 2048, age < 4, r["live_keys"] == 128)
        arms[arm].append(r)
        groups[key][arm].append(r)
    weight = effect = 0
    for high, low in groups.values():
        if high and low:
            w = len(high) * len(low) / (len(low) + len(high))
            weight += w
            effect += w * (rate(low)["rate"] - rate(high)["rate"])
    return dict(
        exposed=rate(arms[1]),
        reference=rate(arms[0]),
        matched_strata=sum(bool(a and b) for a, b in groups.values()),
        adjusted_rate_difference=effect / weight if weight else None,
    )


def phase_report(rows):
    rows = [r for r in rows if r["status"] in ("match", "policy")]
    metrics = ("relative_mass", "mass", "min_mass", "mass_cv", "min_rms", "packed_min_rms", "code_zeros")
    result = dict(
        all=rate(rows),
        low_mean=contrast(rows, lambda r: r["relative_mass"] < 0.1),
        low_head=contrast(rows, lambda r: r["min_mass"] * r["context"] / r["live_keys"] < 0.1),
        below_floor=contrast(rows, lambda r: r["floor_heads"] > 0),
    )
    for status in ("policy", "match"):
        part = [r for r in rows if r["status"] == status]
        result[status] = {key: statistics.median(r[key] for r in part) for key in metrics} if part else {}
    return result


def report(ledger):
    source = iter(read(ledger))
    audit = Audit(next(source))
    side = iter(read(ledger.with_suffix(".observations.ndjson")))
    pv = defaultdict(list)
    failures = defaultdict(Counter)
    checks = defaultdict(Counter)
    for row in source:
        audit.consume(row)
        if row["event"] != "verdict":
            continue
        obs = next(side, None)
        require(obs is not None, "missing diagnostic window")
        for r in reconcile(row, obs):
            tag = r["tag"]
            if r["status"] != "match":
                failures[tag][r["status"]] += 1
            if r["status"] in ("policy", "zero"):
                checks[tag].update(r["reason"]["checks"])
            if tag.endswith("/pv"):
                pv[tag].append(r)
    require(next(side, None) is None, "orphan observations")
    result = audit.result(False)
    return dict(
        windows=result["verdicts"],
        schedule=result["schedule"],
        unique_nonmatches=failures,
        failed_checks=checks,
        pv={tag: phase_report(items) for tag, items in pv.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    print(json.dumps(report(parser.parse_args().ledger), indent=2, sort_keys=True, allow_nan=False))
