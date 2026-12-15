"""Require complete model checks and classified QK work before emitting a timing table."""

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median, quantiles

from .noise_regression import A_HEADER, B_HEADER

ROOT = Path(__file__).resolve().parent
REVISION = "a2856192dd7c25b842431f39c179a6c2c2f627d1"
SHAPES = {"streams": [32, 16], "kernels": [32, 16, 8, 4, 2, 1]}
CHECKS = {
    "streams": {"CudaReadout", "GpuStats", "CudaSeed"},
    "kernels": {"GpuPack", "CudaCommit", "GpuNoise"},
}


def require(flag, why):
    if not flag:
        raise ValueError(why)


def load_index():
    """All 1,024 records in this regression fixture passed exhaustive CPU replay."""
    raw = (ROOT / "replay_vectors.json").read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == "bc08dcfa15accdefda42f5a37e764ea4e55e5d91f927e8c7a357b5aeb4827b0e",
        "changed CPU replay vectors",
    )
    data = json.loads(raw)
    require(
        data["revision"] == REVISION and (data["a_header"], data["b_header"]) == (A_HEADER, B_HEADER),
        "wrong checkpoint or job",
    )
    require(len(data["prompts"]) == len(data["opening_sha256"]) == 32, "incomplete replay")
    mapping = {}
    for i, values in enumerate(data["opening_sha256"]):
        require(len(values) == 32, "incomplete replay layer")
        for j, digest in enumerate(values):
            mapping[i, j] = dict(
                sha256=digest,
                checked=256,
                accepted=256,
                rejected=0,
                mismatches=0,
                useful=8256 * 4096,
                matched=8256 * 4096,
            )
    return data["prompts"], mapping


def count_work(checked, batch, mapping):
    c = Counter()
    for i, ev in enumerate(checked):
        if batch <= 2:
            a = ev["audit"]
            c.update(
                checked=a["tiles_checked"],
                accepted=a["matched_admissible"],
                rejected=a["rejected"],
                mismatches=a["mismatched_tiles"],
                useful=a["useful_causal_qk_macs"],
                matched=a["matched_causal_qk_macs"],
            )
        else:
            require(len(ev["opening_sha256"]) == batch, "missing opening record")
            for j, digest in enumerate(ev["opening_sha256"]):
                old = mapping[i, j]
                require(digest == old["sha256"], f"new record at {batch}/{i}/{j} requires fresh replay")
                c.update({k: old[k] for k in ("checked", "accepted", "rejected", "mismatches", "matched", "useful")})
    require(
        c["checked"] == 8192 * batch == c["accepted"] + c["mismatches"] + c["rejected"],
        "unclassified QK tiles",
    )
    require(0 <= c["matched"] <= c["useful"] == 1082130432 * batch, "missing useful QK work")
    return c


def report(rows):
    require(rows[0]["suite"] == "prep-sweep" and rows[0]["layers"] == list(range(32)), "scope")
    require(rows[-1] == {"event": "complete", "cases": 8}, "incomplete sweep")
    require(not any(e["event"] == "failed_equivalence" for e in rows), "failed candidate")
    (design,) = [r for r in rows if r["event"] == "sweep_design"]
    require(design["cases"] == SHAPES and design["checkpoint"]["download_commit"] == REVISION, "design")
    require((design["a_header"], design["b_header"]) == (A_HEADER, B_HEADER), "wrong job")
    require(
        [(e["phase"], e["batch"]) for e in rows if e["event"] == "case"]
        == [(p, b) for p, bb in SHAPES.items() for b in bb],
        "case order",
    )
    prompts, mapping = load_index()
    summary = []
    for phase, batches in SHAPES.items():
        for batch in batches:
            entries = [e for e in rows if e.get("phase") == phase and e.get("batch") == batch]
            (case,) = [e for e in entries if e["event"] == "case"]
            gates = {x["name"] for x in rows[: rows.index(case)] if x["event"] == "preflight"}
            require(CHECKS["streams"] | CHECKS[phase] <= gates, "required preflight missing")
            arms = ["sdpa", "fold_sdpa", "streams8"]
            arms += (
                [f"streams{n}" for n in (16, 32) if n <= batch]
                if phase == "streams"
                else ["pack", "commit", "noise", "combined"]
            )
            require(case["prompts"] == prompts[:batch] and case["arms"] == arms, "wrong prompts or arms")
            captures = [x for x in entries if x["event"] == "captured"]
            require([x["arm"] for x in captures] == arms[2:], "arm missing")
            for x in captures:
                name = x["arm"]
                cap = int(name[7:]) if name.startswith("streams") else 8
                expect = 0 if batch == 1 or name in ("noise", "combined") else min(batch, cap)
                require(
                    x["streams"] == expect
                    and x["config"]
                    == {
                        "name": name,
                        "stream_limit": cap,
                        "fuse": name in ("pack", "combined"),
                        "batch_commit": name in ("commit", "noise", "combined"),
                        "batch_noise": name in ("noise", "combined"),
                    },
                    "wrong graph configuration",
                )
            checks = [x for x in entries if x["event"] == "checked"]
            require(
                [x["layer"] for x in checks] == list(range(32)) and all(x["arms"] == arms[2:] for x in checks),
                "missing layers",
            )
            c = count_work(checks, batch, mapping)
            (acc,) = [e for e in entries if e["event"] == "accuracy"]
            require(acc["checked"] == arms[2:] and acc["proof"]["predictions"] == batch * 128, "prediction count")
            (trials,) = [e for e in entries if e["event"] == "timings"]
            require(trials["arms"] == arms and set(trials["times"]) == set(arms), "timing arms changed")
            times = {k: v["wall_us"] for k, v in trials["times"].items()}
            for name in arms:
                for unit in ("wall_us", "gpu_us"):
                    t = trials["times"][name][unit]
                    require(
                        len(t) == trials["rounds"] == len(arms) * (5 if phase == "streams" else 3)
                        and all(math.isfinite(x) and x > 0 for x in t)
                        and median(t) == trials["times"][name][unit + "_median"],
                        "invalid timings",
                    )
                ms = median(times[name]) / 1000
                proof = name in arms[2:]
                metric = acc["proof" if proof else "clean"]
                control = "commit" if name == "noise" else "streams8"
                differences = [(a - b) / 1000 for a, b in zip(times[control], times[name], strict=True)]
                q1, _, q3 = quantiles(differences, n=4, method="inclusive")
                summary.append(
                    {
                        "phase": phase,
                        "batch": batch,
                        "arm": name,
                        "ms": ms,
                        "gpu_ms": median(trials["times"][name]["gpu_us"]) / 1000,
                        "gap_to_10pct_ms": ms - 1.10 * median(times["sdpa"]) / 1000,
                        "overhead_pct": 100 * (1000 * ms / median(times["sdpa"]) - 1),
                        "overhead_vs_folded_pct": 100 * (1000 * ms / median(times["fold_sdpa"]) - 1),
                        "speedup_vs_streams8": median(times["streams8"]) / (1000 * ms),
                        "wins_vs_streams8": sum(x < y for x, y in zip(times[name], times["streams8"], strict=True)),
                        "rounds": trials["rounds"],
                        "paired_control": control if proof else None,
                        "paired_wins": sum(v > 0 for v in differences) if proof else None,
                        "paired_saved_q1_ms": q1 if proof else None,
                        "paired_saved_median_ms": median(differences) if proof else None,
                        "paired_saved_q3_ms": q3 if proof else None,
                        "tokens_per_second": batch * 128000 / ms,
                        "matched_pct": 100 * c["matched"] / c["useful"] if proof else None,
                        "tiles": c["checked"] if proof else None,
                        "matched_tiles": c["accepted"] if proof else None,
                        "useful_qk_macs": c["useful"] if proof else None,
                        "matched_qk_macs": c["matched"] if proof else None,
                        "rejected": c["rejected"] if proof else None,
                        "mismatches": c["mismatches"] if proof else None,
                        "top1": metric["agreement_top1"] if name != "sdpa" else 1,
                        "predictions": acc["proof"]["predictions"],
                        "next_token_accuracy": metric.get(
                            "original_top1_accuracy" if name == "sdpa" else "actual_top1_accuracy"
                        ),
                        "mean_kl_nats": metric.get("mean_kl_nats") if name != "sdpa" else 0,
                        "delta_nll_nats": metric.get("delta_nll_nats") if name != "sdpa" else 0,
                    }
                )
    return summary


if __name__ == "__main__":
    src = Path(sys.argv[1])
    rows = list(map(json.loads, src.read_text().splitlines()))
    summary = report(rows)
    out = src.parent / (src.stem + "-analysis")
    out.mkdir(exist_ok=True)
    with (out / "timings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["phase", "batch", "round", "order", "arm", "wall_ms", "gpu_ms"])
        for trial in (t for t in rows if t["event"] == "timings"):
            arms = trial["arms"]
            for i in range(trial["rounds"]):
                offset = i % len(arms)
                for j, arm in enumerate(arms[offset:] + arms[:offset]):
                    times = trial["times"][arm]
                    writer.writerow(
                        [
                            trial["phase"],
                            trial["batch"],
                            i + 1,
                            j + 1,
                            arm,
                            times["wall_us"][i] / 1000,
                            times["gpu_us"][i] / 1000,
                        ]
                    )
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps(summary, indent=2, allow_nan=False))
