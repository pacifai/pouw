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
GRAPH_SHAPES = {"graph": [32, 16, 8, 4, 2, 1]}
FACTORIAL_SHAPES = {"factorial": [16]}
FEATURES = ("overlap", "center", "lean", "causal")
DIRECT_INPUTS = {"inputs", "direct", "both"}
CHECKS = {
    "streams": {"CudaReadout", "GpuStats", "CudaSeed"},
    "kernels": {"GpuPack", "CudaCommit", "GpuNoise"},
    "graph": {"GpuProjections"},
    "factorial": {"GpuMasked", "GpuProjections"},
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


def count_work(checked, batch, mapping, *, require_full=False):
    c = Counter()
    for i, ev in enumerate(checked):
        if batch <= 2:
            a = ev["audit"]
            if require_full:
                require(
                    a["tiles_checked"] == a["matched_admissible"] == 256 * batch
                    and a["mismatched_tiles"] == a["rejected"] == 0
                    and a["matched_causal_qk_macs"] == a["useful_causal_qk_macs"] == 8256 * 4096 * batch,
                    f"incomplete QK coverage at batch {batch}, layer {i}",
                )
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


def expected_arms(phase, batch):
    arms = ["sdpa", "fold_sdpa"]
    if phase == "factorial":
        return arms + [
            "_".join(f for bit, f in enumerate(FEATURES) if mask & (1 << bit)) or "previous"
            for mask in range(1 << len(FEATURES))
        ]
    if phase == "graph":
        return arms + ["combined", "inputs", "output", "direct", "projections", "both"]
    if phase == "streams":
        return arms + [f"streams{n}" for n in (8, 16, 32) if n <= batch]
    return arms + ["streams8", "pack", "commit", "noise", "combined"]


def check_capture(x, batch, graph, *, factorial=False):
    name = x["arm"]
    cap = int(name[7:]) if name.startswith("streams") else 8
    config = {
        "name": name,
        "stream_limit": cap,
        "fuse": graph or name in ("pack", "combined"),
        "batch_commit": graph or name in ("commit", "noise", "combined"),
        "batch_noise": graph or name in ("noise", "combined"),
    }
    if factorial:
        config.update(direct_inputs=True, direct_output=True, fuse_projections=True)
        config.update({feature: feature in name.split("_") for feature in FEATURES})
        require(x.get("correction_streams") == int(config["overlap"]), "wrong correction stream count")
    elif graph:
        config.update(
            direct_inputs=name in DIRECT_INPUTS,
            direct_output=name in ("output", "direct", "both"),
            fuse_projections=name in ("projections", "both"),
        )
    streams = 0 if batch == 1 or config["batch_noise"] else min(batch, cap)
    require(x["streams"] == streams and x["config"] == config, "wrong graph configuration")


def trial_orders(trial):
    arms = trial["arms"]
    if trial["phase"] != "factorial":
        rotation = [arms[i:] + arms[:i] for i in range(len(arms))]
        return [rotation[i % len(arms)] for i in range(trial["rounds"])]
    orders = trial.get("orders", [])
    require(
        len(orders) == trial["rounds"] == 3 * len(arms) and all(Counter(order) == Counter(arms) for order in orders),
        "invalid timing order",
    )
    expected = Counter({arm: 3 for arm in arms})
    require(all(Counter(slot) == expected for slot in zip(*orders, strict=True)), "unbalanced timing order")
    return orders


def report(rows):
    suite = rows[0]["suite"]
    designs = {"prep-sweep": SHAPES, "graph-ab": GRAPH_SHAPES, "factorial": FACTORIAL_SHAPES}
    require(suite in designs and rows[0]["layers"] == list(range(32)), "scope")
    graph = suite in ("graph-ab", "factorial")
    factorial = suite == "factorial"
    shapes = designs[suite]
    require(rows[-1] == {"event": "complete", "cases": sum(map(len, shapes.values()))}, "incomplete sweep")
    require(not any(e["event"] == "failed_equivalence" for e in rows), "failed candidate")
    (design,) = [r for r in rows if r["event"] == "sweep_design"]
    require(design["cases"] == shapes and design["checkpoint"]["download_commit"] == REVISION, "design")
    require((design["a_header"], design["b_header"]) == (A_HEADER, B_HEADER), "wrong job")
    require(
        [(e["phase"], e["batch"]) for e in rows if e["event"] == "case"]
        == [(p, b) for p, bb in shapes.items() for b in bb],
        "case order",
    )
    prompts, mapping = load_index()
    summary = []
    for phase, batches in shapes.items():
        for batch in batches:
            entries = [e for e in rows if e.get("phase") == phase and e.get("batch") == batch]
            (case,) = [e for e in entries if e["event"] == "case"]
            gates = {x["name"] for x in rows[: rows.index(case)] if x["event"] == "preflight"}
            required = CHECKS["streams"] | CHECKS[phase]
            if graph:
                required |= CHECKS["kernels"]
            require(required <= gates, "required preflight missing")
            arms = expected_arms(phase, batch)
            baseline = arms[2]
            require(case["prompts"] == prompts[:batch] and case["arms"] == arms, "wrong prompts or arms")
            captures = [x for x in entries if x["event"] == "captured"]
            require([x["arm"] for x in captures] == arms[2:], "arm missing")
            for x in captures:
                check_capture(x, batch, graph, factorial=factorial)
            checks = [x for x in entries if x["event"] == "checked"]
            require(
                [x["layer"] for x in checks] == list(range(32)) and all(x["arms"] == arms[2:] for x in checks),
                "missing layers",
            )
            c = count_work(checks, batch, mapping, require_full=graph)
            if factorial:
                # The full opening records establish the reference for each retained subset.
                per_layer = {arm: batch * (192 if "causal" in arm.split("_") else 256) for arm in arms[2:]}
                require(all(x.get("retained_tiles") == per_layer for x in checks), "wrong retained tile counts")
            (acc,) = [e for e in entries if e["event"] == "accuracy"]
            require(acc["checked"] == arms[2:] and acc["proof"]["predictions"] == batch * 128, "prediction count")
            if graph:
                direct = arms[2:] if factorial else DIRECT_INPUTS
                require(acc.get("direct_verified") == sorted(direct), "direct inputs unverified")
            (trials,) = [e for e in entries if e["event"] == "timings"]
            require(trials["arms"] == arms and set(trials["times"]) == set(arms), "timing arms changed")
            if factorial:
                trial_orders(trials)
            times = {k: v["wall_us"] for k, v in trials["times"].items()}
            for name in arms:
                for unit in ("wall_us", "gpu_us"):
                    t = trials["times"][name][unit]
                    require(
                        len(t) == trials["rounds"] == len(arms) * (5 if phase in ("streams", "graph") else 3)
                        and all(math.isfinite(x) and x > 0 for x in t)
                        and median(t) == trials["times"][name][unit + "_median"],
                        "invalid timings",
                    )
                ms = median(times[name]) / 1000
                proof = name in arms[2:]
                omitted = c["checked"] - len(checks) * per_layer[name] if factorial and proof else 0
                metric = acc["proof" if proof else "clean"]
                control = "commit" if name == "noise" else baseline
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
                        f"speedup_vs_{baseline}": median(times[baseline]) / (1000 * ms),
                        f"wins_vs_{baseline}": sum(x < y for x, y in zip(times[name], times[baseline], strict=True)),
                        "rounds": trials["rounds"],
                        "paired_control": control if proof else None,
                        "paired_wins": sum(v > 0 for v in differences) if proof else None,
                        "paired_saved_q1_ms": q1 if proof else None,
                        "paired_saved_median_ms": median(differences) if proof else None,
                        "paired_saved_q3_ms": q3 if proof else None,
                        "tokens_per_second": batch * 128000 / ms,
                        "matched_pct": 100 * c["matched"] / c["useful"] if proof else None,
                        "tiles": c["checked"] - omitted if proof else None,
                        "matched_tiles": c["accepted"] - omitted if proof else None,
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
                if factorial:
                    retained = c["checked"] - omitted
                    summary[-1].update(
                        rectangular_tiles=c["checked"] if proof else None,
                        omitted_tiles=omitted if proof else None,
                        rectangular_pct=100 * retained / c["checked"] if proof else None,
                        physical_qk_macs=retained * 4 * 64 * 1024 if proof else None,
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
            for i, order in enumerate(trial_orders(trial)):
                for j, arm in enumerate(order):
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
