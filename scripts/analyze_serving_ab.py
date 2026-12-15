"""Analyze saved serving A/B results locally, without accessing the GPU host.

python scripts/analyze_serving_ab.py summary.json --raw-arm-root live-arms \
    --require-download-complete --out analysis.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

LABEL = re.compile(r"^(compact|queue|padding|poll-slots|poll)-(saturated|prompt-heavy)-r(\d+)-(.+)$")
FLAGS = {
    "full": (False, False, False),
    "compact": (True, False, False),
    "queue": (False, True, False),
    "both": (True, True, False),
    "atomic": (False, False, True),
    "atomic-queue": (False, True, True),
    "slots": (False, False, False),
    "atomic-slots": (False, False, True),
}
CLIENT_METRICS = {
    "output_tps": "output_throughput",
    "request_tps": "request_throughput",
    "p50_ttft_ms": "p50_ttft_ms",
    "p95_ttft_ms": "p95_ttft_ms",
    "p50_e2e_ms": "p50_e2el_ms",
    "p95_e2e_ms": "p95_e2el_ms",
}
PROOF_METRICS = ("proof_payload_bytes", "encode_s", "rpc_s", "total_s")


def finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def distribution(values: list) -> dict | None:
    values = [value for value in values if finite(value)]
    if not values:
        return None
    return {"count": len(values), "median": statistics.median(values), "min": min(values), "max": max(values)}


def arm_result(run: dict) -> dict:
    match = LABEL.fullmatch(run["label"])
    if match is None:
        raise ValueError(f"unrecognized run label: {run['label']}")
    phase, load, repeat, arm = match.groups()
    if arm not in FLAGS and not (phase == "padding" and arm in {"pad4", "padcandidate"}):
        raise ValueError(f"unrecognized arm: {arm}")
    compact, queue, atomic = FLAGS.get(arm, (False, False, False))
    coverage, proofs = run["coverage"], run["proofs"]
    noisy, padding = coverage["noisy_share"], coverage["padding_share"]
    return {
        "label": run["label"],
        "phase": phase,
        "load": load,
        "repeat": int(repeat),
        "arm": arm,
        "transport": "compact" if compact else "full",
        "queue_enabled": queue,
        "atomic_poll": atomic,
        "inflight_limit": 16 if arm in {"slots", "atomic-slots"} else 8,
        "arrival_limited": load == "prompt-heavy",
        "client": {name: run["client"].get(key) for name, key in CLIENT_METRICS.items()},
        "completed_requests": run["client"].get("completed"),
        "failed_requests": run["client"].get("failed"),
        "benchmark_duration_s": run["client"].get("duration"),
        "command_window_s": run["command_window_s"],
        "proof_drain_s": run["proof_drain_s"],
        "coverage": {
            "real_macs": coverage["macs"],
            "real_noisy_macs": coverage["macs"] * noisy,
            "padding_macs": coverage["macs"] * padding,
            "noisy_pct": 100 * noisy,
            "padding_pct_of_real_macs": 100 * padding,
            "completion_busy_pct": 100 * coverage["uncovered_share"].get("completions_in_flight", 0),
            "uncovered_pct": {key: 100 * value for key, value in coverage["uncovered_share"].items()},
            "partition_sum": noisy + sum(coverage["uncovered_share"].values()),
        },
        "proofs": {
            **proofs,
            "rejected": proofs["submitted"] - proofs["accepted"],
        },
        "proof_transport": {key: run.get("proof_transport", {}).get(key) for key in PROOF_METRICS},
        "memory_config": run.get("memory_config"),
        "full_coverage_audit": run.get("full_coverage_audit"),
        "gpu_command_window": run.get("gpu"),
    }


def paired_effect(control: dict, treatment: dict) -> dict:
    changes = {}
    for key, value in control["client"].items():
        other = treatment["client"][key]
        changes[key + "_pct"] = 100 * (other / value - 1) if finite(value) and value and finite(other) else None
    for key in ("noisy_pct", "completion_busy_pct"):
        changes[key.removesuffix("_pct") + "_pp"] = treatment["coverage"][key] - control["coverage"][key]
    return {
        "phase": control["phase"],
        "load": control["load"],
        "repeat": control["repeat"],
        "control": control["label"],
        "treatment": treatment["label"],
        "effects": changes,
        "proofs": {"control": control["proofs"], "treatment": treatment["proofs"]},
        "requests": {
            name: {"completed": run["completed_requests"], "failed": run["failed_requests"]}
            for name, run in (("control", control), ("treatment", treatment))
        },
        "has_client_failures": bool(control["failed_requests"] or treatment["failed_requests"]),
        "completed_counts_match": control["completed_requests"] == treatment["completed_requests"],
        "request_comparable": (
            control["failed_requests"] == treatment["failed_requests"] == 0
            and control["completed_requests"] == treatment["completed_requests"]
        ),
    }


def paired_results(runs: list[dict], kind: str) -> dict:
    fixed_settings = {
        "compact": ("queue_enabled", "atomic_poll", "inflight_limit"),
        "queue": ("transport", "atomic_poll", "inflight_limit"),
        "poll": ("transport", "queue_enabled", "inflight_limit"),
        "slots": ("transport", "queue_enabled", "atomic_poll"),
    }[kind]
    groups = defaultdict(dict)
    for run in runs:
        groups[(run["phase"], run["load"], run["repeat"])][run["arm"]] = run
    pairs = []
    for (phase, _, _), arms in sorted(groups.items()):
        comparisons = []
        if kind == "compact" and phase in {"compact", "queue"}:
            comparisons = [("full", "compact"), ("queue", "both")]
        elif kind == "queue" and phase in {"queue", "poll"}:
            comparisons = [("full", "queue"), ("compact", "both")]
            if phase == "poll":
                comparisons.append(("atomic", "atomic-queue"))
        elif kind == "poll" and phase == "poll":
            comparisons = [("full", "atomic"), ("queue", "atomic-queue")]
        elif kind == "poll" and phase == "poll-slots":
            comparisons = [("full", "atomic"), ("slots", "atomic-slots")]
        elif kind == "slots" and phase == "poll-slots":
            comparisons = [("full", "slots"), ("atomic", "atomic-slots")]
        for before, after in comparisons:
            if before not in arms or after not in arms:
                continue
            pair = paired_effect(arms[before], arms[after])
            pair.update({key: arms[before][key] for key in fixed_settings})
            pairs.append(pair)
    aggregates = defaultdict(list)
    for pair in pairs:
        aggregates[(pair["phase"], pair["load"], *(pair[key] for key in fixed_settings))].append(pair)
    summaries = []
    for (phase, load, *fixed), rows in sorted(aggregates.items()):
        comparable = [row for row in rows if row["request_comparable"]]
        summaries.append(
            {
                "phase": phase,
                "load": load,
                **dict(zip(fixed_settings, fixed, strict=True)),
                "paired_repeats": len(rows),
                "effects": {key: distribution([r["effects"][key] for r in rows]) for key in rows[0]["effects"]},
                "request_comparable_repeats": len(comparable),
                "pairs_with_client_failures": sum(row["has_client_failures"] for row in rows),
                "effects_request_comparable": {
                    key: distribution([r["effects"][key] for r in comparable]) for key in rows[0]["effects"]
                },
                "proofs": {
                    side: {
                        key: sum(row["proofs"][side][key] for row in rows)
                        for key in ("accepted", "submitted", "rejected", "late")
                    }
                    for side in ("control", "treatment")
                },
            }
        )
    return {"pairs": pairs, "aggregates": summaries}


def proof_statistics(rows: list[dict]) -> dict:
    return {"count": len(rows), **{key: distribution([r.get(key) for r in rows]) for key in PROOF_METRICS}}


def raw_proofs(runs: list[dict], root: Path | None, require_complete: bool) -> dict:
    if root is None:
        return {"provided": False}
    groups = defaultdict(lambda: defaultdict(list))
    status_counts, skipped, mismatches = {}, {}, []
    for run in runs:
        folder = root / run["label"]
        required = ["measurement_start", "drain_end"] + (["download.complete"] if require_complete else [])
        missing = [name for name in required if not (folder / name).exists()]
        if missing:
            skipped[run["label"]] = {"missing": missing}
            continue
        start, end = (float((folder / name).read_text()) for name in ("measurement_start", "drain_end"))
        path = folder / "proof_metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
        rows = [row for row in rows if start <= row["timestamp"] <= end]
        status_counts[run["label"]] = dict(Counter(row.get("status", "missing") for row in rows))
        if run["proofs"]["rejected"]:
            population = "contains_rejections"
        elif status_counts[run["label"]].get("sent", 0) == run["proofs"]["accepted"]:
            population = "all_accepted"
        else:
            population = "unresolved_counts"
        for row in rows:
            if row.get("status") != "sent":
                continue
            transport = "compact" if row["compact"] else "full"
            if transport != run["transport"]:
                mismatches.append(run["label"])
                continue
            key = (
                run["phase"],
                run["load"],
                run["queue_enabled"],
                run["atomic_poll"],
                run["inflight_limit"],
                population,
                row["m"],
                row["n"],
                row["k"],
            )
            groups[key][transport].append(row)
    shapes, matches = [], []
    for (phase, load, queue, atomic, limit, population, m, n, k), transports in sorted(groups.items()):
        context = {
            "phase": phase,
            "load": load,
            "queue_enabled": queue,
            "atomic_poll": atomic,
            "inflight_limit": limit,
            "verdict_population": population,
            "shape_m_n_k": [m, n, k],
        }
        stats = {name: proof_statistics(rows) for name, rows in sorted(transports.items())}
        shapes.extend({**context, "transport": name, **value} for name, value in stats.items())
        if set(stats) == {"full", "compact"}:
            matches.append(
                {
                    **context,
                    **stats,
                    "median_bytes_saved_pct": 100
                    * (
                        1
                        - stats["compact"]["proof_payload_bytes"]["median"]
                        / stats["full"]["proof_payload_bytes"]["median"]
                    ),
                }
            )
    return {
        "provided": True,
        "root": str(root),
        "require_download_complete": require_complete,
        "statuses_by_run": status_counts,
        "skipped_runs": skipped,
        "transport_mismatches": mismatches,
        "by_shape": shapes,
        "matched_transport": matches,
    }


def analyze(summary: dict, raw_root: Path | None = None, require_complete: bool = False) -> dict:
    runs = [arm_result(run) for run in summary["runs"]]
    labels = [run["label"] for run in runs]
    if len(labels) != len(set(labels)):
        raise ValueError("summary contains duplicate run labels")
    return {
        "schema": 1,
        "completed_arms": len(runs),
        "planned_arms": summary.get("planned"),
        "provenance": summary.get("provenance"),
        "full_coverage_required": summary.get("full_coverage_required", False),
        "full_coverage_passed": summary.get("full_coverage_passed", False),
        "definitions": {
            "effects": "Treatment/control minus one, in percent; coverage changes are percentage points.",
            "aggregation": "Median and observed min/max of paired repeat effects; no significance or confidence claim.",
            "request_comparability": (
                "All pairs remain visible. A separate sensitivity aggregate keeps only pairs with zero failed "
                "requests and matching completed counts; it does not establish why a request failed."
            ),
            "prompt_heavy": "Arrival-limited at 3 requests/s; TPS does not measure maximum serving capacity.",
            "windows": (
                "Client latency/TPS use benchmark timing. Coverage/GPU telemetry use the outer command window, "
                "including client startup/probes. No MAC/s is inferred."
            ),
            "coverage": (
                "Plugin telemetry, not authenticated capacity evidence. Noisy+uncovered partitions real MACs; "
                "padding is additional work outside that total."
            ),
            "proofs": (
                "Verdicts and raw telemetry include the post-measurement drain. "
                "Proof counts vary randomly; late is a subset of rejected."
            ),
            "raw_matching": (
                "Sent proofs grouped by phase, load, queue/atomic settings, inflight limit and exact m/n/k, "
                "then transport. "
                "Random winning tiles and CPU scheduling still differ; "
                "RPC includes verification and acknowledgement, not only transfer."
            ),
            "raw_verdicts": (
                "Sent does not mean accepted. Metrics lack proof IDs; runs containing rejections or mismatched "
                "sent/accepted counts are separated from fully accepted runs, without guessing verdict joins."
            ),
            "raw_bytes": "Encoded ASCII proof bytes including compact prefix, excluding the JSON envelope.",
            "stage_timing": (
                "encode_s/rpc_s/total_s are wall-clock durations and may include scheduling delays; "
                "they are not CPU utilization or CPU-cycle measurements."
            ),
            "slots": "inflight_limit applies to both completion and winner-check leases; slots arms use 16 versus 8.",
            "memory": (
                "memory_config is forwarded from the harness's log parser, or null when unavailable. "
                "GPU samples include the outer command window; idle client startup can depress utilization."
            ),
        },
        "runs": runs,
        "compact_effects": paired_results(runs, "compact"),
        "queue_effects": paired_results(runs, "queue"),
        "poll_effects": paired_results(runs, "poll"),
        "slot_effects": paired_results(runs, "slots"),
        "raw_proof_telemetry": raw_proofs(runs, raw_root, require_complete),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--raw-arm-root", type=Path)
    parser.add_argument("--require-download-complete", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = analyze(json.loads(args.summary.read_text()), args.raw_arm_root, args.require_download_complete)
    result["source_summary"] = str(args.summary)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
