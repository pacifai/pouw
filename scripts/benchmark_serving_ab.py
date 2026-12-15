"""Plan, run on an existing H100, or summarize paired serving benchmarks.

This script never provisions a machine. The default action only prints a plan.
Run scripts/setup_pod.sh separately before using the run action on the GPU host.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import shlex
import signal
import statistics
import subprocess
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "full": (False, False, False),
    "compact": (True, False, False),
    "queue": (False, True, False),
    "both": (True, True, False),
    "atomic": (False, False, True),
    "atomic-queue": (False, True, True),
    "slots": (False, False, False),
    "atomic-slots": (False, False, True),
}
LOADS = {"saturated": "inf", "prompt-heavy": "3"}
BASE_BUCKETS = "2048,4096,6144,8192"
DEFAULT_PHASES = ("compact", "queue", "padding")
PHASE_ARMS = {
    "compact": ["full", "compact"],
    "queue": ["full", "compact", "queue", "both"],
    "padding": ["pad4", "padcandidate"],
    "poll": ["full", "queue", "atomic", "atomic-queue"],
    "poll-slots": ["full", "atomic", "slots", "atomic-slots"],
}
METRICS = (
    "duration",
    "completed",
    "failed",
    "request_throughput",
    "output_throughput",
    "total_token_throughput",
    "p50_ttft_ms",
    "p95_ttft_ms",
    "p50_e2el_ms",
    "p95_e2el_ms",
    "p50_tpot_ms",
    "p95_tpot_ms",
)


def build_plan(args: argparse.Namespace) -> dict:
    phases = DEFAULT_PHASES if args.phase == "all" else args.phase.split(",")
    runs = []
    for phase in phases:
        repeats = args.repeats or (2 if phase in {"queue", "poll", "poll-slots"} else 3)
        arms = PHASE_ARMS[phase]
        for repeat in range(repeats):
            order = arms if repeat % 2 == 0 else list(reversed(arms))
            for load in args.loads:
                for arm in order:
                    compact, queue, atomic = ARMS.get(arm, (False, False, False))
                    inflight_limit = "16" if arm in {"slots", "atomic-slots"} else "8"
                    label = f"{phase}-{load}-r{repeat + 1}-{arm}"
                    out = args.out / label
                    env = {
                        "LABEL": label,
                        "RUNS": str(args.out),
                        "MODEL": args.model,
                        "VERIFY_WEIGHTS": args.model,
                        "CHANGED_MODEL": "0",
                        "NO_MINING": "0",
                        "QUANTIZATION": "pearl",
                        "WIN": str(args.win),
                        "PROMPTS": str(args.prompts),
                        "INPUT_LEN": "2048",
                        "OUTPUT_LEN": "64",
                        "RATE": LOADS[load],
                        "RANGE_RATIO": "0",
                        "MAX_CONCURRENCY": "",
                        "IGNORE_EOS": "1",
                        "DATASET": "",
                        "COMPILATION_CONFIG": "",
                        "TENSOR_PARALLEL": "1",
                        "MAX_MODEL_LEN": "8192",
                        "ATTRIBUTE": "0",
                        "RECORD": "0",
                        "RELAY": "0",
                        "SHAPES": "1",
                        "STEPS": "1",
                        "MAX_AGE": "15",
                        "KEY_INTERVAL": "300",
                        "BENCH_SEED": str(args.seed + repeat),
                        "BENCH_WARMUP_PROMPTS": "8",
                        "BENCH_MEASURE_WINDOW": "1",
                        "BENCH_FLUSH_LOGS": "1",
                        "BENCH_PERCENTILES": "50,95",
                        "BENCH_RESULT_FILENAME": "benchmark.json",
                        "MINER_SKIP_PROOF_SELF_CHECK": "true",
                        "MINER_SKIP_BLOCK_SUBMISSION": "false",
                        "MINER_NO_GATEWAY": "false",
                        "MINER_COMPACT_KNOWN_WEIGHTS": str(compact).lower(),
                        "MINER_PROOF_METRICS_PATH": str(out / "proof_metrics.jsonl"),
                        "MINER_PROOF_METRICS_LIMIT": "10000",
                        "PEARL_CPU_WINNER_HANDOFF": str(queue).lower(),
                        "PEARL_KEEP_GIL_ATOMIC_POLL": str(atomic).lower(),
                        "PEARL_CPU_WINNER_QUEUE_LIMIT": "8",
                        "PEARL_COMPLETION_METRICS": str(args.diagnostics).lower(),
                        "PEARL_COMPLETION_INFLIGHT_LIMIT": inflight_limit,
                        "PEARL_WINNER_CHECK_INFLIGHT_LIMIT": inflight_limit,
                        "PEARL_MIN_MINING_TOKENS": "1024",
                        "PEARL_M_BUCKETS": args.candidate_buckets if arm == "padcandidate" else BASE_BUCKETS,
                    }
                    runs.append(
                        {
                            "phase": phase,
                            "load": load,
                            "repeat": repeat + 1,
                            "arm": arm,
                            "label": label,
                            "env": env,
                            "command": shlex.join(
                                ["env", *(f"{k}={v}" for k, v in sorted(env.items())), "bash", "scripts/run_e2e.sh"]
                            ),
                        }
                    )
    minutes = sum(260 + args.prompts / (3 if r["load"] == "prompt-heavy" else 20) for r in runs) / 60
    return {
        "schema": 1,
        "require_full_coverage": getattr(args, "require_full_coverage", False),
        "diagnostics": args.diagnostics,
        "runs": runs,
        "run_count": len(runs),
        "max_minutes": args.max_minutes,
        "estimated_minutes_after_setup": minutes,
        "estimated_cost_usd_after_setup": minutes / 60 * args.hourly_usd if args.hourly_usd is not None else None,
        "estimate_basis": (
            "Empirical planning assumption per run: 260 s overhead plus measured prompts at 20 prompts/s "
            "for saturated load or 3 prompts/s for prompt-heavy load. Excludes initial setup, outages and recovery; "
            "the run deadline remains authoritative."
        ),
        "warnings": [
            "Estimates exclude initial setup, downloads, first kernel compilation, outages and recovery; "
            "no GPU has been reserved.",
            "The run deadline can stop a multi-phase plan before all phases complete.",
            "Target probability is fixed, not the random number of proofs. Report observed counts and late proofs.",
            "Production default win=1e-9; use --win 2e-8 only as a separately labelled stress experiment.",
            "Dynamic proof mode only. The committed-tiles GPU prover does not exist in this checkout.",
            "Padding comparison uses full payloads with queue handoff disabled to isolate its effect.",
            "Choose candidate buckets from baseline shapes. Equal bucket counts do not imply equal memory use.",
            "Completion metrics are off in primary timings; --diagnostics enables hot-path logging in separate runs.",
        ],
    }


def json_rows(path: Path, start: float, end: float) -> list[dict]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if start <= r.get("timestamp", r.get("time", -1)) <= end]


def distribution(values: list[float]) -> dict | None:
    values = sorted(v for v in values if isinstance(v, (float, int)) and math.isfinite(v))
    if not values:
        return None
    return {
        "count": len(values),
        "median": statistics.median(values),
        "p95": values[max(0, math.ceil(0.95 * len(values)) - 1)],
        "max": values[-1],
    }


def telemetry(rows: list[dict]) -> dict:
    keys = sorted(
        {
            k
            for r in rows
            for k in r
            if k.endswith("_s") or k.endswith("_bytes") or k in {"completion_held", "winner_held", "queue_depth"}
        }
    )
    return {key: distribution([r[key] for r in rows if isinstance(r.get(key), (int, float))]) for key in keys}


def flush_log_buffers(model: str, result_path: Path) -> None:
    """Flush pre-existing logger rows using tiny forwards outside the measured window."""
    # StepLog flushes on a forward after two seconds. LinearLog flushes every
    # 4096 calls; 64 output tokens produce 8192 calls in the 32-layer model.
    time.sleep(2.1)
    started = time.time()
    request = urllib.request.Request(
        "http://localhost:8000/v1/completions",
        data=json.dumps(
            {"model": model, "prompt": "Hi", "max_tokens": 64, "temperature": 0, "ignore_eos": True}
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        body = json.load(response)
    usage = body.get("usage", {})
    result_path.write_text(json.dumps({"start": started, "end": time.time(), "usage": usage}) + "\n")
    if not body.get("choices") or usage.get("completion_tokens") != 64:
        raise RuntimeError("Logger flush request did not complete all 64 output tokens")
    if not 0 < usage.get("prompt_tokens", 0) < 1024:
        raise RuntimeError("Logger flush request was not a small batch")


def gpu_metrics(path: Path, start: float, end: float) -> dict | None:
    if not path.exists():
        return None
    samples = []
    for row in csv.reader(path.read_text().splitlines()):
        if len(row) != 8:
            continue
        stamp = dt.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()
        if start <= stamp <= end:
            samples.append(row)
    result = {}
    for i, name in (
        (3, "memory_used_mib"),
        (4, "gpu_utilization_pct"),
        (5, "power_w"),
        (6, "temperature_c"),
        (7, "sm_clock_mhz"),
    ):
        values = []
        for row in samples:
            try:
                values.append(float(row[i]))
            except ValueError:
                pass
        result[name] = distribution(values)
    return result


def memory_config(log: str) -> dict:
    """Read post-reservation KV capacity, not vLLM's earlier available-memory estimate."""
    reservations = re.findall(
        r"Reserved ([\d.]+) GiB for bounded Pearl mining work; KV availability (\d+) -> (\d+) bytes", log
    )
    token_counts = re.findall(r"GPU KV cache size:\s*([\d,]+) tokens", log)
    gib, before, after = reservations[-1] if reservations else (None, None, None)
    before, after = int(before) if before is not None else None, int(after) if after is not None else None
    return {
        "kv_available_before_reservation_bytes": before,
        "kv_available_after_reservation_bytes": after,
        "mining_reserved_bytes": before - after if before is not None and after is not None else None,
        "mining_reserved_gib_logged": float(gib) if gib is not None else None,
        "gpu_kv_cache_tokens": int(token_counts[-1].replace(",", "")) if token_counts else None,
    }


def summarize_run(path: Path) -> dict:
    from pouw.record.coverage import RunCoverage

    start = float((path / "measurement_start").read_text())
    end = float((path / "measurement_end").read_text())
    drain = float((path / "drain_end").read_text())
    bench = json.loads((path / "benchmark.json").read_text())

    class WindowCoverage(RunCoverage):
        @staticmethod
        def _read(file: Path, since: float) -> list[dict]:
            return json_rows(file, start, drain if file.name == "verifier.jsonl" else end)

    coverage = WindowCoverage(path).report()
    histogram = {}
    for row in json_rows(path / "gemm_shapes.jsonl", start, end):
        item = histogram.setdefault(str(row["m"]), {"calls": 0, "real_macs": 0, "padding_macs": 0})
        item["calls"] += 1
        item["real_macs"] += row["m"] * row["n"] * row["k"]
        if row["outcome"] == "noisy":
            item["padding_macs"] += (row["rows"] - row["m"]) * row["n"] * row["k"]
    verdicts = json_rows(path / "verifier.jsonl", start, drain)
    proof_rows = json_rows(path / "proof_metrics.jsonl", start, drain)
    completion = []
    vllm_log = (path / "vllm.log").read_text(errors="replace")
    for line in vllm_log.splitlines():
        match = re.search(r"POUW_(?:COMPLETION|WINNER)\s+(\{.*\})", line)
        if match:
            row = json.loads(match[1])
            if start <= row.get("timestamp", row.get("time", -1)) <= drain:
                completion.append(row)
    return {
        "label": path.name,
        "client": {key: bench.get(key) for key in METRICS},
        "command_window_s": end - start,
        "proof_drain_s": drain - end,
        "proofs": {
            "accepted": sum(v["accepted"] for v in verdicts),
            "submitted": len(verdicts),
            "late": sum(v.get("check") == "on_time" for v in verdicts),
            "rejected_by_check": dict(Counter(v.get("check") for v in verdicts if not v["accepted"])),
        },
        "coverage": {
            key: coverage[key]
            for key in ("macs", "noisy_share", "padding_share", "uncovered_share", "linear_calls_logged", "steps")
        },
        "full_coverage_audit": coverage["full_coverage_audit"],
        "proof_transport": telemetry(proof_rows),
        "completion": telemetry(completion),
        "batch_rows_histogram": histogram,
        "gpu": gpu_metrics(path / "gpu.csv", start, end),
        "memory_config": memory_config(vllm_log),
        "notes": "Coverage is plugin telemetry, not authenticated capacity evidence; it can include setup probes.",
    }


def paired_effects(plan: dict, results: list[dict]) -> list[dict]:
    by_label = {r["label"]: r for r in results}
    groups = {}
    for run in plan["runs"]:
        if run["label"] in by_label:
            groups.setdefault((run["phase"], run["load"], run["repeat"]), {})[run["arm"]] = by_label[run["label"]]
    comparisons = {
        "compact": [("full", "compact")],
        "queue": [("full", "compact"), ("full", "queue"), ("compact", "both"), ("queue", "both")],
        "padding": [("pad4", "padcandidate")],
        "poll": [("full", "queue"), ("full", "atomic"), ("queue", "atomic-queue"), ("atomic", "atomic-queue")],
        "poll-slots": [("full", "atomic"), ("slots", "atomic-slots"), ("full", "slots"), ("atomic", "atomic-slots")],
    }
    effects = []
    for (phase, load, repeat), arms in groups.items():
        for control, treatment in comparisons[phase]:
            if control not in arms or treatment not in arms:
                continue
            ratios = {}
            for metric in METRICS:
                a, b = arms[control]["client"].get(metric), arms[treatment]["client"].get(metric)
                if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a != 0:
                    ratios[metric] = b / a - 1
            effects.append(
                {
                    "phase": phase,
                    "load": load,
                    "repeat": repeat,
                    "control": control,
                    "treatment": treatment,
                    "relative_change": ratios,
                }
            )
    return effects


def summarize(out: Path) -> dict:
    plan = json.loads((out / "plan.json").read_text())
    results = [summarize_run(out / r["label"]) for r in plan["runs"] if (out / r["label"] / "drain_end").exists()]
    report = {
        "runs": results,
        "paired_effects": paired_effects(plan, results),
        "planned": plan["run_count"],
        "completed": len(results),
        "full_coverage_required": plan.get("require_full_coverage", False),
        "full_coverage_passed": bool(results)
        and len(results) == plan["run_count"]
        and all(r["full_coverage_audit"]["passed"] for r in results),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def enforce_full_coverage(plan: dict, result: dict) -> None:
    if plan.get("require_full_coverage") and not result.get("full_coverage_audit", {}).get("passed", False):
        raise RuntimeError(
            f"{result['label']} failed the full-coverage log audit; see summary.json. "
            "Its timings are not full-coverage measurements."
        )


def run_plan(plan: dict, args: argparse.Namespace) -> None:
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite existing benchmark directory: {args.out}")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"], text=True
    )
    if len(gpu.strip().splitlines()) != 1 or "H100" not in gpu:
        raise SystemExit("this controlled benchmark requires exactly one visible H100")
    vllm = ROOT / "scripts/run_e2e.sh"
    if not vllm.exists() or not Path(args.model, "config.json").exists():
        raise SystemExit("run setup_pod.sh first; the script and local model must exist")
    atomic_check = (
        "from pearl_gemm.pow import _hit_signal; "
        "assert hasattr(_hit_signal, '_KEEP_GIL_ATOMIC_POLL'), 'atomic-poll patch missing'; "
        if any(run["env"]["PEARL_KEEP_GIL_ATOMIC_POLL"] == "true" for run in plan["runs"])
        else ""
    )
    preflight = subprocess.check_output(
        [
            "/opt/upstream/.venv/bin/python",
            "-c",
            "import json,torch,vllm; from miner_base.settings import MinerSettings; "
            "from vllm_miner.settings import RuntimeSettings; "
            "assert 'compact_known_weights' in MinerSettings.model_fields, 'compact patch missing'; "
            "assert 'cpu_winner_handoff' in RuntimeSettings.model_fields, 'completion patch missing'; "
            "assert vllm.__version__.startswith('0.28.'), 'benchmark CLI checked against vLLM 0.28'; "
            + atomic_check
            + "print(json.dumps({'torch':torch.__version__,'vllm':vllm.__version__,'cuda':torch.version.cuda}))",
        ],
        text=True,
        timeout=60,
    )
    args.out.mkdir(parents=True)
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (args.out / "gpu_identity.txt").write_text(gpu)
    (args.out / "versions.json").write_text(preflight)
    deadline = time.monotonic() + args.max_minutes * 60
    try:
        for run in plan["runs"]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("benchmark time budget exhausted")
            folder = args.out / run["label"]
            folder.mkdir()
            (folder / "benchmark_env.json").write_text(json.dumps(run, indent=2) + "\n")
            print(f"Running {run['label']}; {remaining / 60:.1f} minutes remain", flush=True)
            with (folder / "driver.log").open("w") as log, (folder / "gpu.csv").open("w") as gpu_log:
                monitor = subprocess.Popen(
                    [
                        "nvidia-smi",
                        "--query-gpu=timestamp,index,uuid,memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.sm",
                        "--format=csv,noheader,nounits",
                        "-lms",
                        "1000",
                    ],
                    env={**os.environ, "TZ": "UTC"},
                    stdout=gpu_log,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                process = subprocess.Popen(
                    ["bash", str(vllm)],
                    cwd=ROOT,
                    env={**os.environ, **run["env"]},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    code = process.wait(timeout=min(remaining, args.run_timeout_minutes * 60))
                    if code:
                        raise RuntimeError(f"{run['label']} failed with exit {code}; see {folder / 'driver.log'}")
                finally:
                    stop(process)
                    stop(monitor)
            report = summarize(args.out)
            enforce_full_coverage(plan, report["runs"][-1])
    finally:
        if (args.out / "plan.json").exists():
            summarize(args.out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("plan", "run", "summarize"), default="plan")
    parser.add_argument("--phase", choices=(*PHASE_ARMS, "compact,queue", "all"), default="compact")
    parser.add_argument("--loads", nargs="+", choices=tuple(LOADS), default=list(LOADS))
    parser.add_argument("--out", type=Path, default=Path("/root/runs/benchmark-ab"))
    parser.add_argument("--model", default="/root/model")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--prompts", type=int, default=200)
    parser.add_argument("--win", type=float, default=1e-9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-minutes", type=float, default=60)
    parser.add_argument("--run-timeout-minutes", type=float, default=10)
    parser.add_argument("--hourly-usd", type=float)
    parser.add_argument("--candidate-buckets", default="1024,3072,5120,8192")
    parser.add_argument(
        "--diagnostics", action="store_true", help="enable completion logs; keep separate from primary timings"
    )
    parser.add_argument(
        "--require-full-coverage",
        action="store_true",
        help="fail after any arm with unprotected, missing, or excess modeled matrix work; this is a log audit",
    )
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.prompts <= 0 or args.repeats is not None and args.repeats <= 0 or not 0 < args.win <= 1:
        parser.error("prompts and repeats must be positive; win must be in (0,1]")
    if any(not math.isfinite(v) or v <= 0 for v in (args.max_minutes, args.run_timeout_minutes)):
        parser.error("time budgets must be positive")
    if args.hourly_usd is not None and (not math.isfinite(args.hourly_usd) or args.hourly_usd < 0):
        parser.error("hourly rate must be finite and nonnegative")
    try:
        buckets = [int(value) for value in args.candidate_buckets.split(",")]
    except ValueError:
        parser.error("candidate buckets must be comma-separated integers")
    if not buckets or buckets != sorted(set(buckets)) or any(value <= 0 or value % 64 for value in buckets):
        parser.error("candidate buckets must be positive, increasing multiples of 64")
    if args.action == "summarize":
        print(json.dumps(summarize(args.out), indent=2))
    else:
        plan = build_plan(args)
        if args.action == "run":
            run_plan(plan, args)
        else:
            print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
