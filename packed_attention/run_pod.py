#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["runpod>=2.1,<3", "fabric>=3.2,<4", "python-dotenv>=1.0"]
# ///
"""Plan or run the packed-attention experiment on one bounded RunPod H100.

The default action is an offline plan. Only `run` reads the specified .env,
contacts RunPod, or provisions a GPU. Rental requires separate user approval.
After a failed stage, write `retry` or `abort` to the printed control path.
Retries use the same pod and never extend its original lifetime deadline.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
import secrets
import shlex
import tarfile
import threading
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

if __package__:
    from .full_policy import MODEL_REVISION, arguments, parse_policy
else:
    from full_policy import MODEL_REVISION, arguments, parse_policy

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT
REMOTE = "/root/pouw"
PYTHON = "/opt/upstream/.venv/bin/python"
RETRIEVAL_RESERVE_S = 600
LONG_SUITES = (["--suite=request-long"], ["--suite=paired-replay"])
LIVE_SUITES = (["--suite=full-long"], ["--suite=pv-diagnostic"])
TIMED_SUITES = (["--suite=pearl-repro"], *LONG_SUITES, *LIVE_SUITES)
SOURCE_SUFFIXES = {".py", ".cu", ".cuh", ".cpp", ".h", ".hpp"}


def sources(benchmark_only=False):
    """Return an explicit source allowlist; never include credentials or results."""
    selected = {}
    for path in sorted((ROOT / "packed_attention").rglob("*")):
        relative = path.relative_to(ROOT / "packed_attention")
        if any(part.startswith(".") or part in {"runs", "__pycache__"} for part in relative.parts):
            continue
        if path.name == "run_pod.py" or path.suffix not in SOURCE_SUFFIXES:
            continue
        if path.is_symlink():
            raise ValueError(f"refusing source symlink: {path}")
        if path.is_file():
            selected[str(path.relative_to(ROOT))] = path
    if benchmark_only:
        return selected
    for path in sorted((REPO / "src").rglob("*")):
        if path.suffix == ".py" or path.name == "py.typed":
            if path.is_symlink():
                raise ValueError(f"refusing source symlink: {path}")
            if path.is_file():
                selected[str(path.relative_to(REPO))] = path
    fixed = ["pyproject.toml", "patches/UPSTREAM", "scripts/fetch_upstream.sh", "scripts/setup_pod.sh"]
    fixed += [str(path.relative_to(REPO)) for path in sorted((REPO / "patches").glob("*.patch"))]
    for name in fixed:
        path = REPO / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or symlinked input: {path}")
        selected[name] = path
    return selected


def manifest(selected):
    return {
        name: {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for name, path in selected.items()
    }


def upload(conn, selected, stage, attempt, output):
    payload = {name: path.read_bytes() for name, path in selected.items()}
    inventory = {
        name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()} for name, data in payload.items()
    }
    name = f"source-{stage}-{attempt}.json"
    (output / name).write_text(json.dumps(inventory, indent=2) + "\n")
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for relative, data in payload.items():
            info = tarfile.TarInfo(relative)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        data = json.dumps(inventory, indent=2).encode()
        info = tarfile.TarInfo(f"{name}")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    archive.seek(0)
    conn.sftp().get_channel().settimeout(60)
    conn.put(archive, "/root/packed-source.tar.gz")
    conn.run(f"mkdir -p {REMOTE} /root/runs && tar xzf /root/packed-source.tar.gz -C {REMOTE}", timeout=30)


def commands(args):
    blackwell = args.benchmark_arg == ["--suite=pearl-repro"]
    model_args = f"MODEL_REPO={shlex.quote(args.model_repo)}"
    download = ""
    if args.model_revision:
        model_args += " SKIP_MODEL_DOWNLOAD=1"
        download = (
            shlex.join(
                [
                    "/root/.local/bin/uvx",
                    "--from",
                    "huggingface_hub",
                    "hf",
                    "download",
                    args.model_repo,
                    "--revision",
                    args.model_revision,
                    "--local-dir",
                    "/root/model",
                ]
            )
            + " && "
        )
    setup = (
        f"env {model_args} bash {REMOTE}/scripts/setup_pod.sh && {download}"
        f"/root/.local/bin/uv pip install --python {PYTHON} --no-upgrade ninja accelerate && "
        "nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv && "
        "/usr/local/cuda/bin/nvcc --version"
    )
    benchmark = shlex.join(
        [
            "env",
            *(
                [
                    "VLLM_ENABLE_V1_MULTIPROCESSING=0",
                    "VLLM_USE_V2_MODEL_RUNNER=1",
                    "VLLM_PLUGINS=",
                    "VLLM_NO_USAGE_STATS=1",
                    "HF_HUB_OFFLINE=1",
                    "TOKENIZERS_PARALLELISM=false",
                    "OMP_NUM_THREADS=2",
                    "RAYON_NUM_THREADS=2",
                ]
                if args.benchmark_arg
                in (
                    ["--suite=request-vllm"],
                    ["--suite=request-profile"],
                    ["--suite=request-five"],
                    ["--suite=request-rotation"],
                    ["--suite=request-kernel-ab"],
                    *TIMED_SUITES,
                )
                else []
            ),
            f"PYTHONPATH={REMOTE}/src:{REMOTE}:/opt/upstream/miner/vllm-miner/src",
            "CUDA_HOME=/usr/local/cuda",
            "MAX_JOBS=8",
            PYTHON,
            "-u",
            "-m",
            "packed_attention.pearl_repro"
            if blackwell
            else "packed_attention.full_run"
            if args.benchmark_arg in LIVE_SUITES
            else "packed_attention.request_long"
            if args.benchmark_arg in LONG_SUITES
            else "packed_attention.benchmark",
            "--model",
            "/root/model",
            "--out",
            "/root/runs/packed",
            *args.benchmark_arg,
            *getattr(args, "selection", []),
        ]
    )
    return {"setup": setup, "benchmark": benchmark}


def load_runner():
    spec = importlib.util.spec_from_file_location("packed_runpod_helpers", REPO / "runpod/record.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fetch(runner, endpoint, key, output):
    """Use a fresh connection; retrieve partial results even after a failed stage."""
    with runner.connect(*endpoint, key) as conn:
        conn.run(
            "tar czf /root/packed-results.tar.gz -C /root runs",
            hide=True,
            timeout=runner.FETCH_TAR_TIMEOUT_S,
        )
        conn.sftp().get_channel().settimeout(runner.SFTP_TIMEOUT_S)
        archive = output / "results.tar.gz.part"
        conn.get("/root/packed-results.tar.gz", str(archive))
    target = output / "results.tar.gz"
    archive.replace(target)
    with tarfile.open(target) as tar:
        tar.extractall(output, filter="data")


def write_record(output, record):
    temporary = output / "run.json.tmp"
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "run.json")


def retry_requested(path, seconds, deadline, reserve=RETRIEVAL_RESERVE_S):
    end = min(time.monotonic() + seconds, deadline - reserve - 60)
    if end <= time.monotonic():
        return False
    print(f"Failed stage: write retry or abort to {path}; window {(end - time.monotonic()) / 60:.1f} min.", flush=True)
    while time.monotonic() < end:
        if path.exists():
            if path.is_symlink() or not path.is_file():
                raise ValueError("retry control must be a regular file")
            if path.stat().st_size > 32:
                raise ValueError("retry control exceeds 32 bytes")
            value = path.read_text().strip()
            if value not in {"retry", "abort"}:
                raise ValueError("retry control must contain retry or abort")
            path.unlink()
            return value == "retry"
        time.sleep(min(5, max(0, end - time.monotonic())))
    return False


def run(args):
    from dotenv import load_dotenv

    load_dotenv(args.env_file, override=False)
    runner = load_runner()
    # These JSON-only studies write small archives. The same
    # independent absolute lifetime watchdog covers setup, retry and retrieval.
    small_logs = args.benchmark_arg in (
        ["--suite=fusion", "--fusion-long-only"],
        ["--suite=fold"],
        ["--suite=scale"],
        ["--suite=prep-sweep"],
        ["--suite=graph-ab"],
        ["--suite=factorial"],
        ["--suite=integrated"],
        ["--suite=isolation"],
        ["--suite=request-vllm"],
        ["--suite=request-profile"],
        ["--suite=request-five"],
        ["--suite=request-rotation"],
        ["--suite=request-kernel-ab"],
    )
    reserve = 120 if small_logs else RETRIEVAL_RESERVE_S
    if args.benchmark_arg in (
        ["--suite=isolation-pad"],
        ["--suite=request-profile"],
        *TIMED_SUITES,
    ):
        # Tiny JSON-only diagnostics. The runner still reserves an additional
        # 45 seconds and enforces the independent absolute lifetime limit.
        reserve = 45
    if not os.environ.get("RUNPOD_API_KEY"):
        raise ValueError("RUNPOD_API_KEY is required for run")
    args.key = os.path.expanduser(args.key or os.environ.get("POUW_SSH_KEY", ""))
    if not Path(args.key).is_file():
        raise ValueError("--key or POUW_SSH_KEY must name the registered SSH private key")
    runner.runpod.api_key = os.environ["RUNPOD_API_KEY"]
    if not (ROOT / "packed_attention/benchmark.py").is_file():
        raise ValueError("packed_attention/benchmark.py is not ready; nothing rented")
    selected = sources()
    for path in selected.values():
        if path.resolve() in {Path(args.key).resolve(), args.env_file.resolve()}:
            raise ValueError("a selected source resolves to a credential path")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    control = output / "retry"
    args.attention_smoke = args.benchmark_arg not in LIVE_SUITES
    runner.confirm_price(args)
    deadline = time.monotonic() + args.max_hours * 3600
    record = {
        "started_at": datetime.now(UTC).isoformat(),
        "max_hours": args.max_hours,
        "max_gpu_price": args.max_gpu_price,
        "gpu_upper_bound_usd": args.gpu_upper_bound_usd,
        "retrieval_reserve_s": reserve,
        "storage_tax_extra": True,
        "upstream_commit": (REPO / "patches/UPSTREAM").read_text().strip(),
        "commands": commands(args),
        "retry_file": str(control),
        "attempts": [],
        "completed": False,
    }
    write_record(output, record)
    pod_id = runner.rent(args)
    record["pod_id"] = pod_id
    cancelled = threading.Event()
    watchdog = threading.Timer(max(0, deadline - time.monotonic()), runner._deadline_terminate, (pod_id, cancelled))
    watchdog.daemon = True
    watchdog.start()
    endpoint = None
    uploaded = False
    try:
        write_record(output, record)
        conn = runner.wait_for_ssh(pod_id, args.key)
        if conn is None:
            raise RuntimeError("pod did not answer over SSH")
        endpoint = (conn.host, conn.port)
        record["ssh"] = {"host": conn.host, "port": conn.port}
        conn.close()
        for stage, command in commands(args).items():
            attempt = 0
            while True:
                remaining = int(deadline - time.monotonic() - reserve - 45)
                stage_seconds = min(remaining, args.setup_max_minutes * 60) if stage == "setup" else remaining
                if stage_seconds < 60:
                    raise TimeoutError("insufficient time remains after the retrieval reserve")
                attempt += 1
                with runner.connect(*endpoint, args.key) as fresh:
                    upload(fresh, sources(benchmark_only=stage == "benchmark"), stage, attempt, output)
                uploaded = True
                remaining = int(deadline - time.monotonic() - reserve - 45)
                stage_seconds = min(remaining, args.setup_max_minutes * 60) if stage == "setup" else remaining
                if stage_seconds < 60:
                    raise TimeoutError("upload consumed the available stage time")
                logfile = f"/root/runs/{stage}-attempt-{attempt}.log"
                if stage == "benchmark" and args.benchmark_arg in TIMED_SUITES:
                    command = command.split(" --seconds=", 1)[0] + f" --seconds={stage_seconds}"
                shell = "set -o pipefail; { " + command + "; } 2>&1 | tee " + shlex.quote(logfile)
                bounded = shlex.join(
                    ["timeout", "--signal=TERM", "--kill-after=30s", str(stage_seconds), "bash", "-c", shell]
                )
                item = {"stage": stage, "attempt": attempt, "started_at": time.time(), "timeout_s": stage_seconds}
                record["attempts"].append(item)
                write_record(output, record)
                try:
                    code = runner.run_detached_benchmark(*endpoint, args.key, bounded, stage_seconds + 40, label=stage)
                    item["exit_code"] = code
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception as error:
                    item["error"] = f"{type(error).__name__}: {error}"
                    # An uncertain launch or observation must never create a duplicate GPU workload.
                    raise
                finally:
                    item["finished_at"] = time.time()
                    write_record(output, record)
                if code == 0:
                    break
                try:
                    fetch(runner, endpoint, args.key, output)
                except Exception as error:  # noqa: BLE001 - best effort before mandatory final fetch
                    item["partial_fetch_error"] = f"{type(error).__name__}: {error}"
                    write_record(output, record)
                    print(f"Partial fetch failed ({type(error).__name__}); final retrieval will retry.", flush=True)
                if not retry_requested(control, args.retry_minutes * 60, deadline, reserve):
                    raise RuntimeError(f"{stage} failed with exit code {code}; retry declined or expired")
        record["completed"] = True
    finally:
        try:
            if uploaded and endpoint is not None:
                fetch(runner, endpoint, args.key, output)
        finally:
            try:
                runner.terminate(pod_id)
                record["termination_verified_at"] = datetime.now(UTC).isoformat()
                cancelled.set()
                watchdog.cancel()
            finally:
                record["finished_at"] = datetime.now(UTC).isoformat()
                write_record(output, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=["plan", "run"], default="plan")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "packed_attention/runs" / datetime.now(UTC).strftime("%Y%m%d-%H%M%S"),
    )
    parser.add_argument("--gpu", default="NVIDIA H100 80GB HBM3")
    parser.add_argument("--cloud", choices=["SECURE", "COMMUNITY"], default="SECURE")
    parser.add_argument("--disk", type=int, default=150)
    parser.add_argument("--key")
    parser.add_argument("--max-hours", type=float, default=2.5)
    parser.add_argument("--max-gpu-price", type=float, default=5.0)
    parser.add_argument("--setup-max-minutes", type=int, default=60)
    parser.add_argument("--retry-minutes", type=float, default=5.0)
    parser.add_argument("--model-repo", default="unsloth/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--model-revision", help="pin the checkpoint download to a specific revision")
    parser.add_argument(
        "--benchmark-arg", action="append", default=[], help="additional benchmark argv item; use = for a leading dash"
    )
    parser.add_argument("--name", default=f"packed-attention-{datetime.now(UTC):%Y%m%dT%H%M%S}-{secrets.token_hex(3)}")
    parser.add_argument("--yes", action="store_true", help="skip rental prompt only after separate user approval")
    arguments(parser)
    args = parser.parse_args()
    full_long = args.benchmark_arg == ["--suite=full-long"]
    try:
        policy = parse_policy(args, full_long)
    except ValueError as exc:
        parser.error(str(exc))
    live = ("--suite=full-long", "--suite=pv-diagnostic", "--pouw-", "--split-commitments")
    if any(x.startswith(live) for x in args.benchmark_arg) and args.benchmark_arg not in LIVE_SUITES:
        parser.error("use one live suite and pass --pouw-* options directly to the runner")
    if args.benchmark_arg in LIVE_SUITES:
        if args.model_revision not in (None, MODEL_REVISION):
            parser.error(f"the long verifier requires --model-revision={MODEL_REVISION}")
        args.model_revision = MODEL_REVISION
    args.selection = policy.argv() if full_long else []
    if args.split_commitments:
        args.selection.append("--split-commitments")
    if any(not math.isfinite(x) or x <= 0 for x in (args.max_hours, args.max_gpu_price, args.retry_minutes)):
        parser.error("hours, hourly price ceiling, and retry minutes must be finite positive values")
    if args.benchmark_arg == ["--suite=pv-diagnostic"] and (args.max_hours > 0.75 or args.max_gpu_price > 4.40):
        parser.error("PV diagnostic cap exceeded")
    args.gpu_upper_bound_usd = float(Decimal(str(args.max_hours)) * Decimal(str(args.max_gpu_price)))
    if full_long:
        full_limit = 3.5 if args.split_commitments else 1.5
        if args.max_hours > full_limit or args.max_gpu_price > 4.40:
            parser.error("full-long cap exceeded")
    elif args.benchmark_arg == ["--suite=pearl-repro"]:
        if args.max_gpu_price > 9.30 or args.max_hours * args.max_gpu_price > 2.94 or args.max_hours > 0.5:
            parser.error("Blackwell comparison capped at $2.94 total, $9.30/hour, 30 minutes")
    elif args.max_hours > 2.5 or args.max_gpu_price > 5:
        parser.error("this experiment is capped at 2.5 hours and $5/GPU-hour")
    if args.disk <= 0 or args.setup_max_minutes <= 0:
        parser.error("disk size and setup minutes must be positive")
    if args.action == "plan":
        inventory = manifest(sources())
        print(
            json.dumps(
                {
                    "action": "plan_only_no_network_or_credentials",
                    "gpu": args.gpu,
                    "image": "nvidia/cuda:13.0.3-devel-ubuntu24.04",
                    "max_hours": args.max_hours,
                    "max_gpu_price": args.max_gpu_price,
                    "gpu_upper_bound_usd": args.gpu_upper_bound_usd,
                    "storage_tax_extra": True,
                    "commands": commands(args),
                    **({"long_plan": policy.plan(24, 8192, 1024)} if full_long else {}),
                    **({"commitment_mode": "phase_product"} if args.split_commitments else {}),
                    "env_file_read_only_on_run": str(args.env_file),
                    "retry_minutes": args.retry_minutes,
                    "benchmark_present": (ROOT / "packed_attention/benchmark.py").is_file(),
                    "upload_bytes": sum(row["bytes"] for row in inventory.values()),
                    "sources": inventory,
                },
                indent=2,
            )
        )
    else:
        run(args)


if __name__ == "__main__":
    main()
