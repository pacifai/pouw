#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["runpod>=2.1,<3", "fabric>=3.2,<4", "python-dotenv>=1.0"]
# ///
"""Rents a RunPod H100, records a session on it, and releases it.

Copies this tree to the pod, builds upstream's vLLM plugin with this repo's
patches, records the honest, relay, and changed-model runs, and writes the
session file to results/sessions/ and the raw runs to runs/. With --coverage,
it records the coverage runs instead (scripts/record_coverage.sh) and saves
only the raw runs. Then it terminates the pod. The pod also stops itself after --max-hours, which ends GPU billing.
With --benchmark-ab, it runs the paired serving experiment instead. A local
deadline watchdog and a retrying in-pod stop command limit its lifetime.
With --attention-smoke, it runs only the experimental attention arithmetic
diagnostic: no serving, RPC submission, acceptance, or work credit.

Ordinary setup and recording survive dropped SSH connections. The pod runs
each step independently while this script follows its log over fresh connections.

Reads RUNPOD_API_KEY and POUW_SSH_KEY from the shell or the repo's .env.
Run with: uv run runpod/record.py
Exit: 0 done, 1 a prerequisite is missing, 2 renting failed, 3 the pod failed.
"""

import argparse
import io
import json
import math
import os
import secrets
import shlex
import subprocess
import sys
import tarfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fabric import Connection
from runpod.cli.utils.rp_info import get_pod_ssh_ip_port

import runpod

ROOT = Path(__file__).resolve().parent.parent
POD_REPO = "/root/pouw"
POD_SESSION = "/root/session.json"
SESSIONS = ROOT / "results" / "sessions"
IMAGE = "nvidia/cuda:13.0.3-devel-ubuntu24.04"
HOST_CUDA_VERSIONS = ["13.0", "13.1", "13.2"]
SSH_WAIT_S = 900
POLL_S = 30
CALL_TIMEOUT_S = 60
FETCH_WAIT_S = 900
SETUP_TIMEOUT_S = 7200
RECORD_TIMEOUT_S = 5400
SSH_COMMAND_TIMEOUT_S = 30
SFTP_TIMEOUT_S = 60
FETCH_TAR_TIMEOUT_S = 120
BENCHMARK_POLL_S = 15
BENCHMARK_START_TIMEOUT_S = 60
ATTENTION_SMOKE_TIMEOUT_S = 1200
# The CUDA image has no SSH server. The start command installs one, and first
# arms a timer that stops the pod through RunPod's API after the hard cap. The
# Pod-scoped key RunPod supplies authenticates the stop request.
START = (
    "bash -c '(sleep {cap_s}; until curl -fsS --max-time 20 -o /root/stop.out -X POST"
    " https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action"
    ' -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json"'
    ' -d "{{\\"action\\":\\"stop\\"}}"; do sleep 15; done) >/root/stop.log 2>&1 &'
    " apt-get update -q >/dev/null && DEBIAN_FRONTEND=noninteractive apt-get install -y -q"
    " openssh-server git curl build-essential >/dev/null;"
    ' mkdir -p /run/sshd /root/.ssh && echo "$PUBLIC_KEY" > /root/.ssh/authorized_keys'
    " && chmod 600 /root/.ssh/authorized_keys && exec /usr/sbin/sshd -D'"
)


def say(title):
    print(f"\n== {title} ==", flush=True)


def fail(message, code):
    print(f"\nFAILED: {message}", file=sys.stderr, flush=True)
    sys.exit(code)


def connect(host, port, key):
    return Connection(
        host,
        user="root",
        port=port,
        connect_timeout=15,
        connect_kwargs={
            "key_filename": key,
            "look_for_keys": False,
            "allow_agent": False,
            "banner_timeout": 15,
            "auth_timeout": 15,
            "channel_timeout": SSH_COMMAND_TIMEOUT_S,
        },
    )


class Pod:
    """A rented pod's ssh address. Every call opens its own connection."""

    def __init__(self, host, port, key):
        self.host, self.port, self.key = host, port, key

    def connection(self):
        return connect(self.host, self.port, self.key)

    def download(self, remote, local):
        with self.connection() as conn:
            conn.sftp().get_channel().settimeout(SFTP_TIMEOUT_S)
            conn.get(remote, str(local))

    def run(self, command):
        """A short command's output. Raises if the command fails."""
        with self.connection() as conn:
            return conn.run(command, hide=True, timeout=CALL_TIMEOUT_S).stdout

    def run_until(self, deadline, command):
        return until(deadline, lambda: self.run(command))

    def follow(self, name, command, timeout_s):
        """Runs a step detached on the pod and prints its log. Returns its exit status, or None after timeout_s."""
        log, status = f"/root/{name}.log", f"/root/{name}.exit"
        step = shlex.quote(f"({command}); echo $? > {status}")
        deadline = time.monotonic() + timeout_s
        self.run_until(deadline, f"[ -e {log} ] || nohup bash -c {step} > {log} 2>&1 < /dev/null &")
        shown = 0
        while time.monotonic() < deadline:
            time.sleep(POLL_S)
            try:
                exited = self.run(f"cat {status} 2>/dev/null || true").strip()
                lines = self.run(f"tail -n +{shown + 1} {log}")
            except unreachable() as err:
                print(f"  the pod can't be reached ({reason(err)}); the step runs on", flush=True)
                continue
            whole = lines[: lines.rfind("\n") + 1] if not exited else lines
            shown += whole.count("\n")
            print(whole, end="", flush=True)
            if exited:
                return int(exited)
        return None


def unreachable():
    from invoke.exceptions import CommandTimedOut
    from paramiko.ssh_exception import SSHException

    return (OSError, EOFError, SSHException, CommandTimedOut)


def reason(err):
    return (str(err).splitlines() or [type(err).__name__])[0]


def until(deadline, call):
    """call()'s result, tried again every POLL_S while the pod can't be reached, until the deadline."""
    while True:
        try:
            return call()
        except FileNotFoundError:
            raise
        except unreachable() as err:
            if time.monotonic() >= deadline:
                raise
            print(f"  the pod can't be reached ({reason(err)}); trying again", flush=True)
            time.sleep(POLL_S)


def confirm_price(args):
    say("price")
    try:
        gpu = runpod.get_gpu(args.gpu)
    except ValueError:
        fail(f"no GPU with id {args.gpu!r}; list them with runpod.get_gpus()", 1)
    price = (gpu.get("price") or {}).get(args.cloud.lower())
    if price is None:
        fail(f"no {args.cloud} price for {args.gpu}; not renting without one", 2)
    try:
        price = float(price)
    except (TypeError, ValueError):
        fail("GPU price is not numeric; nothing rented", 2)
    if not math.isfinite(price) or price < 0:
        fail("GPU price is not finite and nonnegative; nothing rented", 2)
    if args.max_gpu_price is not None and price > args.max_gpu_price:
        fail(f"GPU quote ${price}/hr exceeds the ${args.max_gpu_price}/hr ceiling; nothing rented", 2)
    print(f"{args.gpu}, {args.cloud} cloud: ${price}/hr, stock {gpu.get('availability', '?')}")
    if getattr(args, "attention_smoke", False):
        print(f"Attention arithmetic diagnostic only; lifetime limit {args.max_hours} hours. No RPC or work credit.")
    elif getattr(args, "benchmark_ab", None):
        print(f"A/B setup plus up to {args.ab_max_minutes} benchmark minutes; lifetime limit {args.max_hours} hours.")
    else:
        print(f"A recording takes about 1.5 hours. The pod stops itself after {args.max_hours} hours at most.")
    if (
        not args.yes
        and input("\nRent it? It bills by the second until the recording ends. [y/N] ").strip().lower() != "y"
    ):
        print("Nothing rented.")
        sys.exit(0)


def rent(args):
    """Creates the pod and returns its id. A pod created despite an error is found by name and terminated."""
    say("renting")
    name = args.name or f"pouw-record-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{secrets.token_hex(3)}"
    try:
        return runpod.create_pod(
            name,
            image_name=IMAGE,
            gpu_type_id=args.gpu,
            cloud_type=args.cloud,
            container_disk_in_gb=args.disk,
            ports="22/tcp",
            allowed_cuda_versions=HOST_CUDA_VERSIONS,
            docker_args=START.format(cap_s=int(args.max_hours * 3600)),
        )["id"]
    except Exception as err:
        print(f"create_pod failed: {err}")
    for pod in runpod.get_pods():
        if pod.get("name") == name:
            runpod.terminate_pod(pod["id"])
            fail(f"pod {pod['id']} was created despite the error and has been terminated", 2)
    fail(f"could not rent a {args.gpu}. Try again later, or --cloud COMMUNITY.", 2)


def wait_for_ssh(pod_id, key):
    """Returns a connection once the pod answers over ssh, or None after SSH_WAIT_S."""
    say("waiting for ssh")
    deadline = time.monotonic() + SSH_WAIT_S
    try:
        host, port = get_pod_ssh_ip_port(pod_id, timeout=SSH_WAIT_S)
    except TimeoutError as err:
        print(err)
        return None
    while time.monotonic() < deadline:
        conn = connect(host, port, key)
        try:
            conn.run("true", hide=True, timeout=CALL_TIMEOUT_S)
            print(f"ssh -i {key} -p {port} root@{host}")
            return conn
        except Exception:
            conn.close()
            time.sleep(10)
    return None


def ship(conn, excluded_paths=()):
    """Copies source to POD_REPO, excluding credential files, with the commit in .commit."""
    say("copying this working tree")
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode()
    archive = io.BytesIO()
    excluded = {Path(path).resolve() for path in excluded_paths}
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name in filter(None, listed.split("\0")):
            path = ROOT / name
            if path.name == ".env" or path.suffix == ".env" or path.resolve() in excluded:
                continue
            if path.is_file():
                tar.add(path, arcname=name)
        commit = commit_id().encode()
        info = tarfile.TarInfo(".commit")
        info.size = len(commit)
        tar.addfile(info, io.BytesIO(commit))
    archive.seek(0)
    conn.put(archive, "/root/pouw.tar.gz")
    conn.run(f"mkdir -p {POD_REPO} && tar xzf /root/pouw.tar.gz -C {POD_REPO}", hide=True)


def commit_id():
    """The checked-out commit, with -dirty if the working tree differs from it."""
    return subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"], cwd=ROOT, capture_output=True, check=True, text=True
    ).stdout.strip()


def fetch(conn, stamp, with_session=True):
    """Downloads the raw runs and logs, then the session file. Returns the session file's path, or None."""
    runs = ROOT / "runs" / stamp
    runs.mkdir(parents=True, exist_ok=True)
    pack = "bash -c 'mkdir -p /root/runs; cd /root; shopt -s nullglob; tar czf runs.tar.gz runs runs-*.log'"
    if isinstance(conn, Pod):
        deadline = time.monotonic() + FETCH_WAIT_S
        if conn.follow("pack", pack, FETCH_WAIT_S) != 0:
            fail("packing the recording failed or ran out of time", 3)

        def download(remote, local):
            until(deadline, lambda: conn.download(remote, local))
    else:
        conn.run(pack, hide=True, timeout=FETCH_TAR_TIMEOUT_S)
        conn.sftp().get_channel().settimeout(SFTP_TIMEOUT_S)
        download = conn.get
    download("/root/runs.tar.gz", str(runs / "runs.tar.gz"))
    with tarfile.open(runs / "runs.tar.gz") as tar:
        tar.extractall(runs, filter="data")
    (runs / "runs.tar.gz").unlink()
    print(f"  {runs.relative_to(ROOT)}")
    if not with_session:
        return None
    SESSIONS.mkdir(parents=True, exist_ok=True)
    session = SESSIONS / f"{stamp}.json"
    try:
        download(POD_SESSION, str(session))
    except Exception as err:
        session.unlink(missing_ok=True)
        print(f"no session file ({err}); rebuild it from {runs.relative_to(ROOT)} with python -m pouw session")
        return None
    return session


def benchmark_wrapper(command, status_path, pid_path):
    """Publish a status only after the benchmark command exits."""
    status = shlex.quote(status_path)
    temporary = shlex.quote(status_path + ".tmp")
    pid = shlex.quote(pid_path)
    temporary_pid = shlex.quote(pid_path + ".tmp")
    return (
        "#!/bin/bash\nset +e\n"
        f"printf '%s\\n' \"$$\" > {temporary_pid}\n"
        f"mv -- {temporary_pid} {pid}\n"
        f"{command}\n"
        "result=$?\n"
        f'printf \'{{"exit_code":%s}}\\n\' "$result" > {temporary}\n'
        f"mv -- {temporary} {status}\n"
        'exit "$result"\n'
    )


def run_detached_benchmark(host, port, key, command, timeout_s, *, label="Benchmark"):
    """Launch once, then observe persistent status through fresh SSH connections."""
    started = time.monotonic()
    deadline = started + timeout_s
    token = secrets.token_hex(8)
    script = f"/root/pouw-ab-{token}.sh"
    status_path = f"/root/runs/benchmark-ab-{token}.json"
    pid_path = f"/root/runs/benchmark-ab-{token}.pid"
    launch_attempted = False
    try:
        with connect(host, port, key) as fresh:
            fresh.sftp().get_channel().settimeout(SFTP_TIMEOUT_S)
            fresh.put(io.BytesIO(benchmark_wrapper(command, status_path, pid_path).encode()), script)
            launch_attempted = True
            fresh.run(
                f"nohup setsid bash {shlex.quote(script)} > /root/runs-ab.log 2>&1 < /dev/null &",
                hide=True,
                timeout=SSH_COMMAND_TIMEOUT_S,
            )
    except Exception as error:
        if not launch_attempted:
            raise
        # A lost SSH reply does not establish whether launch happened. Never relaunch.
        print(f"Detached launch reply lost ({type(error).__name__}); checking saved status.", flush=True)
    status = shlex.quote(status_path)
    pid = shlex.quote(pid_path)
    probe = (
        f"if test -f {status}; then cat {status}; "
        f"elif test -f {pid}; then "
        f'if kill -0 "$(cat {pid})" 2>/dev/null; then '
        "printf '{\"running\":true}\\n'; "
        f"elif test -f {status}; then cat {status}; "
        "else printf '{\"running\":false}\\n'; fi; "
        "else printf '{\"starting\":true}\\n'; fi"
    )
    next_progress = started
    while time.monotonic() < deadline:
        try:
            with connect(host, port, key) as fresh:
                response = fresh.run(
                    probe, hide=True, timeout=min(SSH_COMMAND_TIMEOUT_S, max(1, deadline - time.monotonic()))
                ).stdout
        except Exception as error:
            print(f"Benchmark status poll failed ({type(error).__name__}); reconnecting.", flush=True)
        else:
            state = json.loads(response)
            if "exit_code" in state:
                code = state["exit_code"]
                if type(code) is not int or not 0 <= code <= 255:
                    raise ValueError("invalid detached benchmark exit status")
                return code
            if state.get("running") is False:
                raise RuntimeError("detached benchmark disappeared without an exit status")
            if state.get("starting") and time.monotonic() - started >= BENCHMARK_START_TIMEOUT_S:
                raise RuntimeError("detached benchmark did not start")
            if state.get("running") is not True and state.get("starting") is not True:
                raise ValueError("invalid detached benchmark status")
            if time.monotonic() >= next_progress:
                print(f"{label} running; {(deadline - time.monotonic()) / 60:.1f} minutes remain.", flush=True)
                next_progress = time.monotonic() + 60
        time.sleep(min(BENCHMARK_POLL_S, max(0, deadline - time.monotonic())))
    raise TimeoutError("detached benchmark exceeded its time budget")


def record(args):
    attention_smoke = getattr(args, "attention_smoke", False)
    benchmark_ab = getattr(args, "benchmark_ab", None)
    coverage = getattr(args, "coverage", False)
    detached = bool(benchmark_ab or attention_smoke)
    confirm_price(args)
    deadline = time.monotonic() + args.max_hours * 3600
    pod_id = rent(args)
    watchdog_cancel = threading.Event()
    watchdog = threading.Timer(max(0, deadline - time.monotonic()), _deadline_terminate, (pod_id, watchdog_cancel))
    watchdog.daemon = True
    watchdog.start()
    print(f"pod {pod_id}")
    stamp = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    conn, recorded, session = None, None, None
    fetch_ready = False
    try:
        conn = wait_for_ssh(pod_id, args.key)
        if conn is None:
            fail(f"pod {pod_id} never answered over ssh", 2)
        ship(conn, excluded_paths=(args.key,))
        conn.run("mkdir -p /root/runs", hide=True)
        pod = Pod(conn.host, conn.port, args.key)
        fetch_ready = True
        say("building upstream" if attention_smoke else "building upstream and downloading the model")
        setup_env = "env SKIP_MODEL_DOWNLOAD=1 " if attention_smoke else ""
        setup = "bash -o pipefail -c " + shlex.quote(
            f"{setup_env}bash {POD_REPO}/scripts/setup_pod.sh 2>&1 | tee /root/runs-setup.log"
        )
        if detached:
            setup_code = conn.run(setup, warn=True, timeout=SETUP_TIMEOUT_S).exited
        else:
            conn.close()
            setup_code = pod.follow("runs-setup", f"bash {POD_REPO}/scripts/setup_pod.sh", SETUP_TIMEOUT_S)
        if setup_code != 0:
            fail("setup_pod.sh failed or ran out of time (see above)", 3)
        say("attention arithmetic diagnostic (zero RPC credit)" if attention_smoke else "recording")
        if attention_smoke:
            smoke_seconds = min(ATTENTION_SMOKE_TIMEOUT_S, int(deadline - time.monotonic() - 600))
            if smoke_seconds < 60:
                fail("less than one diagnostic minute remains after reserving time to fetch results", 3)
            smoke = shlex.join(
                [
                    "env",
                    f"PYTHONPATH={POD_REPO}/src",
                    "/opt/upstream/.venv/bin/python",
                    "-u",
                    f"{POD_REPO}/scripts/smoke_full_attention.py",
                    "--query-tokens",
                    "2",
                    "--kv-tokens",
                    "64",
                    "--iterations",
                    "2",
                ]
            )
            command = "bash -c " + shlex.quote(
                f"mkdir -p /root/runs/attention-smoke && {smoke} > /root/runs/attention-smoke/smoke.log 2>&1"
            )
        elif benchmark_ab:
            minutes = min(args.ab_max_minutes, int((deadline - time.monotonic() - 600) // 60))
            if minutes < 5:
                fail("less than five benchmark minutes remain after reserving time to fetch results", 3)
            benchmark_args = [
                "env",
                f"PYTHONPATH={POD_REPO}/src",
                "/opt/upstream/.venv/bin/python",
                f"{POD_REPO}/scripts/benchmark_serving_ab.py",
                "run",
                "--phase",
                benchmark_ab,
                "--out",
                "/root/runs/benchmark-ab",
                "--max-minutes",
                str(minutes),
                "--win",
                str(args.ab_win),
                "--prompts",
                str(args.ab_prompts),
            ]
            if args.ab_repeats is not None:
                benchmark_args.extend(["--repeats", str(args.ab_repeats)])
            if args.ab_loads is not None:
                benchmark_args.extend(["--loads", *args.ab_loads])
            command = shlex.join(benchmark_args)
        elif coverage:
            command = f"bash {POD_REPO}/scripts/record_coverage.sh"
        else:
            command = f"bash {POD_REPO}/scripts/record_session.sh {POD_SESSION}{' --shapes' if args.shapes else ''}"
        if detached:
            conn.close()
            if attention_smoke:
                recorded = run_detached_benchmark(
                    conn.host, conn.port, args.key, command, smoke_seconds, label="Attention diagnostic"
                )
            else:
                recorded = run_detached_benchmark(conn.host, conn.port, args.key, command, minutes * 60 + 120)
        else:
            recorded = pod.follow("runs-record", command, RECORD_TIMEOUT_S)
    finally:
        try:
            if fetch_ready:
                if detached:
                    with pod.connection() as fresh:
                        fetch(fresh, stamp, with_session=False)
                else:
                    session = fetch(pod, stamp, with_session=recorded is not None and not coverage)
        finally:
            terminate(pod_id)
            watchdog_cancel.set()
            watchdog.cancel()
    say("recorded")
    if coverage or detached:
        if recorded != 0:
            kind = "attention diagnostic" if attention_smoke else ("A/B run" if benchmark_ab else "coverage run")
            fail(f"the {kind} failed (see above)", 3)
        return
    if session is None:
        fail("the session file is missing (see above)", 3)
    print(f"  {session.relative_to(ROOT)}")
    if recorded != 0:
        fail("a run failed and is missing from the session (see above)", 3)


def _deadline_terminate(pod_id, cancelled):
    """Retry termination at the local deadline, independently of SSH and the remote timer."""
    print(f"Pod {pod_id} reached its lifetime limit; terminating.", flush=True)
    while not cancelled.is_set():
        try:
            if runpod.get_pod(pod_id) is None:
                return
            runpod.terminate_pod(pod_id)
            pod = runpod.get_pod(pod_id)
            if pod is None or pod.get("status") == "TERMINATED":
                return
        except Exception as error:
            print(f"Deadline termination retry needed ({type(error).__name__}).", flush=True)
        cancelled.wait(15)


def terminate(pod_id):
    say("terminating")
    try:
        runpod.terminate_pod(pod_id)
    except Exception:
        if runpod.get_pod(pod_id) is not None:
            raise
    for _ in range(10):
        pod = runpod.get_pod(pod_id)
        if pod is None or pod.get("status") == "TERMINATED":
            print(f"pod {pod_id} is terminated and no longer billing")
            return
        time.sleep(3)
    fail(f"{pod_id} still reports {pod.get('status')}; check the RunPod console", 3)


def main():
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", default="NVIDIA H100 80GB HBM3", help="RunPod GPU type id; the kernels need a Hopper GPU")
    p.add_argument("--cloud", default="SECURE", choices=["SECURE", "COMMUNITY"])
    p.add_argument("--disk", type=int, default=150, help="container disk in GB")
    p.add_argument(
        "--key",
        default=os.environ.get("POUW_SSH_KEY"),
        help="SSH private key registered on the account (default: POUW_SSH_KEY)",
    )
    p.add_argument("--max-hours", type=float, default=3, help="the pod stops itself this long after it starts")
    p.add_argument("--shapes", action="store_true", help="log GEMM shapes, for each run's noisy and proven shares")
    p.add_argument("--coverage", action="store_true", help="record the coverage runs instead of a session")
    p.add_argument(
        "--attention-smoke",
        action="store_true",
        help="run only the experimental attention arithmetic diagnostic, with no RPC or work credit",
    )
    p.add_argument(
        "--benchmark-ab",
        choices=["compact", "queue", "compact,queue", "padding", "poll", "poll-slots", "all"],
        help="run controlled serving comparisons",
    )
    p.add_argument(
        "--ab-max-minutes", type=int, default=120, help="benchmark deadline, also limited by remaining pod time"
    )
    p.add_argument("--ab-win", type=float, default=1e-9, help="fixed win probability in every A/B arm")
    p.add_argument("--ab-prompts", type=int, default=200, help="measured prompts per A/B arm (default: 200)")
    p.add_argument("--ab-repeats", type=int, help="override the A/B phase's repetition count")
    p.add_argument(
        "--ab-loads", nargs="+", choices=["saturated", "prompt-heavy"], help="select A/B loads (default: both)"
    )
    p.add_argument(
        "--max-gpu-price", type=float, help="refuse a GPU quote above this dollars/hour ceiling; storage is extra"
    )
    p.add_argument("--name", help="pod name (default: pouw-record- and the time)")
    p.add_argument("--yes", "-y", action="store_true", help="rent without asking")
    args = p.parse_args()

    if not os.environ.get("RUNPOD_API_KEY"):
        fail("RUNPOD_API_KEY is not set. Export it or put it in .env (see .env.example).", 1)
    runpod.api_key = os.environ["RUNPOD_API_KEY"]
    args.key = os.path.expanduser(args.key or "")
    if not os.path.isfile(args.key):
        fail("POUW_SSH_KEY or --key must name an SSH private key registered on your RunPod account.", 1)
    if not math.isfinite(args.max_hours) or args.max_hours <= 0:
        fail("--max-hours takes a positive number", 1)
    if args.max_gpu_price is not None and (not math.isfinite(args.max_gpu_price) or args.max_gpu_price <= 0):
        fail("--max-gpu-price takes a finite positive number", 1)
    if sum((bool(args.coverage), bool(args.benchmark_ab), bool(args.attention_smoke))) > 1:
        fail("choose only one of --coverage, --benchmark-ab, or --attention-smoke", 1)
    if args.ab_max_minutes <= 0 or not 0 < args.ab_win < 1:
        fail("A/B minutes must be positive and win probability between zero and one", 1)
    if args.ab_repeats is not None and args.ab_repeats <= 0:
        fail("--ab-repeats takes a positive integer", 1)
    if args.ab_prompts <= 0:
        fail("--ab-prompts takes a positive integer", 1)
    record(args)


if __name__ == "__main__":
    main()
