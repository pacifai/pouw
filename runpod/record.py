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

The pod runs each step on its own, and this script follows the step's log over
a new connection every POLL_S seconds, so a recording outlasts a connection
that drops. A pod that stops itself loses its disk, and the runs with it.

Reads RUNPOD_API_KEY and POUW_SSH_KEY from the shell or the repo's .env.
Run with: uv run runpod/record.py
Exit: 0 done, 1 a prerequisite is missing, 2 renting failed, 3 the pod failed.
"""

import argparse
import io
import os
import secrets
import shlex
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fabric import Connection
from invoke.exceptions import CommandTimedOut
from paramiko.ssh_exception import SSHException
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
# A command over a dropped connection can wait forever, so each gets this long.
CALL_TIMEOUT_S = 60
FETCH_WAIT_S = 900
UNREACHABLE = (OSError, EOFError, SSHException, CommandTimedOut)
SETUP_TIMEOUT_S = 7200
RECORD_TIMEOUT_S = 5400
# The CUDA image has no SSH server. The start command installs one, and first
# arms a timer that stops the pod through RunPod's API after the hard cap. The
# key RunPod gives the pod may stop it but not delete it.
START = (
    'bash -c \'(sleep {cap_s}; curl -s -o /root/stop.out -w "%{{http_code}}\\n" -X POST'
    " https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action"
    ' -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json"'
    ' -d "{{\\"action\\":\\"stop\\"}}") >/root/stop.log 2>&1 &'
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


class Pod:
    """A rented pod's ssh address. Every call opens its own connection."""

    def __init__(self, host, port, key):
        self.host, self.port, self.key = host, port, key

    def connection(self):
        return Connection(
            self.host,
            user="root",
            port=self.port,
            connect_timeout=15,
            connect_kwargs={"key_filename": self.key, "look_for_keys": False, "allow_agent": False},
        )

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
            except UNREACHABLE as err:
                print(f"  the pod can't be reached ({reason(err)}); the step runs on", flush=True)
                continue
            whole = lines[: lines.rfind("\n") + 1] if not exited else lines
            shown += whole.count("\n")
            print(whole, end="", flush=True)
            if exited:
                return int(exited)
        return None


def reason(err):
    return (str(err).splitlines() or [type(err).__name__])[0]


def until(deadline, call):
    """call()'s result, tried again every POLL_S while the pod can't be reached, until the deadline."""
    while True:
        try:
            return call()
        except FileNotFoundError:
            raise
        except UNREACHABLE as err:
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
    print(f"{args.gpu}, {args.cloud} cloud: ${price}/hr, stock {gpu.get('availability', '?')}")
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
    """Returns the pod once it answers over ssh, or None after SSH_WAIT_S."""
    say("waiting for ssh")
    deadline = time.monotonic() + SSH_WAIT_S
    try:
        host, port = get_pod_ssh_ip_port(pod_id, timeout=SSH_WAIT_S)
    except TimeoutError as err:
        print(err)
        return None
    pod = Pod(host, port, key)
    while time.monotonic() < deadline:
        try:
            pod.run("true")
            print(f"ssh -i {key} -p {port} root@{host}")
            return pod
        except Exception:
            time.sleep(10)
    return None


def ship(pod):
    """Copies every file git would track, committed or not, to POD_REPO, with the commit in .commit."""
    say("copying this working tree")
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode()
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name in filter(None, listed.split("\0")):
            if (ROOT / name).is_file():
                tar.add(ROOT / name, arcname=name)
        commit = commit_id().encode()
        info = tarfile.TarInfo(".commit")
        info.size = len(commit)
        tar.addfile(info, io.BytesIO(commit))
    with pod.connection() as conn:
        archive.seek(0)
        conn.put(archive, "/root/pouw.tar.gz")
    pod.run(f"mkdir -p {POD_REPO} && tar xzf /root/pouw.tar.gz -C {POD_REPO}")


def commit_id():
    """The checked-out commit, with -dirty if the working tree differs from it."""
    return subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"], cwd=ROOT, capture_output=True, check=True, text=True
    ).stdout.strip()


def fetch(pod, stamp, with_session=True):
    """Downloads the raw runs and logs, then the session file. Returns the session file's path, or None."""
    runs = ROOT / "runs" / stamp
    runs.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + FETCH_WAIT_S
    pod.follow("pack", "cd /root && tar czf runs.tar.gz runs runs-*.log setup.log record.log", FETCH_WAIT_S)
    until(deadline, lambda: download(pod, "/root/runs.tar.gz", runs / "runs.tar.gz"))
    with tarfile.open(runs / "runs.tar.gz") as tar:
        tar.extractall(runs, filter="data")
    (runs / "runs.tar.gz").unlink()
    print(f"  {runs.relative_to(ROOT)}")
    if not with_session:
        return None
    SESSIONS.mkdir(parents=True, exist_ok=True)
    session = SESSIONS / f"{stamp}.json"
    try:
        until(deadline, lambda: download(pod, POD_SESSION, session))
    except Exception as err:
        session.unlink(missing_ok=True)
        print(f"no session file ({err}); rebuild it from {runs.relative_to(ROOT)} with python -m pouw session")
        return None
    return session


def download(pod, remote, local):
    with pod.connection() as conn:
        conn.get(remote, str(local))


def record(args):
    confirm_price(args)
    pod_id = rent(args)
    print(f"pod {pod_id}")
    stamp = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    try:
        pod = wait_for_ssh(pod_id, args.key)
        if pod is None:
            fail(f"pod {pod_id} never answered over ssh", 2)
        ship(pod)
        say("building upstream and downloading the model")
        if pod.follow("setup", f"bash {POD_REPO}/scripts/setup_pod.sh", SETUP_TIMEOUT_S) != 0:
            fail("setup_pod.sh failed or ran out of time (see above)", 3)
        say("recording")
        if args.coverage:
            command = f"bash {POD_REPO}/scripts/record_coverage.sh"
        else:
            command = f"bash {POD_REPO}/scripts/record_session.sh {POD_SESSION}{' --shapes' if args.shapes else ''}"
        recorded = pod.follow("record", command, RECORD_TIMEOUT_S)
        session = fetch(pod, stamp, with_session=not args.coverage)
    finally:
        terminate(pod_id)
    say("recorded")
    if args.coverage:
        if recorded != 0:
            fail("a coverage run failed or ran out of time (see above)", 3)
        return
    if session is None:
        fail("the session file is missing (see above)", 3)
    print(f"  {session.relative_to(ROOT)}")
    if recorded != 0:
        fail("a run failed or ran out of time, and is missing from the session (see above)", 3)


def terminate(pod_id):
    say("terminating")
    runpod.terminate_pod(pod_id)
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
    p.add_argument("--name", help="pod name (default: pouw-record- and the time)")
    p.add_argument("--yes", "-y", action="store_true", help="rent without asking")
    args = p.parse_args()

    if not os.environ.get("RUNPOD_API_KEY"):
        fail("RUNPOD_API_KEY is not set. Export it or put it in .env (see .env.example).", 1)
    runpod.api_key = os.environ["RUNPOD_API_KEY"]
    args.key = os.path.expanduser(args.key or "")
    if not os.path.isfile(args.key):
        fail("POUW_SSH_KEY or --key must name an SSH private key registered on your RunPod account.", 1)
    if args.max_hours <= 0:
        fail("--max-hours takes a positive number", 1)
    record(args)


if __name__ == "__main__":
    main()
