"""Recheck scaling with the separate, concurrent CPU verifier kept off the timing core.

Restrict only this experiment's own spawned replay workers. Restore their original
CPU sets when each group of interleaved timings ends. No changes to GPU, billing
or lifetime controls. Verify the exported openings match the first pass.
"""

import json
import os
from contextlib import contextmanager
from pathlib import Path

from . import scale_capture as capture

REPLICATE = os.environ.get("SCALE_REPLICATION") == "1"
RAW = Path("/root/scale-export/capture.jsonl")


def direct_workers():
    prefix = [
        b"-m",
        b"packed_attention.benchmark",
        b"--model",
        b"/root/model",
        b"--out",
        b"/root/runs/packed",
        b"--suite=scale",
    ]
    candidates = []
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().split(b"\0")
        except FileNotFoundError:
            continue
        if args[1:2] == [b"-u"] and args[2:-1] == prefix:
            candidates.append(path.parent)
    if len(candidates) != 1:
        raise ValueError(f"expected one scale job, got {len(candidates)}")
    parent = candidates[0]
    children = set()
    for file in (parent / "task").glob("*/children"):
        children.update(file.read_text().split())
    workers = []
    for child in children:
        cmd = Path("/proc", child, "cmdline").read_bytes()
        if b"from multiprocessing.spawn import spawn_main" in cmd:
            workers.append(int(child))
    if len(workers) != 12:
        raise ValueError(f"expected 12 CPU replay workers, got {len(workers)}")
    return workers


@contextmanager
def isolate():
    workers = direct_workers()
    own = os.sched_getaffinity(0)
    quota = Path("/sys/fs/cgroup/cpu.max")
    cap = quota.read_text().split() if quota.exists() else ["max"]
    slots = len(own) if cap[0] == "max" else int(cap[0]) // int(cap[1])
    use = 1 if REPLICATE else max(1, min(slots - 3, len(own) - 2, 4))
    if len(own) < 3 or slots < 3:
        raise ValueError("insufficient CPU slots to isolate inference")
    pool = set(sorted(own)[:use])
    prior = {i: os.sched_getaffinity(i) for i in workers}
    if not all(pool <= cpus for cpus in prior.values()):
        raise RuntimeError("cannot constrain workers within their current affinity")
    try:
        for i in workers:
            os.sched_setaffinity(i, pool)
        os.sched_setaffinity(0, own - pool)
        capture.emit(event="timing_isolation", worker_count=len(workers), replay_cores=use, cpu_slots=slots)
        yield
    finally:
        os.sched_setaffinity(0, own)
        for i, cpus in prior.items():
            os.sched_setaffinity(i, cpus)


def main():
    prior = list(map(json.loads, RAW.read_text().splitlines()))
    if prior[-1]["event"] != "complete":
        raise ValueError("missing first pass")
    keys = {(e["batch"], e["layer"]): e["sha256"] for e in prior if e["event"] == "pending"}
    if len(keys) != 96:
        raise RuntimeError("missing layer exports")
    capture.BASE = Path("/root/scale-repeat" if REPLICATE else "/root/scale-isolated")
    capture.main(timing_scope=isolate, expected=keys, replicate=REPLICATE)


if __name__ == "__main__":
    main()
