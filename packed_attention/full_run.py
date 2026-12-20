"""Run the full-coverage serving and live verifier experiment on one bounded Hopper."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .full_policy import arguments, parse_policy

GEOMETRY = {"smoke": (4, 256, 5), "long": (24, 8192, 1024), "pv96": (24, 8192, 96)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["full-long", "pv-diagnostic"], default="full-long")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--child", choices=list(GEOMETRY))
    parser.add_argument("--end", type=float)
    arguments(parser)
    args = parser.parse_args()
    try:
        policy = parse_policy(args, args.suite == "full-long")
    except ValueError as exc:
        parser.error(str(exc))
    selection = policy.argv() if args.suite == "full-long" else []
    identifier = hashlib.sha256(json.dumps(policy.as_dict(), sort_keys=True).encode()).hexdigest()
    os.environ["PATH"] = os.pathsep.join((os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ["PATH"]))
    if not args.child:
        args.out.mkdir(exist_ok=True, parents=True)
        end = time.monotonic() + args.seconds - 30
        stages = ("smoke", "pv96") if args.suite == "pv-diagnostic" else ("smoke", "long")
        for name in stages:
            marker = Path("/root") / f"{args.suite}-{name}-{identifier}-finished"
            if marker.is_file():
                print("Finished in prior attempt:", name, flush=True)
                continue
            path = args.out / f"{time.time_ns()}.jsonl"
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "packed_attention.full_run",
                    "--child",
                    name,
                    "--suite",
                    args.suite,
                    "--model",
                    args.model,
                    "--out",
                    str(path),
                    "--end",
                    str(end),
                    *selection,
                ],
                check=True,
            )
            last = json.loads(path.read_text().splitlines()[-1])
            if last["event"] != "complete" or last["policy"] != policy.as_dict():
                raise RuntimeError("incomplete serving pass")
            marker.write_text(path.name)
        return

    def log(row):
        line = json.dumps(dict(row, ts=time.time(), mode=args.child), sort_keys=True, allow_nan=False)
        with args.out.open("a") as output:
            output.write(line + "\n")
        print(line, flush=True)

    import torch

    from .full_engine import serve
    from .full_ledger import Ledger
    from .request_five import PIN, UPSTREAM

    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("Hopper required")
    pin = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if pin != PIN.read_text().strip():
        raise RuntimeError("different upstream revision")
    batch, length, outputs = GEOMETRY[args.child]
    cfg = dict(batch=batch, length=length, outputs=outputs)
    log(
        dict(
            event="start",
            policy=policy.as_dict(),
            pin=pin,
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
            torch=str(torch.__version__),
            remaining=args.end - time.monotonic(),
            **cfg,
        )
    )
    diagnostics = args.out.with_suffix(".observations.ndjson") if args.suite == "pv-diagnostic" else None
    if diagnostics is not None:
        diagnostics.touch(exist_ok=False)
    sink = Ledger(log, args.end, diagnostics=diagnostics, policy=policy, **cfg)
    try:
        info = serve(args.model, sink, log, **cfg)
        if info["schedule"] != sink.plan.schedule:
            raise RuntimeError("unmatched workload")
    except BaseException as e:
        log(dict(event="aborted", error=type(e).__name__, **sink.summary()))
        raise
    finally:
        sink.close()
    log(dict(event="complete", policy=policy.as_dict(), remaining=args.end - time.monotonic(), **cfg))


if __name__ == "__main__":
    main()
