"""Preview a coverage policy offline or run the local verifier on a prepared Hopper host."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from .full_policy import MODEL_REVISION, arguments, parse_policy

GEOMETRY = {"smoke": (4, 256, 5), "long": (24, 8192, 1024), "pv96": (24, 8192, 96)}


def preview(name, policy):
    batch, length, outputs = GEOMETRY[name]
    plan = policy.plan(batch, length, outputs)
    scheduled = plan["workload_macs"]
    selected = plan["selected_macs"]

    def totals(phase):
        tags = [tag for tag in scheduled if phase is None or tag.startswith(phase + "/")]
        total = sum(scheduled[k] for k in tags)
        proofs = sum(selected[k] for k in tags)
        return dict(
            scheduled_macs=total,
            selected_macs=proofs,
            selected_fraction=proofs / total,
            selected_output_fraction=0.0 if policy.shadow else proofs / total,
        )

    return dict(
        batch=batch,
        length=length,
        outputs=outputs,
        total=totals(None),
        prefill=totals("prefill"),
        decode=totals("decode"),
    )


def completed(path, name, policy, split=False):
    if not path.is_file() or path.is_symlink():
        return False
    with path.open(encoding="utf-8") as stream:
        first = next(stream, "")
        last = ""
        for line in stream:
            last = line
    try:
        for line, event in ((first, "start"), (last, "complete")):
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("event") != event or row.get("mode") != name:
                return False
            if (
                row.get("policy") != policy.as_dict()
                or row.get("commitment_mode") != ("phase_product" if split else None)
                or tuple(row.get(k) for k in ("batch", "length", "outputs")) != GEOMETRY[name]
            ):
                return False
    except json.JSONDecodeError:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--plan", action="store_true", help="show scheduled work without loading a model or using a GPU"
    )
    parser.add_argument("--smoke-only", action="store_true", help="run only the four-request check")
    parser.add_argument("--suite", choices=["full-long", "pv-diagnostic"], default="full-long")
    parser.add_argument("--model", help="local pinned checkpoint")
    parser.add_argument("--out", type=Path, help="ledger directory, also used for retries")
    parser.add_argument("--seconds", type=float, help="time budget for setup, generation and verification")
    parser.add_argument("--child", choices=list(GEOMETRY), help=argparse.SUPPRESS)
    parser.add_argument("--end", type=float, help=argparse.SUPPRESS)
    arguments(parser)
    args = parser.parse_args()
    try:
        policy = parse_policy(args, args.suite == "full-long")
    except ValueError as exc:
        parser.error(str(exc))
    stages = ("smoke", "pv96") if args.suite == "pv-diagnostic" else ("smoke", "long")
    if args.smoke_only:
        stages = ("smoke",)
    mode = {"commitment_mode": "phase_product"} if args.split_commitments else {}
    if args.plan:
        plan = dict(
            model_revision=MODEL_REVISION,
            policy=policy.as_dict(),
            stages={name: preview(name, policy) for name in stages},
            **mode,
        )
        print(json.dumps(plan, indent=2))
        return
    if not args.model or not args.out:
        parser.error("execution requires --model and --out, or use --plan for an offline preview")
    if args.child:
        if args.child not in stages or args.end is None or not math.isfinite(args.end):
            parser.error("invalid child stage or deadline")
    elif args.seconds is None or not math.isfinite(args.seconds) or args.seconds <= 110:
        parser.error("supply --seconds above 110 to allow the 30 s reserve and an 80 s verification window")
    selection = policy.argv() if args.suite == "full-long" else []
    if args.split_commitments:
        selection.append("--split-commitments")
    identifier = hashlib.sha256(json.dumps({**policy.as_dict(), **mode}, sort_keys=True).encode()).hexdigest()
    os.environ["PATH"] = os.pathsep.join((os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ["PATH"]))
    if not args.child:
        args.out.mkdir(exist_ok=True, parents=True)
        end = time.monotonic() + args.seconds - 30
        for name in stages:
            marker = args.out / f".{args.suite}-{name}-{identifier}-finished"
            if marker.is_file():
                previous = marker.read_text()
                if Path(previous).name == previous and completed(
                    args.out / previous, name, policy, args.split_commitments
                ):
                    print("Finished in prior attempt:", args.out / previous, flush=True)
                    continue
                raise RuntimeError(f"stale or incomplete stage marker {marker}, use a fresh --out directory")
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
            if not completed(path, name, policy, args.split_commitments):
                raise RuntimeError("incomplete serving pass")
            marker.write_text(path.name)
            print(f"{name} ledger: {path}", flush=True)
        return

    def log(row):
        line = json.dumps(dict(row, ts=time.time(), mode=args.child, **mode), sort_keys=True, allow_nan=False)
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
    sink = Ledger(log, args.end, diagnostics=diagnostics, policy=policy, split=args.split_commitments, **cfg)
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
