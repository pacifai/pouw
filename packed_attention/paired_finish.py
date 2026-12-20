"""Summarize matched CPU replay and run fresh complete verifier trials on the same device."""

import hashlib
import json
import multiprocessing as mp
import os
import secrets
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from pouw.upstream import EncodedMatrix, JobHeader, Proof, Target
from pouw.verifier.jobs import JobIssuer

from .paired_plan import NK

ARMS = ("stock", "custom")
PHASES = ("decode", "prefill")


def prepare(folder):
    challenge = folder / "paired_header.json"
    if not challenge.exists():
        target = Target.for_win_probability(1e-12, 4096)
        challenge.write_text(json.dumps(JobIssuer(target, 5, 15, 300).current().message().to_dict()))
        (folder / "audit_seed").write_text(secrets.token_hex(32))
    os.environ["PAIRED_MASTER_PATH"] = str(challenge)


def check(path):
    from pearl_mining import diagnose_jackpot_policy_v4

    result = []
    with Path(path).open() as file:
        for line in file:
            item = json.loads(line)
            draw = item["draw"]
            header = JobHeader(bytes.fromhex(item["header"]))
            proof = Proof.decode(item["proof"])
            stock = path.parent.name.startswith("stock")
            row, col = draw["pearl_corner" if stock else "rotated_corner"]
            n, k = NK[draw["op"]]
            m = 8192 if stock else 128 if draw["phase"] == "prefill" else 4
            if (
                proof.shape != (m, n, k)
                or proof.rows != list(range(row, row + 4))
                or proof.cols != list(range(col, col + 64))
            ):
                raise ValueError("unexpected proof coordinates")
            digest, problem = proof.tile_hash(header)
            if problem:
                state, reason = "invalid", problem[:200]
            elif digest is None:
                state = "policy"
                reason = diagnose_jackpot_policy_v4(header.upstream(), proof.plain)[:850]
            elif digest.hex() != item["digest"]:
                state, reason = "mismatch", ""
            else:
                state, reason = "match", ""
            result.append(dict(draw=draw, owner_ok=item["owner_ok"], state=state, reason=reason))
    return result


def diagnostics(folder, out):
    from .credit_trial import _cpu_count

    jobs = [folder / (arm + "-proofs") / f"{i:03}.jsonl" for arm in ARMS for i in range(128)]
    rows = {arm: [] for arm in ARMS}
    workers = min(16, _cpu_count())
    with mp.get_context("spawn").Pool(workers) as pool:
        for j, group in enumerate(pool.imap(check, jobs)):
            rows[ARMS[j // 128]].extend(group)
            if (j + 1) % 32 == 0:
                print("CPU audit", j + 1, "of", len(jobs), flush=True)
    if len(rows["stock"]) != 6016 or [x["draw"] for x in rows["stock"]] != [x["draw"] for x in rows["custom"]]:
        raise RuntimeError("unpaired sample")
    for arm, sample in rows.items():
        counts = defaultdict(Counter)
        for x in sample:
            d = x["draw"]
            for name in ("total", d["phase"], d["phase"] + "/" + d["op"]):
                counts[name][x["state"]] += 1
                counts[name]["draws"] += 1
                counts[name]["owner_errors"] += int(not x["owner_ok"])
                counts[name]["mass"] += d["mac_weight"]
                if x["owner_ok"] and x["state"] == "match":
                    counts[name]["matched_mass"] += d["mac_weight"]
        if (
            counts["prefill"]["draws"] != 3072
            or counts["decode"]["draws"] != 2944
            or counts["total"]["mass"] != 1372190511464448
        ):
            raise RuntimeError("missing projection")
        path = out.parent / (arm + "-evidence.json")
        path.write_text(json.dumps(sample, separators=(",", ":")))
        log(
            out,
            dict(
                event="numerical",
                mode=arm,
                counts=dict(counts),
                file=path.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                workers=workers,
            ),
        )


def log(out, row):
    value = json.dumps(dict(row, ts=time.time()), sort_keys=True, allow_nan=False)
    with out.open("a") as f:
        f.write(value + "\n")
    print(value, flush=True)


def credit(folder, out, end):
    import numpy as np
    import torch

    from .credit_trial import run_credit
    from .fresh_gpu import gpu

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for phase in PHASES:
        for op in ("o_proj", "qkv_proj", "gate_up_proj", "down_proj"):
            for arm in ARMS:
                labels = dict(mode=arm, phase=phase, op=op)
                done = folder / f"done-{arm}-{phase}-{op}"
                if done.exists():
                    log(out, dict(event="prior_credit", file=done.read_text(), **labels))
                    continue
                if end - time.monotonic() < 75:
                    log(out, dict(event="credit_budget_stop", **labels))
                    return
                path = folder / (arm + "-proofs") / (phase + "-" + op + ".npz")
                with np.load(path, allow_pickle=False) as data:
                    a, b = EncodedMatrix(data["ac"], data["asc"]), EncodedMatrix(data["bc"], data["bs"])
                if a.shape != (128 if phase == "prefill" else 4, NK[op][1]) or b.shape != NK[op]:
                    raise ValueError("wrong replay product")
                log(out, dict(event="credit_start", remaining=end - time.monotonic(), **labels))
                result = run_credit([(op, a, b)], gpu, lambda row: log(out, dict(**row, **labels)))
                log(out, dict(event="paired_credit", **result, **labels))
                done.write_text(out.name)


def finish(folder, out, emit, end):
    captures = {}
    for arm in ARMS:
        path = out.parent / (folder / arm).read_text().strip()
        captures[arm] = next(
            item
            for item in map(json.loads, path.read_text().splitlines())
            if item.get("event") == "paired_capture" and item["mode"] == arm
        )
    if captures["stock"]["schedule"] != captures["custom"]["schedule"]:
        raise RuntimeError("unmatched schedules")
    emit(dict(event="paired_schedule", sha256=captures["stock"]["schedule"]))
    for mode in ("diagnostics", "credit"):
        done = folder / ("complete-" + mode)
        if done.exists():
            continue
        emit(dict(event="start_" + mode, remaining=end - time.monotonic()))
        subprocess.run(
            [sys.executable, "-u", "-m", "packed_attention.paired_finish", mode, str(folder), str(out), str(end)],
            check=True,
            env=dict(os.environ, OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
        )
        done.write_text(out.name)


if __name__ == "__main__":
    mode, root, dest, deadline = sys.argv[1:]
    if mode == "diagnostics":
        diagnostics(Path(root), Path(dest))
    elif mode == "credit":
        credit(Path(root), Path(dest), float(deadline))
    else:
        raise ValueError("unexpected replay stage")
