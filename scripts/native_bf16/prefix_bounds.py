"""Check sufficient prefix conditions for the BF16 arithmetic bounds."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from study import projections

INTERVALS = (16, 32, 64)
TAILS = (8, 16, 32, 64)


def magnitudes(w):
    if w.ndim != 2 or w.device.type != "cpu" or w.dtype != torch.bfloat16:
        raise ValueError("expected a BF16 matrix on the CPU")
    n, k = w.shape
    if not 2 <= n <= 8192 or not 16 <= k <= 16384 or k % 16:
        raise ValueError("expected 2..8192 features and 16..16384 columns in groups of 16")
    words = w.detach().contiguous().view(torch.int16).numpy().view(np.uint16) & 0x7FFF
    if words.min() < (127 - 33) << 7 or words.max() > 127 << 7:
        raise ValueError("dense certificate requires magnitudes in [2^-33, 1]")
    return words


def shifts(words):
    # Move the upper median into the binade beginning at 2^-4 if possible.
    mid = words.shape[1] // 2
    med = np.partition(words, mid, axis=1)[:, mid]
    return np.clip(123 - (med.astype(np.int32) >> 7), 0, 6).astype(np.uint16)


def first_prefixes(w, binary):
    """Lower triangle ordered by larger feature index, then smaller index."""
    words = magnitudes(w)
    n, k = words.shape
    data = np.array([n, k], dtype=np.uint16).tobytes() + shifts(words).tobytes() + words.tobytes()
    output = subprocess.run([str(Path(binary).resolve())], input=data, stdout=subprocess.PIPE, check=True)
    return np.frombuffer(output.stdout, dtype=np.uint16).reshape(n * (n - 1) // 2, 8)


def square(triangle, n):
    prefix = np.zeros((n, n), dtype=triangle.dtype)
    off = 0
    for i in range(1, n):
        prefix[i, :i] = triangle[off : off + i]
        off += i
    return prefix + prefix.T


def select(prefix, endpoint):
    """Greedily retain a subset meeting every pair condition."""
    conflict = prefix > endpoint
    order = np.argsort(conflict.sum(axis=1), kind="stable")
    blocked = np.zeros(len(prefix), dtype=bool)
    pick = []
    for j in order:
        if not blocked[j]:
            pick.append(int(j))
            blocked |= conflict[j]
    return pick


def unit_tail_plan(triangle, n, k, interval):
    """Use h=1 at every endpoint, including the first complete block."""
    latest = int(triangle.max())
    prefix = square(triangle, n) if latest > interval else None
    return [[e, n if e >= latest else len(select(prefix, e))] for e in range(interval, k + 1, interval)]


def summary(bounds, n, k, interval):
    # Each set is chosen at a single checkpoint. The comparison proof
    # across different checkpoints does not need a common set of features.
    if interval not in INTERVALS or k % interval:
        raise ValueError("expected whole blocks at a supported interval")
    if bounds.shape != (n * (n - 1) // 2, 8):
        raise ValueError("bad pair-count table")
    # A single feature needs no pair test at its checkpoint.
    best = {e: (interval, interval, 1) for e in range(2 * interval, k + 1, interval)}
    for col, h in reversed(list(enumerate(TAILS))):
        if h > interval:
            continue
        max_e = int(bounds[:, col].max())
        prefix = None
        for e, (score, _, _) in best.items():
            if n * h <= score:
                continue
            if max_e <= e:
                size = n
            else:
                if prefix is None:
                    prefix = square(bounds[:, col], n)
                size = len(select(prefix, e))
            best[e] = max(best[e], (size * h, h, size))
    first = int(bounds[:, 4 + INTERVALS.index(interval)].max())
    first = ((first + interval - 1) // interval) * interval
    count = max(0, k - first + interval) // interval
    selected = sum(size for _, _, size in best.values())
    demand = sum(score for score, _, _ in best.values())
    unit_plan = unit_tail_plan(bounds[:, 7], n, k, interval)
    return dict(
        interval=interval,
        n=n,
        k=k,
        reference=n * (k - 1),
        first_metric_endpoint=first if count else None,
        metric_length=count * n * interval,
        state_updates=demand,
        selected_checkpoints=selected,
        clipped_deduction_cap=demand - selected,
        weight_only_state_floor=max(selected, sum(size for _, size in unit_plan)),
        unit_tail_plan=unit_plan,
        tail_plan=[[e, h, size] for e, (_, h, size) in best.items()],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("runs/pair_counts"))
    args = parser.parse_args()
    with args.weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    for name, w in projections(args.weights):
        bounds = first_prefixes(w, args.binary)
        for b in INTERVALS:
            print(json.dumps(dict(projection=name, weights_sha256=digest, **summary(bounds, *w.shape, b))), flush=True)


if __name__ == "__main__":
    main()
