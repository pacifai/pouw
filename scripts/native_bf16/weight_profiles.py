"""Check BF16 prefix and input-dependence bounds for fixed-weight circuits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from study import projections

PERIODS = (16, 32, 64, 128, 256, 512)


def _ordered_rows(w: torch.Tensor) -> np.ndarray:
    if w.device.type != "cpu" or w.dtype != torch.bfloat16 or w.ndim != 2 or w.numel() == 0:
        raise ValueError("expected a nonempty BF16 weight matrix on CPU")
    words = w.detach().contiguous().view(torch.int16).numpy().view(np.uint16).copy()
    magnitude = words & 0x7FFF
    if magnitude.max() >= 0x7F80 or np.any((magnitude != 0) & (magnitude < 0x80)):
        raise ValueError("unit probes require finite normal BF16 weights or zeros")

    # The first nonzero fixes the same sign for every nonzero prefix of a row.
    first = np.argmax(magnitude != 0, axis=1)
    words ^= (words[np.arange(len(words)), first] & 0x8000)[:, None]
    words[magnitude == 0] = 0
    # Lexicographic order on raw bytes makes every equal-prefix class contiguous.
    keys = words.view(f"V{words.strides[0]}").ravel()
    return words[np.argsort(keys)]


def _count(rows: np.ndarray, period: int) -> int:
    if period <= 0:
        raise ValueError("period must be positive")
    nonzeros = np.zeros(len(rows), dtype=np.int64)
    distinct = np.zeros(len(rows), dtype=bool)
    distinct[0] = True
    count = 0
    for start in range(0, rows.shape[1], period):
        block = rows[:, start : start + period]
        added = np.count_nonzero(block, axis=1)
        nonzeros += added
        distinct[1:] |= np.any(block[1:] != block[:-1], axis=1)
        # An all-zero extension gives exactly the previous padded prefix.
        count += np.count_nonzero(distinct & (nonzeros >= 2) & (added > 0))
    return int(count)


def count_profiles(w: torch.Tensor, periods=PERIODS) -> dict[int, int]:
    """Count distinct zero-padded prefixes with at least two nonzeros, identifying p and -p."""
    rows = _ordered_rows(w)
    return {period: _count(rows, period) for period in periods}


def path_profiles(w: torch.Tensor, marked: torch.Tensor, periods=PERIODS) -> dict[int, int]:
    """Count distinguishable checkpoint scalars for one row after control marking."""
    if w.ndim != 2 or marked.device.type != "cpu" or marked.dtype != torch.bool or marked.shape != (w.shape[1],):
        raise ValueError("expected a CPU Boolean control mask for the reduction coordinates")
    if w.device.type != "cpu" or w.dtype != torch.bfloat16 or not w.numel():
        raise ValueError("expected a nonempty BF16 weight matrix on CPU")
    mag = w.abs()
    if not bool(((mag == 0) | ((mag >= 2**-33) & (mag <= 1))).all()):
        raise ValueError("path probes require nonzero magnitudes in [2^-33, 1]")
    # Keep checkpoint boundaries fixed when projecting onto unmarked inputs.
    return count_profiles(w.masked_fill(marked, 0), periods)


def summarize(name: str, w: torch.Tensor) -> dict:
    counts = count_profiles(w)
    n, k = w.shape
    degree = torch.count_nonzero(w, dim=1)
    magnitude = w.abs()
    largest = magnitude.max().item()
    smallest = magnitude.masked_fill(magnitude == 0, torch.inf).min().item() if largest else None
    return dict(
        projection=name,
        n=n,
        k=k,
        nonzero_weights=int(degree.sum()),
        min_nonzero_magnitude=smallest,
        max_magnitude=largest,
        adaptive_weight_range=largest <= 1 and (smallest is None or smallest >= 2**-33),
        minimum_degree=int(degree.min()),
        sum_excess_degree_per_row=int((degree - 1).clamp_min(0).sum()),
        checkpoints=[
            dict(period=b, required_per_row=n * ((k + b - 1) // b), distinct_profiles_per_row=d)
            for b, d in counts.items()
        ],
    )


def run(path: Path) -> dict:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return dict(weights_sha256=digest, results=[summarize(name, w) for name, w in projections(path)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    print(json.dumps(run(parser.parse_args().weights), indent=2))
