"""Lower bounds for binary merges from exact BF16 unit-probe pair labels."""

import argparse
import hashlib
import json
from fractions import Fraction
from math import ceil
from pathlib import Path

import numpy as np
from study import projections
from weight_profiles import PERIODS, _ordered_rows


def _ratio_table():
    # Normalize each ratio to [1,2), then reduce its numerator and denominator.
    m = np.arange(128, 256, dtype=np.uint32)
    a, b = m[:, None], m[None, :]
    adjust = (a < b).astype(np.uint32)
    p = a << adjust
    d = np.gcd(p, b)
    return ((p // d) << 8) | (b // d), adjust


_FRACTION, _ADJUST = _ratio_table()


def labels(x, y, rule):
    """Positive label for a pair of normal BF16 words, zero for any missing term."""
    x, y = np.asarray(x, dtype=np.uint32), np.asarray(y, dtype=np.uint32)
    a, b = x & 0x7FFF, y & 0x7FFF
    if rule == "magnitude":
        key = (a << 15) | b
    elif rule == "ratio":
        pos = a & 127, b & 127
        exponent = 254 + (a >> 7) - (b >> 7) - _ADJUST[pos]
        key = (((x ^ y) >> 15) << 26) | (exponent << 17) | _FRACTION[pos]
    else:
        raise ValueError("unsupported label rule")
    return np.where((a != 0) & (b != 0), key, 0)


def _conflicts(keys, earlier, levels):
    """Return a bit mask of disallowed levels per feature for this coordinate."""
    n = keys.shape[1]
    # Each row is one pair of input coordinates. Sort across features only.
    packed = (keys.astype(np.uint64) << 32) | np.arange(n, dtype=np.uint64)
    packed.sort(axis=1)
    sorted_keys = (packed >> 32).astype(np.uint32)
    equal = (sorted_keys[:, 1:] == sorted_keys[:, :-1]) & (sorted_keys[:, 1:] != 0)
    blocked = np.zeros(n, dtype=np.uint32)
    if not equal.any():
        return blocked
    runs = np.zeros_like(keys, dtype=bool)
    runs[:, :-1] |= equal
    runs[:, 1:] |= equal
    left, rank = np.nonzero(runs)
    ids = (packed[left, rank] & 0xFFFFFFFF).astype(np.intp)
    sig = keys[left, ids]
    start = (left[1:] != left[:-1]) | (sig[1:] != sig[:-1])
    sizes = np.diff(np.r_[0, np.flatnonzero(start) + 1, len(left)])
    # A class of size c forbids the pair at thresholds 1 through c - 1.
    masks = (1 << np.minimum(sizes - 1, levels)) - 1
    np.bitwise_or.at(blocked, ids, earlier[left, ids] & np.repeat(masks.astype(np.uint32), sizes))
    return blocked


def independent_counts(words, rule, levels):
    """Columns are features. Each bit represents one separate independent set."""
    length, n = words.shape
    selected = np.zeros((length, n), dtype=np.uint32)
    counts = np.zeros((levels, n), dtype=np.int32)
    mask = np.uint32((1 << levels) - 1)
    bit = (np.uint32(1) << np.arange(levels, dtype=np.uint32))[:, None]
    for i in range(length):
        allowed = np.where((words[i] & 0x7FFF) != 0, mask, np.uint32(0))
        if i:
            keys = labels(words[:i], words[i], rule)
            allowed &= ~_conflicts(keys, selected[:i], levels)
        selected[i] = allowed
        counts += (allowed & bit) != 0
    # A set feasible at a smaller threshold remains feasible at every larger one.
    return np.maximum.accumulate(counts, axis=0)


def block_bound(words, rule, levels):
    n = words.shape[1]
    counts = independent_counts(words, rule, levels)
    demands = np.maximum(counts - 1, 0).sum(axis=1).tolist()
    support = np.count_nonzero(words & 0x7FFF, axis=0)
    full = int(np.maximum(support - 1, 0).sum())
    value = Fraction(full, n)
    for t, demand in enumerate(demands, 1):
        following = t + 1 if t < levels else n
        value += demand * (Fraction(1, t) - Fraction(1, following))
    return ceil(value), demands, full


def ordered_bound(words, rule):
    """Count labels on neighboring nonzero raw positions in an ordered reduction."""
    count = 0
    for start in range(0, len(words) - 1, 64):
        stop = min(start + 64, len(words) - 1)
        keys = labels(words[start:stop], words[start + 1 : stop + 1], rule)
        keys.sort(axis=1)
        count += np.count_nonzero(keys[:, 0])
        count += np.count_nonzero(keys[:, 1:] != keys[:, :-1])
    return int(count)


def count_bounds(w, period=64, rule="magnitude", levels=12):
    if period not in PERIODS or rule not in ("magnitude", "ratio") or not 1 <= levels <= 32:
        raise ValueError("invalid period, rule or number of thresholds")
    # The same row sign is applied to all coordinates. Both labels are invariant.
    words = _ordered_rows(w).T.astype(np.uint32, order="C")
    k, n = words.shape
    levels = min(levels, n)
    required = 0
    demands = [0] * levels
    support = 0
    for first in range(0, k, period):
        # Include only the last position before the block as the older coordinate.
        block = words[max(0, first - 1) : first + period]
        lower, here, total = block_bound(block, rule, levels)
        required += lower
        demands = [a + b for a, b in zip(demands, here, strict=True)]
        support += total
    return dict(
        n=n,
        k=k,
        period=period,
        rule=rule,
        levels=levels,
        threshold_counts=demands,
        full_count=support,
        merge_lower_bound_per_row=required,
        ordered_bound_per_row=ordered_bound(words, rule),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--periods", type=int, nargs="+", choices=PERIODS, default=[16, 32, 64])
    parser.add_argument("--rules", nargs="+", choices=("ratio", "magnitude"), default=["magnitude", "ratio"])
    parser.add_argument("--levels", type=int, default=12)
    args = parser.parse_args()
    with args.weights.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    for name, w in projections(args.weights):
        for period in args.periods:
            for rule in args.rules:
                record = count_bounds(w, period, rule, args.levels)
                print(json.dumps(dict(projection=name, weights_sha256=digest, **record)), flush=True)


if __name__ == "__main__":
    main()
