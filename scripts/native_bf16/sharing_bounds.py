"""Lower bounds on binary combinations from BF16 probe comparisons."""

import argparse
import hashlib
import json
from fractions import Fraction
from functools import cache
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
RULES = ("magnitude", "ratio", "order")


@cache
def _rank_table():
    """Index all distinct normalized significand ratios with no gaps."""
    numbers = [int(v) for v in np.unique(_FRACTION)]
    numbers.sort(key=lambda v: Fraction(v >> 8, v & 255))
    lookup = np.zeros(1 << 17, dtype=np.uint32)
    lookup[numbers] = np.arange(len(numbers), dtype=np.uint32)
    return lookup[_FRACTION], len(numbers)


def labels(x, y, rule):
    """Positive label for a pair of normal BF16 words, zero for any missing term."""
    x, y = np.asarray(x, dtype=np.uint32), np.asarray(y, dtype=np.uint32)
    a, b = x & 0x7FFF, y & 0x7FFF
    if rule == "magnitude":
        key = (a << 15) | b
    elif rule in ("ratio", "order"):
        pos = a & 127, b & 127
        exponent = 254 + (a >> 7) - (b >> 7) - _ADJUST[pos]
        sign = (x ^ y) >> 15
        if rule == "ratio":
            key = (sign << 26) | (exponent << 17) | _FRACTION[pos]
        else:
            ranks, length = _rank_table()
            # Separate the signs and keep zero outside the rank intervals.
            key = (sign << 26) + exponent * length + ranks[pos] + 2
    else:
        raise ValueError("unsupported label rule")
    return np.where((a != 0) & (b != 0), key, 0)


def _conflicts(keys, earlier, levels, adjacent=False):
    """Return a bit mask of disallowed levels per feature for this coordinate."""
    n = keys.shape[1]
    # Each row is one pair of input coordinates. Sort across features only.
    packed = (keys.astype(np.uint64) << 32) | np.arange(n, dtype=np.uint64)
    packed.sort(axis=1)
    sorted_keys = (packed >> 32).astype(np.uint32)
    equal = (np.diff(sorted_keys, axis=1) <= int(adjacent)) & (sorted_keys[:, :-1] != 0)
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
    if adjacent:
        # A shared gate's users can occupy two adjacent buckets at most.
        # No three-bucket cluster can contribute its whole size at once.
        first = np.r_[0, np.flatnonzero(start) + 1]
        neighbors = (np.diff(sig[first]) == 1) & (np.diff(left[first]) == 0)
        extra = np.zeros_like(sizes)
        extra[1:] = neighbors * sizes[:-1]
        extra[:-1] = np.maximum(extra[:-1], neighbors * sizes[1:])
        multiplicity = sizes + extra
    else:
        multiplicity = sizes
    # A class of size c forbids the pair at thresholds 1 through c - 1.
    masks = (1 << np.minimum(multiplicity - 1, levels)) - 1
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
            allowed &= ~_conflicts(keys, selected[:i], levels, adjacent=rule == "order")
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
        if rule == "order":
            for row in keys:
                distinct = np.unique(row[row != 0])
                # A run of d consecutive ranks requires ceil(d/2) gates.
                cuts = np.flatnonzero(np.diff(distinct) != 1) + 1
                lengths = np.diff(np.r_[0, cuts, len(distinct)])
                count += ((lengths + 1) // 2).sum()
            continue
        count += np.count_nonzero(keys[:, 0])
        count += np.count_nonzero(keys[:, 1:] != keys[:, :-1])
    return int(count)


def count_bounds(w, period=64, rule="magnitude", levels=12):
    if period not in PERIODS or rule not in RULES or not 1 <= levels <= 32:
        raise ValueError("invalid period, rule or number of thresholds")
    # All three rules are invariant under applying a common sign to a row.
    words = _ordered_rows(w).T.astype(np.uint32, order="C")
    if rule == "order":
        mag = words & 0x7FFF
        if np.any((mag != 0) & (mag < ((127 - 33) << 7))) or mag.max() > (127 << 7):
            raise ValueError("order probes require nonzero magnitudes in [2^-33, 1]")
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
    parser.add_argument("--rules", nargs="+", choices=RULES, default=["magnitude", "ratio"])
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
