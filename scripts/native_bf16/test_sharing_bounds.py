from collections import Counter
from fractions import Fraction
from functools import cache
from math import ceil

import numpy as np
import pytest
import torch
from sharing_bounds import count_bounds, labels


def _key(x, y, mode):
    if not x or not y:
        return None
    if mode == "order":
        # The small reference fixtures use ratios between 1/8 and 8.
        return (1 if x * y > 0 else -1) * _test_ranks()[abs(Fraction(x) / Fraction(y))]
    return (abs(x), abs(y)) if mode == "magnitude" else Fraction(x) / Fraction(y)


@cache
def _test_ranks():
    """All rational thresholds in the range of the reference matrices."""
    probes = {Fraction(p, q) * Fraction(2) ** h for p in range(128, 256) for q in range(128, 256) for h in range(-3, 4)}
    return {key: i for i, key in enumerate(sorted(probes), 2)}


def _limit(freq, key, mode):
    if mode == "order":
        return freq[key] + max(freq[key - 1], freq[key + 1])
    return freq[key]


def _cover(keys, mode):
    if mode != "order":
        return len(keys)
    last = None
    result = 0
    for key in sorted(keys):
        if last is None or key > last + 1:
            last = key
            result += 1
    return result


def _reference(w, b, mode, levels):
    """Direct feature scans with exact rational numbers and no packed keys."""
    rows = w.tolist()
    n, k = w.shape
    levels = min(n, levels)
    ordered = sum(_cover({_key(row[r - 1], row[r], mode) for row in rows} - {None}, mode) for r in range(1, k))
    bound, full = 0, 0
    demands = [0] * levels
    for start in range(0, k, b):
        coords = range(max(0, start - 1), min(start + b, k))
        freq = {(r, s): Counter(_key(row[r], row[s], mode) for row in rows) for r in coords for s in coords if r < s}
        here = [0] * levels
        all_edges = 0
        for row in rows:
            available = [s for s in coords if row[s]]
            all_edges += max(0, len(available) - 1)
            best = 0
            for t in range(1, levels + 1):
                subset = []
                for s in available:
                    if all(_limit(freq[r, s], _key(row[r], row[s], mode), mode) <= t for r in subset):
                        subset.append(s)
                best = max(best, len(subset) - 1)
                here[t - 1] += best
        full += all_edges
        demands = [a + h for a, h in zip(demands, here, strict=True)]
        # Charge the increments at their respective thresholds.
        charge = Fraction(all_edges - here[-1], n)
        for idx, c in enumerate(here):
            charge += Fraction(c - (here[idx - 1] if idx else 0), idx + 1)
        bound += ceil(charge)
    return (bound, ordered, demands, full)


@pytest.mark.parametrize("mode", ["ratio", "magnitude", "order"])
@pytest.mark.parametrize(
    "n,k,b,levels", [(1, 1, 16, 1), (9, 35, 16, 2), (8, 32, 32, 7), (37, 17, 16, 32), (6, 33, 16, 12)]
)
def test_direct_counts(mode, n, k, b, levels):
    generator = torch.Generator().manual_seed(n * 19 + k)
    w = torch.randint(-3, 4, (n, k), generator=generator).bfloat16()
    if n > 1:
        w[1] = -w[0]
    if n > 2:
        w[2] = 2 * w[0]
    if n > 3:
        w[3] = 0
    if mode == "order":
        w = w / 8
    before = w.view(torch.int16).clone()
    result = count_bounds(w, b, mode, levels)
    assert _reference(w, b, mode, levels) == (
        result["merge_lower_bound_per_row"],
        result["ordered_bound_per_row"],
        result["threshold_counts"],
        result["full_count"],
    )
    assert torch.equal(before, w.view(torch.int16))


@pytest.mark.parametrize("mode", ["ratio", "magnitude"])
def test_all_equal_rows_and_unique_rows(mode):
    w = torch.ones((37, 80), dtype=torch.bfloat16)
    for levels in (1, 12, 32):
        out = count_bounds(w, 32, mode, levels)
        assert out["merge_lower_bound_per_row"] == out["ordered_bound_per_row"] == 79
        assert out["full_count"] == 37 * 79
    w = torch.tensor([[1, 1, 1], [1, 2, 4], [1, 3, 9]], dtype=torch.bfloat16)
    out = count_bounds(w, 16, mode)
    assert out["merge_lower_bound_per_row"] == out["ordered_bound_per_row"] == 6


def test_pair_ratio_encoding_matches_rational_equality():
    # All significand pairs at two adjacent exponents exercise normalization across powers of two.
    lhs = np.arange(0x3F80, 0x4000, dtype=np.uint16)
    rhs = np.arange(0x3F80, 0x4080, dtype=np.uint16)
    x, y = np.meshgrid(lhs, rhs)
    raw_samples = np.array(
        [
            [0x80, 0xFF7F],
            [0x7F7F, 0x80],
            [0x0080, 0x7F7F],
            [0x7F7F, 0x8080],
            [0x0080, 0x0080],
            [0xFF7F, 0xFF7F],
            [0, 0x80],
            [0x8000, 0x0080],
        ],
        dtype=np.uint16,
    )
    a = np.concatenate([x.ravel(), x.ravel() | 0x8000, raw_samples[:, 0]])
    b = np.concatenate([y.ravel(), y.ravel(), raw_samples[:, 1]])
    fa, fb = [torch.from_numpy(z.view(np.int16)).view(torch.bfloat16).tolist() for z in [a, b]]
    for mode in ["ratio", "magnitude"]:
        codes = labels(a, b, mode)
        lookup = {None: 0}
        for key, p, q in zip(codes, fa, fb, strict=True):
            assert lookup.setdefault(_key(p, q, mode), int(key)) == key
        assert len(lookup) == len(set(lookup.values()))


def test_bad_arguments():
    w = torch.ones((2, 16), dtype=torch.bfloat16)
    for kwargs in ({"levels": 0}, {"levels": 33}, {"period": 8}, {"rule": "invalid"}):
        with pytest.raises(ValueError):
            count_bounds(w, **kwargs)
    for val in (torch.nan, torch.inf, 2.0**-132):
        w[0, 0] = val
        with pytest.raises(ValueError):
            count_bounds(w)


def test_order_exponent_bins_and_multiplicities():
    # Consecutive ratios centered at 1, with differently populated adjacent buckets.
    ranks = _test_ranks()
    run = sorted(v for v, i in ranks.items() if abs(i - ranks[1]) <= 3)
    values = []
    for a in run:
        scale = 2 ** (max(a.numerator, a.denominator).bit_length())
        values.append((a.numerator / scale, a.denominator / scale))
    rows = [pair for i, pair in enumerate(values) for _ in range(i + 1)]
    rows += [(a, -b) for a, b in values] + [(0, 1), (1, 0)]
    w = torch.tensor(rows, dtype=torch.bfloat16)
    assert [Fraction(a) / Fraction(b) for a, b in torch.tensor(values, dtype=torch.bfloat16).tolist()] == run
    for level in (1, 4, 9, 12, 32):
        result = count_bounds(w, 16, "order", level)
        assert result["ordered_bound_per_row"] == 8
        assert _reference(w, 16, "order", level) == (
            result["merge_lower_bound_per_row"],
            result["ordered_bound_per_row"],
            result["threshold_counts"],
            result["full_count"],
        )


def test_order_dense_ranks_and_signs():
    ranks = _test_ranks()
    for h in (-2, -1, 0, 1, 2):
        x, y = np.meshgrid(np.arange(128), np.arange(128))
        x, y = x.ravel(), y.ravel()
        keys = labels(((125 + h) << 7) + x, (125 << 7) + y, "order")
        expected = [ranks[Fraction(128 + int(a), 128 + int(b)) * Fraction(2) ** h] for a, b in zip(x, y, strict=True)]
        # A single common offset must work across both sides of all exponent boundaries.
        assert np.all(keys.astype(np.int64) - expected == int(labels(125 << 7, 125 << 7, "order")) - ranks[1])
    assert labels(0x3F80, 0xBF80, "order") > labels(0x3F80, 0x2F00, "order") + 1


def test_order_weight_range():
    for x in (2.0**-34, 2.0):
        w = torch.tensor([[1, x]], dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="order probes"):
            count_bounds(w, rule="order")
    assert count_bounds(torch.tensor([[0, 2.0**-33, 1]], dtype=torch.bfloat16), rule="order")["full_count"] == 1
