from collections import Counter
from fractions import Fraction
from math import ceil

import numpy as np
import pytest
import torch
from sharing_bounds import count_bounds, labels


def _key(x, y, mode):
    if not x or not y:
        return None
    return (abs(x), abs(y)) if mode == "magnitude" else Fraction(x) / Fraction(y)


def _reference(w, b, mode, levels):
    """Direct feature scans with exact rational numbers and no packed keys."""
    rows = w.tolist()
    n, k = w.shape
    levels = min(n, levels)
    ordered = sum(len({_key(row[r - 1], row[r], mode) for row in rows} - {None}) for r in range(1, k))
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
                    if all(freq[r, s][_key(row[r], row[s], mode)] <= t for r in subset):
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


@pytest.mark.parametrize("mode", ["ratio", "magnitude"])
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
