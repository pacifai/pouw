import shutil
import subprocess
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import torch
from prefix_bounds import INTERVALS, TAILS, first_prefixes, magnitudes, select, shifts, square, summary


@pytest.fixture(scope="module")
def counter(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("the optional prefix checker requires a C++17 compiler")
    program = tmp_path_factory.mktemp("pair-checker") / "counter"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-pthread",
            str(Path(__file__).with_name("pair_counts.cpp")),
            "-o",
            str(program),
        ],
        check=True,
    )
    return program


def _reference(w):
    """Use ordinary floating comparisons, exact for these dyadic powers of two."""
    n, k = w.shape
    mag = w.double().abs().numpy()
    values = mag * (2.0 ** shifts(magnitudes(w)))[:, None]
    out = []
    for i in range(n):
        for j in range(i):
            a, b = values[i], values[j]
            good = np.minimum((a >= 2 * b).cumsum(), (b >= 2 * a).cumsum())
            unequal = (mag[i] != mag[j]).cumsum()

            def first(counts, threshold):
                return next((e for e in range(16, k + 1, 16) if counts[e - 1] >= threshold), k + 16)

            out.append(
                [first(good, 2 * h) for h in TAILS] + [first(unequal, 3 * b) for b in INTERVALS] + [first(good, 2)]
            )
    return np.asarray(out)


def _fixture(n, k):
    rng = torch.Generator().manual_seed(k)
    vals = torch.randint(1, 256, (n, k), generator=rng).double() / 256
    vals *= torch.tensor([(-1) ** i * 2.0 ** -(i % 8) for i in range(n)])[:, None]
    vals[1] = -vals[0]
    vals[2, ::2], vals[2, 1::2] = 1, 0.5
    vals[3, ::2], vals[3, 1::2] = 0.5, 1
    vals[4, :] = 2.0**-33
    return vals.bfloat16()


@pytest.mark.parametrize("k", [16, 64, 224, 1024])
def test_exact_crossings(counter, k):
    w = _fixture(19, k)
    before = w.clone()
    actual = first_prefixes(w, counter)
    np.testing.assert_array_equal(actual, _reference(w))
    assert torch.equal(w, before)
    assert (actual[0] == k + 16).all()


def test_each_selected_weight_pair(counter):
    w = _fixture(23, 1024)
    n, k = w.shape
    counts = first_prefixes(w, counter)
    expected = _reference(w)
    for b in INTERVALS:
        r = summary(counts, n, k, b)
        # The duplicate row and its negation preclude a common metric endpoint.
        assert r["metric_length"] == 0
        total = 0
        assert [e for e, _, _ in r["tail_plan"]] == list(range(2 * b, k + 1, b))
        for e, h, size in r["tail_plan"]:
            assert h <= b
            pairs = square(expected[:, TAILS.index(h)], n)
            subset = select(pairs, e)
            assert len(subset) == size
            assert all(pairs[i, j] <= e for i, j in combinations(subset, 2))
            total += len(subset) * h
        assert r["state_updates"] == total
        selected = sum(size for _, _, size in r["tail_plan"])
        assert r["selected_checkpoints"] == selected
        assert r["clipped_deduction_cap"] == total - selected
        pairs = square(expected[:, 7], n)
        assert [e for e, _ in r["unit_tail_plan"]] == list(range(b, k + 1, b))
        for e, size in r["unit_tail_plan"]:
            subset = select(pairs, e)
            assert len(subset) == size and all(pairs[i, j] <= e for i, j in combinations(subset, 2))
        assert r["weight_only_state_floor"] == max(selected, sum(size for _, size in r["unit_tail_plan"]))
    r = summary(first_prefixes(w[2:4], counter), 2, k, 64)
    assert r["first_metric_endpoint"] == 192
    assert r["metric_length"] == 2 * (k - 192 + 64)
    assert r["weight_only_state_floor"] == 2 * (k // 64)


def test_unit_tail_charges_once_even_when_many_features_coincide(counter):
    w = torch.ones((7, 64), dtype=torch.bfloat16)
    counts = first_prefixes(w, counter)
    for b in INTERVALS:
        r = summary(counts, *w.shape, b)
        assert r["weight_only_state_floor"] == 64 // b
        assert r["clipped_deduction_cap"] == (64 // b - 1) * (b - 1)


def test_prefix_domain():
    w = _fixture(5, 64)
    for bad in (0, 2.0**-34, 1.25, float("nan"), float("inf")):
        v = w.clone()
        v[0, 1] = bad
        with pytest.raises(ValueError):
            magnitudes(v)
    for other in (w[:1], w[:, :63], w.float(), w[1]):
        with pytest.raises(ValueError):
            magnitudes(other)


def test_two_feature_probe_gaps():
    main = F(251, 128)
    error = 4 * (F(9, 4) * main + F(129, 64) * 9 / 2**14 + F(1, 1024)) / (2**20 - 4)
    assert error < F(17, 10**6)
    assert min(1 - main / 2, F(1, 128)) * F(3, 8) - F(129, 64) * 18 / 2**14 > 2 * error
    assert F(5, 8) / 2**14 > 2 * error
    assert 72 * (503**2 - 255**2) * 19**2 == 4886080128 > 2**32
    for p in range(128, 256):
        c = F(p, 128)
        if c >= F(3, 2):
            c /= 2
        q = -(-20 // c)
        assert F(3, 4) <= c < F(3, 2)
        assert 9 * q <= 255 and F(5, 4) <= c * q / 16 < F(43, 32)


def test_two_checkpoint_probe_gaps():
    main = F(251, 128)
    fine = F(62, 2**15)
    old = 2 * (F(3, 2) * (main + fine) + 1) / (2**20 - 2)
    assert old < F(8, 10**6)
    assert min(F(3, 4) / 128 - 3 * fine, F(3, 4) / 2**15) > 2 * old
    contamination = F(3, 2**13)
    assert F(3, 2) * (main + fine) * 2**33 / 2**46 < contamination
    new = contamination + 3 * (F(3, 2) * main + contamination + F(1, 2**71)) / (2**20 - 3)
    assert new < F(4, 10000) and F(3, 4) / 128 > 2 * new
    assert 26 * 23 * 248 * 248 * 124 == 4560644608 > 2**32
