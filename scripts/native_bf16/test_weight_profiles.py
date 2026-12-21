import pytest
import torch
from weight_profiles import count_profiles, path_profiles, summarize


def _brute(w, period):
    profiles = set()
    for row in w.tolist():
        for start in range(0, len(row), period):
            end = min(start + period, len(row))
            p = tuple(row[:end]) + (0,) * (len(row) - end)
            if sum(x != 0 for x in p) >= 2:
                profiles.add(min(p, tuple(-x for x in p)))
    return len(profiles)


def test_padded_prefixes_and_signs():
    w = torch.tensor(
        [
            [0, 0, 0, 0, 0],
            [0, 0, -0.0, 0, 1],
            [0, 0, 1, -2, 0],
            [-0.0, 0, -1, 2, -0.0],
            [1, -2, 0, 0, 0],
            [1, -2, 0, 0, 0],
            [-1, 2, 0, 0, 3],
            [1, -2, 0, 1, 0],
        ],
        dtype=torch.bfloat16,
    )
    before = w.view(torch.int16).clone()
    periods = (1, 2, 3, 4, 5, 8)
    counts = count_profiles(w, periods)
    assert counts[2] == 4
    assert counts == {p: _brute(w, p) for p in periods}
    assert torch.equal(w.view(torch.int16), before)


@pytest.mark.parametrize("n,k", [(1, 1), (1, 13), (40, 1), (200, 9), (33, 67)])
def test_exact_byte_order_matches_explicit_profiles(n, k):
    rng = torch.Generator().manual_seed(123)
    w = torch.randint(-1, 2, (k, n), generator=rng).bfloat16().T
    periods = (1, 2, 3, 8, 16, 32, 64, 128)
    assert count_profiles(w, periods) == {p: _brute(w, p) for p in periods}


def test_numeric_boundary_words_and_nearly_equal_prefixes():
    bits = torch.tensor(
        [
            [0, 0x80, 0x7F7F, 0x4081, 0],
            [0, 0x80, 0x7F7E, 0x4081, 0],
            [0, 0x80, 0x7F7F, 0x4080, 0],
            [0, 0x80, 0x7F7F, 0x4081, 0],
        ],
        dtype=torch.int16,
    )
    w = bits.view(torch.bfloat16)
    w[-1].neg_()
    assert count_profiles(w, (3, 4)) == {3: 5, 4: 3}


def test_profile_preconditions():
    valid = torch.ones(2, 3, dtype=torch.bfloat16)
    for invalid in (valid.float(), valid[0], valid[:0], valid[:, :0]):
        with pytest.raises(ValueError):
            count_profiles(invalid)
    for code in (1, -32767, 127, 0x7F80, -128, 0x7FC0):
        w = valid.clone()
        w.view(torch.int16)[1, 1] = code
        with pytest.raises(ValueError, match="finite normal"):
            count_profiles(w)
    with pytest.raises(ValueError, match="period"):
        count_profiles(valid, [0])


def test_support_degree_and_duplicate_outputs_are_separate_counts():
    w = torch.tensor([[1, 2, 3, 4], [-1, -2, -3, -4], [0, 2, 0, 0], [0, -0.0, 0, 0]], dtype=torch.bfloat16)
    result = summarize("fixture", w)
    assert result["nonzero_weights"] == 9
    assert result["minimum_degree"] == 0
    assert result["sum_excess_degree_per_row"] == 6
    assert result["checkpoints"][0] == dict(period=16, required_per_row=4, distinct_profiles_per_row=1)


def test_dense_shape_counts():
    w = torch.arange(1, 193).reshape(3, 64).bfloat16()
    result = summarize("dense", w)
    assert result["sum_excess_degree_per_row"] == 189
    assert [r["distinct_profiles_per_row"] for r in result["checkpoints"]] == [12, 6, 3, 3, 3, 3]


def test_adaptive_weight_range():
    w = torch.tensor([[0, -0.0, -(2**-33), 1]], dtype=torch.bfloat16)
    result = summarize("ends", w)
    assert result["adaptive_weight_range"]
    assert result["min_nonzero_magnitude"] == 2**-33
    assert result["max_magnitude"] == 1.0
    assert not summarize("small", w / 2)["adaptive_weight_range"]
    assert not summarize("large", 2 * w)["adaptive_weight_range"]
    assert summarize("zero", w.zero_())["min_nonzero_magnitude"] is None


def test_path_profiles_keep_raw_boundaries_and_project_before_normalizing():
    w = torch.tensor([[1, 1, -1, 1, 0], [1, -1, 1, -1, 0], [-1, 1, -1, 1, 1]], dtype=torch.bfloat16)
    before = w.clone()
    for bits in range(1 << w.shape[1]):
        marked = torch.tensor([bool(bits & (1 << r)) for r in range(w.shape[1])])
        reduced = w.clone()
        reduced[:, marked] = 0
        periods = (1, 2, 3, 4, 8)
        assert path_profiles(w, marked, periods) == {p: _brute(reduced, p) for p in periods}
    assert torch.equal(before, w)


def test_path_profiles_reject_out_of_range_weights_even_if_marked():
    w = torch.tensor([[1, 0, 1]], dtype=torch.bfloat16)
    mask = torch.tensor([True, False, False])
    for bad in (mask.int(), mask.expand(2, 3), mask[:2]):
        with pytest.raises(ValueError, match="mask"):
            path_profiles(w, bad)
    for x in (float("nan"), float("inf"), 2**-34, 2.0):
        w[0, 0] = x
        with pytest.raises(ValueError, match="path probes"):
            path_profiles(w, mask)
