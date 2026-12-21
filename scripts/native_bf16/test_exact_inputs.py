"""Reference arithmetic for the sparse observations in ExactInputs.lean."""

from itertools import permutations, product

import torch


def test_sparse_grid_observations():
    # Enumerate BF16 magnitudes by representation, including both range endpoints.
    words = torch.arange((127 - 33) << 7, (127 << 7) + 1, dtype=torch.int16)
    pos = words.view(torch.bfloat16)
    d = torch.cat([-pos, torch.zeros(1, dtype=torch.bfloat16), pos])
    assert len(d) == 8451
    assert pos[0].item() == 2.0**-33 and pos[-1].item() == 1
    scaled = d.double() * 2**40
    assert torch.equal(scaled, scaled.round())
    for s in (-1, 1):
        assert torch.equal((d.float() * s).bfloat16().double(), d.double() * s)
    small = (d.float() * 2.0**-33).bfloat16().double()
    assert torch.equal(small, d.double() * 2.0**-33)
    inside = (small == 0) | (small.abs() >= 2.0**-33)
    assert torch.equal(inside, (d == 0) | (d.abs() == 1))


def test_three_separate_groups_reference_fp32():
    # One nonzero product per group. This is IEEE nearest rounding on CPU.
    eps = 2.0**-30
    for values in permutations((1.0, -1.0, eps)):
        for signs in product((-1, 1), repeat=3):
            lhs = torch.tensor(signs, dtype=torch.bfloat16)
            rhs = (torch.tensor(values) * lhs.float()).bfloat16()
            state = torch.zeros((), dtype=torch.float32)
            for x, w in zip(lhs, rhs, strict=True):
                state = state + x.float() * w.float()
            expected = eps if values[-1] == eps else 0.0
            assert state.item() == expected
            assert state.bfloat16().item() == expected


def test_last_group_order_on_small_perfect_matchings():
    # Without the optional three-product premise the last-member condition is absent.
    for count in range(3, 8):
        for perm in permutations(range(count)):
            last = all(max(perm[:j]) < perm[j] for j in range(2, count))
            assert last == (perm[2:] == tuple(range(2, count)))
