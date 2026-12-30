"""The router check: honest rows pass it in 8 bits too, and a row can't be made to pass for any expert."""

import numpy as np
import pytest
import torch
from helpers import K

from pouw.setup.router import TOLERANCE, Router
from pouw.upstream import QuantizedMatrix

EXPERTS, TOP, ROWS = 32, 8, 1024


def _random_router(seed, experts=EXPERTS):
    return np.random.default_rng(seed).standard_normal((experts, K), dtype=np.float32) * K**-0.5


def _with_outliers(rows):
    """Four columns with very large values, as language models have."""
    rows = rows.copy()
    rows[:, [3, 200, 201, 900]] *= 60
    return rows


ACTIVATIONS = np.random.default_rng(1).standard_normal((ROWS, K), dtype=np.float32)
# Experts whose weights are alike, so that their products are close to each other.
ALIKE = _random_router(2, 1) + 0.3 * _random_router(3)


@pytest.mark.parametrize(
    "rows, weights",
    [(ACTIVATIONS, _random_router(2)), (_with_outliers(ACTIVATIONS), _random_router(2)), (ACTIVATIONS, ALIKE)],
    ids=["random", "outliers", "alike"],
)
def test_no_row_that_the_server_routed_is_refused(rows, weights):
    router = Router.declare(weights, TOP)
    # The server routes the bf16 row, before it is quantized.
    half = torch.from_numpy(rows).to(torch.bfloat16)
    products = half.double().numpy() @ router.weights.T
    chosen = np.zeros_like(products, dtype=bool)
    np.put_along_axis(chosen, np.argsort(-products, axis=1)[:, :TOP], True, axis=1)
    quantized = QuantizedMatrix.quantize(half)
    behind = np.stack([router.behind(quantized, expert) for expert in range(EXPERTS)], axis=1)
    # Without a tolerance, a few honest rows would be refused. They need far less than there is.
    assert 0 < (behind[chosen] > 0).sum() < 0.01 * chosen.sum()
    assert behind[chosen].max() < TOLERANCE / 2
    # The tolerance lets each row pass for less than one expert more, of the 24 that it didn't go to.
    assert (behind[~chosen] <= TOLERANCE).sum() < ROWS


def test_all_of_the_rows_have_to_go_to_the_expert():
    router = Router.declare(_random_router(2), TOP)
    rows = QuantizedMatrix.quantize(ACTIVATIONS)
    behind = router.behind(rows, 0)
    near, far = np.flatnonzero(behind <= 0)[:3], np.flatnonzero(behind > TOLERANCE)[:1]

    def some(indices):
        return QuantizedMatrix(rows.codes[indices], rows.scales[indices])

    assert router.chooses(some(near), 0) and not router.chooses(some([*near, *far]), 0)


def test_small_codes_with_a_large_scale_do_not_widen_the_tolerance():
    router = Router.declare(_random_router(2), TOP)
    # Codes of 1 at most, whose scales claim that every value was rounded by up to half of it.
    codes = np.random.default_rng(4).integers(-1, 2, (64, K)).astype(np.int8)
    scales = torch.full((64, K // 8), 1.0, dtype=torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    coarse = QuantizedMatrix(codes, scales)
    passing = sum((router.behind(coarse, expert) <= TOLERANCE).sum() for expert in range(EXPERTS))
    assert passing < 64 * (TOP + 2)


def test_a_row_that_is_not_finite_goes_to_no_expert():
    router = Router.declare(_random_router(2), TOP)
    rows = QuantizedMatrix.quantize(ACTIVATIONS[:4])
    for bits in (0x7F80, 0x7FC0):  # Infinity, and not a number.
        scales = rows.scales.copy()
        scales[1, 5] = bits
        assert not any(router.chooses(QuantizedMatrix(rows.codes, scales), expert) for expert in range(EXPERTS))


def test_a_row_of_zeros_can_go_to_any_expert():
    router = Router.declare(_random_router(2), TOP)
    zeros = QuantizedMatrix.quantize(np.zeros((4, K), dtype=np.float32))
    assert all(router.chooses(zeros, expert) for expert in range(EXPERTS))
