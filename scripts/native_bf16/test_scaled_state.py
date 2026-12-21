"""Exactness, domain guards and product counts for the single-pass reference."""

import pytest
import scaled_state as scale
import torch


def check_states(x, w, shifts):
    # Every product in the admitted range is exactly representable in FP32.
    ref = torch.zeros(x.size(0), w.size(0), dtype=torch.float32)
    for t, live in enumerate(scale._states(x, w.T.float(), shifts)):
        for j in range(t * 16, (t + 1) * 16):
            ref = ref + x[:, j : j + 1].float() * w[:, j].float()
        expected = torch.ldexp(ref, shifts[:, t : t + 1])
        assert torch.equal(live.view(torch.int32), expected.view(torch.int32))
        decoded = scale._restore(live, shifts[:, t : t + 1])
        assert torch.equal(decoded.view(torch.int32), ref.view(torch.int32))
    output = scale.scaled_matmul(x, w, shifts)
    assert torch.equal(output.view(torch.int16), ref.bfloat16().view(torch.int16))


@pytest.mark.parametrize("m", [1, 4, 16])
def test_independent_rows_and_endpoints(m):
    generator = torch.Generator().manual_seed(51)
    x = torch.randn((m, 80), generator=generator).bfloat16()
    w = torch.randn((7, 80), generator=generator).bfloat16()
    shifts = scale.schedule(m, 80, generator)
    assert int(shifts.abs().min()) >= 1 and int(shifts.abs().max()) <= 32
    shifts[0] = torch.tensor([-32, 32, -32, 0, 32])
    check_states(x, w, shifts)
    report = scale.compare(x, w, shifts)
    assert report["checkpoints"] == 5 * m * 7
    assert report["changed_live_words"] > 0
    assert report["restored_fp32_mismatches"] == report["bf16_mismatches"] == 0
    assert report["linear_bf16_mismatches"] == 0


def test_signed_zero_grid_cancellation_and_ties():
    x = torch.full((4, 48), -0.0, dtype=torch.bfloat16)
    w = torch.ones((1, 48), dtype=torch.bfloat16)
    # 129^2 - 128*130 = 1 in the smallest input grid units.
    x[0, :2] = torch.tensor([129, -128]) * 2.0**-40
    w[0, :2] = torch.tensor([129, 130]) * 2.0**-40
    x[1, 2:4] = torch.tensor([1024, -1024])
    w[0, 2:4] = 1024
    x[2, 4:8] = torch.tensor([1, 2.0**-24, 2.0**-23, 2.0**-24])
    shifts = torch.tensor([[-32, 32, -32]] * 4, dtype=torch.int32)
    check_states(x, w, shifts)
    live = next(scale._states(x, w.T.float(), shifts))
    assert live[0, 0].item() == 2.0**-112
    assert scale._restore(live, shifts[:, :1])[2, 0].item() == 1 + 2.0**-22
    assert scale.compare(x, w, shifts)["changed_live_words"] == 6


def test_widest_reduction_and_largest_magnitudes():
    x = torch.full((1, 16384), 1024, dtype=torch.bfloat16)
    shifts = torch.tensor([[-32, 32] * 512])
    y = scale.scaled_matmul(x, x, shifts)
    assert y.item() == 2.0**34


def test_fp32_zero_code_dichotomy():
    # Include the neighbors of every exponent boundary and both signs.
    powers = torch.tensor([2.0**e for e in range(-149, 128)], dtype=torch.float32)
    positives = torch.cat(
        (
            torch.nextafter(powers, torch.zeros_like(powers)),
            powers,
            torch.nextafter(powers, torch.full_like(powers, torch.inf)),
            torch.tensor([torch.finfo(torch.float32).max]),
        )
    )
    values = torch.cat((positives, -positives))
    large = values.abs() >= 2.0**-25
    assert (values[large] + 2.0**-60 == values[large]).all()
    assert ((values[~large] + 1) - 1 == 0).all()


def test_one_outer_product_per_coordinate(monkeypatch):
    calls = []
    original = torch.Tensor.addcmul_

    def count(self, a, b):
        calls.append((a.shape, b.shape))
        return original(self, a, b)

    monkeypatch.setattr(torch.Tensor, "addcmul_", count)
    x = torch.ones((3, 48), dtype=torch.bfloat16)
    shifts = torch.tensor([[-32, 32, -32], [2, 3, 4], [0, 0, 0]])
    assert (scale.scaled_matmul(x, x[:2], shifts) == 48).all()
    assert calls == [((3, 1), (2,))] * 48


def test_one_regular_linear_call(monkeypatch):
    original = torch.nn.functional.linear
    generator = torch.Generator().manual_seed(314)
    x = torch.randn((3, 64), generator=generator).bfloat16()
    w = torch.randn((18, 64), generator=generator).bfloat16()
    ref = original(x, w)
    calls = []

    def record(inputs, weight):
        assert weight is w
        assert inputs.dtype == torch.bfloat16
        calls.append(inputs)
        return original(inputs, weight)

    monkeypatch.setattr(torch.nn.functional, "linear", record)
    shifts = torch.tensor([[-32], [0], [32]])
    with pytest.raises(ValueError, match="shifts"):
        scale.scaled_linear(x, w, shifts.expand(-1, 4))
    decoded = scale.scaled_linear(x, w, shifts)
    assert len(calls) == 1
    assert torch.equal(calls[0].float(), torch.ldexp(x.float(), shifts))
    assert torch.equal(ref.view(torch.int16), decoded.view(torch.int16))


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -2048, 2**-34])
def test_reject_outside_scale_domain(invalid):
    good = torch.ones((1, 16), dtype=torch.bfloat16)
    bad = good.clone()
    bad[0, 0] = invalid
    for x, w in ((bad, good), (good, bad)):
        with pytest.raises(ValueError, match="magnitude"):
            scale.scaled_matmul(x, w, torch.tensor([[1]]))


@pytest.mark.parametrize("shifts", [[[33]], [[-33]], [[1.0]], [[2, 3]], [1]])
def test_reject_invalid_schedule(shifts):
    x = torch.ones((1, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shift"):
        scale.scaled_matmul(x, x, torch.tensor(shifts))


@pytest.mark.parametrize("k,width", [(0, 0), (15, 15), (16, 32), (16400, 16400)])
def test_reject_invalid_reduction(k, width):
    x = torch.ones((1, k), dtype=torch.bfloat16)
    w = torch.ones((1, width), dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        scale.scaled_matmul(x, w, torch.tensor([[0]]))
