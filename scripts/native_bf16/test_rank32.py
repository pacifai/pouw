import pytest
import torch
from rank32 import RANK, BenchmarkKernel, correct_, perturb, prepare, row_factor


def _fixture(m=5):
    rng = torch.Generator().manual_seed(111)
    x = torch.randn(m, 128, generator=rng).bfloat16()
    w = torch.randn(64, 128, generator=rng).bfloat16()
    return rng, x, w


def _fp32(x, w):
    return x.float() @ w.float().T


def test_correction_subtracts_both_offsets_and_one_cross_term():
    rng, x, w = _fixture()
    p = prepare(w, 1.0, rng)
    u = row_factor(x, 1.0, rng)
    assert u.shape == (len(x), RANK) and p.v.shape == (len(w), RANK)
    dx = u.double() @ p.f.double().T
    dw = p.v.double() @ p.g.double().T
    exact_shifted = (x.double() + dx) @ (w.double() + dw).T
    exact_clean = x.double() @ w.double().T
    actual = correct_(exact_shifted.float(), x, u, p)
    torch.testing.assert_close(actual, exact_clean.float(), atol=5e-5, rtol=1e-5)

    # The actual measured case rounds each shifted operand before multiplication.
    raw = _fp32(perturb(x, u, p.f), p.weight)
    expected = raw.double() - (exact_shifted - exact_clean)
    torch.testing.assert_close(correct_(raw, x, u, p), expected.float(), atol=5e-5, rtol=1e-5)


def test_both_arms_share_exactly_one_main_multiplication():
    _, x, w = _fixture(1)
    seen = []

    def observed(a, b):
        seen.append((a.clone(), b.clone()))
        return _fp32(a, b)

    kernel = BenchmarkKernel(observed, "cpu")
    kernel.prepare(w, "w")
    kernel.begin(432)
    clean = kernel.linear(x, w, "w", False)
    y = kernel.linear(x, w, "w", True)
    assert len(seen) == 2
    assert torch.equal(clean, _fp32(x, w).bfloat16())
    for a, b in zip(seen[0], seen[1], strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16 and not torch.equal(a, b)
    assert not torch.equal(y, clean)
    kernel.begin(432)
    assert torch.equal(kernel.linear(x, w, "w", True), y)
    assert not torch.equal(kernel.linear(x, w, "w", True), y)
    with pytest.raises(ValueError):
        kernel.linear(x, w.clone(), "w", True)
    with pytest.raises(ValueError):
        kernel.prepare(w, "w")


def test_scale_and_zero_control():
    rng, x, w = _fixture(256)
    x[0] = 0
    u = row_factor(x, 1.0, rng)
    p = prepare(w, 1.0, rng)
    a = perturb(x, u, p.f)
    assert not a[0].count_nonzero()
    assert 0.95 < (a.float() - x.float()).norm() / x.float().norm() < 1.05
    assert 0.95 < (p.weight.float() - w.float()).norm() / w.float().norm() < 1.05
    kernel = BenchmarkKernel(_fp32, "cpu", noise_scale=0.0)
    kernel.prepare(w, "w")
    assert torch.equal(kernel.linear(x, w, "w", False), kernel.linear(x, w, "w", True))
