"""Scalar product exactness and the effect of delaying correction past rounding."""

import product_state as product
import pytest
import torch


def _words(data):
    return data.view(torch.int32)


@pytest.mark.parametrize("bit", range(7))
def test_all_mantissas_and_signs(bit):
    positive = torch.arange(128, 256, dtype=torch.float32) / 128
    factors = torch.cat((positive, -positive, torch.tensor([0.0, -0.0])))
    x = factors[:, None].expand(-1, 16).bfloat16()
    w = x.clone()
    bits = torch.full(x.shape, bit)
    coded, adj, restored = next(product._blocks(x, w, bits))
    clean = factors[:, None] * factors
    changed = _words(coded[0]) != _words(clean)
    assert torch.equal(changed, clean != 0)
    assert torch.equal(_words(restored[0]), _words(clean))
    assert torch.equal(adj[0], coded[0] - clean)


def test_all_exponents_and_extremal_values():
    vals = [m * 2.0 ** (e - 7) for e in range(-33, 10) for m in [128, 129, 254, 255]] + [1024.0]
    factors = torch.tensor(vals + [-v for v in vals], dtype=torch.bfloat16)
    x = factors[:, None].expand(-1, 16)
    w = x.clone()
    bits = (torch.arange(16) % 7).expand_as(x)
    coded, adj, restored = next(product._blocks(x, w, bits))
    clean = factors.float()[:, None] * factors.float()
    assert torch.equal(_words(restored), _words(clean).expand_as(restored))
    assert torch.equal(adj, coded - clean)
    assert (coded != clean).all()


def test_rounded_group_and_entire_correction_list_can_coincide():
    x = torch.zeros((2, 32), dtype=torch.bfloat16)
    x[:, 0] = 1
    x[:, 1] = torch.tensor([1.5, 1.75])
    x[:, 16] = -1
    w = torch.ones((1, 32), dtype=torch.bfloat16)
    w[:, 0] = w[:, 16] = 1.5
    w[:, 1] = 5 * 2.0**-27
    bits = torch.full(x.shape, 6)
    state = torch.zeros((2, 1))
    for coded, adjustment, _ in product._blocks(x, w, bits):
        product._advance(state, coded)
        assert torch.equal(_words(state[0]), _words(state[1]))
        assert torch.equal(_words(adjustment[:, 0]), _words(adjustment[:, 1]))
    assert state.flatten().tolist() == [0.0, 0.0]
    exact = product.product_matmul(x, w, bits)
    assert exact.flatten().tolist() == [0.0, 2.0**-23]
    report = product.compare(x, w, bits)
    assert report["early_bf16"] == 0
    assert report["late_bf16"] > 0


@pytest.mark.parametrize("m,n,k", [(1, 4, 16), (3, 7, 48), (16, 19, 128)])
def test_sequential_output_and_one_product_per_pair(monkeypatch, m, n, k):
    generator = torch.Generator().manual_seed(36)
    x = torch.randn((m, k), generator=generator).bfloat16()
    w = torch.randn((n, k), generator=generator).bfloat16()
    bits = torch.randint(0, 7, x.shape, generator=generator)
    reference = torch.zeros((m, n), dtype=torch.float32)
    for j in range(k):
        reference.addcmul_(x[:, j : j + 1].float(), w[:, j].float())
    counts = []
    multiply = torch.Tensor.__mul__

    def track(self, other):
        out = multiply(self, other)
        if self.dtype == torch.float32:
            counts.append(out.numel())
        return out

    monkeypatch.setattr(torch.Tensor, "__mul__", track)
    decoded = product.product_matmul(x, w, bits)
    assert counts == [16 * m * n] * (k // 16)
    assert torch.equal(reference.bfloat16().view(torch.int16), decoded.view(torch.int16))


@pytest.mark.parametrize("invalid", [-1, 7, 2.0])
def test_reject_bit(invalid):
    x = torch.ones((1, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="bit"):
        product.product_matmul(x, x, torch.full(x.shape, invalid))


def test_reject_shape_and_range():
    x = torch.ones((2, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="bit"):
        product.product_matmul(x, x, torch.zeros(16, dtype=torch.int32))
    with pytest.raises(ValueError, match="magnitude"):
        product.product_matmul(x, x * 2**-34, torch.zeros_like(x, dtype=torch.int32))


def test_uniform_block_eligibility():
    matrix = torch.ones((4, 32), dtype=torch.bfloat16)
    matrix[0, :16] = -1
    matrix[0, 0] = -1.25
    matrix[1, 0] = 2
    matrix[2, 0] = -1
    matrix[3, :16] = 0
    assert product._uniform_counts(matrix).tolist() == [1, 4]
    report = product.compare(matrix, matrix, torch.zeros_like(matrix, dtype=torch.int32))
    assert report["uniform_pairs"] == 17


def test_reflection_with_separate_corrections_on_the_positive_grid():
    generator = torch.Generator().manual_seed(812)
    x = torch.randint(128, 256, (7, 16), generator=generator).float()
    w = torch.randint(128, 256, (23, 16), generator=generator).float()
    mask = torch.randint(0, 2, (16,), generator=generator).bool()
    left = torch.where(mask, 383 - x, x)
    right = torch.where(mask, 383 - w, w)
    coded = left @ right.T
    adjustment = 383 * (x[:, mask].sum(1, keepdim=True) + w[:, mask].sum(1) - 383 * int(mask.sum()))
    assert not torch.equal(coded, x @ w.T)
    assert torch.equal(coded + adjustment, x @ w.T)
