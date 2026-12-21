"""Numerical and history invariants of the one-pass feedback reference."""

import math
import struct

import history_state as hist
import pytest
import torch


def _symbol(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    mag = bits & ((1 << 31) - 1)
    return (bits >> 31) + 2 * (mag - (47 << 23) + 1 if mag else 0)


def test_field_and_range():
    assert all(hist.P % candidate for candidate in range(2, math.isqrt(hist.P) + 1))
    maximum = 2 * (115 << 23) + 1
    assert maximum < hist.P
    assert (hist.P - 1) * (maximum + 1) < 2**63


def test_all_exponents_extremal_fractions_and_shifts():
    bits = torch.arange(47, 162, dtype=torch.int32)[:, None] << 23
    normal = (bits + torch.tensor([0, 1, (1 << 23) - 1], dtype=torch.int32)).view(torch.float32).flatten()
    positive = torch.cat([torch.zeros(1), normal])
    clean = torch.cat([positive, -positive])
    symbols = torch.tensor([_symbol(x) for x in clean.tolist()], dtype=torch.int32)
    assert len(torch.unique(symbols)) == len(symbols)
    shifts = torch.arange(-32, 33)[:, None]
    live = torch.ldexp(clean, shifts)
    assert torch.equal(hist._symbols(live, shifts), symbols.expand_as(live))


def test_identical_current_state_different_histories():
    x = torch.zeros((2, 48), dtype=torch.bfloat16)
    x[:, ::16] = torch.tensor([[1, 1, 1], [2, 0, 1]], dtype=torch.bfloat16)
    w = torch.ones((1, 48), dtype=torch.bfloat16)
    base = torch.full((2, 3), -32)
    r = torch.full((3,), 128)
    states = list(hist._states(x, w.T.float(), base, r))
    # Check the same row position and shape in two separate executions as well.
    for i in range(2):
        single = hist._states(x[i : i + 1], w.T.float(), base[:1], r)
        for run, batch in zip(single, states, strict=True):
            assert all(torch.equal(value, rows[i : i + 1]) for value, rows in zip(run, batch, strict=True))
    # Same coins and same native value after group two, different live states and tags.
    live, q, tags = states[1]
    assert hist.scale._restore(live, q).flatten().tolist() == [2.0, 2.0]
    assert tags.flatten().tolist() == [673, 674]
    final, q, last = states[2]
    assert q.flatten().tolist() == [2, 3]
    assert final.flatten().tolist() == [12.0, 24.0]
    assert last[1, 0] - last[0, 0] == 1
    y, h = hist.history_matmul(x, w, base, r)
    assert y.flatten().tolist() == [3.0, 3.0]
    assert torch.equal(h, last)


@pytest.mark.parametrize("m,n,k", [(1, 9, 16), (3, 5, 80), (16, 7, 128)])
def test_oracle_and_product_count(monkeypatch, m, n, k):
    gen = torch.Generator().manual_seed(143)
    x = torch.randn((m, k), generator=gen).bfloat16()
    w = torch.randn((n, k), generator=gen).bfloat16()
    base = hist.scale.schedule(m, k, gen).int()
    r = torch.randint(1, hist.P, (k // 16,), generator=gen)
    r[-1] = hist.P - 1
    # Scalar integer arithmetic independent of the implementation's vector packing.
    reference = torch.zeros(m, n)
    tags = torch.zeros((m, n), dtype=torch.int32)
    for j in range(k):
        reference = reference + x[:, j : j + 1].float() * w[:, j].float()
        if (j + 1) % 16 == 0:
            for row in range(m):
                for col in range(n):
                    value = _symbol(reference[row, col].item())
                    tags[row, col] = (tags[row, col].item() + r[j // 16].item() * value) % hist.P
    calls = []
    original = torch.Tensor.addcmul_

    def count(self, a, b):
        calls.append((a.shape, b.shape))
        return original(self, a, b)

    monkeypatch.setattr(torch.Tensor, "addcmul_", count)
    y, h = hist.history_matmul(x, w, base, r)
    assert calls == [((m, 1), (n,))] * k
    assert torch.equal(y.view(torch.int16), reference.bfloat16().view(torch.int16))
    assert torch.equal(h, tags)
    assert h.dtype == torch.int32


def test_scale_schedule_does_not_change_history_labels():
    gen = torch.Generator().manual_seed(816)
    x = torch.randn((4, 96), generator=gen).bfloat16()
    w = torch.randn((5, 96), generator=gen).bfloat16()
    r = torch.randint(1, hist.P, (6,), generator=gen)
    a = torch.full((4, 6), 32)
    b = -a
    y, h = hist.history_matmul(x, w, a, r)
    z, f = hist.history_matmul(x, w, b, r)
    assert torch.equal(y.view(torch.int16), z.view(torch.int16))
    assert torch.equal(h, f)
    report = hist.compare(x, w, a, r)
    assert report["fp32_mismatches"] == report["bf16_mismatches"] == report["tag_mismatches"] == 0
    assert report["checkpoints"] == 6 * 20


def test_endpoint_operands_and_feedback():
    x = torch.zeros((3, 48), dtype=torch.bfloat16)
    w = torch.ones((1, 48), dtype=torch.bfloat16)
    x[0, :2] = torch.tensor([129, -128]) * 2.0**-40
    w[0, :2] = torch.tensor([129, 130]) * 2.0**-40
    x[1, 2:] = 1024
    w[0, 2:] = 1024
    x[2, :] = -0.0
    base = torch.tensor([[-32, 32, -32], [32, -32, 32], [-1, 1, -1]])
    r = torch.tensor([hist.P - 1, hist.P - 2, 1])
    report = hist.compare(x, w, base, r)
    assert report["tag_mismatches"] == report["fp32_mismatches"] == report["bf16_mismatches"] == 0
    y, _ = hist.history_matmul(x, w, base, r)
    assert y.flatten().tolist() == [2**-80, 46 * 2**20, 0.0]


@pytest.mark.parametrize("r", [[0], [hist.P], [-1], [1.0], [1, 2], [[2]]])
def test_reject_invalid_coefficients(r):
    x = torch.ones((1, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="coefficient"):
        hist.history_matmul(x, x, torch.tensor([[1]]), torch.tensor(r))


def test_reject_bad_schedule_and_invalid_inputs():
    x = torch.ones((1, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="nonzero"):
        hist.history_matmul(x, x, torch.tensor([[0]]), torch.tensor([1]))
    with pytest.raises(ValueError, match="magnitude"):
        hist.history_matmul(x * 2**-34, x, torch.tensor([[1]]), torch.tensor([1]))


def test_independent_binary_histories_with_fixed_dense_weights():
    # Each example changes one internal checkpoint and preserves the last one.
    generator = torch.Generator().manual_seed(99)
    rows, n, groups = 2, 16, 5
    count = rows * n * (groups - 1)
    h = torch.ones(1, 1)
    for _ in range(4):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    assert torch.equal(h @ h.T, 16 * torch.eye(16))
    w = h.repeat(1, groups).bfloat16()
    target = torch.randint(0, 2, (rows, groups, n), generator=generator).float()
    target[:, -1] = 0
    family = target.repeat(count + 1, 1, 1, 1)
    for t in range(count):
        row, pos = divmod(t, (groups - 1) * n)
        group, col = divmod(pos, n)
        family[t + 1, row, group, col] = 1 - family[t + 1, row, group, col]
    traces = family.flatten(0, 1)
    delta = torch.diff(traces, dim=1, prepend=torch.zeros_like(traces[:, :1]))
    x = (delta @ h / 16).flatten(1).bfloat16()
    base = hist.scale.schedule(rows, groups * 16, generator).repeat(count + 1, 1)
    coefficients = torch.randint(1, hist.P, (groups,), generator=generator)
    for t, (live, q, tags) in enumerate(hist._states(x, w.T.float(), base, coefficients)):
        assert torch.equal(hist.scale._restore(live, q), traces[:, t])
    final = tags.reshape(count + 1, rows, n)
    assert ((final[1:] != final[0]).sum((1, 2)) == 1).all()
