"""Offline checks of long attention planning, causal readout and page retention."""

from types import SimpleNamespace

import pytest
import torch

from . import full_attention as att
from .full_layout import inventory, schedule


def test_real_schedule():
    total = 0
    steps = 0
    for entries in schedule(24, 8192, 1024):
        all_coords = []
        rows = 0
        for coords, starts, tables, prefill, padded in att.batches(entries, 8192):
            live = sum(g[4] for g in coords)
            assert 0 < live <= padded
            assert (padded in (16, 64)) if prefill else (padded <= 512 and padded % 32 == 0)
            for group, start, table in zip(coords, starts, tables, strict=True):
                request, pos, count, first, banks = group
                assert request == entries[table][0] and first == 0
                assert start == rows and prefill == (pos < 8192)
                assert pos // 128 == banks - 1 == (pos + count - 1) // 128
                rows += count
            total += live
            all_coords.extend(coords)
        assert rows == sum(e[2] for e in entries)
        assert tuple(all_coords) == inventory(entries, 8192)[1]
        steps += 1
    assert steps == 1048 and total * 32 == 55_459_616


@pytest.mark.parametrize("entries", [
    (), ((0, 0, 0, 0),), ((0, 0, 1, 0), (0, 1, 1, 1)),
    ((0, 255, 2, 0),), ((0, 258, 2, 5),)
])
def test_invalid_schedule(entries):
    with pytest.raises(ValueError):
        tuple(att.batches(entries, 256))


def test_last_decode_step():
    entries = ((17, 9214, 1, 1087),)
    plan, = att._plans(entries, 8192, 16, torch.device("cpu"))
    assert plan.live == 72 and plan.valid[-1] == 127
    out = plan.probabilities(torch.zeros((72, 32, 1, 128)))
    assert out[-1, :, :, -1].count_nonzero() == 0
    torch.testing.assert_close(out.sum((0, 3)), torch.ones(32, 1))
    torch.testing.assert_close(out[0, 0, 0, 0], torch.tensor(1 / 9215))


def _test_planes(a, b):
    # Return BF16 operand vectors unchanged. CUDA packing is tested on device.
    ac = a.reshape(a.size(0), a.size(1), 8, 4, 128).transpose(2, 3).reshape(a.size(0), -1, 1024)
    bc = b.reshape(b.size(0), 128, 1024)
    return None, None, ac, ac[..., ::8], bc, bc[..., ::8]


def _test_product(p, a, b, ka):
    _, _, ac, asc, bc, bs = _test_planes(a, b)
    assert a.size(0) == ka.size(0) and torch.isfinite(a).all() and torch.isfinite(b).all()
    x = a.float().view(len(a), a.size(1), 8, 4, 128)
    y = torch.einsum("btghd,bkgd->bghtk", x, b.float()).flatten(1, 2).bfloat16()
    return y, SimpleNamespace(codes=ac, scales=asc, other=(bc, bs, None))


class _Sink:
    length = 256

    def __init__(self):
        self.retained = []

    def keys(self, layer, name, coords, padded):
        return torch.zeros((padded, 32), dtype=torch.uint8)

    def record(self, layer, name, coords, r, source, retained_bytes):
        assert retained_bytes[0] > 0 and retained_bytes[1] == 0
        count = sum(g[-1] for g in coords)
        indices = [count - 1, 0, count // 2]
        expected = tuple(x[indices].clone() for x in (r.codes, r.scales, *r.other[:2]))
        self.retained.append((indices, source, expected))


def test_mixed_global_softmax_and_reconstruction(monkeypatch):
    # Three decode and partly scheduled prompt inputs, in scheduler order.
    # The prompt begins in the middle of a block and spans a boundary.
    entries = ((8, 256, 1, 2), (4, 129, 63, 1), (6, 89, 71, 1), (9, 398, 1, 10), (7, 511, 1, 16))
    page_size = 16
    torch.manual_seed(49)
    n = sum(e[2] for e in entries)
    pages = 512 // page_size
    table = torch.randperm(len(entries) * pages).reshape(len(entries), pages)
    cache = torch.full((table.numel(), 8, page_size, 256), torch.nan, dtype=torch.bfloat16)
    slots, refs = [], []
    q = torch.randn(n, 32, 128).bfloat16()
    k, v = [torch.randn(n, 8, 128).bfloat16() for _ in range(2)]
    basis = torch.linalg.qr(torch.randn(128, 128)).Q.bfloat16()
    row = 0
    for i, (_, pos, count, _) in enumerate(entries):
        t = torch.arange(pos + count)
        loc = table[i, t // page_size] * page_size + t % page_size
        slots.extend(loc[pos:].tolist())
        kv = torch.randn(pos + count, 8, 256).bfloat16()
        prior = torch.cat((kv[:pos, :, :128] @ basis, kv[:pos, :, 128:]), -1)
        cache[loc[:pos] // page_size, :, loc[:pos] % page_size] = prior
        kv[pos:] = torch.cat((k[row:row + count], v[row:row + count]), -1)
        keys, values = kv.float().chunk(2, -1)
        scores = torch.einsum("tghd,kgd->ghtk", q[row:row + count].float().reshape(count, 8, 4, 128), keys)
        mask = t[None] > t[pos:, None]
        prob = (scores / 128**0.5).masked_fill(mask, -torch.inf).softmax(-1)
        refs.append(torch.einsum("ghtk,kgd->tghd", prob, values).reshape(count, 4096))
        row += count

    def update(module, key, value, cache_, slots_):
        cache_[slots_ // page_size, :, slots_ % page_size] = torch.cat((key, value), -1)

    module = SimpleNamespace(kv_cache=cache, impl=SimpleNamespace(do_kv_cache_update=update))
    p = SimpleNamespace(
        fused_attention=True, rotate=basis, time=basis, pad=torch.randn(128, 8, 128).sign().bfloat16()
    )
    monkeypatch.setattr(att, "_packed", _test_product)
    monkeypatch.setattr(att, "_pack", _test_planes)
    sink = _Sink()
    y = att.attend(p, 0, module, q.flatten(1), k.flatten(1), v.flatten(1), table, torch.tensor(slots), entries, sink)
    expected = torch.cat(refs)
    assert torch.isfinite(y).all() and y.shape == expected.shape
    assert (y.float() - expected).norm() / expected.norm() < 0.018
    assert len(sink.retained) == 6
    # The scheduler later reorders rows and writes more tokens in the
    # previously unoccupied portions of partial cache pages.
    table.fill_(-1)
    cache.nan_to_num_(nan=5.5)
    for indices, source, planes in sink.retained:
        for actual, saved in zip(source(indices), planes, strict=True):
            assert torch.equal(actual, saved)
