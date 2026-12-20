"""Offline checks of long attention planning, causal readout and page retention."""

from types import SimpleNamespace

import pytest
import torch

from . import full_attention as att
from .full_layout import inventory, schedule
from .full_policy import Policy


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


@pytest.mark.parametrize(
    "entries", [(), ((0, 0, 0, 0),), ((0, 0, 1, 0), (0, 1, 1, 1)), ((0, 255, 2, 0),), ((0, 258, 2, 5),)]
)
def test_invalid_schedule(entries):
    with pytest.raises(ValueError):
        tuple(att.batches(entries, 256))


def test_last_decode_step():
    entries = ((17, 9214, 1, 1087),)
    (plan,) = att._plans(entries, 8192, 16, torch.device("cpu"))
    assert plan.live == 72 and plan.valid[-1] == 127
    out = plan.probabilities(torch.zeros((72, 32, 1, 128)))
    assert out[-1, :, :, -1].count_nonzero() == 0
    torch.testing.assert_close(out.sum((0, 3)), torch.ones(32, 1))
    torch.testing.assert_close(out[0, 0, 0, 0], torch.tensor(1 / 9215))


def test_uniform_pv_mass_across_ragged_queries():
    entries = ((3, 129, 3, 2), (5, 255, 2, 4))
    (plan,) = att._plans(entries, 512, 16, torch.device("cpu"))
    probs = plan.probabilities(torch.zeros(plan.live, 32, 128, 128))
    snap = att.PVSnapshot.capture(plan, probs, probs.transpose(1, 2).bfloat16())
    assert snap.values.nbytes == 7 * 128 * 256
    for idx, row, context, bank, live in (
        (0, 0, 130, 0, 128),
        (1, 8, 132, 1, 4),
        (3, 0, 256, 1, 128),
        (6, 0, 257, 2, 1),
    ):
        r = snap.metrics(idx, row)
        assert (r["context"], r["bank"], r["live_keys"]) == (context, bank, live)
        assert r["mass"] == pytest.approx(live / context)
        assert r["relative_mass"] == pytest.approx(1)
        assert r["zero_heads"] == r["mass_cv"] == 0
    for idx, row in [(-1, 0), (0, 2), (0, 12), (2, 4), (7, 0)]:
        with pytest.raises(ValueError):
            snap.metrics(idx, row)


def test_pv_head_imbalance_and_zero_mass():
    (plan,) = att._plans(((0, 256, 1, 2),), 256, 16, torch.device("cpu"))
    scores = torch.zeros(3, 32, 1, 128)
    scores[0, :16] = -torch.inf
    scores[2] = -torch.inf
    probs = plan.probabilities(scores)
    scale = torch.ones(3, 128, 8)
    scale[0, :, 4:] = 2
    a, _ = att._pv_inputs(probs, torch.zeros(3, 128, 8, 128).bfloat16(), scale, torch.eye(128).bfloat16())
    snap = att.PVSnapshot.capture(plan, probs, a)
    probs.fill_(1)
    a.fill_(1)
    assert snap.values.nbytes == 3 * 256
    r = snap.metrics(0, 0)
    assert r["mass"] == 0.25 and r["relative_mass"] == 0.25 * 257 / 128
    assert r["zero_heads"] == r["floor_heads"] == 16
    assert r["min_mass"] == r["min_rms"] == 0
    assert r["max_mass"] == 0.5 and r["mass_cv"] == 1
    assert r["max_rms"] == pytest.approx(2 / 256)
    empty = snap.metrics(2, 0)
    assert empty["mass"] == empty["relative_mass"] == 0
    assert empty["zero_heads"] == empty["floor_heads"] == 32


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

    def __init__(self, policy, capture_pv=False):
        self.policy = policy
        self.products = []
        self.retained = []
        self.capture_pv = capture_pv

    def keys(self, layer, name, coords, padded):
        self.products.append((name, coords, padded))
        return torch.zeros((padded, 32), dtype=torch.uint8)

    def record(self, layer, name, coords, r, source, retained_bytes):
        count = sum(g[-1] for g in coords)
        tokens = 128 if coords[0][1] < self.length else 1
        capture = self.capture_pv and name == "pv"
        assert retained_bytes[0] > 0
        assert retained_bytes[1] == (count * tokens * 256 if capture else 0)
        if capture:
            assert source.pv_metrics(0, 0)["context"] == coords[0][1] + 1
        else:
            with pytest.raises(ValueError):
                source.pv_metrics(0, 0)
        indices = [count - 1, 0, count // 2]
        expected = tuple(x[indices].clone() for x in (r.codes, r.scales, *r.other[:2]))
        self.retained.append((indices, source, expected))


@pytest.mark.parametrize(
    "policy",
    [
        Policy(),
        Policy.parse("qk", "pv"),
        Policy.parse("pv", "qk"),
        Policy.parse("none", "attention"),
        Policy.parse("qk", "none"),
        Policy.parse("attention", "attention", "bf16-shadow"),
        Policy.parse("qk", "pv", "bf16-shadow"),
    ],
)
@pytest.mark.parametrize("single_phase", [False, True])
def test_mixed_global_softmax_and_reconstruction(monkeypatch, policy, single_phase):
    # Three decode and partly scheduled prompt inputs, in scheduler order.
    # The prompt begins in the middle of a block and spans a boundary.
    entries = ((8, 256, 1, 2), (4, 129, 63, 1), (6, 89, 71, 1), (9, 398, 1, 10), (7, 511, 1, 16))
    if single_phase:
        entries = tuple(e for e in entries if (e[1] < 256) == bool(policy.prefill))
    native_step = policy.shadow or (not single_phase and policy.raw_cache)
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
        kv[pos:] = torch.cat((k[row : row + count], v[row : row + count]), -1)
        if native_step:
            cache[loc // page_size, :, loc % page_size] = kv
        elif policy.raw_cache:
            cache[loc[:pos] // page_size, :, loc[:pos] % page_size] = kv[:pos]
        else:
            prior = torch.cat((kv[:pos, :, :128] @ basis, kv[:pos, :, 128:]), -1)
            cache[loc[:pos] // page_size, :, loc[:pos] % page_size] = prior
        keys, values = kv.float().chunk(2, -1)
        scores = torch.einsum("tghd,kgd->ghtk", q[row : row + count].float().reshape(count, 8, 4, 128), keys)
        mask = t[None] > t[pos:, None]
        prob = (scores / 128**0.5).masked_fill(mask, -torch.inf).softmax(-1)
        refs.append(torch.einsum("ghtk,kgd->tghd", prob, values).reshape(count, 4096))
        row += count

    def update(module, key, value, cache_, slots_):
        assert not native_step
        if policy.raw_cache:
            assert torch.equal(key, k)
        cache_[slots_ // page_size, :, slots_ % page_size] = torch.cat((key, value), -1)

    module = SimpleNamespace(kv_cache=cache, impl=SimpleNamespace(do_kv_cache_update=update))
    p = SimpleNamespace(fused_attention=True, rotate=basis, time=basis, pad=torch.randn(128, 8, 128).sign().bfloat16())
    p.graphs = SimpleNamespace(attention=lambda a, b, ka: _test_product(p, a, b, ka))
    monkeypatch.setattr(att, "_pack", _test_planes)
    sink = _Sink(policy)
    args = p, 0, module, q.flatten(1), k.flatten(1), v.flatten(1), table, torch.tensor(slots), entries
    sentinel = torch.randn(n, 4096).bfloat16()
    with pytest.raises(ValueError, match="cache format"):
        att.attend(*args, sink, native=None if native_step else sentinel)
    native = sentinel.clone() if native_step else None
    before = cache.view(torch.uint8).clone() if native_step else None
    y = att.attend(*args, sink, native=native)
    if native_step:
        assert torch.equal(before, cache.view(torch.uint8))
    if policy.shadow:
        assert y is native
    expected = torch.cat(refs)
    assert torch.isfinite(y).all() and y.shape == expected.shape
    products = []
    offset = 0
    for coords, _, _, prompt, padded in att.batches(entries, sink.length):
        names = [name for name in ("qk", "pv") if policy.enabled(name, prompt)]
        products.extend((name, coords, padded) for name in names)
        end = offset + sum(g[2] for g in coords)
        if not names or policy.shadow:
            assert torch.equal(y[offset:end], sentinel[offset:end])
        else:
            ref = expected[offset:end]
            assert (y[offset:end].float() - ref).norm() / ref.norm() < 0.018
        offset = end
    assert sink.products == products and len(sink.retained) == len(products)
    if policy == Policy() and not single_phase:
        assert len(sink.retained) == 6
        captured = _Sink(policy, capture_pv=True)
        repeated = att.attend(*args, captured)
        assert torch.equal(y, repeated)
        for (_, _, original), (_, _, after) in zip(sink.retained, captured.retained, strict=True):
            for before, observed in zip(original, after, strict=True):
                assert torch.equal(before, observed)
    # The scheduler later reorders rows and writes more tokens in the
    # previously unoccupied portions of partial cache pages.
    table.fill_(-1)
    cache.nan_to_num_(nan=5.5)
    for indices, source, planes in sink.retained:
        for actual, saved in zip(source(indices), planes, strict=True):
            assert torch.equal(actual, saved)
