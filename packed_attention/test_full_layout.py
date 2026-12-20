"""Boundary and accounting tests, no accelerator required."""

from collections import Counter

import pytest
import torch

from .full_attention import batches
from .full_engine import layout
from .full_layout import DENSE, HEADS, PICKS, Batch, Manifest, child, child_prefix, inventory
from .full_ledger import Submission, commit, select, verdict


@pytest.mark.parametrize(
    "outputs, steps, products, expected_pairs, macs",
    [(1024, 1048, 114458048, 55459616, 1823609827885056), (96, 120, 13283264, 6386720, 1605370694860800)],
)
def test_every_long_step(outputs, steps, products, expected_pairs, macs):
    m = Manifest(24, 8192, outputs)
    counts = Counter()
    for step, entries in enumerate(m.plan):
        slots = layout(entries, 8192)
        dense, attention, heads = inventory(entries, 8192)
        assert set(slots.head) == set(heads)
        assert set(slots.prompt + slots.decode) == set(dense)
        parts = list(batches(entries, 8192))
        assert [c for coords, *_ in parts for c in coords] == list(attention)
        m.start(step, entries)
        for i in range(32):
            m.next_layer(step, i)
            for op in DENSE:
                for coords in (slots.prompt, slots.decode):
                    if coords:
                        m.take(i, op, coords, len(coords))
            for cs, _, _, _, padded in parts:
                for op in ("qk", "pv"):
                    b = m.take(i, op, cs, padded)
                    if not i:
                        counts[op] += 32 * b.size
                        for which in (0, b.total // 2, b.total - 1):
                            (bank, row, col), tag = b.pick(which)
                            assert bank < b.size and row < b.m and col < b.n
        for i in HEADS:
            m.take(i, "head", slots.head, len(slots.head))
        m.end(step)
    m.finish()
    assert len(m.plan) == steps and m.products == products
    if outputs == 96:
        assert m.schedule == "c2bc0a2a2b024f2ce090f852095456b774b036bd51383a71da729ba64e003a14"
    assert counts == {"qk": expected_pairs, "pv": expected_pairs}
    assert sum(m.seen.values()) == macs


def test_missing_duplicate_or_tail():
    m = Manifest(4, 256, 5)
    with pytest.raises(ValueError):
        m.start(0, [])
    m.start(0, m.plan[0])
    m.next_layer(0, 0)
    coords = inventory(m.plan[0], 256)[0]
    m.take(0, "qkv", coords, len(coords))
    with pytest.raises(ValueError):
        m.take(0, "qkv", coords, len(coords))
    with pytest.raises(ValueError):
        m.next_layer(0, 1)
    with pytest.raises(ValueError):
        m.end(0)
    with pytest.raises(ValueError):
        m.finish()


def test_causal_mapping():
    for start, n in ((0, 128), (121, 7), (128, 128), (8189, 3), (8192, 1), (9214, 1)):
        coords = ((0, start, n, 0, (start + n + 127) // 128),)
        b = Batch(1, 0, "qk", coords, 8192)
        pv = Batch(1, 0, "pv", coords, 8192)
        j = 0
        for t in range(n):
            for key in range(0, start + t + 1, 64):
                mac = (j + key) * 4096
                assert b.pick(mac)[0] == (key // 128, 4 * t, key % 128)
                assert pv.pick(mac + 4095)[0] == (key // 128, 4 * t, 64)
            j += start + t + 1
        assert b.total == j * 4096
        assert b.pick(b.total - 1)[0][1] == 4 * (n - 1)


def test_manifest_binding_and_credit():
    b = Batch(0, 1, "qk", ((0, 127, 1, 0, 1),), 128)
    s = Submission(b, torch.zeros(1, 128, dtype=torch.uint8), torch.zeros(b.grid, dtype=torch.uint8), b"", None)
    root, work = commit(bytes(76), bytes(32), 0, [s])
    draws = select(root, [s])
    assert sum(sum(c.values()) for c in draws[0].values()) == PICKS
    assert set(draws[0]) == {(0, 0, 0), (0, 0, 64)}
    s.hashes[0, 0, 1, 3] = 1
    assert commit(bytes(76), bytes(32), 0, [s])[0] != root
    assert commit(bytes(76), bytes(32), 1, [s])[0] != root
    prefix = child_prefix(bytes(76), b)
    assert child(bytes(76), prefix, 0) != child(bytes(76), prefix, 1)
    md = [(0, k, v) for k, v in draws[0].items()]
    ok = ("match", "", 20, 200)
    result = verdict(0, 10, work, md, [ok, ok])
    assert result["complete"] and 0.99 < result["credited"] / sum(work.values()) < 0.991
    for error in ("mismatch", "policy", "invalid", "roots"):
        assert verdict(0, 10, work, md, [ok, (error, "", 20, 100)])["credited"] == 0
    assert verdict(0, 16, work, md, [ok, ok])["credited"] == 0
    assert verdict(0, 10, work, md, [ok, ("match", "", 61, 100)])["credited"] == 0
    with pytest.raises(ValueError):
        verdict(0, 10, work, md, [ok])
