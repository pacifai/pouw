"""CPU regressions for graph dispatch, fresh keys and evidence lifetime."""

from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from . import full_engine
from .full_attention import _retain
from .full_graphs import Capture, Graphs, compare, demand
from .full_layout import schedule
from .full_policy import Policy


@pytest.mark.parametrize(
    "batch, length, outputs, steps, prefill_groups, decode_groups",
    [(4, 256, 5, 9, 5, 8), (24, 8192, 96, 120, 1031, 389), (24, 8192, 1024, 1048, 1031, 4101)],
)
def test_expected_replays(batch, length, outputs, steps, prefill_groups, decode_groups):
    counts = demand(schedule(batch, length, outputs), length)
    totals = Counter()
    for (kind, _), n in counts.items():
        totals[kind] += n
    assert totals == {
        "decode": (steps - 1) * 128,
        "head": steps * 8,
        "prefill_attention": prefill_groups * 64,
        "decode_attention": decode_groups * 64,
    }
    graphs = Graphs.__new__(Graphs)
    graphs.expected = counts
    graphs.counts = counts.copy()
    assert sum(graphs.report().values()) == sum(totals.values())
    graphs.counts["head", 16] -= 1
    with pytest.raises(ValueError, match="replay counts"):
        graphs.report()


def test_replay_refreshes_both_operands_and_owner_keys(monkeypatch):
    graph = Mock()
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kw: nullcontext())

    def tensors(z):
        return (torch.tensor([z]), torch.tensor([z + 1]), torch.full((1, 32), z, dtype=torch.uint8))

    trace = Capture(lambda *inputs: inputs, tensors(0), None)
    for z in (1, 2):
        operands = tensors(z)
        snapshots = trace(*operands)
        for got, source in zip(snapshots, operands, strict=True):
            assert torch.equal(got, source) and got.data_ptr() != source.data_ptr()
    with pytest.raises(ValueError, match="input layout"):
        trace(*tensors(3)[:2], torch.zeros((1, 32)))
    assert graph.replay.call_count == 2


@pytest.mark.parametrize("name", ["output", "codes", "scales", "owners", "hashes", "a_roots", "plane_roots", "other"])
def test_warmup_rejects_mismatches(name):
    def record():
        r = NS(**{k: torch.zeros(1) for k in ("codes", "scales", "owners", "hashes", "a_roots", "plane_roots")})
        r.other = tuple(torch.zeros(1) for _ in range(3))
        return torch.zeros(1), r

    ref = record()
    y, r = got = record()
    attention = name in ("plane_roots", "other")
    compare(ref, got, attention=attention)
    value = y if name == "output" else r.other[0] if name == "other" else getattr(r, name)
    value.fill_(-0.0)
    with pytest.raises(RuntimeError, match="optimized launch changed"):
        compare(ref, got, attention=attention)


@pytest.mark.parametrize("name", ["qk", "pv"])
def test_attention_evidence_survives_graph_reuse(name):
    live = 3
    t = torch.arange(live)
    plan = NS(starts=t[:1], valid=t, owner=t, coords=(), live=live, prefill=False)
    r = NS(codes=torch.ones(32, 4, 1024, dtype=torch.uint8), scales=torch.ones(32, 4, 128, dtype=torch.uint8))
    sink = Mock()
    _retain(sink, NS(pad=None, time=None), 1, name, plan, None, t, r, None)
    saved = sink.record.call_args.args[-1]
    r.codes.zero_()
    r.scales.zero_()
    assert len(saved.codes) == (live if name == "pv" else 1)
    assert saved.codes.all() and saved.scales.all()


@pytest.mark.parametrize("index", [0, 1, 24, 25, -1])
def test_live_dispatch_and_order(monkeypatch, index):
    entries = list(schedule(24, 8192, 96))[index]
    step = full_engine.layout(entries, 8192)
    calls = []
    sink, p, main = Mock(), Mock(), Mock()
    sink.policy = Policy()
    g = full_engine.Generation(None, p, sink, Mock(), 8192, 96)
    g.require = Mock()
    g.plan = step
    g.kind = "mixed" if step.decode and step.prompt else "prefill" if step.prompt else "decode_tail"
    g.simple = not step.decode and len(step.gather_prompt) == step.rows
    g.pre, g.dec, g.restore = map(torch.tensor, (step.gather_prompt, step.gather_decode, step.restore))
    g.side = Mock()
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main)

    def fresh(i, op, coords, padded):
        calls.append(("keys", len(coords)))
        return torch.full((padded, 32), len(calls))

    def prompt(prod, i, op, x, prefill, keys, rows):
        assert prefill and len(rows) == len(keys) * 128
        return x.index_select(0, rows), keys[0, 0].item()

    sink.keys.side_effect = fresh
    sink.record.side_effect = lambda i, op, coords, r: calls.append(("record", r))
    p.graphs.dense.side_effect = lambda i, op, x, keys: (x, keys[0, 0].item())
    p.ext.join_rows.side_effect = lambda a, b, restore, qkv: torch.cat((a, b))[restore]
    monkeypatch.setattr(full_engine, "_project", prompt)
    x = torch.arange(step.rows).view(-1, 1)
    y, _ = g.linear(0, "qkv", Mock(side_effect=AssertionError))(x)
    assert torch.equal(y, x)
    parts = [part for part in (step.prompt, step.decode) if part]
    assert calls == [v for j, part in enumerate(parts) for v in (("keys", len(part)), ("record", 2 * j + 1))]
    assert p.graphs.dense.call_count == int(bool(step.decode))
    assert g.side.wait_stream.call_count == main.wait_stream.call_count == int(len(parts) == 2)
