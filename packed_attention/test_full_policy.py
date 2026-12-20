"""Proof selection, native output routing and accounting on CPU fixtures."""

import json
import shlex
import sys
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from . import run_pod
from .full_attention import batches
from .full_engine import CHUNK, ORDER, VOCAB, Generation, layout
from .full_graphs import demand
from .full_layout import HEADS, Manifest, inventory
from .full_ledger import Ledger
from .full_policy import DENSE, DYNAMIC, MODEL_REVISION, Policy


def test_plan(monkeypatch, capsys):
    args = ["run_pod.py", "plan", "--max-hours=1.5", "--max-gpu-price=4.40", "--benchmark-arg=--suite=full-long"]
    flags = ["--pouw-prefill=dense,head", "--pouw-decode=qk", "--pouw-output=bf16-shadow"]
    monkeypatch.setattr(sys, "argv", args + flags)
    run_pod.main()
    data = json.loads(capsys.readouterr().out)
    policy = Policy.parse("dense,head", "qk", "bf16-shadow")
    assert data["long_plan"] == policy.plan(24, 8192, 1024)
    assert f"--revision {MODEL_REVISION}" in data["commands"]["setup"]
    assert data["gpu_upper_bound_usd"] == pytest.approx(6.60)
    assert shlex.split(data["commands"]["benchmark"])[-3:] == policy.argv()
    assert sum(data["long_plan"]["workload_macs"].values()) == 1823609827885056
    assert Policy.parse("dense,attention,head") == Policy()
    for bad in (["--max-hours=1.51"], ["--benchmark-arg=--pouw-output=pouw"], ["--pouw-decode=pvv"]):
        monkeypatch.setattr(sys, "argv", args + bad)
        with pytest.raises(SystemExit):
            run_pod.main()
    monkeypatch.setattr(sys, "argv", args[:-1] + flags)
    with pytest.raises(SystemExit):
        run_pod.main()
    monkeypatch.setattr(sys, "argv", args + ["--model-revision=wrong"])
    with pytest.raises(SystemExit):
        run_pod.main()


@pytest.mark.parametrize("spec", ["", "qk,", "pv,pv", "all,o", "dense,down", "none,qk", "attention,pv", "ffn"])
def test_invalid_selection(spec):
    with pytest.raises(ValueError):
        Policy.parse(spec)
    with pytest.raises(ValueError):
        Policy.parse("none", "none")


@pytest.mark.parametrize("pre,dec", [("head", "none"), ("none", "down,qk"), ("dense,pv", "o,head"), ("qk", "pv")])
def test_manifest(pre, dec):
    policy = Policy.parse(pre, dec)
    m = Manifest(4, 256, 5, policy)
    graphs = Counter()
    for index, entries in enumerate(m.plan):
        m.start(index, entries)
        slots = layout(entries, m.length)
        heads = [c for c in slots.head if policy.enabled("head", c[1] < m.length)]
        parts = list(batches(entries, m.length))
        for i in range(32):
            active = m.next_layer(index, i)
            covered = False
            for op in DENSE:
                for coords in (slots.prompt, slots.decode):
                    if coords and policy.enabled(op, coords[0][1] < m.length):
                        m.take(i, op, coords, len(coords))
                        covered = True
                        if coords is slots.decode:
                            graphs["decode", len(slots.gather_decode)] += 1
            for coords, _, _, prompt, padded in parts:
                for op in DYNAMIC:
                    if policy.enabled(op, prompt):
                        m.take(i, op, coords, padded)
                        covered = True
                        graphs["prefill_attention" if prompt else "decode_attention", padded] += 1
            assert active == (covered or bool(i == 31 and heads))
        if heads:
            for j in HEADS:
                m.take(j, "head", heads, len(heads))
                graphs["head", 16] += 1
        m.end(index)
    m.finish()
    assert 0 < sum(m.seen.values()) < sum(m.expected.values())
    assert graphs == demand(m.plan, 256, policy)
    ledger = Ledger.__new__(Ledger)
    work = sum(m.seen.values())
    ledger.plan, ledger.policy, ledger.audited = m, policy, m.seen
    ledger.window, ledger.log = None, Mock()
    ledger.reports = [dict(credited=work * 0.9, complete=True, work=m.seen, distinct=1, unresolved=0)]
    ledger.finish()
    summary = ledger.log.call_args.args[0]
    assert summary["credited_fraction"] == pytest.approx(0.9 * work / sum(m.expected.values()))
    ledger.audited = m.expected
    with pytest.raises(ValueError, match="missing work"):
        ledger.finish()


def test_manifest_excludes_undeclared_and_requires_selected():
    m = Manifest(4, 256, 5, Policy.parse("o", "none"))
    m.start(0, m.plan[0])
    m.next_layer(0, 0)
    with pytest.raises(ValueError, match="unplanned"):
        m.take(0, "qkv", inventory(m.plan[0], 256)[0], 16)
    with pytest.raises(ValueError, match="missing"):
        m.next_layer(0, 1)


def mixed(policy):
    g = Generation(NS(model=NS(lm_head=object())), Mock(), NS(policy=policy, timing=Mock()), Mock(), 256, 5)
    g.entries = [(0, 256, 1, 2), (1, 201, 55, 2), (2, 257, 1, 3), (3, 0, 37, 0)]
    g.plan = layout(g.entries, g.length)
    g.pre = torch.tensor(g.plan.gather_prompt)
    g.dec = torch.tensor(g.plan.gather_decode)
    g.restore = torch.tensor(g.plan.restore)
    g.selected = torch.tensor(g.plan.selected)
    g.prepare_selection(torch.tensor)
    g.side, g.kind, g.simple = Mock(), "mixed", False
    g.p.ext.join_rows.side_effect = lambda top, dec, order, qkv: torch.cat((top, dec))[order]
    g.require = Mock()
    return g


@pytest.mark.parametrize("pre,dec", [("qkv", "qkv"), ("qkv", "pv"), ("pv", "qkv"), ("pv", "o")])
@pytest.mark.parametrize("output", ["pouw", "bf16-shadow"])
def test_mixed_projection(monkeypatch, pre, dec, output):
    policy = Policy.parse(pre, dec, output)
    g = mixed(policy)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    x = torch.arange(g.plan.rows).view(-1, 1)
    native = Mock(side_effect=lambda a: (a.clone(), None))
    g.project = Mock(side_effect=lambda i, op, a, coords, prompt: (a[g.pre] if prompt else a) + 1000)
    y, bias = g.linear(0, "qkv", native)(x)
    expected = x.clone()
    if not policy.shadow:
        for j, (r, pos, n, _) in enumerate(g.entries):
            start = sum(entry[2] for entry in g.entries[:j])
            if policy.enabled("qkv", pos < g.length):
                expected[start : start + n] += 1000
    assert bias is None and torch.equal(y, expected)
    assert [c.args[3] for c in g.project.call_args_list] == [
        rows for rows, name in ((g.plan.prompt, pre), (g.plan.decode, dec)) if name == "qkv"
    ]
    if policy.shadow:
        assert native.call_count == 1 and native.call_args.args[0] is x


@pytest.mark.parametrize("pre,dec", [("head", "head"), ("head", "qk"), ("qk", "head"), ("qk", "o")])
@pytest.mark.parametrize("output", ["pouw", "bf16-shadow"])
def test_mixed_head(pre, dec, output):
    policy = Policy.parse(pre, dec, output)
    g = mixed(policy)
    g.ordinal, g.state = len(ORDER), "layers"
    x = torch.arange(4.0).reshape(-1, 1).expand(4, 4096)
    g.original_head = Mock(side_effect=lambda head, x, bias: x[:, :1].expand(-1, VOCAB))
    g.project = Mock(side_effect=lambda i, op, x, coords, prompt: (x[:, :1] + 100).expand(-1, min(CHUNK, VOCAB - i)))
    result = g.head(g.base.model.lm_head, x, None)
    assert result.shape == (4, VOCAB)
    for index, coord in zip(g.plan.selected, g.plan.head, strict=True):
        proved = policy.enabled("head", coord[1] < g.length)
        assert (result[index] == index + 100 * (proved and not policy.shadow)).all()
    assert g.project.call_count == (8 if g.covered_head else 0)
    for call in g.project.call_args_list:
        assert len(call.args[2]) == 16 and call.args[3] == g.covered_head
    if policy.shadow:
        assert g.original_head.call_count == 1 and g.original_head.call_args.args[1] is x
