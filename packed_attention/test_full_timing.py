"""CPU tests of per-operation profile attribution and event lifetimes."""

from contextlib import ExitStack
from types import SimpleNamespace

import torch

from .full_control import _instrument
from .full_timing import Timings


def test_timed_hooks(monkeypatch):
    events = []
    ticks = iter(range(1000))

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing
            events.append(self)

        def record(self):
            self.tick = next(ticks)

        def elapsed_time(self, end):
            return end.tick - self.tick

    def identity(x):
        return x

    def projection():
        return SimpleNamespace(forward=identity)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    attn = SimpleNamespace(qkv_proj=projection(), attn=projection(), o_proj=projection())
    mlp = SimpleNamespace(gate_up_proj=projection(), down_proj=projection())
    layer = SimpleNamespace(self_attn=attn, mlp=mlp)
    head = SimpleNamespace(_apply_head=identity)
    model = SimpleNamespace(model=SimpleNamespace(layers=[layer]), logits_processor=head)
    run = SimpleNamespace()
    times = Timings()
    with ExitStack() as stack:
        _instrument(stack, model, run, times)
        for kind in ("prefill", "mixed", "decode_tail"):
            run.kind = kind
            for m in (attn.qkv_proj, attn.attn, attn.o_proj, mlp.gate_up_proj, mlp.down_proj):
                assert m.forward(42) == 42
            assert head._apply_head(5) == 5
            times.flush()
    assert head._apply_head is attn.qkv_proj.forward is identity
    assert len(events) == 12
    assert times.report() == {
        kind: {op: 0.001 for op in ("qkv", "attention", "o", "gate_up", "down", "head")}
        for kind in ("prefill", "mixed", "decode_tail")
    }
