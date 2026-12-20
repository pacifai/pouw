"""Matched native vLLM baseline for the live full-coverage runs."""

from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

import torch

from .full_layout import require
from .full_timing import Timings


@dataclass
class Reference:
    metrics: dict
    top: torch.Tensor

    def attach(self, info, req, t, predictions):
        m = self.metrics
        require(all(info[k] == m[k] for k in ("steps", "rows", "schedule")), "BF16 and PoUW schedules differ")
        require(self.top.shape == (info["batch"], info["outputs"]), "wrong BF16 prediction layout")
        agree = self.top[req, t] == predictions
        for phase, mask in (("prefill", t == 0), ("decode", t > 0)):
            require(m[phase]["n"] == info[phase]["n"] == int(mask.sum()), "unmatched prediction count")
            info[phase]["agree_bf16"] = int(agree[mask].sum())
        info["bf16"] = m


class Schedule:
    def __init__(self, plan, timings=None):
        self.plan = plan
        self.timings = timings

    def prepare(self, step, entries, enabled):
        require(not enabled and tuple(entries) == self.plan[step], "unexpected native BF16 schedule or routing")
        if self.timings is not None and step and step % 32 == 0:
            self.timings.flush()


def _instrument(stack, model, run, timings):
    def watch(module, name, method="forward"):
        original = getattr(module, method)

        def timed(*args, **kwargs):
            start = timings.start()
            value = original(*args, **kwargs)
            timings.end(run.kind, name, start)
            return value

        stack.enter_context(patch.object(module, method, timed))

    for layer in model.model.layers:
        watch(layer.self_attn.qkv_proj, "qkv")
        watch(layer.self_attn.attn, "attention")
        watch(layer.self_attn.o_proj, "o")
        watch(layer.mlp.gate_up_proj, "gate_up")
        watch(layer.mlp.down_proj, "down")
    watch(model.logits_processor, "head", "_apply_head")


def measure(base, tokens, plan, outputs):
    from .request_long import Run

    def one(profile=False):
        run = Run(base, "native", None, True)
        timings = Timings()
        run.capture = Schedule(plan.plan, timings if profile else None)
        with ExitStack() as stack:
            if profile and torch.cuda.is_available():
                _instrument(stack, base.model, run, timings)
            info = run.generate(tokens, outputs, reference_length=plan.length)
        info["device_seconds"] = timings.report()
        require(run.nsteps == len(plan.plan) and not info["projection_calls"], "incomplete native BF16 run")
        info["schedule"] = plan.schedule
        return Reference(info, run.top)

    # Warm the ordinary vLLM kernels before measuring the identical input histories.
    if plan.length == 8192:
        Run(base, "native", None, False).generate(tokens[:3], min(outputs, 5))
    else:
        one()
    trials = [one() for _ in range(3)]
    median = sorted(trials, key=lambda sample: sample.metrics["seconds"])[1]
    median.metrics["trials_s"] = [t.metrics["seconds"] for t in trials]
    profiled = one(profile=True)
    median.metrics["device_seconds"] = profiled.metrics["device_seconds"]
    median.metrics["profile_seconds"] = profiled.metrics["seconds"]
    median.metrics["profile_top_changes"] = int((profiled.top != median.top).sum())
    median.metrics["top_changes"] = [int((t.top != median.top).sum()) for t in trials]
    return median
