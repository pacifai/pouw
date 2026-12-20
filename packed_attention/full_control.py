"""Matched native vLLM baseline for the live full-coverage runs."""

import hashlib
import time
from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

import torch

from .full_layout import require
from .full_timing import Timings

VOCAB = 128256


def _digest(logits):
    # Hash the original bit patterns, including signed zeros, before sampling.
    return hashlib.sha256(logits.detach().contiguous().view(torch.uint8).cpu().numpy()).digest()


class Logits:
    """Keep one native digest per step instead of retaining the vocabulary tensors."""

    def __init__(self):
        self.expected = []
        self.dtype = None
        self.steps = self.rows = self.size = 0
        self.seconds = 0.0

    def capture(self, step, coords, logits):
        require(step == len(self.expected) and logits.shape == (len(coords), VOCAB), "wrong native logit step")
        if self.dtype is None:
            self.dtype = logits.dtype
        require(logits.dtype == self.dtype and self.dtype in (torch.float32, torch.bfloat16), "wrong logit dtype")
        # vLLM computes an extra row for a still-incomplete prompt chunk.
        live = [i for i, (_, t) in enumerate(coords) if t >= 0]
        require(live, "no native prediction rows")
        selected = logits.index_select(0, torch.tensor(live, device=logits.device))
        self.expected.append(([coords[i] for i in live], _digest(selected)))

    def check(self, step, req, t, logits):
        start = time.perf_counter()
        require(step == self.steps < len(self.expected), "unexpected shadow logit step")
        coords, digest = self.expected[step]
        require(
            req.shape == t.shape == (len(coords),) and req.dtype == t.dtype == torch.long, "wrong coordinate layout"
        )
        require(logits.shape == (len(coords), VOCAB) and logits.dtype == self.dtype, "wrong shadow logit layout")
        require(list(zip(req.tolist(), t.tolist(), strict=True)) == coords, "shadow prediction coordinates changed")
        require(_digest(logits) == digest, f"shadow logit bytes differ from native BF16 at step {step}")
        self.steps += 1
        self.rows += len(coords)
        self.size += logits.nbytes
        self.seconds += time.perf_counter() - start

    def report(self, steps, rows):
        require(self.steps == len(self.expected) == steps and self.rows == rows, "incomplete shadow logit check")
        return dict(
            method="sha256",
            dtype=str(self.dtype),
            steps=self.steps,
            rows=self.rows,
            values=self.rows * VOCAB,
            bytes=self.size,
            matched=True,
            check_seconds=self.seconds,
        )


@dataclass
class Reference:
    metrics: dict
    top: torch.Tensor
    logits: Logits | None = None

    def check_logits(self, step, req, t, actual):
        require(self.logits is not None, "missing native logit reference")
        self.logits.check(step, req, t, actual)

    def logit_report(self):
        require(self.logits is not None, "missing native logit reference")
        return self.logits.report(sum(self.metrics["steps"].values()), self.top.numel())

    def attach(self, info, req, t, predictions):
        m = self.metrics
        require(all(info[k] == m[k] for k in ("steps", "rows", "schedule")), "BF16 and PoUW schedules differ")
        require(self.top.shape == (info["batch"], info["outputs"]), "wrong BF16 prediction layout")
        agree = self.top[req, t] == predictions
        if self.logits is not None:
            require(agree.all(), "shadow predictions changed")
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


def measure(base, tokens, plan, outputs, *, check_logits=False):
    from .request_long import Run

    def one(profile=False, logits=None):
        run = Run(base, "native", None, True)
        if logits is not None:
            run.capture_logits = logits.capture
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
    if check_logits:
        # Keep host transfers and hashing outside the timed trials and device profile.
        median.logits = Logits()
        native = one(logits=median.logits)
        require(len(median.logits.expected) == len(plan.plan), "missing native logit capture")
        require(torch.equal(native.top, median.top), "native logit reference differs from BF16 median predictions")
    return median
