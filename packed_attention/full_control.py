"""Matched native vLLM baseline for the live full-coverage runs."""

from dataclasses import dataclass

import torch

from .full_layout import require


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
    def __init__(self, plan):
        self.plan = plan

    def prepare(self, step, entries, enabled):
        require(not enabled and tuple(entries) == self.plan[step], "unexpected native BF16 schedule or routing")


def measure(base, tokens, plan, outputs):
    from .request_long import Run

    def one():
        run = Run(base, "native", None, True)
        run.capture = Schedule(plan.plan)
        info = run.generate(tokens, outputs, reference_length=plan.length)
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
    median.metrics["top_changes"] = [int((t.top != median.top).sum()) for t in trials]
    return median
