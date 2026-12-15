"""Hopper profile of the corrected 128-token prefill graph.

The timed model paths are unchanged SDPA and corrected packed QK. Separate
diagnostic passes measure (1) graph internals on actual packed activations
and (2) whole attention hooks on a normal model forward. The prepared-input
microbenchmark never substitutes for attention in the model.
"""

import math
from itertools import pairwise

import torch

from .cache_ab import Experiment, compare_products
from .device_prep import Replay
from .incremental import fused_product, read_prepared
from .prep_ab import same

PARENT = (
    "start",
    "center",
    "rotate",
    "balance_pack",
    "prequant",
    "b_commit_stats",
    "b_seed",
    "b_noise_a_prep",
    "stack",
    "wgmma_hash",
    "projections",
    "rescaling",
    "correction_softmax_pv",
)
# Nested measurements on the first request's stream only. Never add these
# to the parent or multiply them by the number of concurrent streams.
LANES = (
    ("lane0_b_start", "lane0_b_commit", "lane0_b_stats"),
    ("lane0_noise_start", "lane0_b_noise", "lane0_a_commit", "lane0_a_stats", "lane0_a_noise", "lane0_copy"),
)


def us(start, end):
    value = start.elapsed_time(end) * 1000
    if not math.isfinite(value) or value < 0:
        raise RuntimeError("invalid CUDA event interval")
    return value


def intervals(events):
    def split(names):
        return {b: us(events[a], events[b]) for a, b in pairwise(names)}

    parent = split(PARENT)
    span = us(events[PARENT[0]], events[PARENT[-1]])
    if span <= 0 or abs(sum(parent.values()) - span) > max(1, span * 0.01):
        raise RuntimeError("missing or inconsistent graph events")
    return parent, {k: v for group in LANES for k, v in split(group).items()}


def event():
    return torch.cuda.Event(enable_timing=True)


def check_result(reference, candidate):
    compare_products(reference[0], candidate[0])
    same(reference[1], candidate[1], "profile.output")


class Profile(Experiment):
    profile_arm = "fused"

    @staticmethod
    def arms(decode, steps):
        if decode or steps != 1:
            raise ValueError("only 128-token prefill is profiled")
        return ("sdpa", "fused")

    def __init__(self, q, k, v, job, prefixes, *, rotate=True):
        if q.shape[1] != 128 or k.shape[1] != 128 or prefixes:
            raise ValueError("unexpected prefill")
        super().__init__(q, k, v, job, prefixes, exact=True, rotate=rotate)
        self.marks = {
            n: torch.cuda.Event(enable_timing=True, external=True) for group in (PARENT, *LANES) for n in group
        }
        pipe = self.whole

        def mark(name):
            self.marks[name].record()

        self.traced = Replay(pipe, (q, k, v), True, execute_fn=lambda a, b, c: fused_product(pipe, a, b, c, mark=mark))
        # Borrow the ordinary graph's fixed storage. Each layer first runs
        # the *actual* complete audited graph, updating this storage in place.
        prepared = self.fused.outputs[0][0][0]
        self.suffix = Replay(pipe, (v,), True, execute_fn=lambda values: read_prepared(pipe, prepared, values))
        self.edges = {name: (event(), event()) for name in ("ordinary", "marked", "prepared_only")}
        for start, end in self.edges.values():
            start.record()
            end.record()
        self.profiled = []

    def profile_layer(self, layer, q, k, v, emit):
        if layer != len(self.profiled):
            raise RuntimeError("wrong layer order")
        ordinary = self.fused
        # Confirm that the diagnostic graph takes the same inputs and produces
        # the exact same opening bytes, noised operands, proof outputs and PV.
        check_result(ordinary.outputs, self.traced(q, k, v))
        check_result(ordinary.outputs, self.suffix(v))
        graphs = {"ordinary": ordinary, "marked": self.traced, "prepared_only": self.suffix}
        samples = []
        names = list(graphs)
        for i in range(10):
            for name in names[i % 3 :] + names[: i % 3]:
                start, end = self.edges[name]
                start.record()
                graphs[name].graph.replay()
                end.record()
            # A captured event is overwritten on the next replay. Read it
            # once per sample here, never synchronize inside a timed forward.
            end.synchronize()
            parent, lane = intervals(self.marks)
            if i:
                samples.append(
                    {
                        "graph_us": {name: us(*edges) for name, edges in self.edges.items()},
                        "stages_us": parent,
                        "nested_lane0_us": lane,
                    }
                )
        check_result(ordinary.outputs, self.traced.outputs)
        check_result(ordinary.outputs, self.suffix.outputs)
        self.profiled.append(layer)
        emit({"event": "stage_profile", "layer": layer, "samples": samples})

    def trace_forwards(self, dispatch, hook, forward, emit):
        if self.profiled != list(range(32)):
            raise RuntimeError("incomplete profile")
        # Distinct outer events for each call. Include graph input copies
        # and output layout conversion here, unlike the graph-only timings.
        pairs = [(event(), event()) for _ in self.profiled]
        begin, finish = event(), event()
        names = ("sdpa", self.profile_arm)
        baseline = {name: forward(name) for name in names}
        calls = 0

        def timed_hook(*args, **kwargs):
            nonlocal calls
            start, stop = pairs[calls]
            calls += 1
            start.record()
            result = hook(*args, **kwargs)
            stop.record()
            return result

        try:
            dispatch["sdpa"] = timed_hook
            for i in range(14):
                for name in names if i % 2 else names[::-1]:
                    calls = 0
                    begin.record()
                    logits = forward(name)
                    finish.record()
                    finish.synchronize()
                    if calls != 32:
                        raise RuntimeError("incomplete attention trace")
                    same(baseline[name], logits, "profile." + name + ".logits")
                    if i:
                        emit(
                            {
                                "event": "attention_trace",
                                "arm": name,
                                "repeat": i - 1,
                                "forward_us": us(begin, finish),
                                "hook_us": [us(*p) for p in pairs],
                            }
                        )
                    del logits
        finally:
            dispatch["sdpa"] = hook
