"""CPU tests for profile accounting, instrumentation order and arm selection."""

import unittest
from unittest.mock import patch

import torch

from . import profile_prefill as prof


class Stamp:
    count = 0

    def __init__(self, t=0):
        self.t = t

    def record(self):
        type(self).count += 1
        self.t = type(self).count

    def synchronize(self):
        pass

    def elapsed_time(self, end):
        return (end.t - self.t) / 1000


class ProfileChecks(unittest.TestCase):
    def test_overlap(self):
        events = {k: Stamp(10 * i) for i, k in enumerate(prof.PARENT)}
        for group in prof.LANES:
            events.update({k: Stamp(i) for i, k in enumerate(group)})
        parent, lane = prof.intervals(events)
        self.assertEqual(sum(parent.values()), 10 * (len(prof.PARENT) - 1))
        self.assertEqual(sum(lane.values()), sum(len(g) - 1 for g in prof.LANES))
        events["rotate"].t = -1
        with self.assertRaises(RuntimeError):
            prof.intervals(events)

    def test_arms(self):
        self.assertEqual(prof.Profile.arms(False, 1), ("sdpa", "fused"))
        with self.assertRaises(ValueError):
            prof.Profile.arms(True, 1)

    def test_forward_timestamps(self):
        run = object.__new__(prof.Profile)
        run.profiled = list(range(32))
        rows = []

        def original():
            return 1

        dispatch = {"sdpa": original}

        def forward(name):
            return torch.tensor([sum(dispatch["sdpa"]() for _ in range(32))])

        with patch.object(prof, "event", Stamp):
            run.trace_forwards(dispatch, original, forward, rows.append)
        self.assertIs(dispatch["sdpa"], original)
        self.assertEqual(len(rows), 26)
        for r in rows:
            self.assertEqual(r["hook_us"], [1] * 32)
            self.assertEqual(r["forward_us"], 65)
        self.assertEqual([x["arm"] for x in rows[:4]], ["sdpa", "fused", "fused", "sdpa"])
