import unittest
from itertools import pairwise

import torch

from .request_cuda import _CUDA
from .request_profile import ARMS, FIELDS, SCHEDULE, aggregate, inputs, summarize


class Profile(unittest.TestCase):
    def test_pipeline(self):
        # The mul, reduction, fold and hash must remain byte-identical source.
        kernel = _CUDA.split("__global__ void dense_kernel")[1].split("std::vector<T> dense(")[0]
        other = _CUDA.split("__global__ void pipeline_kernel")[1].split("std::vector<T> pipeline(")[0]
        self.assertEqual(kernel[kernel.index("fence.proxy.async") :], other[other.index("fence.proxy.async") :])
        self.assertIn("cp.async.wait_group 1", other)
        self.assertIn("fetch_pair(storage+16384*((head+1)&1)", other)
        self.assertEqual(other.count("cp.async.commit_group;"), 2)

    def test_intervals(self):
        class Stamp(float):
            def elapsed_time(self, other):
                return other - self

        marks = [
            ("o", "start", Stamp(1)),
            ("o", "rescale", Stamp(4)),
            ("pv", "start", Stamp(29)),
            ("pv", "noise", Stamp(31)),
            ("pv", "correction", Stamp(33)),
        ]
        n, ms = aggregate(marks)
        self.assertEqual(sum(n.values()), 3)
        self.assertEqual(ms, {"o.rescale": 3, "pv.noise": 2, "pv.correction": 2})
        self.assertRaises(ValueError, aggregate, marks + [("o", "correction", Stamp(31))])

    def test_schedule(self):
        for column in zip(*SCHEDULE):
            self.assertCountEqual(column, ARMS)
        self.assertEqual(len({x for order in SCHEDULE for x in pairwise(order)}), 12)
        samples = [{k: dict.fromkeys(FIELDS, i * x) for i, k in enumerate(ARMS, 1)} for x in (1, 2, 3)]
        self.assertEqual(summarize(samples)["decode_ms"]["relative_to_native"]["graph"], 3)

    def test_input_binding(self):
        module = torch.nn.Identity()
        inputs({0: module, 1: None}, {0: module, 1: None})
        self.assertRaises(RuntimeError, inputs, {0: module}, {0: torch.nn.Identity()})
        self.assertRaises(RuntimeError, inputs, {0: module}, {0: module, "slots": None})
        self.assertRaises(RuntimeError, inputs, {0: torch.zeros(1)}, {0: torch.zeros(2)})
