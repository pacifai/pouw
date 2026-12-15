import unittest
from types import SimpleNamespace

import torch

from pouw.upstream.attention_dynamic import DynamicPearlMatmul
from pouw.upstream.attention_reference import Product


class FakeRuntime:
    def __init__(self, fail=None, winner=True):
        self.calls = []
        self.fail = fail
        self.winner = winner
        self.owned = []

    def step(self, name):
        self.calls.append(name)
        if name == self.fail:
            raise RuntimeError(name)

    def validate(self, product, a, b):
        self.step("validate")

    def prepare(self, job, b):
        self.step("prepare")
        snapshot = b.clone()
        self.owned.append(snapshot)
        return SimpleNamespace(job=job, codes=snapshot)

    def launch(self, prepared, a, tag):
        self.step("launch")
        return SimpleNamespace(output=a @ prepared.codes.T, tag=tag)

    def finish(self, product, prepared, launch):
        self.step("finish")
        return SimpleNamespace(job=prepared.job, b=prepared.codes, accepted_credit=0) if self.winner else None

    def fence(self, a):
        self.calls.append("fence")


class DynamicCallbackTests(unittest.TestCase):
    def setUp(self):
        self.product = Product("qk", 0, 0, 4, 4, 64, 1024, 128)
        self.a = torch.ones(4, 1024)
        self.b = torch.ones(64, 1024)

    def test_actual_output_and_owned_dynamic_context(self):
        runtime, received = FakeRuntime(), []
        jobs = iter(["first", "second"])
        callback = DynamicPearlMatmul(lambda: next(jobs), received.append, runtime=runtime)
        first = callback(self.product, self.a, self.b)
        self.b.fill_(2)
        second = callback(self.product, self.a, self.b)
        torch.testing.assert_close(second, first * 2)
        self.assertEqual(received[0].job, "first")
        self.assertEqual(received[1].job, "second")
        self.assertTrue(torch.equal(received[0].b, torch.ones_like(self.b)))
        self.assertTrue(all(r.accepted_credit == 0 for r in received))

    def test_no_winner_still_returns_real_kernel_result(self):
        runtime, received = FakeRuntime(winner=False), []
        callback = DynamicPearlMatmul(lambda: "job", received.append, runtime=runtime)
        torch.testing.assert_close(callback(self.product, self.a, self.b), self.a @ self.b.T)
        self.assertEqual(received, [])

    def test_failures_fence_then_stop_without_fallback(self):
        for stage in ["prepare", "launch", "finish"]:
            with self.subTest(stage=stage):
                runtime = FakeRuntime(fail=stage)
                callback = DynamicPearlMatmul(lambda: "job", lambda r: None, runtime=runtime)
                with self.assertRaisesRegex(RuntimeError, stage):
                    callback(self.product, self.a, self.b)
                self.assertEqual(runtime.calls[-1], "fence")
                calls = list(runtime.calls)
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    callback(self.product, self.a, self.b)
                self.assertEqual(runtime.calls, calls)

    def test_missing_job_refuses_uncovered_work(self):
        runtime = FakeRuntime()
        callback = DynamicPearlMatmul(lambda: None, lambda r: None, runtime=runtime)
        with self.assertRaisesRegex(RuntimeError, "no fresh verifier job"):
            callback(self.product, self.a, self.b)
        self.assertEqual(runtime.calls, ["validate"])

    def test_receipt_sink_failure_is_fenced(self):
        runtime = FakeRuntime()

        def failed_sink(receipt):
            raise RuntimeError("sink")

        callback = DynamicPearlMatmul(lambda: "job", failed_sink, runtime=runtime)
        with self.assertRaisesRegex(RuntimeError, "sink"):
            callback(self.product, self.a, self.b)
        self.assertEqual(runtime.calls[-1], "fence")

    def test_wrong_shape_is_rejected_before_runtime(self):
        runtime = FakeRuntime()
        callback = DynamicPearlMatmul(lambda: "job", lambda r: None, runtime=runtime)
        with self.assertRaises(ValueError):
            callback(self.product, self.a[:1], self.b)
        self.assertEqual(runtime.calls, [])


if __name__ == "__main__":
    unittest.main()
