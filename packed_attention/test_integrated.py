"""Negative controls for the batch-16 prefill manifest."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch
from miner_base.protocol import Device
from vllm_miner.mining_config import effective_work_per_matmul

from .causality import drift, interventions
from .dense_basis import rotate
from .integrated import DENSE, EXPECTED, TOTAL, Dense, Prefill, coverage, diagnostic_job, summarize


class Coverage(unittest.TestCase):
    def test_dense_rotation(self):
        generator = torch.Generator().manual_seed(89)
        for k in (4096, 14336):
            a, b = (torch.randn(n, k, generator=generator) for n in (7, 21))
            ref = a @ b.T
            for dtype, tolerance in ((torch.float32, 0.00001), (torch.bfloat16, 0.012)):
                x = rotate(a.to(dtype), weight=False)
                y = rotate(b.to(dtype), weight=True)
                self.assertTrue(x.is_contiguous() and y.is_contiguous())
                self.assertLess((x.float() @ y.float().T - ref).norm() / ref.norm(), tolerance)
        with self.assertRaises(ValueError):
            rotate(torch.ones(2, 8192), weight=True)

    def test_logit_drift(self):
        left = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        right = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
        same = drift(left, left)
        self.assertEqual((same["top1_changes"], same["mean_tv"], same["rms"]), (0, 0, 0))
        diff = drift(left, right)
        self.assertEqual((diff["top1_changes"], diff["positions"], diff["boundary_top1_changes"]), (1, 2, 1))
        self.assertAlmostEqual(diff["mean_tv"], 0.23105858)
        self.assertAlmostEqual(diff["mean_kl_nats"], 0.23105858)

    def test_interventions(self):
        x = torch.arange(2048).view(16, 128)
        changes = {}
        for name, y, b, t in interventions(x):
            self.assertTrue(torch.equal(x[:b, :t], y[:b, :t]))
            changes[name] = int((x != y).sum())
        self.assertEqual(changes, dict(half=1024, last=16, peer=128))

    def test_paired_overhead(self):
        samples = [
            dict(native_ms=10, protected_ms=14, with_dense_handoff_ms=15),
            dict(native_ms=20, protected_ms=22, with_dense_handoff_ms=26),
        ]
        result = summarize(samples)
        self.assertAlmostEqual(result["protected_overhead_pct"], 25)
        self.assertAlmostEqual(result["with_dense_handoff_overhead_pct"], 40)
        with self.assertRaises(ValueError):
            summarize(samples[:1])

    def test_model_wiring(self):
        # The meta backend checks the full layer loop without allocating model weights.
        def bf(*shape):
            return torch.empty(*shape, device="meta", dtype=torch.bfloat16)

        class MetaBlock:
            def __init__(self, p):
                self.p = p

            def __call__(self, x):
                if x.shape != (16, 128, self.p.k):
                    raise ValueError("bad projection input")
                return bf(16, 128, self.p.n), self.p

        def attention(q, k, v):
            self.assertEqual(q.shape, (16, 128, 32, 128))
            self.assertEqual(k.shape, (16, 128, 8, 128))
            self.assertEqual(k.shape, v.shape)
            rec = (bf(16, 512, 1024), bf(16, 128, 1024), bf(16, 32), bf(16, 512, 128), bf(16, 128, 2, 32))
            return q, rec, rec

        bench = object.__new__(Prefill)
        layer = SimpleNamespace(input_layernorm=torch.nn.Identity(), post_attention_layernorm=torch.nn.Identity())
        model = SimpleNamespace(
            layers=[layer] * 32, norm=torch.nn.Identity(), embed_tokens=lambda ids: bf(*ids.shape, 4096)
        )
        bench.model = SimpleNamespace(model=model)
        bench.fold = SimpleNamespace(table=bf(128, 128, 128))
        bench.blocks = {(p.layer, p.name): MetaBlock(p) for p in DENSE}
        bench.attention = attention
        ids = torch.empty(16, 128, device="meta", dtype=torch.long)
        logits, launches, records = bench.forward(ids)
        self.assertEqual(logits.shape, (16, 128, 128256))
        self.assertEqual(tuple(p for _, p in launches), DENSE)
        self.assertEqual(len(records), 64)
        model.layers.pop()
        with self.assertRaisesRegex(RuntimeError, "missing"):
            bench.forward(ids)

    def test_plan(self):
        c = coverage(EXPECTED)
        self.assertEqual(sum(c.values()), TOTAL)
        self.assertEqual(c["head"], 1075889307648)
        self.assertEqual(c["qk"], 17314086912)
        self.assertEqual(c["pv"], c["qk"])
        self.assertEqual(len(DENSE), 136)
        self.assertEqual(len(set(EXPECTED)), len(EXPECTED))
        for p in DENSE:
            self.assertEqual(effective_work_per_matmul(p.m, p.n, p.k, device=Device.HOPPER), p.useful)
        for i in range(len(EXPECTED)):
            with self.assertRaises(RuntimeError):
                coverage(EXPECTED[:i] + EXPECTED[i + 1 :])
            with self.assertRaises(RuntimeError):
                coverage(EXPECTED[:i] + (EXPECTED[i - 1],) + EXPECTED[i + 1 :])
        with self.assertRaises(RuntimeError):
            coverage((*EXPECTED[:-1], replace(EXPECTED[-1], n=1)))

    def test_missing_snapshot(self):
        job, (_, header) = diagnostic_job()
        self.assertEqual(header.raw, job.incomplete_header_bytes)
        block = object.__new__(Dense)
        block.p = DENSE[0]
        block.prepared = SimpleNamespace()
        launch = SimpleNamespace(signal=SimpleNamespace(take_owned_hit=lambda owner: None))
        with self.assertRaisesRegex(RuntimeError, "missing owned"):
            block.collect(launch, bytes(32))

    def test_invalid_batch(self):
        block = object.__new__(Dense)
        block.p = DENSE[0]
        with self.assertRaises(ValueError):
            block(torch.empty(15, 128, 4096, device="meta"))
