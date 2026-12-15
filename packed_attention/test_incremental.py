"""CPU checks against the same pinned Pearl verifier used in the GPU audit."""

import unittest

import torch

from .benchmark import native_qk, readout, softmax
from .cache_ab import coverage
from .incremental import pad_tail
from .parallel_audit import audit
from .test_hopper import simulate


class Incremental(unittest.TestCase):
    def test_partial_accounting(self):
        torch.manual_seed(711)
        q, k = torch.randn(1, 1, 32, 128).bfloat16(), torch.randn(1, 64, 8, 128).bfloat16()
        pipe, p, _, total, hashes = simulate(q, k, True)
        for live in (1, 61, 64):
            result = audit(pipe, p, total, hashes, 1, 64, valid_length=live)
            counts = coverage([result], live * 4096)
            self.assertEqual(counts["tiles_checked"], 1)
            self.assertEqual(counts["matched_causal_qk_macs"], result["matched_admissible"] * live * 4096)
            with self.assertRaisesRegex(RuntimeError, "missing"):
                coverage([result], (live + 1) * 4096)
        for bad in (0, 65):
            with self.assertRaisesRegex(ValueError, "padding"):
                audit(pipe, p, total, hashes, 1, 64, valid_length=bad)

    def test_common_center(self):
        torch.manual_seed(712)
        q = torch.randn(2, 1, 32, 128)
        for n in (128, 2048):
            k = torch.randn(2, n, 8, 128)
            v = torch.randn_like(k)
            cut = n - 64
            center = k[:, :cut].mean(1, keepdim=True)
            for live in (cut + 1, n - 1, n):
                x, y = pad_tail(k[:, :live], v[:, :live], n)
                a = native_qk(q, x[:, :cut] - center)
                b = native_qk(q, x[:, cut:] - center)
                scores = torch.cat([a, b], -1)
                scores[..., live:] = -torch.inf
                ref = readout(softmax(native_qk(q, k[:, :live])), v[:, :live])
                torch.testing.assert_close(readout(softmax(scores), y), ref, atol=1e-6, rtol=1e-5)
            with self.assertRaises(ValueError):
                pad_tail(k[:, :cut], v[:, :cut], n)
            with self.assertRaises(ValueError):
                pad_tail(k, v, n - 64)
