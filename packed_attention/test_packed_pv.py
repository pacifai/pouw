"""Check PV with the independent CPU FP8 simulator and the upstream verifier."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import torch

from . import parallel_audit
from .benchmark import readout, softmax
from .hopper import hadamard_pair, recover
from .packed_pv import balance_time, check_tiles, pv_operands
from .test_hopper import simulate


class PackedPV(unittest.TestCase):
    def test_token_balance_preserves_grouped_readout(self):
        generator = torch.Generator().manual_seed(222)
        p = softmax(torch.randn((2, 32, 128, 128), generator=generator))
        v = torch.randn((2, 128, 8, 128), generator=generator).bfloat16()
        v[:, 0, ::2] *= 64
        v[:, 3, 1::2] /= 32
        v[:, 5, 0] = 0
        a, b = balance_time(p, v)
        self.assertTrue(torch.equal(readout(p, v), readout(a, b)))
        self.assertTrue(torch.equal(a == 0, p == 0))
        self.assertLess(b[:, 0].float().square().mean().item(), 2.0)

    def test_suffix_sensitivity(self):
        self.enterContext(patch("packed_attention.packed_pv.BALANCE_TIME", False))
        generator = torch.Generator().manual_seed(21)
        prob = softmax(torch.randn((1, 32, 128, 128), generator=generator) * 11)
        v = torch.randn((1, 128, 8, 128), generator=generator).bfloat16()
        w = v.clone()
        w[:, 64:] = torch.randn((1, 64, 8, 128), generator=generator).bfloat16()

        def outputs(val):
            expected = readout(prob, val)
            a, b = pv_operands(prob, val, hadamard_pair(211, 212).bfloat16())
            rotated = readout(a.transpose(1, 2).contiguous(), b.permute(0, 3, 2, 1))
            with patch("pouw.upstream.job_header.os.urandom", np.random.default_rng(45).bytes):
                _, p, windows, *_ = simulate(a, b, True)
            out = recover(p.ready, windows, p.sa, p.sb)
            return [t[:, :, :64].float() for t in (expected, rotated, out)]

        x, y = outputs(v), outputs(w)
        changes = [float((a - b).norm() / x[0].norm()) for a, b in zip(x, y, strict=True)]
        print("Relative prefix change for BF16, rotated BF16 and recovered FP8 PV", changes)
        self.assertEqual(changes[0], 0)
        self.assertTrue(all(np.isfinite(changes)))

    def test_product_and_every_channel(self):
        self.enterContext(patch("pouw.upstream.job_header.os.urandom", np.random.default_rng(45).bytes))
        generator = torch.Generator().manual_seed(21)
        prob = softmax(torch.randn((1, 32, 128, 128), generator=generator) * 11)
        v = torch.randn((1, 128, 8, 128), generator=generator).bfloat16()
        a, b = pv_operands(prob, v, hadamard_pair(211, 212).bfloat16())
        expected = readout(prob, v).float()
        rotated = readout(a.transpose(1, 2).contiguous(), b.permute(0, 3, 2, 1)).float()
        self.assertLess((rotated - expected).norm() / expected.norm(), 0.01)
        pipe, p, windows, total, hashes = simulate(a, b, True)
        actual = recover(p.ready, windows, p.sa, p.sb).float()
        self.assertLess((actual - expected).norm() / expected.norm(), 0.13)
        executor = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.enterContext(patch.object(parallel_audit, "_pool", return_value=(executor, 12)))
        result = parallel_audit.audit(pipe, p, total, hashes, 128, 128)
        self.assertEqual(check_tiles("pv", result, 1), 256)
        # The last half of the very first query has real value channels.
        hashes[0, 0, 1, 0] ^= 1
        with self.assertRaises(RuntimeError):
            parallel_audit.audit(pipe, p, total, hashes, 128, 128)

    def test_incomplete_rectangle_is_fatal(self):
        record = dict(tiles_checked=256, matched_admissible=255, rejected=1, mismatched_tiles=0, reused_tiles=0)
        with self.assertRaises(RuntimeError):
            check_tiles("pv", record, 1)
        with self.assertRaises(RuntimeError):
            check_tiles("pv", {**record, "tiles_checked": 192, "matched_admissible": 192, "rejected": 0}, 1)
