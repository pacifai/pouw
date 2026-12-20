"""Hopper regression for independent rounding of the BF16 correction."""

import os
import unittest

import torch

from .hopper import recover
from .request_attention import fused_recover
from .test_fused_projections import fixture


@unittest.skipUnless(os.environ.get("PACKED_PROJECTIONS_GPU_TEST") == "1", "explicit GPU opt-in")
class Recovery(unittest.TestCase):
    def test_recovery_after_dot(self):
        for m in (512, 4):
            g = torch.Generator(device="cuda").manual_seed(503)
            p = fixture(16, "cuda", 4)
            p.f1, p.f2 = [f.transpose(1, 2).contiguous().transpose(1, 2) for f in (p.f1, p.f2)]
            p.x = p.x[:, :m].contiguous()
            p.u = p.u[:, :m].contiguous()
            p.alpha = torch.randn(16, m, device="cuda", generator=g).abs().add_(1).bfloat16()
            p.gamma = torch.randn(16, 128, device="cuda", generator=g).abs().add_(1).bfloat16()
            w = torch.randn(16, 8, m, 128, device="cuda", generator=g)
            sa, sb = [torch.ones(16, t, 8, device="cuda").transpose(1, 2) for t in (m, 128)]
            expected = recover(p, w, sa, sb)
            actual = fused_recover(p, w, sa, sb)
            self.assertTrue(torch.equal(expected.contiguous().view(torch.uint8), actual.view(torch.uint8)))
