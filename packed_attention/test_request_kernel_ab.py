import ast
import os
import unittest
from pathlib import Path

import torch

from .fused_pack import prepare
from .fused_projections import _validate
from .request_five import REPEATS
from .request_kernel_ab import ARMS, FIELDS, SHAPES, statistics
from .request_ops import check_same
from .request_sm90 import adapt, shape
from .test_fused_projections import fixture


class Kernels(unittest.TestCase):
    def test_key_map(self):
        self.assertEqual(len(SHAPES), 10)
        for m, n, k in SHAPES:
            tm, tn = shape(m, n, k)
            self.assertEqual(m % tm, 0)
            self.assertEqual(n % tn, 0)
            self.assertEqual([i // (m // 64) for i in range(m // 4)], [j for j in range(16) for _ in range(m // 64)])
            self.assertEqual((m // 4) * (n // 64) * 8 * 4, m * n // 8)
        for bad in [(128, 128, 4096), (64, 127, 4096), (2048, 128, 128)]:
            self.assertRaises(ValueError, shape, *bad)

    def test_source(self):
        root = Path(os.environ.get("PEARL_GEMM_SOURCE", "miner/pearl-gemm/src/pearl_gemm/mixed_gemm"))
        if not root.exists():
            self.skipTest("set PEARL_GEMM_SOURCE for the upstream kernel check")
        common, sm = adapt(root).values()
        for src in (common, sm):
            ast.parse(src)
        self.assertIn("mRecord[offset + i] = digest[i]", common)
        self.assertNotIn("self._publish_hit(", common)
        self.assertIn("tile_row // (self.problem_m // 64)", common)
        self.assertIn("acc.load() + correction.load()", sm)
        self.assertLess(sm.index("self._stage_lottery_messages"), sm.index("self._issue_peel("))
        self.assertNotIn("rcp_approx", sm)

    def test_decode_layout(self):
        p = fixture(2, "cpu", 0)
        p.x = p.x[:, :4].contiguous()
        p.u = p.u[:, :4].contiguous()
        for name in ("f1", "f2"):
            setattr(p, name, getattr(p, name).transpose(1, 2).contiguous().transpose(1, 2))
        self.assertEqual(_validate(p, request=True), 2)
        self.assertRaises(ValueError, _validate, p)
        p.f1 = p.f1.contiguous()
        self.assertRaises(ValueError, _validate, p, request=True)
        q = torch.zeros(2, 1, 32, 128, dtype=torch.bfloat16)
        k = torch.zeros(2, 128, 8, 128, dtype=torch.bfloat16)
        self.assertRaises(ValueError, prepare, q, k)
        self.assertRaises(RuntimeError, prepare, q, k, allow_decode=True)
        for m in (4, 512):
            offsets = sorted((4 * h + i % 4) * (m // 4) + i // 4 for i in range(m) for h in range(8))
            self.assertEqual(offsets, list(range(8 * m)))

    def test_equivalence(self):
        x = torch.zeros(10)
        y = x.clone()
        check_same(x, y, "ok")
        y[2] = -0.0
        self.assertRaises(RuntimeError, check_same, x, y, "zero")
        self.assertRaises(RuntimeError, check_same, x, x.bfloat16(), "type")

    def test_statistics(self):
        def sample(ms):
            return {k: ms for k in FIELDS}

        data = {a: [dict(native=sample(2), graph=sample(10 - i)) for _ in range(REPEATS)] for i, a in enumerate(ARMS)}
        s = statistics(data)
        self.assertEqual(s["arms"]["both"]["ratio"]["prefill_ms"], 3.5)
        self.assertEqual(s["arms"]["both"]["relative_to_original"]["decode_ms"], 0.7)
        data["original"].pop()
        self.assertRaises(RuntimeError, statistics, data)
