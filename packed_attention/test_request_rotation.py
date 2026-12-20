import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .integrated import EXPECTED
from .request_five import REPEATS
from .request_ops import ROTATIONS, B, banks, merge_banks, public_padding, value_inputs
from .request_rotation import fingerprint, require_full, summarize


class Rotation(unittest.TestCase):
    def test_selectors(self):
        self.assertEqual(ROTATIONS["all"], {p.name for p in EXPECTED})
        self.assertEqual(ROTATIONS["down"], {"down"})
        self.assertEqual(ROTATIONS["down_attention"], {"down", "pv", "qk"})
        self.assertEqual(sum(p.name == "down" for p in EXPECTED), 32)

    def test_unrotated_pv(self):
        torch.manual_seed(7)
        for t in (0, 1, 8):
            n = 128 + t
            v = torch.randn(B, n, 8, 128).bfloat16()
            parts = list(banks(t, v, v, public_padding("cpu")))
            p = torch.randn(B, 32, 1 if t else 128, n)
            if not t:
                p.masked_fill_(torch.ones(128, 128, dtype=torch.bool).triu(1), -torch.inf)
            p = p.softmax(-1)
            pieces = [p[..., i :: len(parts)] for i in range(len(parts))]
            pairs = value_inputs(pieces, parts, None)
            self.assertEqual(len(pairs), len(parts))
            outputs = []
            for (a, b), (_, _, length) in zip(pairs, parts, strict=True):
                self.assertEqual(torch.count_nonzero(a[..., length:]).item(), 0)
                outputs.append(
                    a.transpose(1, 2).float() @ b.repeat_interleave(4, 2).transpose(1, 2).float().transpose(2, 3)
                )
            y = merge_banks(outputs, None).float()
            gold = p @ v.repeat_interleave(4, 2).transpose(1, 2).float()
            self.assertLess((gold - y).norm() / gold.norm(), 0.01)
            if t:
                torch.testing.assert_close(merge_banks(outputs, True), (sum(outputs) * 0.5).bfloat16())
        self.assertRaises(ValueError, merge_banks, [], None)

    def test_fingerprint(self):
        r = SimpleNamespace(owners=torch.zeros(32, dtype=torch.uint8), hashes=torch.zeros(32, dtype=torch.uint8))
        sample = SimpleNamespace(frames=[{(1, 0): r}], logits=[torch.ones(8).bfloat16()])
        h = fingerprint(sample)
        r.hashes[0] = 1
        self.assertNotEqual(h, fingerprint(sample))
        self.assertRaises(RuntimeError, require_full, sample)
        with patch(__package__ + ".request_rotation.custom_steps", return_value=[{"routed": {}, "launches": 0}] * 9):
            self.assertRaises(RuntimeError, require_full, sample)

    def test_summary(self):
        rows = {
            arm: [dict(prefill_ms=v, decode_ms=2 * v, generate_ms=17 * v)] * REPEATS
            for arm, v in (("native", 2), ("eager", 10), ("graph", 7))
        }
        self.assertEqual(summarize(rows)["graph"]["decode_ms"]["ratio"], 3.5)
        rows["graph"].pop()
        self.assertRaises(RuntimeError, summarize, rows)
