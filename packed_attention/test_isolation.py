import unittest

import numpy as np
import torch

from .hopper import hadamard_pair
from .integrated import diagnostic_job
from .isolated import child, operands, prefix_indices, public_padding, source, value_args, winner
from .isolation_ab import assert_transcript, timings


class IsolatedTests(unittest.TestCase):
    def test_headers(self):
        master = diagnostic_job()[1][1]
        a = child(master, 0, 0)
        self.assertEqual(a, child(master, 0, 0))
        self.assertEqual(a.raw[:36] + a.raw[68:], master.raw[:36] + master.raw[68:])
        self.assertEqual(len({child(master, j, i).raw for j in (0, 1, 199) for i in (0, 1, 128, 2047)}), 12)
        for coords in ((-1, 0), (200, 0), (0, 2048), (0, -1)):
            self.assertRaises(ValueError, child, master, *coords)

    def test_causal_operands(self):
        torch.manual_seed(291)
        x = [torch.randn(2, 128, h, 128, dtype=torch.bfloat16) for h in (32, 8, 8)]
        idx = prefix_indices("cpu")
        part = slice(0, 65)
        visible = operands(source(*x), idx, part)
        fixed = operands(source(*x), idx, part, public_padding("cpu"))
        mask = fixed[-1]
        self.assertTrue(torch.equal(fixed[1][~mask], visible[1][~mask]))
        self.assertTrue(torch.equal(fixed[1][mask], public_padding("cpu").expand_as(fixed[1])[mask]))
        for t in x:
            t[1].zero_()
            t[0, 65:].fill_(4)
        actual = operands(source(*x), idx, part)
        padded = operands(source(*x), idx, part, public_padding("cpu"))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(fixed, padded, strict=True)))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(visible, actual, strict=True)))
        q, k, v, s, mask = visible
        self.assertEqual(mask[0].sum().item(), 127)
        self.assertTrue(torch.equal(k[0], x[1][0, 0].expand_as(k[0])))

        def gqa(z):
            return z.repeat_interleave(4, 2).transpose(1, 2).float()

        scores = q.transpose(1, 2).float() @ gqa(k).transpose(-1, -2)
        basis = hadamard_pair(211, 212).bfloat16()
        a, b = value_args(scores.clone(), v, s, mask, basis)
        y = a.transpose(1, 2).float() @ gqa(b).transpose(-1, -2)
        full_scores = x[0][:1].transpose(1, 2).float() @ gqa(x[1][:1]).transpose(-1, -2)
        p = (full_scores[:, :, :65] * 128**-0.5).masked_fill(mask[None, None], -torch.inf).softmax(-1)
        ref = (p @ gqa(x[2][:1])).transpose(0, 2)
        self.assertLess((y - ref).norm() / ref.norm(), 0.02)

    def test_fail_closed(self):
        a = {0: (torch.zeros(2048, 32), torch.zeros(2048, 2, 32))}
        b = {0: tuple(z.clone() for z in a[0])}
        b[0][-1][127, 1, 31] = 1
        assert_transcript(a, b, 16, 127)
        self.assertRaises(RuntimeError, assert_transcript, a, b)
        self.assertRaises(RuntimeError, assert_transcript, a, {})
        d = np.full((16, 5, 32), 255, dtype=np.uint8)
        self.assertRaises(RuntimeError, winner, d, bytes(32))
        d[11, 2] = 0
        self.assertEqual(winner(d, bytes(32)), (11, 2))
        self.assertEqual(timings([{"native": 10, "A": 20, "B": 80}])["ratios"]["B_over_A"], 4)
