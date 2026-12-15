"""Integer-frame RMS checks against the pinned CPU proof implementation."""

import math
import os
import unittest

import torch


def grid(s, emax):
    if not s:
        return (127 - 32) << 7
    p = (s.bit_length() - 1 + emax - 295) // 2
    if p < -32:
        return (127 - 32) << 7
    shift = 2 * p - emax + 281
    m = math.isqrt(s >> shift)
    mid = (2 * m + 1) ** 2 << (shift - 2)
    m += int(s > mid or (s == mid and m % 2))
    return (((p + 126) << 7) + m + 2) & ~3


def fixtures():
    gen = torch.Generator().manual_seed(61214)
    codes = torch.randint(-128, 128, (1027, 1024), dtype=torch.int8, generator=gen)
    scalebits = torch.randint(1, 144 << 7, (len(codes), 128), dtype=torch.int16, generator=gen)
    scales = scalebits.view(torch.bfloat16)
    scales[::3, ::2].neg_()
    codes[0].zero_()
    scales[1].zero_()
    scales[2].fill_(2**-133)
    codes[3].fill_(-128)
    codes[4, 8:].zero_()
    scales[4, 0] = 2**-7
    scales[4, 1:] = 2**40
    # Exact BF16 half-way points with +/- one in the sum of squares.
    # A row with constant absolute value a*scale, a odd and a*scale at
    # 129.5, 133.5, ... exercises a grid crossing after round-to-nearest.
    for i, a in enumerate([37, 89, 55, 47, 61, 67, 73, 79]):
        base = 5 + 3 * i
        codes[base : base + 3].fill_(a)
        scales[base : base + 3].fill_(3.5)
        codes[base, 0] -= 1
        codes[base + 2, 0] += 1
    return codes, scales


def oracle(codes, scales):
    from miner_base.prequant import PrequantMatrix
    from vllm_miner import b_prepare_cpu as bp

    norms = bp.exact_row_norms(PrequantMatrix(codes, scales))
    return norms.l2.flatten().float().clamp_min(2**-32), norms.linf.flatten().float()


class Canonical(unittest.TestCase):
    def test_integer_frame(self):
        c, scales = fixtures()
        expected, _ = oracle(c, scales)
        a = c.to(torch.long).view(-1, 128, 8)
        s = scales.view(torch.int16).long() & 32767
        exp = (s >> 7).clamp_min(1) * 2
        sig = (s & 127) + (s >= 128).long() * 128
        p = sig.square() * a.square().sum(-1)
        e = (exp * (p > 0)).amax(-1)
        sums = ((p << 17) >> (e[:, None] - exp).clamp(0, 63)).sum(-1)
        bits = [grid(x, y) for x, y in zip(sums.tolist(), e.tolist(), strict=True)]
        self.assertEqual(bits, expected.bfloat16().view(torch.int16).tolist())

    def test_midpoint(self):
        for m in range(129, 256, 4):
            # p=0, emax=254, d=27. Every lower mantissa here is odd.
            mid = (2 * m + 1) ** 2 << 25
            self.assertEqual(grid(mid - 1, 254) + 4, grid(mid, 254))
            self.assertEqual(grid(mid, 254), grid(mid + 1, 254))


@unittest.skipUnless(os.environ.get("PACKED_EXACT_TEST") == "1", "explicit GPU opt-in")
class GpuStats(unittest.TestCase):
    def test_stats_replay(self):
        from .exact_stats import exact_stats

        codes, scales = fixtures()
        a, b = codes.cuda(), scales.cuda()
        stats = torch.empty(len(codes), 4, device="cuda")
        exact_stats(a, b, stats)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            exact_stats(a, b, stats)
        for c, s in ((codes, scales), (codes.flip(0), scales.flip(0))):
            a.copy_(c)
            b.copy_(s)
            stats.fill_(float("nan"))
            g.replay()
            l2, peak = oracle(c, s)
            raw = stats.cpu()
            self.assertTrue(torch.equal((raw[:, 0] / 1024).sqrt(), l2))
            self.assertTrue(torch.equal(raw[:, 1].bfloat16().float(), peak))
            self.assertFalse(raw[:, 2:].any())
