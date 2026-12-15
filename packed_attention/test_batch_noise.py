"""Address-space, layout, CUDA graph and byte parity checks for batched noising."""

import math
import os
import struct
import unittest

import torch

from .batch_noise import _validate, noise


def fixtures(batch):
    rng = torch.Generator().manual_seed(88171)

    def codes(n):
        c = torch.randint(-127, 128, (batch, n, 1024), generator=rng, dtype=torch.int8)
        s = (torch.rand(batch, n, 128, generator=rng) * 0.06).bfloat16()
        c[:, 0].zero_()
        s[:, 0].zero_()
        s[:, 1].fill_(2**-40)
        s[:, 2].fill_(2**10)
        return c, s

    return (
        *codes(512),
        *codes(128),
        torch.empty(batch, 2048),
        torch.empty(batch, 512),
        torch.randint(0, 256, (batch, 96), generator=rng, dtype=torch.uint8),
        torch.randint(0, 256, (batch, 32), generator=rng, dtype=torch.uint8),
    )


class Layout(unittest.TestCase):
    def test_line_addresses(self):
        from blake3 import blake3
        from vllm_miner.b_prepare_cpu import _lines

        a = bytes(range(32))
        b = a[::-1]
        blocks = []
        for side, factor, count in ((0, 1, 1024), (1, 1, 1024), (0, 0, 512), (1, 0, 128)):
            key = b if factor or side else a
            lines = _lines(key, bytes((side, factor)), count)
            for row in (0, 1, count // 2, count - 1):
                msg = (side | (factor << 8) | row << 16).to_bytes(64, "little")
                d = list(blake3(msg, key=key).digest())
                values = [(-1 if x & 128 else 1) * ((x & 127) + 1) for x in d]
                r = math.isqrt(1024 * sum(x * x for x in values))
                scale = (8192 / torch.tensor(float(r)).bfloat16().float()).bfloat16()
                expected = (torch.tensor(values).float() * scale.float()).bfloat16().to(torch.float8_e4m3fn)
                self.assertTrue(torch.equal(expected.view(torch.uint8), lines[row].view(torch.uint8)))
                self.assertGreaterEqual(float(expected.float().abs().min()), 0.25)
            blocks.extend((side, factor, r) for r in range(count))
        for line, (side, factor, row) in enumerate(blocks):
            self.assertEqual(line < 2048, bool(factor))
            self.assertEqual((1024 <= line < 2048 or line >= 2560), bool(side))
            self.assertEqual(row, line % 1024 if factor else line - (2560 if side else 2048))
            self.assertEqual(
                struct.pack("<BBI", side, factor, row)[:4],
                (side | factor << 8 | row << 16).to_bytes(4, "little"),
            )
        self.assertEqual(len(blocks), 21 * 128)

    def test_mma_scatter(self):
        positions = set()
        written = set()
        for tid in range(128):
            lane = tid % 32
            for i in range(32):
                col = tid // 32 * 16 + lane // 4 + 8 * ((i // 2) % 2)
                row = 8 * (i // 4) + 2 * (lane % 4) + (i % 2)
                positions.add((row, col))
            for i in range(8):
                written.update((tid // 16 + i * 8, (tid % 16) * 4 + x) for x in range(4))
        self.assertEqual(positions, written)
        self.assertEqual(len(written), 4096)

    def test_shapes(self):
        args = fixtures(2)
        _validate(args)
        for i in range(8):
            broken = list(args)
            broken[i] = broken[i][:1]
            with self.assertRaises(ValueError):
                _validate(broken)
        with self.assertRaises(ValueError):
            noise(*args)


def reference(inputs):
    from pearl_gemm import (
        LABEL_F1,
        LABEL_F2,
        NoisyQuantConfig,
        noise_lines,
        noisy_quant,
        noisy_quant_b,
    )

    from .hopper import Ready

    def empty(*size, dtype=torch.bfloat16):
        return torch.empty(*size, dtype=dtype, device=inputs[0].device)

    fp8 = torch.float8_e4m3fn
    entries = []
    for ac, asc, bc, bs, ast, bst, ak, bk in zip(*inputs, strict=True):
        f1t, f2t = empty(1024, 32, dtype=fp8), empty(1024, 32, dtype=fp8)
        noise_lines(bk, LABEL_F1, f1t)
        noise_lines(bk, LABEL_F2, f2t)
        f1, f2 = f1t.t().contiguous(), f2t.t().contiguous()
        alpha, gamma = empty(512), empty(128)
        x, y = empty(512, 1024, dtype=fp8), empty(128, 1024, dtype=fp8)
        ap, bp = empty(512, 64), empty(128, 64)
        noisy_quant_b(
            bc,
            bs,
            bk,
            bst,
            f2t.view(torch.int8),
            f1,
            gamma,
            empty(128),
            empty(128, 32, dtype=fp8),
            y,
            bp,
            empty(32, 32, dtype=torch.float32),
        )
        noisy_quant(
            ac,
            asc,
            ak[32:64],
            ast,
            f1t.view(torch.int8),
            f2,
            alpha,
            empty(512),
            empty(512, 32, dtype=fp8),
            x,
            ap,
            config=NoisyQuantConfig(noise_rows=16),
        )
        entries.append((x, y, ap[:, :32], -bp[:, 32:], alpha, gamma, f1, f2, ak[64:]))
    return Ready(*(torch.stack(x) for x in zip(*entries, strict=True)))


@unittest.skipUnless(os.environ.get("PACKED_BATCH_NOISE_TEST") == "1", "explicit GPU opt-in")
class GpuNoise(unittest.TestCase):
    def test_byte_parity(self):
        from vllm_miner.runtime import apply_cutlass_46_compat

        from .exact_stats import exact_stats
        from .prep_ab import same

        apply_cutlass_46_compat()
        args = tuple(x.cuda() for x in fixtures(3))
        for off in (0, 2):
            exact_stats(args[off].flatten(0, 1), args[off + 1].flatten(0, 1), args[4 + off // 2])
        noise(*args)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            got = noise(*args)
        for idx in (None, 6, 7):
            if idx is not None:
                # Changing A or B keys in just one request tests request indexing
                # and dynamic reads of both key spaces in the captured graph.
                args[idx][1].bitwise_xor_(105)
            g.replay()
            expected = reference(args)
            for name, x in vars(expected).items():
                y = getattr(got, name)
                self.assertTrue(y.is_contiguous())
                if not torch.equal(x.view(torch.uint8), y.view(torch.uint8)):
                    bad = x.view(torch.uint8) != y.view(torch.uint8)
                    loc = tuple(bad.nonzero()[0].tolist())
                    self.fail(
                        f"batch noise {name}: {int(bad.sum())} bytes differ, first {loc}: "
                        f"expected {int(x.view(torch.uint8)[loc])} got {int(y.view(torch.uint8)[loc])}"
                    )
                same(x, y, name)
