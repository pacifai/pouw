"""Byte-level controls for the fused folded-prefill operand preparation."""

import os
import unittest

import torch

from .fused_pack import prepare
from .hopper import pack, quantize


def inputs(batch, device):
    gen = torch.Generator(device=device).manual_seed(137)

    def make(heads):
        # Position-major storage as returned by the folded position maps.
        x = torch.randn(128, batch, heads, 128, device=device, generator=gen).bfloat16()
        x[:8].zero_()
        # Include signed zero, floored and saturated balancing exponents, and
        # power-of-two impulses giving exact ties in rounded log2(RMS).
        x[0, ..., 0] = -0.0
        for i, power in enumerate((-100, -24, 0, 4, 5, 20, 38), 1):
            x[i, ..., 0] = 2.0**power
        x[8, ..., :8] = torch.tensor([127, -126, 1.5, -1.5, 2.5, -2.5, -0.5, 0.5], dtype=x.dtype, device=device)
        return x.transpose(0, 1)

    return make(32), make(8)


def same(lhs, rhs, name):
    if lhs.shape != rhs.shape or lhs.dtype != rhs.dtype:
        raise AssertionError(f"{name}: shape/dtype mismatch")
    x, y = (t.contiguous().view(torch.uint8) for t in (lhs, rhs))
    if not torch.equal(x, y):
        changed = x != y
        index = changed.nonzero()[0].tolist()
        raise AssertionError(f"{name}: {int(changed.sum())} different bytes, first at {index}")


def reference(q, k):
    a, b, sa, sb = pack(q, k)
    ac, asc = (x.unflatten(0, (len(q), 512)) for x in quantize(a.flatten(0, 1)))
    bc, bs = (x.unflatten(0, (len(q), 128)) for x in quantize(b.flatten(0, 1)))
    return a, b, sa, sb, ac, asc, bc, bs


def check(actual, expected):
    for x, y, name in zip(actual, expected, ("a", "b", "sa", "sb", "ac", "asc", "bc", "bs"), strict=True):
        same(x, y, name)


class Layout(unittest.TestCase):
    def test_head_mapping_and_rounding(self):
        from pouw.upstream import EncodedMatrix

        q, k = inputs(2, "cpu")
        a, b, sa, sb = pack(q, k)
        for x, packed, balance, heads in ((q, a, sa, 32), (k, b, sb, 8)):
            index = torch.arange(128 * heads)
            token = index // heads
            h = (index & 7) * 4 + ((index >> 3) & 3) if heads == 32 else index & 7
            dst = x[:, token, h]
            # Four consecutive FP32 squares per lane then a warp reduction.
            squares = dst.float().square().unflatten(-1, (32, 4))
            s = squares[..., 0]
            for j in (1, 2, 3):
                s = s + squares[..., j]
            for d in (16, 8, 4, 2, 1):
                s = s[..., :d] + s[..., d:]
            e = (0.5 * (s / 128).clamp(2**-60, 2**60).log2()).round()
            balanced = (dst.float() * (-e).exp2()).bfloat16().reshape_as(packed)
            same(balanced, packed, "balanced")
            same(e.exp2().reshape(len(x), -1, 8).transpose(1, 2), balance, "power")
            blocks = balanced.float().unflatten(-1, (128, 8))
            maximum = blocks.abs().amax(-1).clamp_min(2**-100)
            scales = (maximum / 127).bfloat16()
            codes = (blocks * scales.float().reciprocal()[..., None]).round().clamp(-127, 127)
            oracle = EncodedMatrix.encode(packed.flatten(0, 1)).planes()
            same(codes.reshape_as(oracle[0]).to(torch.int8), oracle[0], "codes")
            same(scales.flatten(0, 1), oracle[1], "scales")

    def test_reject_invalid(self):
        q, k = inputs(1, "cpu")
        for a, b in ((q.float(), k), (q[:, :1], k), (q, k[..., :64]), (q, k.transpose(-1, -2))):
            with self.assertRaises(ValueError):
                prepare(a, b)
        with self.assertRaises(RuntimeError):
            prepare(q, k)


@unittest.skipUnless(os.environ.get("PACKED_FUSED_PACK_GPU_TEST") == "1", "explicit GPU opt-in")
class GpuPack(unittest.TestCase):
    def test_aligned_contiguous_and_position_major(self):
        from vllm_miner.runtime import apply_cutlass_46_compat

        apply_cutlass_46_compat()
        for batch in (1, 3, 32):
            q, k = inputs(batch, "cuda")
            for x, y in ((q, k), (q.contiguous(), k.contiguous())):
                check(prepare(x, y), reference(x, y))

    def test_centering_and_optional_packed_matrices(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            q, k = inputs(16, "cuda")
            k[:, :, 0, 3] = 9.0
            k[:, :, 0, 4] = -0.0

            def variants():
                return (
                    prepare(q, k, center=True),
                    prepare(q, k, center=True, retain_packed=False),
                    prepare(q, k, retain_packed=False),
                )

            variants()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            centered, lean_centered, lean_raw = variants()
        for _ in range(2):
            graph.replay()
            expected = prepare(q, (k.float() - k.float().mean(dim=1, keepdim=True)).bfloat16())
            check(centered, expected)
            for lean, ref in ((lean_centered, expected), (lean_raw, prepare(q, k))):
                self.assertEqual(lean[:2], (None, None))
                check((*ref[:2], *lean[2:]), ref)
            k[:, 32:64].add_(2.25)

    def test_replay(self):
        from vllm_miner.runtime import apply_cutlass_46_compat

        apply_cutlass_46_compat()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            q, k = inputs(2, "cuda")
            prepare(q, k)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = prepare(q, k)
        for _ in range(2):
            graph.replay()
            check(out, reference(q, k))
            q.neg_()
            k.mul_(2.0)
