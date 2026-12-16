"""CPU projection shape checks and opt-in Hopper byte parity."""

import os
import unittest
from types import SimpleNamespace

import torch

from .fused_projections import _validate, fused_projections
from .hopper import projections


def fixture(batch, device, seed):
    gen = torch.Generator(device=device).manual_seed(seed)

    def operand(n):
        value = torch.randn(batch, n, 1024, generator=gen, device=device)
        return (value * 48).clamp_(-448, 448).to(torch.float8_e4m3fn)

    def noise(n):
        value = torch.randn(batch, n, 32, generator=gen, device=device)
        value[:, 0, 0] = 0.0
        value[:, 0, 1] = -0.0
        return (value / 8).bfloat16()

    return SimpleNamespace(x=operand(512), y=operand(128), u=noise(512), v=noise(128), f1=operand(32), f2=operand(32))


class Layout(unittest.TestCase):
    def test_contract(self):
        p = fixture(2, "cpu", 4)
        self.assertEqual(_validate(p), 2)
        for attr in vars(p):
            broken = vars(p).copy()
            broken[attr] = broken[attr][:1]
            with self.assertRaises(ValueError):
                _validate(SimpleNamespace(**broken))
        x = p.x
        for bad in (x.float(), x.transpose(1, 2).contiguous().transpose(1, 2), x[:0]):
            with self.assertRaises(ValueError):
                _validate(SimpleNamespace(**{**vars(p), "x": bad}))
        with self.assertRaises(ValueError):
            fused_projections(p)

    def test_group_and_tile_layout(self):
        p = fixture(2, "cpu", 1)
        # Dyadic entries keep every inner product exact before the BF16 casts.
        for name, v in vars(p).items():
            v.copy_((v.float() * 8 if v.dtype == torch.bfloat16 else v.float() / 16).round().clamp(-8, 8))
        ref_left, ref_right = projections(p)
        left, right = torch.empty_like(ref_left), torch.empty_like(ref_right)
        for group in range(2 * 8):
            b, h = divmod(group, 8)
            k = slice(h * 128, (h + 1) * 128)
            f, g = p.f1[b, :, k].float(), p.f2[b, :, k].float()
            for tile in range(10):
                row = slice((tile % 8) * 64, (tile % 8 + 1) * 64)
                if tile < 8:
                    left[b, h, row, :32] = p.u[b, row]
                    left[b, h, row, 32:] = p.x[b, row, k].float() @ g.T
                else:
                    v = p.v[b, row].float()
                    gram = (g @ f.T).bfloat16()
                    yf = (p.y[b, row, k].float() @ f.T).bfloat16()
                    right[b, h, row, :32] = (v @ gram.float()).bfloat16() - yf
                    right[b, h, row, 32:] = -v
        for ref, got in ((ref_left, left), (ref_right, right)):
            self.assertTrue(torch.equal(ref.view(torch.uint8), got.view(torch.uint8)))


@unittest.skipUnless(os.environ.get("PACKED_PROJECTIONS_GPU_TEST") == "1", "explicit GPU opt-in")
class GpuProjections(unittest.TestCase):
    def check_bytes(self, p, outputs):
        for name, ref, got in zip(("left", "right"), projections(p), outputs, strict=True):
            self.assertEqual(got.dtype, torch.bfloat16)
            self.assertEqual(got.shape, ref.shape)
            self.assertTrue(got.is_contiguous())
            changed = ref.view(torch.int16) != got.view(torch.int16)
            if changed.any():
                pos = tuple(changed.nonzero()[0].tolist())
                self.fail(f"{name} differed in {int(changed.sum())} entries, first at {pos}: {ref[pos]} vs {got[pos]}")

    def test_reference_and_graph(self):
        for batch in (1, 3, 32):
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                p = fixture(batch, "cuda", 73)
                self.check_bytes(p, fused_projections(p))
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = fused_projections(p)
            with torch.cuda.stream(stream):
                for name, t in vars(fixture(1, "cuda", 311)).items():
                    getattr(p, name)[-1].copy_(t[0])
                graph.replay()
                self.check_bytes(p, outputs)
            stream.synchronize()
