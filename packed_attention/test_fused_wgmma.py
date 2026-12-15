"""Layout checks and explicitly opted-in Hopper proof/numerical regression."""

import os
import unittest

from . import fused_wgmma


class Layout(unittest.TestCase):
    def test_bf16_fragment_coordinates_cover_one_warp_tile(self):
        # Four accumulator scalars per lane cover the 16x8 output exactly.
        coords = [(lane // 4 + 8 * (i // 2), 2 * (lane % 4) + i % 2) for lane in range(32) for i in range(4)]
        self.assertEqual(len(set(coords)), 128)
        self.assertEqual(set(coords), {(r, c) for r in range(16) for c in range(8)})
        # BF16 A and B fragment storage accounts for every 16x16 / 16x8 value.
        aa = [
            (lane // 4 + 8 * (reg % 2), 2 * (lane % 4) + 8 * (reg // 2) + pair)
            for lane in range(32)
            for reg in range(4)
            for pair in range(2)
        ]
        bb = [
            (2 * (lane % 4) + 8 * reg + pair, lane // 4) for lane in range(32) for reg in range(2) for pair in range(2)
        ]
        self.assertEqual(set(aa), {(r, k) for r in range(16) for k in range(16)})
        self.assertEqual(set(bb), {(k, c) for k in range(16) for c in range(8)})

    def test_hash_tiles_cover_original_rectangle(self):
        coords = []
        for tile in range(32):
            half, tr = divmod(tile, 16)
            for word in range(16):
                for j in range(16):
                    flat = word * 16 + j
                    coords.append((tr * 4 + flat // 64, half * 64 + flat % 64))
        self.assertEqual(len(coords), 64 * 128)
        self.assertEqual(set(coords), {(r, c) for r in range(64) for c in range(128)})
        self.assertIn("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3", fused_wgmma._CUDA)
        self.assertIn("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16", fused_wgmma._CUDA)
        self.assertEqual(fused_wgmma._CUDA.count("{"), fused_wgmma._CUDA.count("}"))


@unittest.skipUnless(os.environ.get("PACKED_FUSED_WGMMA_GPU_TEST") == "1", "explicit GPU opt-in required")
class CudaFused(unittest.TestCase):
    def test_original_proof_bits_and_attention_current_stream_graph(self):
        import torch

        from .test_fused_readout import CudaReadout
        from .wgmma import launch as original

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            self.skipTest("Hopper required")
        torch.manual_seed(876)
        for batch, heads in ((1, 1), (2, 8)):
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                a = torch.randn(batch, 512, 1024, device="cuda").to(torch.float8_e4m3fn)
                b = torch.randn(batch, 128, 1024, device="cuda").to(torch.float8_e4m3fn)
                key = torch.randint(0, 256, (batch, 32), device="cuda", dtype=torch.uint8)
                left = (torch.randn(batch, 8, 512, 64, device="cuda") * 0.1).bfloat16()
                right = (torch.randn(batch, 8, 128, 64, device="cuda") * 0.1).bfloat16()
                ia = torch.rand(batch, heads, 512, device="cuda") * 0.03 + 0.03
                ib = torch.rand(batch, heads, 128, device="cuda") + 0.5
                v = torch.randn(batch, 8, 128, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
                args = (a, b, key, left, right, ia, ib, v)
                local, total, hashes = original(a, b, key)
                expected = CudaReadout.reference(local, left, right, ia, ib, v)
                result = fused_wgmma.launch(*args)
            stream.synchronize()

            def check(result, expected, total, hashes, batch=batch, v=v):
                output, got_total, got_hashes = result
                self.assertTrue(torch.equal(got_total.view(torch.int32), total.view(torch.int32)))
                self.assertTrue(torch.equal(got_hashes, hashes))
                self.assertEqual(tuple(output.shape), (batch, 32, 128, 128))
                self.assertTrue(bool(output.isfinite().all()))
                torch.testing.assert_close(output, expected, atol=0.01, rtol=0.01)
                error = (output.float() - expected.float()).norm() / expected.float().norm()
                self.assertLess(float(error), 0.005)
                torch.testing.assert_close(output[:, :, 0], v[:, 0].repeat_interleave(4, 1), atol=0, rtol=0)

            check(result, expected, total, hashes)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = fused_wgmma.launch(*args)
            with torch.cuda.stream(stream):
                key.bitwise_xor_(17)
                graph.replay()
                local, total, hashes = original(a, b, key)
                expected = CudaReadout.reference(local, left, right, ia, ib, v)
            stream.synchronize()
            check(captured, expected, total, hashes)


if __name__ == "__main__":
    unittest.main()
