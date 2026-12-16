"""CPU layout/contract checks; CUDA tests require PACKED_FUSED_GPU_TEST=1."""

import os
import unittest

from .fused_readout import _check_shapes


class Layout(unittest.TestCase):
    def test_shapes_and_broadcast_scale_heads(self):
        for batch in (1, 2, 8):
            for ha in (1, 8):
                for hb in (1, 8):
                    shapes = (
                        (batch, 8, 512, 128),
                        (batch, 8, 512, 64),
                        (batch, 8, 128, 64),
                        (batch, ha, 512),
                        (batch, hb, 128),
                        (batch, 128, 8, 128),
                    )
                    self.assertEqual(_check_shapes(shapes), batch)
        shapes = [
            (1, 8, 512, 128),
            (1, 8, 512, 64),
            (1, 8, 128, 64),
            (1, 8, 512),
            (1, 8, 128),
            (1, 128, 8, 128),
        ]
        for index, invalid in (
            (0, (1, 8, 4, 128)),
            (1, (1, 8, 512, 32)),
            (3, (1, 4, 512)),
            (5, (1, 8, 128, 128)),
        ):
            changed = list(shapes)
            changed[index] = invalid
            with self.assertRaises(ValueError):
                _check_shapes(changed)

    def test_packed_row_output_mapping_and_causality(self):
        # hopper.unpack takes [head,token,group,key], transposes token/group,
        # then flattens head/group. Check each output row is written once.
        observed = set()
        visible = 0
        for head in range(8):
            for row in range(512):
                token, group = divmod(row, 4)
                output_head = 4 * head + group
                observed.add((output_head, token))
                visible += sum(key <= token for key in range(128))
        self.assertEqual(observed, {(h, t) for h in range(32) for t in range(128)})
        self.assertEqual(visible, 32 * 128 * 129 // 2)


@unittest.skipUnless(os.environ.get("PACKED_FUSED_GPU_TEST") == "1", "explicit GPU opt-in required")
class CudaReadout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            raise unittest.SkipTest("Hopper required")

    @staticmethod
    def reference(local, left, right, inv_a, inv_b, value):
        import torch

        batch = local.shape[0]
        correction = torch.bmm(left.flatten(0, 1), right.flatten(0, 1).transpose(1, 2), out_dtype=torch.float32)
        scores = ((local + correction.view_as(local)) * inv_a[..., None] * inv_b[..., None, :]).bfloat16()
        scores = scores.view(batch, 8, 128, 4, 128).transpose(2, 3).reshape(batch, 32, 128, 128)
        scaled = scores.float() * 128**-0.5
        mask = torch.ones(128, 128, device=local.device, dtype=torch.bool).triu(1)
        probability = scaled.masked_fill(mask, -torch.inf).softmax(-1).bfloat16()
        return (probability.view(batch, 8, 512, 128) @ value.transpose(1, 2)).view(batch, 32, 128, 128)

    def test_reference_current_stream_and_graph(self):
        import torch

        from .fused_readout import fused_readout

        torch.manual_seed(42)
        for batch, scale_heads in ((1, 1), (2, 8)):
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                local = torch.randn(batch, 8, 512, 128, device="cuda")
                left = (torch.randn(batch, 8, 512, 64, device="cuda") * 0.1).bfloat16()
                right = (torch.randn(batch, 8, 128, 64, device="cuda") * 0.1).bfloat16()
                inv_a = torch.rand(batch, scale_heads, 512, device="cuda") + 0.5
                inv_b = torch.rand(batch, scale_heads, 128, device="cuda") + 0.5
                # Deliberately noncontiguous V, as provided by attention hooks.
                value = torch.randn(batch, 8, 128, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
                args = (local, left, right, inv_a, inv_b, value)
                expected = self.reference(*args)
                actual = fused_readout(*args)
                direct = fused_readout(*args, token_major=True)
            stream.synchronize()
            self.assertTrue(direct.transpose(1, 2).is_contiguous())
            self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8), direct.contiguous().view(torch.uint8)))
            self.assertEqual(tuple(actual.shape), (batch, 32, 128, 128))
            self.assertEqual(actual.dtype, torch.bfloat16)
            torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)
            relative = (actual.float() - expected.float()).norm() / expected.float().norm()
            self.assertLess(float(relative), 0.005)
            # Token zero can attend only to V[0], with exactly one probability.
            torch.testing.assert_close(actual[:, :, 0], value[:, 0].repeat_interleave(4, 1), atol=0, rtol=0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = fused_readout(*args)
            with torch.cuda.stream(stream):
                local.add_(0.125)
                graph.replay()
                expected = self.reference(*args)
            stream.synchronize()
            torch.testing.assert_close(captured, expected, atol=0.01, rtol=0.01)

    def test_uniform_scores_are_causal_and_large_scores_finite(self):
        import torch

        from .fused_readout import fused_readout

        local = torch.zeros(1, 8, 512, 128, device="cuda")
        left = torch.zeros(1, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
        right = torch.zeros(1, 8, 128, 64, device="cuda", dtype=torch.bfloat16)
        inv_a, inv_b = torch.ones(1, 1, 512, device="cuda"), torch.ones(1, 1, 128, device="cuda")
        value = torch.randn(1, 128, 8, 128, device="cuda", dtype=torch.bfloat16)
        args = (local, left, right, inv_a, inv_b, value)
        for large in (False, True):
            if large:
                local.normal_().mul_(10000)
            expected, actual = self.reference(*args), fused_readout(*args)
            self.assertTrue(bool(actual.isfinite().all()))
            torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)


if __name__ == "__main__":
    unittest.main()
