"""Causal tile accounting and opt-in byte checks on Hopper."""

import os
import unittest

from .wgmma import check_causal, launch


class MaskedLayout(unittest.TestCase):
    def test_skip_only_wholly_masked_blocks(self):
        retained = set()
        for row in range(0, 512, 64):
            for col in range(0, 128, 64):
                if col == 64 and row < 256:
                    continue
                retained.update((t, col) for t in range(row // 4, (row + 64) // 4))
        visible = {(t, k) for t in range(128) for k in range(t + 1)}
        self.assertEqual(retained, {(t, k // 64 * 64) for t, k in visible})
        self.assertEqual(len(retained), 192)
        self.assertEqual(sum(min(64, t - col + 1) for t, col in retained), 8256)

    def test_reference_enforces_boundary_and_zero_bytes(self):
        import torch

        full = torch.ones(512, 128)
        hashes = torch.ones(128, 2, 32, dtype=torch.uint8)
        result, digests = full.clone(), hashes.clone()
        result[:256, 64:] = 0
        digests[:64, 1] = 0
        check_causal(full, hashes, result, digests)
        for tensor, index, value in (
            (result, (255, 64), -0.0),
            (result, (256, 64), 0),
            (result, (0, 63), 0),
            (digests, (63, 1, 0), 1),
            (digests, (64, 1, 31), 0),
            (digests, (0, 0, 0), 0),
        ):
            saved = tensor[index].item()
            tensor[index] = value
            with self.assertRaises(RuntimeError):
                check_causal(full, hashes, result, digests)
            tensor[index] = saved


@unittest.skipUnless(os.environ.get("PACKED_MASKED_GPU_TEST") == "1", "explicit GPU opt-in")
class GpuMasked(unittest.TestCase):
    def test_exact_windows_and_proofs_on_replay(self):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            self.skipTest("Hopper required")
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            generator = torch.Generator(device="cuda").manual_seed(178)

            def operand(rows):
                return torch.randn(2, rows, 1024, device="cuda", generator=generator).to(torch.float8_e4m3fn)

            a, b = operand(512), operand(128)
            key = torch.randint(256, (2, 32), device="cuda", dtype=torch.uint8, generator=generator)

            def compare(outputs):
                local, total, hashes = launch(a, b, key)
                check_causal(total, hashes, outputs[1], outputs[2])
                local[..., :256, 64:] = 0
                self.assertTrue(torch.equal(local.view(torch.int32), outputs[0].view(torch.int32)))

            compare(launch(a, b, key, causal_only=True))
            with self.assertRaises(ValueError):
                launch(a[:1, :4], b[:1], key[:1], causal_only=True)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = launch(a, b, key, causal_only=True)
        with torch.cuda.stream(stream):
            for output in outputs:
                output.fill_(17)
            key.bitwise_xor_(17)
            b.copy_(operand(128))
            graph.replay()
            compare(outputs)
        stream.synchronize()
