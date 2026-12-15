import contextlib
import io
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from test_attention_reference import direct_attention

from pouw.upstream.attention_forward import HopperAttentionForward, grouped_attention
from pouw.upstream.attention_reference import native_matmul


class HopperForwardTests(unittest.TestCase):
    def backend(self, **overrides):
        kwargs = dict(num_heads=4, num_kv_heads=1, head_size=128, scale=1, cache_updater=lambda *args: None)
        return HopperAttentionForward(native_matmul, **(kwargs | overrides))

    def test_actual_dispatch_math_with_float32_test_callback(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        for q, length in [(1, 19), (7, 7), (33, 37)]:
            with self.subTest(q=q, length=length):
                tensors = [torch.randn(q, 8, 128), torch.randn(length, 2, 128), torch.randn(length, 2, 128)]
                actual = grouped_attention(*tensors, native_matmul, 128**-0.5, max_rows=64)
                expected = direct_attention(*[t.double() for t in tensors]).float()
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_profiling_requires_explicit_scope(self):
        kwargs = dict(num_heads=4, num_kv_heads=1, head_size=128, scale=128**-0.5, cache_updater=lambda *args: None)
        output = torch.ones(1, 4, 128)
        with self.assertRaisesRegex(ValueError, "missing attention metadata"):
            HopperAttentionForward(native_matmul, **kwargs).forward(None, None, None, None, None, None, output)
        allowed = HopperAttentionForward(native_matmul, **kwargs, profile_allowed=lambda: True)
        self.assertIs(allowed.forward(None, None, None, None, None, None, output), output)
        self.assertFalse(output.any())

    def test_cache_update_is_delegated_once(self):
        calls = []
        backend = HopperAttentionForward(
            native_matmul,
            num_heads=4,
            num_kv_heads=1,
            head_size=128,
            scale=1,
            cache_updater=lambda *args: calls.append(args),
        )
        backend.do_kv_cache_update(1, 2, 3, 4, 5)
        self.assertEqual(calls, [(1, 2, 3, 4, 5)])

    def test_unsupported_configuration_is_rejected_before_execution(self):
        modes = {
            "attn_type": "encoder",
            "alibi_slopes": [],
            "sliding_window": 128,
            "logits_soft_cap": 0.0,
            "sinks": torch.zeros(4),
            "kv_sharing_target_layer_name": "other.layer",
            "kv_cache_dtype": "fp8",
            "dcp_world_size": 2,
            "pcp_world_size": 2,
        }
        for name, value in modes.items():
            with self.subTest(mode=name), self.assertRaises(ValueError):
                self.backend(**{name: value})

    def test_noncausal_and_dynamic_causal_metadata_are_rejected(self):
        for causal in (False, None, 1, torch.tensor(True), torch.tensor([True, False])):
            with self.subTest(causal=causal), self.assertRaisesRegex(ValueError, "scalar causal=True"):
                self.backend().forward(None, None, None, None, None, SimpleNamespace(causal=causal), None)

    def test_extended_masks_and_context_parallel_metadata_are_rejected(self):
        unsupported = {
            "use_cascade": True,
            "max_dcp_context_kv_len": 0,
            "dcp_context_kv_lens": torch.zeros(1),
            "mm_prefix_query_range_tensor": torch.empty(0, 2),
            "rswa_prefix_lens": torch.zeros(1),
            "rswa_window": 0,
            "rswa_window_tensor": torch.tensor(0),
        }
        for name, value in unsupported.items():
            metadata = SimpleNamespace(causal=True, **{name: value})
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, "unsupported"):
                self.backend().forward(None, None, None, None, None, metadata, None)

    def test_plain_causal_metadata_reaches_tensor_validation(self):
        metadata = SimpleNamespace(
            causal=True,
            use_cascade=False,
            max_dcp_context_kv_len=None,
            dcp_context_kv_lens=None,
            mm_prefix_query_range_tensor=None,
            rswa_prefix_lens=None,
            rswa_window=None,
            rswa_window_tensor=None,
        )
        with self.assertRaisesRegex(ValueError, "CUDA BF16"):
            self.backend().forward(None, torch.zeros(1, 4, 128), None, None, torch.zeros(1, 1, 4, 256), metadata, None)

    def test_bad_qk_and_pv_callback_outputs_are_rejected(self):
        tensors = [torch.randn(1, 4, 128), torch.randn(3, 1, 128), torch.randn(3, 1, 128)]
        for stage in ("qk", "pv"):
            for failure in ("shape", "dtype", "device", "finite"):
                with self.subTest(stage=stage, failure=failure):

                    def bad_output(product, a, b):
                        result = native_matmul(product, a, b)
                        if product.kind != stage:
                            return result
                        if failure == "shape":
                            return result[:1]
                        if failure == "dtype":
                            return result.double()
                        if failure == "device":
                            return torch.empty_like(result, device="meta")
                        result[0, 0] = torch.nan
                        return result

                    with self.assertRaisesRegex(ValueError, f"{stage.upper()} callback output"):
                        grouped_attention(*tensors, bad_output, 128**-0.5)


class SmokeDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "smoke_full_attention.py"))

    def test_invalid_arguments_fail_before_gpu_check(self):
        invalid = [
            ["--iterations", "0"],
            ["--iterations", "-1"],
            ["--query-tokens", "0"],
            ["--kv-tokens", "-1"],
            ["--query-heads", "0"],
            ["--kv-heads", "0"],
            ["--query-tokens", "65", "--kv-tokens", "64"],
            ["--query-heads", "5", "--kv-heads", "2"],
            ["--kv-tokens", "8193"],
            ["--max-relative-l2-error", "nan"],
            ["--max-relative-l2-error", "inf"],
            ["--max-relative-l2-error", "-0.1"],
        ]
        for args in invalid:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.script["parse_args"](args)
                self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.script["parse_args"]([]).iterations, 2)
        self.assertEqual(self.script["parse_args"]([]).max_relative_l2_error, 0.05)

    def test_nonfinite_results_fail_instead_of_reporting_success(self):
        compare = self.script["comparison_metrics"]
        for output, reference in [
            (torch.tensor([float("nan")]), torch.ones(1)),
            (torch.ones(1), torch.tensor([float("inf")])),
        ]:
            with self.subTest(output=output, reference=reference), self.assertRaisesRegex(RuntimeError, "nonfinite"):
                compare(output, reference)
        with self.assertRaisesRegex(RuntimeError, "undefined relative"):
            compare(torch.ones(1), torch.zeros(1))

    def test_reference_label_identifies_the_explicit_arithmetic(self):
        report = self.script["comparison_metrics"](torch.ones(2), torch.ones(2))
        self.assertIn("BF16 QK -> FP32 scaled causal softmax -> BF16 probabilities/PV", report["reference"])
        self.assertIn("not FlashAttention", report["reference"])
        self.assertTrue(report["output_finite"])
        self.assertEqual(report["relative_l2_error_against_explicit_bf16_reference"], 0)

    def test_numerical_tolerance_and_proof_replay_are_gates(self):
        compare = self.script["comparison_metrics"]
        with self.assertRaisesRegex(RuntimeError, "exceeds diagnostic tolerance"):
            compare(torch.full((2,), 1.1), torch.ones(2), 0.05)
        with self.assertRaisesRegex(RuntimeError, "failed upstream proof replay"):
            self.script["replay_summary"]([SimpleNamespace(upstream_wins=False, reason="malformed proof")])
        summary = self.script["replay_summary"](
            [
                SimpleNamespace(upstream_wins=True),
                SimpleNamespace(upstream_wins=False, reason="The jackpot is not admissible"),
            ]
        )
        self.assertEqual(summary["upstream_winning_candidates"], 1)
        self.assertEqual(summary["upstream_policy_rejections"], 1)
        self.assertIn("no exact GPU lottery-hash comparison", summary["proof_validation_scope"])
        with self.assertRaisesRegex(RuntimeError, "inconclusive"):
            self.script["require_replayed_proof"](0)
        self.script["require_replayed_proof"](1)

    def test_smoke_reports_padding_as_overhead_not_useful_work(self):
        report = self.script["work_metrics"](self.script["parse_args"]([]))
        self.assertEqual(report["useful_causal_macs"], 130048)
        self.assertEqual(report["launched_macs"], 12582912)
        self.assertAlmostEqual(report["launched_to_useful_ratio"], 96.75590551181102)
        self.assertAlmostEqual(report["padding_overhead_fraction"], report["launched_to_useful_ratio"] - 1)
        self.assertEqual(
            self.script["runtime_limits"](self.script["parse_args"]([])),
            {"max_m": 64, "max_n": 128, "max_k": 1024},
        )


if __name__ == "__main__":
    unittest.main()
