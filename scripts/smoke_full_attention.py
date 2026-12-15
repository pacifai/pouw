"""GPU diagnostic only. No RPC, model registration, acceptance, or work credit.

Run only on an already authorized, prepared Hopper host. The host needs the
pinned upstream packages plus this repository on PYTHONPATH. Cold compilation
is measured separately. This script does not provision or rent hardware.
"""

import argparse
import json
import math
import time
from types import SimpleNamespace

import torch

from pouw.upstream import GPU_TILE, Target
from pouw.upstream.attention_dynamic import DynamicPearlMatmul, HopperRuntime
from pouw.upstream.attention_forward import grouped_attention
from pouw.upstream.attention_reference import native_matmul, plan_attention
from pouw.verifier.jobs import JobIssuer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-tokens", type=int, default=2)
    parser.add_argument("--kv-tokens", type=int, default=64)
    parser.add_argument("--query-heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument(
        "--max-relative-l2-error",
        type=float,
        default=0.05,
        help="tensor diagnostic threshold (default: %(default)s); not a model-quality threshold",
    )
    args = parser.parse_args(argv)
    for name in ("query_tokens", "kv_tokens", "query_heads", "kv_heads", "iterations"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.query_tokens > args.kv_tokens:
        parser.error("--query-tokens must not exceed --kv-tokens")
    if args.query_heads % args.kv_heads:
        parser.error("--query-heads must be divisible by --kv-heads")
    if args.kv_tokens > 8192:
        parser.error("--kv-tokens must not exceed the prototype's 8192-token memory bound")
    if not math.isfinite(args.max_relative_l2_error) or args.max_relative_l2_error < 0:
        parser.error("--max-relative-l2-error must be finite and nonnegative")
    return args


def comparison_metrics(output, reference, max_relative_l2_error=None):
    if not bool(torch.isfinite(output).all()) or not bool(torch.isfinite(reference).all()):
        raise RuntimeError("nonfinite attention output or diagnostic reference")
    difference = output.float() - reference.float()
    norm = float(reference.float().norm())
    error = float(difference.norm())
    relative = error / norm if norm else (0.0 if not error else math.inf)
    if not math.isfinite(relative):
        raise RuntimeError("undefined relative error against the diagnostic reference")
    if max_relative_l2_error is not None and relative > max_relative_l2_error:
        raise RuntimeError(f"relative L2 error {relative} exceeds diagnostic tolerance {max_relative_l2_error}")
    return {
        "reference": "explicit BF16 QK -> FP32 scaled causal softmax -> BF16 probabilities/PV; not FlashAttention",
        "output_finite": True,
        "relative_l2_error_against_explicit_bf16_reference": relative,
        "max_absolute_error": float(difference.abs().max()),
        "diagnostic_relative_l2_tolerance": max_relative_l2_error,
    }


def replay_summary(receipts):
    winning = 0
    policy_rejections = []
    for receipt in receipts:
        if receipt.upstream_wins:
            winning += 1
        elif receipt.reason == "The jackpot is not admissible":
            policy_rejections.append(receipt.reason)
        else:
            raise RuntimeError(f"local GPU candidate failed upstream proof replay: {receipt.reason}")
    return {
        "upstream_winning_candidates": winning,
        "upstream_policy_rejections": len(policy_rejections),
        "policy_rejection_reasons": policy_rejections,
        "proof_validation_scope": "input-constructed V4 policy replay; no exact GPU lottery-hash comparison",
    }


def require_replayed_proof(count):
    if count < 1:
        raise RuntimeError("no winning proof was replayed; the diagnostic is inconclusive")


def work_metrics(args):
    products = plan_attention(args.query_tokens, args.kv_tokens, args.query_heads, args.kv_heads, 128)
    useful = sum(product.useful_macs for product in products)
    launched = sum(product.launched_macs for product in products)
    return {
        "useful_causal_macs": useful,
        "launched_macs": launched,
        "launched_to_useful_ratio": launched / useful,
        "padding_overhead_fraction": (launched - useful) / useful,
    }


def runtime_limits(args):
    products = plan_attention(args.query_tokens, args.kv_tokens, args.query_heads, args.kv_heads, 128)
    return {f"max_{axis}": max(getattr(product, axis) for product in products) for axis in ("m", "n", "k")}


def main():
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        raise SystemExit("This diagnostic requires an explicitly authorized Hopper host.")
    torch.manual_seed(42)
    q = torch.randn(args.query_tokens, args.query_heads, 128, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(args.kv_tokens, args.kv_heads, 128, dtype=torch.bfloat16, device="cuda")
    v = torch.randn_like(k)
    issuer = JobIssuer(Target.for_win_probability(0.5, 1024), interval_s=5, max_age_s=15, weights_key_interval_s=300)

    def current_job():
        job = issuer.current()
        return SimpleNamespace(
            incomplete_header_bytes=job.header.raw, parent_header=job.weights_keys[0].raw, target=job.target.value
        )

    receipts = []
    limits = runtime_limits(args)
    callback = DynamicPearlMatmul(current_job, receipts.append, runtime=HopperRuntime(**limits))
    reference = grouped_attention(q, k, v, native_matmul, 128**-0.5)
    work = work_metrics(args)
    replayed = 0
    for iteration in range(args.iterations):
        receipts.clear()
        torch.cuda.synchronize()
        started = time.monotonic()
        output = grouped_attention(q, k, v, callback, 128**-0.5)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        comparison = comparison_metrics(output, reference, args.max_relative_l2_error)
        replays = replay_summary(receipts)
        replayed += replays["upstream_winning_candidates"]
        print(
            json.dumps(
                {
                    "iteration": iteration,
                    "includes_cold_compilation": iteration == 0,
                    "elapsed_s": elapsed,
                    **comparison,
                    **work,
                    **replays,
                    "runtime_dimension_limits": limits,
                    "hit_payload_bytes_per_gpu_or_host_copy": limits["max_m"] * limits["max_k"] * 5 // 4,
                    "target_scope": "artificial diagnostic exposure; not production difficulty",
                    "target_reference_win_probability": 0.5,
                    "target_reference_k": 1024,
                    "target_reference_tile": [GPU_TILE.rows, GPU_TILE.cols],
                    "local_candidates": len(receipts),
                    "accepted_credit": 0,
                }
            ),
            flush=True,
        )
    require_replayed_proof(replayed)


if __name__ == "__main__":
    main()
