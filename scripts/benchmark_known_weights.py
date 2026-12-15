"""Measure known-weights proof transport on synthetic matrices, using the real upstream codec.

Run from the test image: python scripts/benchmark_known_weights.py
Use --shape 2048,4096,4096 for a full-size Llama projection. This does not
run a GPU multiplication or measure inference throughput.
"""

from __future__ import annotations

import argparse
import base64
import json
import platform
import statistics
import time
from collections.abc import Callable
from typing import TypeVar

import numpy as np
import torch

from pouw.upstream import GPU_TILE, CommittedProduct, EncodedMatrix, Proof
from pouw.upstream.job_header import JobHeader, WeightsKey
from pouw.upstream.known_weights import PREFIX, KnownWeightsProof

T = TypeVar("T")
DEFAULT_SHAPES = [(64, 256, 1024), (64, 256, 4096), (64, 256, 14336)]


def shape_arg(value: str) -> tuple[int, int, int]:
    try:
        m, n, k = (int(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("shape must be m,n,k") from exc
    if m <= 0 or n <= 0 or k < 1024 or m % GPU_TILE.rows or n % GPU_TILE.cols or k % 512:
        raise argparse.ArgumentTypeError(
            "require positive m,n; m divisible by 4, n by 64, and k >= 1024 divisible by 512"
        )
    return m, n, k


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def once(fn: Callable[[], T]) -> tuple[T, float]:
    start = time.perf_counter_ns()
    result = fn()
    return result, (time.perf_counter_ns() - start) / 1e6


def timings(fn: Callable[[], object], iterations: int) -> dict[str, float]:
    for _ in range(3):
        fn()
    samples = [once(fn)[1] for _ in range(iterations)]
    return {
        "median_ms": statistics.median(samples),
        "p95_ms": float(np.percentile(samples, 95)),
        "min_ms": min(samples),
    }


def benchmark(shape: tuple[int, int, int], iterations: int, seed: int, verify: bool) -> dict:
    m, n, k = shape
    rng = np.random.default_rng(seed)
    a_float = rng.standard_normal((m, k), dtype=np.float32)
    b_float = rng.standard_normal((n, k), dtype=np.float32) * 0.02
    a, a_encode_ms = once(lambda values=a_float: EncodedMatrix.encode(values))
    b, b_encode_ms = once(lambda values=b_float: EncodedMatrix.encode(values))
    del a_float, b_float

    key = WeightsKey.new(None, 0x207FFFFF, 1_800_000_000)
    header = JobHeader.new(key, 0x207FFFFF, 1_800_000_001)
    product, commit_ms = once(lambda: CommittedProduct(header, (key,), a, b))
    proof, proof_ms = once(lambda: product.proof(0, 0))
    full = proof.encode()
    compact = KnownWeightsProof.encode(proof)
    decoded = KnownWeightsProof.decode(compact)
    hydrated, first_hydrate_ms = once(lambda: decoded.hydrate(b))
    full_raw = base64.b64decode(full, validate=True)
    compact_raw = base64.b64decode(compact.removeprefix(PREFIX), validate=True)
    if hydrated.encode() != full:
        raise AssertionError("hydration changed the upstream proof bytes")
    if Proof.decode(full).encode() != full:
        raise AssertionError("upstream full codec did not round-trip")

    result = {
        "shape_m_n_k": shape,
        "tile_rows_cols": [GPU_TILE.rows, GPU_TILE.cols],
        "synthetic_seed": seed,
        "iterations": iterations,
        "encoded_matrix_bytes": {
            "a": a.codes.nbytes + a.scales.nbytes,
            "b": b.codes.nbytes + b.scales.nbytes,
        },
        "proof_bytes": {
            "full_raw": len(full_raw),
            "compact_raw": len(compact_raw),
            "full_wire": len(full.encode("ascii")),
            "compact_wire_including_prefix": len(compact.encode("ascii")),
            "raw_saved_fraction": 1 - len(compact_raw) / len(full_raw),
            "wire_saved_fraction": 1 - len(compact) / len(full),
        },
        "setup_ms": {
            "encode_a": a_encode_ms,
            "encode_b": b_encode_ms,
            "commit_a_and_b": commit_ms,
            "construct_one_proof": proof_ms,
            "first_hydrate": first_hydrate_ms,
        },
        "round_trip_full_bytes_equal": True,
        "timings": {
            "encode_full": timings(proof.encode, iterations),
            "encode_compact": timings(lambda: KnownWeightsProof.encode(proof), iterations),
            "decode_full": timings(lambda: Proof.decode(full), iterations),
            "decode_compact": timings(lambda: KnownWeightsProof.decode(compact), iterations),
            "hydrate_decoded": timings(lambda: decoded.hydrate(b), iterations),
            "decode_and_hydrate_compact": timings(lambda: KnownWeightsProof.decode(compact).hydrate(b), iterations),
        },
    }
    if verify:
        original_verdict, original_ms = once(lambda: proof.tile_hash(header))
        hydrated_verdict, hydrated_ms = once(lambda: hydrated.tile_hash(header))
        if original_verdict != hydrated_verdict or original_verdict[1]:
            raise AssertionError(f"upstream verification differed or errored: {original_verdict}, {hydrated_verdict}")
        result["upstream_check"] = {
            "verdicts_equal": True,
            "policy_admissible": original_verdict[0] is not None,
            "original_ms": original_ms,
            "hydrated_ms": hydrated_ms,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape", action="append", type=shape_arg, help="repeatable m,n,k; defaults to three small matrices"
    )
    parser.add_argument("--iterations", type=positive, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--torch-threads", type=positive, default=1)
    parser.add_argument("--verify", action="store_true", help="also compare upstream tile-hash verdicts once per shape")
    args = parser.parse_args()
    torch.set_num_threads(args.torch_threads)
    print(
        json.dumps(
            {
                "kind": "environment",
                "python": platform.python_version(),
                "platform": platform.platform(),
                "torch": torch.__version__,
                "torch_threads": torch.get_num_threads(),
                "notes": (
                    "CPU codec benchmark; synthetic matrices; no GPU or inference benchmark; no computation credited."
                ),
            }
        ),
        flush=True,
    )
    for shape in args.shape or DEFAULT_SHAPES:
        print(json.dumps(benchmark(shape, args.iterations, args.seed, args.verify)), flush=True)


if __name__ == "__main__":
    main()
