# 0007: One tile format, and weights quantized as the GPU holds them

**Status:** accepted

## Context

Upstream's fp8 plugin quantizes each matrix to 8-bit codes with one bf16 scale
for eight values. An opened tile says how it was computed: the GPU type whose
arithmetic to repeat, the tile's size, the noise rank, and the size of the
Merkle leaves. The prover writes all of it, and upstream's library follows.

## Decision

- The verifier accepts one format: an H100, tiles of 4 rows of `A` by 64 rows
  of `B`, noise of rank 32, and 1,024-byte leaves for `B`. It refuses any
  other before it recomputes anything. [0014](0014-expert-tiles.md) adds the
  format of mixture-of-experts tiles.
- The leaves of `A` can be 128, 256, 512 or 1,024 bytes. The plugin picks the
  size by the size of the batch, to hash small batches faster. The noise
  depends on the root, so the same activations in another leaf size are
  multiplied again from the start.
- It declares the checkpoint's bf16 matrices, and fp8 ones turned into bf16
  as the plugin does, quantized with upstream's own
  code and fused as vLLM fuses them.

## Evidence

- `tests/test_check.py`, under lines 5 and 6: a B200's tile, another noise
  rank, leaf size of `B` or tile size, and an expert's tile in place of a
  dense one are refused. Each leaf size of `A` earns the same credit, and an opening that
  names another than its tree has is refused.
- `tests/test_quantized_matrix.py`: roots, trees and opened rows equal
  upstream's, for shapes that end inside a leaf and shapes that don't.
- On an H100 on 2026-12-03, Llama 3.1 8B, Qwen 2.5 7B and Mistral 7B v0.3 ran
  with no change to the verifier, and all their tiles recomputed.

## Consequences

- The declared model is the quantized one. Two checkpoints with the same codes
  and scales are the same model.
- Another GPU type needs its format accepted, after a check that upstream's
  library repeats its arithmetic.
- The verifier holds 1.25 bytes for each weight, about 8 GiB for Llama 3.1 8B.
