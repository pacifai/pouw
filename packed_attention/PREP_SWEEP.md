# Reducing packed QK preparation time

**The combined kernels reduced batch-32 overhead from 41.1% to 12.5% versus ordinary BF16.** They cut median full-forward latency by 35.03 ms, removing 69.5% of the original gap. At batch 32, reaching 10% would still require saving 3.10 ms against ordinary BF16 or 8.50 ms against the faster folded BF16 baseline. No tested batch reached 10%.

This experiment adds local checks for the packed query–key (QK) product to a complete forward. The proof covers the aggregate across eight head groups. It does not cover the individual heads, probability–value multiplication (PV), dense layers or output head. The timing excludes CPU verification and any remote proof service.

## Full-model prefill

One H100 80 GB HBM3 ran Llama 3.1 8B Instruct with CUDA 13.0 and PyTorch 2.13.0. These are median wall times in milliseconds through the output logits. Each prompt contains 128 tokens. Each of the seven methods ran 21 timed rounds per batch. Overheads are ratios of medians before rounding. “Original” uses the eight-stream preparation code and the same folded weights as the new kernels.

| Batch | BF16 | Folded BF16 | Original | Combined | Original vs BF16 | Combined vs BF16 | Combined vs folded BF16 | Combined tokens/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.28 | 12.21 | 21.45 | 16.61 | 61.6% | 25.1% | 36.0% | 7,707 |
| 2 | 14.24 | 13.45 | 26.23 | 20.00 | 84.2% | 40.4% | 48.7% | 12,797 |
| 4 | 19.81 | 18.54 | 32.94 | 25.88 | 66.3% | 30.7% | 39.6% | 19,781 |
| 8 | 31.87 | 30.64 | 49.30 | 38.85 | 54.7% | 21.9% | 26.8% | 26,360 |
| 16 | 61.89 | 59.49 | 90.90 | 71.19 | 46.9% | 15.0% | 19.7% | 28,767 |
| 32 | 122.79 | 117.88 | 173.20 | 138.17 | 41.1% | 12.5% | 17.2% | 29,644 |

At batch 16, the combined path delivered 97% of batch 32's throughput at about half the batch latency. Waiting to fill a batch is excluded. Batch 2 had the largest percentage penalty. From batch 1 to 2, ordinary BF16 took 0.97 ms longer while the combined path took 3.40 ms longer. These measurements do not isolate the cause.

## Which changes helped?

The stream experiment ran first with separate controls. At batch 32, the 8-, 16- and 32-stream limits gave 172.89, 161.14 and 158.18 ms respectively. All 25 rounds favored 32 streams over 8. At batch 16, 16 streams beat 8 in all 20 rounds, taking 83.42 versus 91.40 ms. The best stream-only overhead was 29.2% at batch 32 and 36.2% at batch 16. The stream limits describe scheduling. We did not measure how many streams executed simultaneously.

The kernel experiment then retimed all controls. Its combined path batches work across sequences on the parent stream, so the earlier stream gains cannot be added to these savings. The last column shows paired savings against the original in milliseconds, with the 25th and 75th percentiles of the observed rounds in brackets.

| Batch | Original | Pack only | Commit only | Commit + noise | Combined | Paired savings, median [Q1, Q3] |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 21.45 | 20.14 | 20.26 | 18.01 | 16.61 | 4.84 [4.80, 4.89] |
| 2 | 26.23 | 24.33 | 24.78 | 21.86 | 20.00 | 6.23 [6.22, 6.25] |
| 4 | 32.94 | 30.50 | 31.42 | 28.24 | 25.88 | 7.05 [6.99, 7.09] |
| 8 | 49.30 | 44.42 | 46.23 | 42.28 | 38.85 | 10.41 [10.17, 10.97] |
| 16 | 90.90 | 82.22 | 84.30 | 76.57 | 71.19 | 19.96 [19.44, 20.11] |
| 32 | 173.20 | 158.56 | 161.39 | 147.64 | 138.17 | 35.22 [33.81, 36.29] |

At batch 32, fused packing alone saved 14.64 ms and batched commitment alone saved 11.81 ms. Adding batched noising to batched commitments saved another 13.75 ms. Adding packing to that pair saved 9.47 ms. These are differences of medians. The combined method beat the original in every one of 126 paired rounds.

## Accuracy and eligibility

All six required GPU test classes passed. Every candidate matched the original proof path byte for byte, including final logits. The table compares those logits against ordinary BF16. The six batches are nested subsets of 32 numbered prompts based on eight prose passages, so these are regression checks on a small sample.

| Batch | Matched QK tiles | Top-1 agreement | Correct next tokens, BF16 / combined | Predictions | Change in loss (nats) |
|---:|---:|---:|---:|---:|---:|
| 1 | 8,192 | 96.09% | 45 / 48 | 128 | −0.02715 |
| 2 | 16,384 | 95.31% | 84 / 85 | 256 | +0.01872 |
| 4 | 32,768 | 95.51% | 190 / 192 | 512 | +0.02118 |
| 8 | 65,536 | 95.21% | 380 / 378 | 1,024 | +0.00192 |
| 16 | 131,072 | 95.61% | 751 / 750 | 2,048 | −0.00396 |
| 32 | 262,144 | 95.21% | 1,494 / 1,499 | 4,096 | +0.00106 |

Across these six checked forwards, all 516,096 packed tiles matched, accounting for 68,174,217,216 useful causal QK multiply-accumulates. No tile was rejected or mismatched. The count excludes duplicates from the stream phase, repeated timings and other equivalent kernels. Each timing measures the forward only. CPU auditing and remote verification are outside the measured overhead.

## Experiment

The [benchmark](prep_sweep.py) runs 128-token prefill on all 32 layers of Llama 3.1 8B Instruct through the output logits. It times ordinary BF16 SDPA, folded BF16 SDPA, and the following centered, balanced QK variants with the [folded Hadamard transform](README.md#rotation-and-eligibility). Each sequence constructs its own commitment trees, derives keys and produces openings. All requests use the same public diagnostic job. Repeated inputs can produce identical proof records and do not establish fresh work.

| Comparison | Batches | What changes |
|---|---|---|
| `streams8`, `streams16`, `streams32` | 32, 16 | Change the worker stream limit on the same preparation code. Omit 32 streams at batch 16. |
| `pack` vs `streams8` | 32, 16, 8, 4, 2, 1 | Fuse balancing, head packing and prequantization after key centering. |
| `commit` vs `streams8` | Same six | Batch the four commitment planes, key derivations and row statistics. Keep the original noising kernels. |
| `noise` vs `commit` | Same six | Batch the random factors and FP8 noising. Skip whole-width correction intermediates unused by the per-head readout. |
| `combined` vs `streams8` | Same six | Apply all three kernel changes together. |

Each case uses two warmups per method and rotates the order of timed calls. The stream comparisons have 25 rounds at batch 32 and 20 at batch 16. The kernel comparisons have 21 rounds each. The benchmark reports GPU event and synchronized wall times, excluding setup, graph capture, equivalence checks and CPU verification. It checks the actual number of distinct worker streams. Batch 1 uses the parent stream. The fully batched noising variants also use the parent stream.

## Local checks

1. Required GPU tests run before each phase. The benchmark aborts on a skipped test, a missing layer, an unexpected shape or a byte difference between a proof variant and the eight-stream reference. It compares packed inputs, scales, noised tensors, keys, opening planes, aggregate accumulators, hashes and attention outputs at each layer. It also compares final logits on separate full forwards. There is no automatic switch to SDPA.
2. Batches 1 and 2 receive fresh CPU replay. For larger batches, the benchmark independently re-encodes each sequence and checks its aggregate hash. The [analyzer](analyze_prep_sweep.py) requires each opening record's SHA-256 to match the same layer and sequence in the [expected hashes from an exhaustive CPU replay](replay_vectors.json). A changed record requires fresh replay. Incomplete runs do not produce a summary.
3. The denominator is 8,256 causal query-key pairs × 4,096 terms × 32 layers per sequence. The audit classifies 8,192 packed tiles per sequence. Rejections and digest mismatches remain visible and earn zero matched work. Top-1 agreement is relative to ordinary BF16.

This measures local packed QK eligibility on specific prompts. The benchmark includes the rest of the model in latency, but the packed proof excludes PV, linear layers and the output head. See the [aligned-input control](README.md#rotation-and-eligibility). These checks cannot establish security for adversarial matrices or account for spare GPU capacity.

## Reproduction

The [experiment guide](README.md#reproduction) gives the checkpoint revision, environment, commands and replay procedure. The published numbers are from a single H100 session on December 14, 2026. The analyzer checks all 51 method and batch combinations and exports the 1,087 individual wall and GPU timings.
