# Batch-16 prefill on Hopper

**Keep the full proof grid and combine stream overlap with key centering
during packing.** This pair had the lowest full-grid median, 66.321 ms
through the logits versus 67.912 ms for the [previous path](GRAPH_AB.md).
It won 42 of 54 paired rounds. The median paired saving was 1.043 ms
with a middle 50% range of 0.070 to 2.543 ms. The 1.591 ms difference
between the two medians is a separate statistic.

Ordinary BF16 took 63.171 ms. Folded BF16 took 59.840 ms. The recommended
path cost 4.99% over ordinary BF16 and 10.83% over folded BF16, or about
30,880 tokens/s. Just 20 of 54 rounds were below 5% against ordinary BF16.
These ratios of medians describe one session and carry no latency guarantee.

## What changed

- **Overlap** schedules the low-rank correction projections and rescaling
  on a second CUDA stream after noising. The original stream computes the
  authenticated multiplication and hashes. The two join before attention.
  This tests scheduling. No hardware trace measured simultaneous execution.
- **Center** keeps the FP32 key mean reduction. Packing subtracts that mean
  and rounds to BF16 on load, eliminating a separate centered key matrix.
- **Lean** omits two diagnostic BF16 matrices after packing. At batch 16
  this avoids 20 MiB of stores per layer, or 640 MiB per forward. The
  encoded operand planes, scales, keys and proof outputs remain available.
- **Causal** changes the set of required tiles. This opt-in experimental
  kernel skips multiplication and hashing only where all positions are
  future keys. It clears the unused output slots on each replay.

Every row uses direct graph buffers, fused low-rank projections, folded
Hadamard rotation, key centering and rank-32 noise. “None” uses just those
existing optimizations with the indicated grid.

## All 16 combinations

One NVIDIA H100 80 GB HBM3 ran Llama 3.1 8B Instruct on the same 16
unpadded 128-token prompts with PyTorch 2.13.0 and CUDA 13.0.
Graph time measures the captured attention computation on real inputs
from layers 0, 15 and 31. Model time covers every layer and the output
head. Wins count full forwards faster than the previous full-grid path
within the same round.

| Grid | Changes | Graph µs | Model ms | vs BF16 | vs folded BF16 | Wins / 54 |
|---|---|---:|---:|---:|---:|---:|
| Full | None | 285.22 | 67.912 | 7.51% | 13.49% | — |
| Full | Overlap | 270.50 | 67.493 | 6.84% | 12.79% | 35 |
| Full | Center | 269.22 | 67.302 | 6.54% | 12.47% | 29 |
| Full | Overlap + center | 254.44 | 66.321 | 4.99% | 10.83% | 42 |
| Full | Lean | 280.03 | 67.907 | 7.50% | 13.48% | 30 |
| Full | Overlap + lean | 265.24 | 66.884 | 5.88% | 11.77% | 35 |
| Full | Center + lean | 264.59 | 67.249 | 6.46% | 12.38% | 32 |
| Full | Overlap + center + lean | 249.68 | 66.459 | 5.21% | 11.06% | 39 |
| Causal | None | 278.69 | 67.990 | 7.63% | 13.62% | 28 |
| Causal | Overlap | 257.13 | 66.373 | 5.07% | 10.92% | 36 |
| Causal | Center | 262.88 | 67.087 | 6.20% | 12.11% | 36 |
| Causal | Overlap + center | 239.98 | 66.116 | 4.66% | 10.49% | 45 |
| Causal | Lean | 272.85 | 67.032 | 6.11% | 12.02% | 33 |
| Causal | Overlap + lean | 251.38 | 66.457 | 5.20% | 11.06% | 42 |
| Causal | Center + lean | 256.93 | 66.652 | 5.51% | 11.38% | 39 |
| Causal | Overlap + center + lean | 235.87 | 65.922 | 4.36% | 10.16% | 48 |

The two full-grid changes each helped in isolation. Adding lean packing
to that pair saved a median 4.69 µs within the attention graph but lost
0.14 ms in the median full-forward comparison, winning 24/54. The run
does not establish an end-to-end benefit from that addition.

Holding overlap and centering fixed, skipping wholly masked tiles saved
a median 0.383 ms, with a middle 50% range of −0.508 to 1.390 ms and
34/54 wins. With lean packing also enabled the saving was 0.276 ms,
again with 34/54 wins. All four changes together produced the fastest
median, 65.922 ms. This modest gain comes with a different proof grid.

## What the checks establish

The [Hopper kernel](wgmma.py) packs four query rows per token. One proof
tile covers four rows by 64 keys. Queries 0–63 cannot attend to keys
64–127. The causal variant removes exactly those 64 tiles per sequence
and layer. Every mixed tile stays. The omitted slots contain zeroes
and must be excluded from challenges, submissions and work accounting.
They are never valid proof records.

| Across 32 layers | Full | Causal |
|---|---:|---:|
| Matched tiles | 131,072 | 98,304 |
| Omitted tiles | 0 | 32,768 |
| Fraction of rectangular grid | 100% | 75% |
| Useful causal QK multiply-accumulates | 17,314,086,912 | 17,314,086,912 |
| Logical QK multiply-accumulates computed | 34,359,738,368 | 25,769,803,776 |
| Computed positions masked by causality, in multiply-accumulates | 17,045,651,456 | 8,455,716,864 |

All 512 full opening records matched the prior [CPU replay](README.md#replay-reference).
All retained totals and hashes matched the reference byte for byte, with
zero mismatches or rejections. The causal comparison checks the retained
subset against that same reference. A deployment would need the verifier
to derive the allowed subset from authenticated geometry and positions.
The experiment changes neither the upstream verifier nor serving defaults.

All eight GPU test classes passed. Each variant also matched the reference
on the committed planes, balance factors, noised inputs, keys, correction
factors, attention output and logits. The reference matched ordinary BF16
on 95.61% of top token choices. Next-token accuracy was 36.62% versus
36.67% on ordinary BF16, with mean KL divergence 0.00821 nats across
2,048 positions. This is a regression sample.

The proof scope is the packed query–key aggregate. Per-head correctness,
probability–value products, dense layers, the output head and available
GPU capacity remain outside that proof. This experiment gives no general
eligibility guarantee on adversarial inputs.

## Measurement and reproduction

Use the [reproduction commands](README.md#reproduction) with
`--suite=factorial`. The same offline analyzer checks the full reference
opening records, the 32 per-layer retained tile counts for every variant,
the capture configuration and the timing order.

Model timings use two warmups per method followed by 54 rounds of all 18
methods, including the two BF16 controls. Each method occupies each slot
three times and follows every other method three times within rounds.
Graph timings use the same design with 16 methods and 48 rounds per sampled
layer. Each graph sample averages eight replays on resident inputs. The
table reports the median of those 144 samples per method. Times exclude
setup, graph capture, comparison passes, CPU replay and proof transport.
