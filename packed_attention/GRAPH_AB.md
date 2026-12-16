# Graph buffers and low-rank correction on Hopper

This study measures one 128-token prefill through all 32 layers and the
output logits of Llama 3.1 8B Instruct. Each batch uses the same prompts,
job headers, key centering, folded Hadamard rotation and rank-32 noise as
the [preparation study](PREP_SWEEP.md).

**The two changes together cut median latency by 7.6–12.2% across six
batch sizes.** They beat the previous proof path in all 240 paired rounds.
At batch 32, overhead fell from 14.3% to 5.5% against ordinary BF16.
Against folded BF16 it reached 9.5%. The 10% threshold is sensitive to
timing variation. At batch 32 the optimized path stayed below it in
38 of 40 rounds against ordinary BF16 and 23 of 40 against folded BF16.

## Full-forward results

One H100 80 GB HBM3 ran PyTorch 2.13.0 with CUDA 13.0. All times are median
synchronized wall milliseconds. “Previous” is the combined preparation
path retimed on the same GPU. “Both” includes direct graph input and output
plus fused correction projections. Percentages use unrounded medians.

| Batch | BF16 | Folded BF16 | Previous | Both | Previous vs BF16 | Both vs BF16 | Both vs folded | Tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13.32 | 12.29 | 16.83 | 15.54 | 26.4% | 16.7% | 26.5% | 8,235 |
| 2 | 14.20 | 13.74 | 19.41 | 17.45 | 36.7% | 22.9% | 27.0% | 14,672 |
| 4 | 19.74 | 18.53 | 25.95 | 23.26 | 31.5% | 17.9% | 25.6% | 22,008 |
| 8 | 32.64 | 31.30 | 41.42 | 36.38 | 26.9% | 11.5% | 16.2% | 28,150 |
| 16 | 64.89 | 62.37 | 76.00 | 68.77 | 17.1% | 6.0% | 10.3% | 29,779 |
| 32 | 125.41 | 120.83 | 143.34 | 132.32 | 14.3% | 5.5% | 9.5% | 30,956 |

Batch 16 delivered 96% of batch 32's throughput with about half the batch
latency, excluding time spent waiting for requests. Batch 2 still had the
largest overhead. This experiment covers fixed-length prefill only.

## Separate effects

The times below use the same controls. Savings are per-round differences
from the previous proof path in milliseconds, summarized by their median
and the 25th and 75th percentiles. Differences of medians can differ from
these paired savings.

| Batch | Inputs | Output | Direct I/O | Projections | Both | Both paired savings [Q1, Q3] | Both wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16.53 | 16.68 | 16.40 | 16.00 | 15.54 | 1.28 [1.18, 1.41] | 40/40 |
| 2 | 19.12 | 19.26 | 18.93 | 17.98 | 17.45 | 1.96 [1.94, 1.98] | 40/40 |
| 4 | 25.54 | 25.58 | 25.18 | 23.84 | 23.26 | 2.66 [2.59, 2.76] | 40/40 |
| 8 | 39.82 | 39.44 | 38.76 | 36.99 | 36.38 | 5.10 [4.64, 5.37] | 40/40 |
| 16 | 72.31 | 72.05 | 71.53 | 69.75 | 68.77 | 7.60 [6.53, 8.51] | 40/40 |
| 32 | 140.96 | 140.02 | 139.95 | 136.34 | 132.32 | 10.40 [8.65, 12.74] | 40/40 |

Projection fusion was the larger standalone gain in every batch. At batch
32 it saved a paired median of 6.96 ms. Direct buffers alone saved 3.84 ms.
Adding direct buffers to fusion saved another 3.60 ms in the median paired
round and won 31 of 40 rounds. At batches 1 through 8 the same addition
saved 0.46–0.67 ms and won all 160 paired rounds.

## Accuracy and scope

All six proof paths produced identical logits on the measured prompts.
The table compares the optimized path with ordinary BF16. Top-1 agreement
is the fraction of positions where both choose the same token. Accuracy
is the fraction predicting the observed next token. Mean KL divergence
measures the change in the predicted distribution. Prompts are nested
subsets of the same 32 sequences, too few for a general quality estimate.

| Batch | Matched tiles | Top-1 agreement | BF16 accuracy | Proof accuracy | Mean KL (nats) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8,192 | 96.09% | 35.16% | 37.50% | 0.01148 |
| 2 | 16,384 | 95.31% | 32.81% | 33.20% | 0.00589 |
| 4 | 32,768 | 95.51% | 37.11% | 37.50% | 0.00770 |
| 8 | 65,536 | 95.21% | 37.11% | 36.91% | 0.00744 |
| 16 | 131,072 | 95.61% | 36.67% | 36.62% | 0.00821 |
| 32 | 262,144 | 95.21% | 36.47% | 36.60% | 0.00826 |

All 516,096 packed QK tiles across the six checked batches matched, with
zero rejections and zero mismatches. A tile is a 4 × 64 block of the
aggregate product. Batches 1 and 2 used fresh CPU verification for 24,576
tiles. The other batches matched 491,520 tiles through the previously
verified opening records. These counts include repeated prompts across
batches. They count each reference case once, independently of timing
rounds and the number of equivalent implementations.

The first GPU preflight caught a signed-zero difference in the fused
kernel. Flipping the BF16 sign bit explicitly fixed the discrepancy.
All seven required GPU test classes passed before the reported timings.

## What changes

| Method | Change from the combined preparation kernels |
|---|---|
| `combined` | Reference with fused packing, batched commitments and batched noising. |
| `inputs` | Q and K position maps and the V projection write directly to the input buffers of the captured CUDA graph. |
| `output` | Attention writes tokens in the layout the output projection consumes. A view replaces the layout copy. |
| `direct` | Both buffer changes. |
| `projections` | One Triton kernel builds both low-rank correction factors from the noised operands. It preserves each intermediate BF16 rounding step. |
| `both` | Both buffer changes and the fused projection kernel. |

The [graph input writers](graph_io.py) require one sequential forward on
the graph's owner stream, fixed shapes and no key/value cache. They check
the layer order and the address, shape, dtype and strides of each input
before replay. The next layer may reuse the buffers after the previous
layer's consumer has been queued on the same stream. Overlapping requests
would need separate buffers or explicit synchronization.

The [projection kernel](fused_projections.py) reads FP8 operands directly
and converts blocks to BF16 on chip. Each of the two key blocks per head
computes a small 32 × 32 product locally. This duplicates some arithmetic
and removes separate conversion, matrix multiplication and concatenation
launches. The kernel runs after the aggregate proof and hashes are computed.

## Checks and timing

The benchmark aborts on a skipped GPU preflight, a missing layer or a
failed comparison. At each layer it checks packed operands, scales,
noised operands, keys, opening data, totals, hashes, both correction
factors and attention outputs against `combined` byte for byte. A separate
forward checks the actual direct writes against the original producers,
replays the reference on the same inputs and compares the products.
Every proof variant must also match the reference logits exactly.

The proof still covers only the packed query–key (QK) aggregate across
eight head groups. The checks above are local regressions. They provide
no new guarantee about individual heads, the probability–value product,
dense layers, output head, adversarial eligibility or idle capacity.
No rank, challenge, admissibility threshold or tile selection changes.

Each method runs twice for warmup and then 40 times in a rotating order.
Each method occupies each of eight positions five times. Timings include
the full forward and synchronization. They exclude model preparation,
graph capture, comparison passes, CPU verification and remote submission.
See [reproduction and replay](README.md#reproduction) for the
`graph-ab` commands and the reference opening checks.
