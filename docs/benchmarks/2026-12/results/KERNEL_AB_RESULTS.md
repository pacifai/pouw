# H100 kernel comparison at batch 16

**Use both kernels for the tested Llama workload.** They cut elapsed time
by 43.9% at full routing coverage. Generating nine outputs per request
still took 3.70 times as long as native BF16. Decode accounts for roughly
80% of the new total. The coverage experiment below is a separate test
of selected prefill projections with all decode work left uncovered.

## Full-coverage measurements

One NVIDIA H100 80 GB HBM3 ran Llama 3.1 8B Instruct under vLLM 0.28.0.
All 16 requests had 128 prompt tokens. Prefill predicts the first output
token. Each decode step adds one token for all 16 requests. The
[benchmark guide](https://github.com/pacifai/pouw/blob/573a51d741270f5a8426d7ea6da7f839061bbf31/packed_attention/REQUEST_KERNEL_AB.md) describes the
implementation, the pinned model and the fixed challenge used for comparisons.

| Path | Prefill | Decode per step | Generate call | Time saved vs original PoUW |
|---|---:|---:|---:|---:|
| Native BF16 | 45.31 ms | 11.86 ms | 141.96 ms | — |
| Original PoUW | 317.90 ms (7.02×) | 76.83 ms (6.48×) | 934.69 ms (6.58×) | — |
| Fused attention only | 292.65 ms (6.46×) | 64.73 ms (5.46×) | 813.46 ms (5.73×) | 13.0% |
| Adapted Pearl dense kernel only | 130.06 ms (2.87×) | 64.98 ms (5.48×) | 651.60 ms (4.59×) | 30.3% |
| Both | **104.14 ms (2.30×)** | **52.32 ms (4.41×)** | **524.73 ms (3.70×)** | **43.9%** |

For the combined path this is 130% extra prefill time, 341% extra decode
time and 270% extra time overall. Relative to the original PoUW
implementation it saves 67.2% of prefill and 31.9% of decode time. The
adapted dense kernel contributes the larger prefill saving. Both changes
independently save about 12 ms per decode step.

Each PoUW configuration has eight greedy generations with alternating
native controls. Times are medians. The decode statistic takes the mean
over eight steps in each generation, followed by the median over runs.
Ratios use the common median of all 32 native measurements. The four
configurations were tested in separate blocks on the same host. The
full-call ranges were 931.55–937.10 ms for the original path and
522.56–525.34 ms for the combined path. Native vLLM used synchronous
eager execution with FlashAttention. PoUW replayed CUDA graphs for the
forward pass and output projection. Faster production baselines could
increase the relative overhead. Timings include scheduling, generation
and GPU proof capture, excluding weight preparation, compilation, graph
capture, input tokenization, evidence transfer and CPU verification.

### Accuracy and eligibility

All four PoUW paths produced the same logits, proof inputs, keys, tile
hashes and packed attention totals in the comparisons. A separate accuracy
pass supplied the true next token after recording each prediction. Native
BF16 and all PoUW paths correctly predicted 8 of 16 prefill tokens and
50 of 128 decode tokens. PoUW agreed with BF16 on 133 of 144 predictions.
Average negative log probability of the true token increased from 3.2216
to 3.2645 nats. The sample measures changes on these prompts only.

Every PoUW configuration covered all 14,336,684,720,128 useful prefill
multiply-adds and 965,042,241,536 useful decode multiply-adds. The
manifest has 200 prefill and 2,112 decode records per generation, each
covering 16 requests. The denominator includes dense projections, both
attention products and the full vocabulary head. It excludes padding,
fully masked work, elementwise operations and proof overhead.

The comparison used 36,992 per-request products and retained the same
Hadamard rotations, noise generation, commitments, corrections and
eligibility rules. For each measured generation, the benchmark checked
the retained proof data against the eager reference. Replaying the same
evidence four times would duplicate the checks, so the CPU audit uses
one identical greedy trace. The digest also matched the earlier
[full-rotation run](ROTATION_AB_RESULTS.md).

A tile is a small output block. It is eligible when Pearl's acceptance
rule produces a hash. Every CPU opening had to reproduce the GPU hash.
All 262,144 live attention tiles, all 19,584 randomly chosen dense tiles
and two additional weight checks passed. The random sample covers about
0.139% of the 14,051,136 dense tiles. Full routing coverage and a passing
sample do not imply universal eligibility or a guarantee against covert
training. These experiments use fixed challenges, local evidence and no
remote work credit.

### Rounding and correctness

Two preliminary attempts stopped on output differences before any results
were accepted. A focused H100 test exposed a difference in the fused final
addition. Keeping the FP32 addition after the completed BF16 correction
resolved the mismatch in that test. With real model inputs a second error
remained in the four-row left projection during decode. The accepted
version preserves the original BF16 reduction for that projection. Decode
still uses fused packing, the fused right projection, correction, scaling
and head reordering. The runner stopped on differences and never silently
substituted an ordinary matrix multiplication for a required PoUW product.


## How much work fits under a small overhead budget?

The separate sweep ran one projection type through the adapted dense kernel
in the first N layers during prefill. All other work used the native BF16
path, including every decode step. Each selection had 12 paired generations
alternating which implementation ran first. The baseline used the same
hooks, with zero projections selected. The reported overhead is the
median of the paired percentage increases in full generation time.

The table gives the **highest measured share of total useful matrix work**
meeting each criterion, including uncovered decode work in the denominator.
The stability check requires at least ten of twelve pairs under budget.
All winning selections were the MLP gate/up projection. The last two rows
reach the largest selection tested. No combination of projection types
was timed in this rental.

| Extra elapsed time allowed | Best coverage by median | Layers | Measured overhead | Pairs under budget | Best coverage in ≥10 pairs | Layers | Measured overhead | Pairs under budget |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1% | 25.15% | 16 | 0.96% | 6/12 | 18.86% | 12 | 0.69% | 10/12 |
| 2% | 50.30% | 32 | 1.94% | 6/12 | 37.72% | 24 | 1.27% | 11/12 |
| 3% | 50.30% | 32 | 1.94% | 12/12 | 50.30% | 32 | 1.94% | 12/12 |
| 5% | 50.30% | 32 | 1.94% | 12/12 | 50.30% | 32 | 1.94% | 12/12 |

On all 32 gate/up projections, median full-call latency was 139.88 ms
for BF16 and 142.56 ms with PoUW. The middle half of paired overheads was
1.73–2.22%. The same selection provided **53.68% prefill coverage at
5.16% prefill overhead**. It got 58 of 144 predictions right and agreed
with BF16 on 141. It left **100% of decode, all attention, the vocabulary
head and all other dense operations unchecked**. The small aggregate cost
relies on the relative time spent decoding in this short workload.

If the overhead ceiling applies to prefill time itself, the results differ.

| Prefill overhead budget | Highest prefill coverage by median | Layers | Highest prefill coverage in ≥10 pairs | Layers |
|---|---:|---:|---:|---:|
| 1% | 10.07% | 6 | 6.71% | 4 |
| 2% | 20.13% | 12 | 13.42% | 8 |
| 3% | 26.84% | 16 | 26.84% | 16 |
| 5% | 40.26% | 24 | 40.26% | 24 |

Layer choice matters. For the same 6.29% total arithmetic coverage, four
gate/up layers cost 0.13% median end-to-end overhead and eight MLP down
layers cost 2.83%. One small query/key/value projection measured slightly
faster than BF16, consistent with timing noise. The per-projection
measurements cannot establish additivity across mixed selections.
A useful next comparison would hold all gate/up layers fixed and add
down and query/key/value projections until the 3% and 5% limits are crossed.

For example, if separate median overheads added exactly, all 32 gate/up
layers plus the first two down projections would cost 2.70% at 51.87%
coverage. Adding eight down projections instead would cost 4.76% at
56.59% coverage. These are candidates for measurement only. Shared
resources and the changed intermediate values may affect the combined
cost. None of the table entries rely on that assumption.

### Limits for compute accounting

The sweep checks the declared layer schedule, stable keys and tile hashes
on repeat runs, and greedy logits. The CPU replay for the four full paths
does not apply to the partial runs. Those rows measure work sent through
PoUW. They have no independent eligibility estimate. A predictable
selection cannot establish that the remaining work was performed. A
fraction of model multiply-adds also does not measure GPU occupancy or
power. Treat both the unselected work and the possibility of unused
capacity separately in any capacity bound.

As a comparison, one could run the complete PoUW path on only a fraction
of equal-sized batches. Using 3.6964× full latency, the estimated fraction
that fits at average overhead b is b / (3.6964 − 1). For 1%, 2%, 3% and 5%
this gives about 0.37%, 0.74%, 1.11% and 1.85% of batches respectively.
This arithmetic assumes serial execution, a stable mix and no switching
costs. It neither times a sampling implementation nor establishes a
security property for the other batches.

## Detailed sweep

Each row reports the median overhead relative to the paired native call.
The work share covers the complete nine-output workload. Agreement is the
number of top predictions shared with BF16, out of 144.

| Projection | First N layers | Work share | Prefill overhead | Generation overhead | Middle 50% of generation overhead | Correct | Agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP gate/up | 1 | 1.57% | 0.13% | 0.06% | -0.31% to 0.42% | 58 | 144 |
| MLP gate/up | 2 | 3.14% | 0.36% | 0.27% | -0.04% to 0.44% | 58 | 144 |
| MLP gate/up | 3 | 4.72% | 0.21% | 0.20% | -0.18% to 0.35% | 58 | 143 |
| MLP gate/up | 4 | 6.29% | 0.63% | 0.13% | -0.05% to 0.56% | 58 | 143 |
| MLP gate/up | 5 | 7.86% | 1.03% | 0.36% | 0.04% to 0.51% | 58 | 142 |
| MLP gate/up | 6 | 9.43% | 0.76% | 0.26% | 0.11% to 0.40% | 58 | 143 |
| MLP gate/up | 8 | 12.57% | 1.33% | 0.61% | 0.28% to 1.06% | 58 | 142 |
| MLP gate/up | 12 | 18.86% | 1.96% | 0.69% | 0.63% to 0.89% | 58 | 139 |
| MLP gate/up | 16 | 25.15% | 2.45% | 0.96% | 0.55% to 1.12% | 58 | 139 |
| MLP gate/up | 24 | 37.72% | 3.64% | 1.27% | 1.10% to 1.40% | 58 | 141 |
| MLP gate/up | 32 | 50.30% | 5.16% | 1.94% | 1.73% to 2.22% | 58 | 141 |
| MLP down | 1 | 0.79% | 1.52% | 0.37% | 0.12% to 0.66% | 58 | 144 |
| MLP down | 2 | 1.57% | 2.45% | 0.76% | 0.60% to 1.02% | 59 | 139 |
| MLP down | 4 | 3.14% | 4.52% | 1.47% | 1.27% to 1.52% | 59 | 139 |
| MLP down | 6 | 4.72% | 6.83% | 2.31% | 2.22% to 2.47% | 58 | 139 |
| MLP down | 8 | 6.29% | 8.54% | 2.83% | 2.64% to 3.18% | 59 | 138 |
| Query/key/value | 1 | 0.34% | -0.11% | -0.04% | -0.40% to 0.22% | 58 | 144 |
| Query/key/value | 2 | 0.67% | 0.34% | 0.16% | -0.01% to 0.30% | 58 | 144 |
| Query/key/value | 4 | 1.35% | 1.56% | 0.52% | 0.26% to 0.86% | 58 | 143 |
| Attention output | 1 | 0.22% | 0.32% | 0.13% | 0.01% to 0.24% | 58 | 144 |
| Attention output | 2 | 0.45% | 0.71% | 0.41% | -0.16% to 0.60% | 58 | 144 |

## Reproducibility and cost

The local CPU run passed 101 tests and skipped 16, including GPU-only tests.
The final H100 attempt matched all 147 uploaded source files. The code patch
applies cleanly against `a0c910f`. The terminated rental ran for 27 minutes
6 seconds including two failed attempts, recovery checks, 667 seconds of
CPU verification and the partial sweep. At $4.39 per hour the GPU charge
is estimated at $1.98 before storage and tax. RunPod termination was
verified at 15:03:48 UTC on December 19, 2026.

[Measurements and source hashes](kernel-ab-measurements.json) · [Cumulative patch](../patches/kernel-ab.patch.gz) · [Benchmark procedure](https://github.com/pacifai/pouw/blob/573a51d741270f5a8426d7ea6da7f839061bbf31/packed_attention/REQUEST_KERNEL_AB.md)
