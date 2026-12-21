# H100 BF16 checkpoint results

**All six checkpoint intervals preserved the plain custom kernel's output
bits. The custom kernel differed from vLLM.** At batch 16, recording every
64 elements added 2.9% to generation time relative to the plain kernel.
The same run took 3.53 times as long as vLLM. Most of this gap was already
present before checkpointing.

The [benchmark](HOPPER.md) ran on one H100 80 GB HBM3 with CUDA 13.0,
PyTorch 2.13.0+cu130, vLLM 0.28.0 and Llama 3.1 8B. The successful
[source revision](https://github.com/pacifai/pouw/commit/9bf0e07d8a77bbf4ca812a684e2d81c4d5980c57)
puts the active environment's Ninja on the executable path for startup.
All counts and times below come from the complete run after that fix.

## Bitwise agreement

A is native eager vLLM. B replaces all four dense projections in each of
32 layers and the vocabulary head. C adds a rolling update on the raw FP32
accumulator bits every 16 to 512 elements and a final per-tile digest.
All arms use native fused FlashAttention with no internal checkpoints.

* All 384 tile digests from the integer fixtures matched the CPU reference.
* Each C arm matched B on all 6,390,678,272 values in the layer audit
  and all 35,783,424 logits per pass. Timed repetitions also matched their
  respective warmups. The three repetitions use the same inputs.
* Comparing B or any C arm with A, 110,358 of 3,975,936 prefill logits
  differed (2.78%), all at batch 1. In decode, 26,987,838 of 31,807,488
  differed (84.85%). A difference counts a value with any changed bit,
  regardless of magnitude.
* Every arm agreed on the highest-scoring token at all 279 evaluated
  positions. These were teacher-forced histories with related prompts.
  This is a small agreement test. It cannot establish accuracy on other
  inputs or identical free-running generations.

| Batch | Prefill logit differences | Decode logit differences | First prefill difference | First decode difference |
|---:|---:|---:|---|---|
| 1 | 110,358 | 897,669 | Layer 0 MLP down | Layer 0 attention output |
| 2 | 0 | 1,747,310 | None | Layer 0 attention output |
| 4 | 0 | 3,500,039 | None | Layer 0 attention output |
| 8 | 0 | 6,960,486 | None | Layer 0 attention output |
| 16 | 0 | 13,882,334 | None | Layer 0 attention output |

The first decode difference occurred in the output projection **after**
fused attention at every step. Later differences can reflect propagation
through the model. With identical synthetic inputs, isolated B versus
PyTorch linear differed on 4,610 of 28,304,256 outputs across 34 shapes.
The differences came from the attention output projection (243), MLP
down projection (4,298) and isolated probability–value product (69).
All 6 checkpoint intervals matched the isolated B control. The isolated
attention products are separate measurements and do not measure the cost
of adding checkpoints to fused attention.

## Timings

Each generation processes 128 prompt tokens per request followed by eight
decode steps. Times are medians in milliseconds. Decode is the mean per
step within each trial. The last two columns use the median of three
paired time ratios, so they can differ from ratios of the displayed
medians. Generation includes scheduling, sampling and the benchmark's
common instrumentation. It excludes transferring or verifying proofs.

| Batch | Arm | Prefill | Decode per step | Generation | Generation / A | Generation change vs B |
|---:|---|---:|---:|---:|---:|---:|
| 1 | A | 14.71 | 13.04 | 119.59 | 1.00× | – |
| 1 | B | 62.70 | 38.08 | 368.02 | 3.05× | – |
| 1 | C16 | 48.91 | 39.80 | 367.88 | 3.02× | 0.0% |
| 1 | C32 | 46.09 | 38.91 | 358.11 | 2.99× | -2.1% |
| 1 | C64 | 44.48 | 38.64 | 354.52 | 2.94× | -3.5% |
| 1 | C128 | 64.12 | 38.63 | 374.00 | 3.13× | +1.7% |
| 1 | C256 | 64.04 | 38.24 | 370.40 | 3.10× | +1.0% |
| 1 | C512 | 64.32 | 38.89 | 376.16 | 3.15× | +2.4% |
| 2 | A | 13.92 | 12.67 | 115.90 | 1.00× | – |
| 2 | B | 72.22 | 38.25 | 379.12 | 3.30× | – |
| 2 | C16 | 65.88 | 40.17 | 388.23 | 3.31× | +2.5% |
| 2 | C32 | 61.48 | 39.36 | 377.09 | 3.26× | -0.6% |
| 2 | C64 | 59.54 | 39.20 | 373.51 | 3.27× | -1.1% |
| 2 | C128 | 74.82 | 39.93 | 395.62 | 3.41× | +3.3% |
| 2 | C256 | 74.68 | 39.58 | 391.87 | 3.38× | +3.0% |
| 2 | C512 | 74.43 | 39.67 | 392.76 | 3.41× | +3.6% |
| 4 | A | 19.78 | 18.34 | 167.15 | 1.00× | – |
| 4 | B | 98.80 | 38.83 | 410.74 | 2.47× | – |
| 4 | C16 | 104.25 | 41.10 | 434.40 | 2.58× | +6.0% |
| 4 | C32 | 98.08 | 40.33 | 422.00 | 2.52× | +2.2% |
| 4 | C64 | 95.07 | 39.94 | 415.95 | 2.49× | +1.3% |
| 4 | C128 | 112.65 | 40.45 | 437.73 | 2.62× | +6.0% |
| 4 | C256 | 112.07 | 40.32 | 436.02 | 2.62× | +6.2% |
| 4 | C512 | 112.01 | 40.25 | 435.39 | 2.61× | +5.6% |
| 8 | A | 25.03 | 18.24 | 172.96 | 1.00× | – |
| 8 | B | 196.17 | 39.88 | 518.13 | 3.00× | – |
| 8 | C16 | 199.93 | 42.29 | 540.15 | 3.12× | +4.2% |
| 8 | C32 | 187.63 | 41.57 | 521.82 | 3.02× | +0.9% |
| 8 | C64 | 181.07 | 41.12 | 511.84 | 2.96× | -1.1% |
| 8 | C128 | 208.53 | 41.01 | 538.57 | 3.10× | +3.9% |
| 8 | C256 | 207.57 | 41.16 | 538.89 | 3.09× | +4.0% |
| 8 | C512 | 206.84 | 41.09 | 537.45 | 3.11× | +3.9% |
| 16 | A | 45.88 | 18.97 | 200.64 | 1.00× | – |
| 16 | B | 350.28 | 41.76 | 687.22 | 3.43× | – |
| 16 | C16 | 389.35 | 43.96 | 744.00 | 3.73× | +8.6% |
| 16 | C32 | 370.10 | 43.23 | 718.78 | 3.60× | +4.7% |
| 16 | C64 | 356.82 | 43.19 | 704.57 | 3.53× | +2.9% |
| 16 | C128 | 407.99 | 42.38 | 749.68 | 3.76× | +9.4% |
| 16 | C256 | 406.03 | 43.21 | 754.63 | 3.76× | +9.8% |
| 16 | C512 | 405.12 | 43.35 | 754.81 | 3.77× | +9.6% |

C64 had the lowest median generation time among the checkpointed
variants at all five batch sizes. It added 1.9% to 4.1% to the decode
step relative to B. Some small-batch prefill timings were faster than B.
The variants compile separately and change synchronization and register
usage. The timings measure the net cost of each compiled variant. They
do not isolate the cost of a single hash instruction or explain the
nonmonotonic changes at larger intervals.

For a bit-identical implementation, the first checks to repeat are the
layer 0 output projection at decode shapes and the down projection at
128 rows. Preserve the native reduction order and compare on identical
input bytes before changing checkpoint frequency.

The complete run contained 272 isolated measurements, 40 layer audits
and 120 timed generations. Its JSONL SHA-256 was
`ecaba2388752bca96f0ceab4544c1172d5d476611c7901947745726a3f01af64`.
This study assigns no proof-of-work credit.
