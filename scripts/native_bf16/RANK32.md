# BF16 with rank-32 noise and correction

On SmolLM2-135M on CPU, correction left **37 of 837 top predictions
changed** on identical token histories. Perplexity went from 26.844 to
26.875. Decode took 103% longer at batch 1 and 29% longer at batch 16.
These are measurements of an unfused implementation on a six-thread
arm64 CPU. H100 performance remains unmeasured for this experiment.

## What changed between runs

Both arms call the same main matrix multiplication once per projection
with BF16 activations and weights. The clean arm uses the original values.
The other arm adds noise to both operands and subtracts the intended
contribution in FP32. With activations X and weight rows W, the
[implementation](rank32.py) computes

```text
X' = BF16(X + U Fᵀ)
W' = BF16(W + V Gᵀ)
Y  = BF16(product(X', W') − U (W F)ᵀ − (X G + U (Fᵀ G)) Vᵀ)
```

Each factor has 32 columns. Each update has rank at most 32 before
rounding, bounded by its dimensions for small batches. We chose a
noise scale of 1. The expected root mean square of the added noise
matches that of its operand row before rounding. V, F and G stay fixed
per weight matrix. We cache W', W F and Fᵀ G and draw a new U for
each call. Activation noise generation and all online corrections
are timed. Preparing the 211 weight matrices took 162 ms once.

Expanding the product in exact arithmetic cancels both linear terms
and the cross term. Rounding the shifted operands to BF16 changes the
offsets actually applied. The correction uses the intended offsets,
so even a wider output accumulator leaves an error.

The random factors are reproducible test inputs. The experiment omits
checkpoint hashing, proof generation and verification. It establishes
no protection against specially chosen matrices and awards no work credit.

## Small-model CPU results

[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)
ran all seven linear projections in each of 30 layers and the vocabulary
head. We checked that the clean prefill logits matched the original model
bit for bit at every batch size. Both arms used the original attention
implementation. QK (query times key) and PV (probability times value)
received no direct noise.

The 31 prompts use overlapping windows of [short passages](noise_serving.py)
with disjoint target spans. We measured one prediction at the end of a
128-token prompt and eight during decode. Both arms received the same
known continuation after each prediction. Repeating the 279 target
positions with three draws of activation noise yielded 837 comparisons.
The three draws changed 11, 16 and 10 predictions respectively.

| Phase | Changed top prediction | Clean next-token accuracy | Corrected accuracy | Clean perplexity | Corrected perplexity |
|---|---:|---:|---:|---:|---:|
| Prefill | 2/93 (2.15%) | 32.26% | 32.26% | 19.231 | 19.459 |
| Decode | 35/744 (4.70%) | 31.85% | 32.53% | 27.987 | 27.982 |
| Combined | 37/837 (4.42%) | 31.90% | 32.50% | 26.844 | 26.875 |

The top five predictions shared 96.44% of their tokens on average.
90.02% of logits differed in their bits. The norm of the logit error
was 2.12% of the clean logit norm. The sample is too small to infer
a general quality gain or loss. It also leaves open how often a freely
generated sequence would diverge.

The table shows clean → corrected milliseconds. Each time is the median
of three measurements after warmup. Percentages use the median of the
three paired ratios, so they can differ from ratios of column medians.
We alternated arm order. Decode is the mean step time within a run.
Total is wall time for one prefill plus eight decode steps with a cache.

| Batch | Prefill (ms) | Added | Decode step (ms) | Added | Total (ms) | Added |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 184.60 → 216.26 | 16.6% | 7.82 → 15.85 | 102.6% | 247.38 → 344.56 | 40.2% |
| 2 | 356.62 → 403.96 | 13.3% | 10.08 → 19.26 | 91.1% | 437.45 → 558.25 | 27.6% |
| 4 | 705.95 → 793.07 | 12.3% | 14.56 → 24.06 | 67.2% | 819.61 → 985.36 | 20.2% |
| 8 | 1428.64 → 1559.97 | 9.2% | 23.23 → 36.14 | 57.5% | 1614.77 → 1860.80 | 14.7% |
| 16 | 2780.29 → 3019.63 | 8.6% | 41.28 → 54.13 | 29.0% | 3125.06 → 3452.97 | 10.8% |

## Effect of product rounding

The CPU BF16 linear operation returns a BF16 product. Both arms widen
that result to FP32 and return BF16 after any correction. For a separate
reference we widened the BF16 inputs to FP32 before multiplying in both
arms. That keeps the product in FP32 until the final cast. Each comparison
uses its own matched clean result.

We also tested the two [Llama 3.1 8B sample projections](README.md#run-locally)
with synthetic input rows of sizes 1, 2, 4, 8, 16 and 128 and three noise
draws. Each row of the table pools 4,884,480 output comparisons. Relative
error is the norm of the difference divided by the clean output norm.

| CPU product | Relative error before correction | After correction | Changed BF16 values after correction |
|---|---:|---:|---:|
| BF16 output | 172.568% | 0.621% | 72.42% |
| FP32 reference | 172.568% | 0.524% | 68.16% |

On the full small model the FP32 reference changed 38/837 top predictions
against its clean counterpart. Perplexity went from 26.860 to 26.943.
The wider product alone did not restore exact outputs.

## Reproduce

For CPU use the [local environment and BF16 sample](README.md#run-locally)
with Transformers 4.48.3. Place the pinned SmolLM2-135M config, tokenizer
and safetensors weights in `data/smol`. The runner checks the weights digest.

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=6
python scripts/native_bf16/noise_bench.py --device cpu --model data/native.safetensors --out runs/rank32-cpu
python scripts/native_bf16/noise_cpu.py --model data/smol --out runs/rank32-cpu
python scripts/native_bf16/noise_cpu.py --model data/smol --fp32-reference --out runs/rank32-wide
python scripts/native_bf16/noise_report.py runs/rank32-cpu/rank32.jsonl
python scripts/native_bf16/noise_report.py runs/rank32-cpu/model.jsonl
python scripts/native_bf16/noise_report.py runs/rank32-wide/model.jsonl
```

For a provisioned H100, use the [model and environment from A/B/C](HOPPER.md#run-on-a-provisioned-h100)
with CUDA PyTorch supporting BF16 matrix products with FP32 output. Both
arms use the same Hopper kernel with FP32 accumulator output, followed by
the BF16 cast after any correction. The serving test covers 128 fused or
individual projections and the head per step. FlashAttention is unchanged.
The separate synthetic QK and PV tests reuse a fixed right operand and
cannot estimate the cost of modifying attention in a live cache.

```bash
python scripts/native_bf16/noise_bench.py --model "$MODEL" --out runs/rank32-h100
python scripts/native_bf16/noise_report.py runs/rank32-h100/rank32.jsonl
```
