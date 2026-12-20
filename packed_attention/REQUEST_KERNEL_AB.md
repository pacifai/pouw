# Batch-16 Hopper kernel comparison

Run `request-kernel-ab` on one H100 with the same Llama 3.1 8B Instruct
checkpoint, 16 prompts of 128 tokens and eight decode steps as the
[rotation experiment](ROTATION_AB.md). All four PoUW configurations keep
the Hadamard transforms on all products. They cover every dense layer,
the full vocabulary projection and both attention matrix products.

| Configuration | Dense products | Attention preparation and correction |
|---|---|---|
| original | Per-request baseline | Per-request baseline |
| attention | Per-request baseline | Fused |
| pearl | Adapted Pearl SM90 | Per-request baseline |
| both | Adapted Pearl SM90 | Fused |

The dense kernel is an adaptation of Pearl's pinned Hopper implementation.
It selects the key by the row of the 4 × 64 proof tile. Each request owns
32 tile rows in a 128-token projection and one tile row during decode or
at the vocabulary head. The kernel retains every pre-correction digest.
It accumulates the correction separately in FP32 before adding it to the
raw product. The four rows for a single-token projection remain FP32 until
averaging. The source adapter verifies both upstream source hashes and
loads separate modules in the temporary directory of the benchmark process.

Attention combines packing, per-head balancing and quantization in one
CUDA launch per operand pair. Triton computes both low-rank projections
at prefill. Decode uses the original four-row BF16 product on the left
and the fused projection on the right, preserving the original rounding.
Both phases combine correction, scaling and head reordering. Commitments, noising,
the original authenticated multiplication, the causal mask, attention
softmax and both independently keyed decode blocks stay in place.

Warmup compares the two implementations on the same inputs at every affected
product. The timed calls only execute the selected kernels. Each configuration
gets separate CUDA graphs and eight paired greedy generations with native
BF16, alternating order. The denominator for the main ratios is the median
of all native runs. The raw timings also allow comparison against each
configuration's own paired controls. Accuracy uses identical true token
histories in a separate pass.

Require all records in order and byte comparisons with the original eager
path on logits, keys, tile hashes, encoded operands and packed totals.
Missing records or a mismatch abort the benchmark. One independent CPU
replay of the identical greedy evidence checks every live attention tile,
a fresh random dense tile for each product, request and step, plus extra
checks on corrected columns. Policy rejections are recorded as failures.
Dense eligibility is sampled. The benchmark grants no remote work credit.

## Partial prefill experiment

The follow-up begins only if the full-coverage replay passes. It replaces
one kind of projection in the first N layers of prefill with the adapted
Pearl kernel, including its normal rotation and correction. Each selected
projection uses a CUDA graph. Other operators run in native eager BF16.
The control has the same hooks and no selected projections. This compares
two implementations of vLLM inference with the same scheduler and inputs.
The timing includes graph input copies. The two full-model graphs per
step used in the four-way comparison do not apply to the partial runs.

Each of 21 selections gets 12 paired greedy generations, alternating which
goes first. Compare the elapsed time ratio within each pair. Report the
highest coverage with a median ratio under each time budget and how often
it stayed under the budget. Separately require 10 of 12 pairs under budget
as a stability check. When no selection meets a threshold, report that
outcome directly. These are short-run observations, not confidence bounds
or estimates of an optimum over other schedules.

Count the useful multiply-adds in every selected prefill projection divided
by the full model's useful multiply-adds. The numerator excludes all
attention products, the vocabulary head and every decode multiplication.
Check scheduled layers, retained commitment keys, tile hashes and greedy
predictions on repeated runs. The full-coverage CPU replay does not attest
to these different partial traces. Layer selection is predictable, leaving
all unselected work unchecked.

Review the rental plan with the command below. It does not rent a GPU.

```sh
python3 packed_attention/run_pod.py plan \
  --gpu 'NVIDIA H100 80GB HBM3' --max-hours=1.25 --max-gpu-price=4.40 \
  --retry-minutes=8 --setup-max-minutes=12 \
  --benchmark-arg=--suite=request-kernel-ab \
  --model-revision=a2856192dd7c25b842431f39c179a6c2c2f627d1 \
  --out packed_attention/runs/kernel-ab --env-file .env
```

After approval, use `uv run --script packed_attention/run_pod.py run`
with the same options and `--yes`. Choose a fresh output directory.
For the CPU source-adaptation test, set `PEARL_GEMM_SOURCE` to the pinned
checkout's `miner/pearl-gemm/src/pearl_gemm/mixed_gemm` directory.
