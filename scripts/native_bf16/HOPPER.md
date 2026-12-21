# BF16 accumulator checkpoints on H100

[H100 measurements](HOPPER_RESULTS.md) include all five batch sizes
and six checkpoint intervals, with the first bitwise differences by phase.

This benchmark asks two separate questions. Does a custom BF16 kernel
match vLLM, and does reading its accumulators change its result or cost?
The measurements require an H100. Compilation and CPU tests alone do
not establish bitwise accuracy or performance.

| Arm | Serving path |
|---|---|
| A | The original vLLM BF16 model in eager mode |
| B | A custom Hopper kernel for every dense projection and the vocabulary head |
| C | The same kernel family with checkpoints every 16, 32, 64, 128, 256 or 512 elements of the inner dimension |

Compare B with A for the cost of changing kernels, C with B for the
incremental checkpoint cost, and C with A for end-to-end overhead. A
match between B and C alone says nothing about equality with A.

## What runs

[The kernel](hopper.cu) issues Hopper warp-group matrix multiply and
accumulate instructions on BF16 operands with FP32 accumulators. Each
instruction consumes 16 elements of the inner dimension. Each group
computes 64 output features for 8, 16 or 64 physical rows. Inactive rows
are zero padded and never returned. Every 64 elements the kernel waits
before reusing shared memory. The 16 and 32 variants add earlier waits.
There is a final checkpoint even when the interval exceeds the remaining
inner dimension.

C reads each accumulator's raw 32 bits, updates a rolling integer value
per output, then folds each 4 by 64 output tile to 16 words. A separate
GPU kernel computes one keyed BLAKE3 digest per tile. The timed path
includes both kernels. This is a benchmark with a fixed public test key.
It discards the digests after use, issues no remote proofs and awards no
work credit. The [CPU reference](hopper.py) checks every digest and both
BF16 outputs on small integer inputs with exactly representable partial
sums. A discrepancy stops the run.

The [serving experiment](serving.py) runs Llama 3.1 8B with batches of
1, 2, 4, 8 and 16, 128 prompt tokens and eight decode steps. Every arm
feeds the same tokens into the next step. This keeps histories matched
even when logits differ. Sampling is greedy before the forced tokens
replace the sampled ones.

* All 32 layers run the query/key/value, attention output, gate/up and
  down projections, followed by one vocabulary head per step. A missing
  or out-of-order call fails the run.
* All arms retain vLLM's native fused FlashAttention and cache.
  Its output is checked in the layer audit. Its internal query–key (QK)
  and probability–value (PV) products have **no checkpoints**.
* An untimed pass compares each layer's projection and attention outputs
  and the head bit for bit. It records the first difference per step.
  Differences in later layers can arise from an earlier change.
* Three interleaved repetitions measure synchronized prefill and decode
  steps and wall time for generation. All arms capture inputs and logits
  on device. The timed trials compare raw logits against the A, B and
  same-arm warmup outputs after timing. The report shows medians of
  paired ratios. Timings exclude proof transfer and remote verification.

[Isolated measurements](bench.py) use synthetic inputs with layer 0
and vocabulary weights, plus synthetic single-head QK and PV at lengths
1 and 128 against 8,192 keys. A here is PyTorch BF16 linear. Each arm
uses the same inputs, with eight rotated rounds of 20 CUDA graph replays
measured by GPU events. These isolated attention timings cannot predict
the overhead of modifying fused FlashAttention.

## Run on a provisioned H100

Use CUDA 13.0 with nvcc, vLLM 0.28.0, PyTorch with CUDA, NumPy,
safetensors and the Python blake3 package. Use a local Hugging Face
download of `unsloth/Meta-Llama-3.1-8B-Instruct` at revision
`a2856192dd7c25b842431f39c179a6c2c2f627d1` with download metadata.
Set `MODEL` to that directory. The program refuses to substitute a
different model, device or unsupported shape.

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_PLUGINS="" VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python scripts/native_bf16/bench.py --model "$MODEL" --out runs/native-abc
python scripts/native_bf16/report.py runs/native-abc/bf16.jsonl
```

The [report](report.py) requires all batches, intervals, trials and
checkpoint tests. A nonzero mismatch count is a result and stays visible.
The JSON lines retain per-step counts, first differences, top-1 changes
and individual timings for follow-up.

Run the CPU tests without a model or GPU using
`python -m pytest -q scripts/native_bf16`.
