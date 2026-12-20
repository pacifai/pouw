# Batch-16 comparison of Pearl and per-request commitments

Run the `request-five` suite on one H100 with the pinned Llama 3.1 8B Instruct
checkpoint and vLLM 0.28.0. Use the same [offline schedule](VLLM_REQUESTS.md)
for each run. Each request has a 128-token prompt. Prefill includes sampling
the first output token. Each of the eight subsequent decode steps consumes
the previous output and produces one new token per request.

| Path | Dense projections | Vocabulary projection | Attention |
|---|---|---|---|
| Native | BF16 | BF16 | FlashAttention |
| Stock | Pearl with upstream admission rules | BF16 | FlashAttention |
| Strict | Pearl with mandatory mining | Pearl | FlashAttention |
| Dense | Per-request commitments | Per-request commitments | FlashAttention |
| Full | Per-request commitments | Per-request commitments | Per-request commitments on both matrix products |

Stock loads the unpatched Python sources for the plugin, mining client and
GPU kernels from the pinned upstream commit. The shared Rust library includes
the local tile hash diagnostic. Strict uses the repository patches to wait for
capacity and cover the output head. Both plugin processes receive a fixed
job over a private local socket. The hard target makes wins rare. The
per-request paths use the existing diagnostic challenges and retain hashes.
No work is sent to an external service.

vLLM's cache memory setting includes the workspace that Pearl reserves for
mining. The harness adds 6,912 MiB for stock and 2,048 MiB for strict to
the 2,048 MiB cache target. The custom paths compile their own extensions.
The plugin processes also need Ninja on the executable search path for
FlashInfer warmup.

Two controls isolate the FP8 plugin with mining disabled and CUDA graph
replay of the full path. Compare the stock plugin with its mining-disabled
control to estimate the incremental cost of mining at observed coverage.
The five main paths use eager execution. Three processes run sequentially.
One measures stock Pearl with mining on and off, the second measures strict
Pearl and the third alternates native and custom paths. Each path has eight timed
generations after warmup. Compare medians across paths. Step timings include
GPU synchronization and route observation. Preparation, validation and CPU
replay are outside the timed steps.

## Coverage and prediction quality

The denominator counts useful multiply-adds in all 32 layers, including
both causal attention products and one full vocabulary projection per
request per step. Exclude padding, masked positions and proof overhead.
Every plugin trace checks the sequence of layers and matrix shapes. A
covered call must return the noisy result with hit recording enabled.
The trace marks a covered call with `+`, an ordinary fallback with `-` and
a noisy result without hit recording with `x`. The per-request paths
check the ordered records and compare the retained operands, hashes and
logits with their eager reference.

Routing alone cannot establish that a verifier would accept the work.
CPU replay checks one random tile per dense product, request and step,
plus corrected weight columns, and every live packed attention tile for one
full greedy generation. A tile is the small output block opened for a proof.
Rejections fail the comparison after both per-request audits finish.

A separate accuracy pass supplies the same next tokens to each path after
recording predictions. It compares 16 prefill and 128 decode predictions
against the supplied text and native logits. Coverage is recorded for this
pass too. The sample measures agreement on these prompts and has limited
power to estimate general model accuracy.

## Dry run

```sh
python3 packed_attention/run_pod.py plan --gpu 'NVIDIA H100 80GB HBM3' \
  --max-hours=1.08 --max-gpu-price=4.40 --retry-minutes=6 --setup-max-minutes=12 \
  --benchmark-arg=--suite=request-five --model-revision=a2856192dd7c25b842431f39c179a6c2c2f627d1 \
  --out packed_attention/runs/vllm-five
```
