# Profiling the long Hopper benchmark

This isolated benchmark build runs a profile of the [long Llama comparison](REQUEST_LONG.md) using its existing request-long command and model revision. It compares Pearl with slot waiting to our implementation at the same 1,024-row threshold. A scheduling change, any eligible decline, or a change to the count of covered decode rows stops a full trial.

## Workload

The engine accepts 24 simultaneous 8,192-token prompts. Full runs generate 1,024 output tokens per prompt and use wall-clock timing without CUDA events. The profiling and equivalence runs stop after 28 output tokens. All 24 prompt-bearing steps eligible for PoUW have run by then, before any request finishes. The harness checks that the same 254 decode rows and 3,072 eligible projections were covered. Only the fraction for the 1,024-output workload is comparable to the full-generation benchmark.

The CUDA events bracket stages on the main stream. The two implementations use different stage boundaries. Pearl combines statistics with hashing, and includes the left correction in its noise preparation. Group those stages together for comparison. The main GEMM includes record or hit computation, correction and final scaling. The other elapsed time includes attention, the output head, scheduler and CPU overhead, and possible gaps between launches. The measurements describe one workload. Changes to one stage may change utilization elsewhere.

## Candidates

- The first variant reads the scheduled rows while applying the same sign pattern before the Hadamard transform. A CUDA kernel restores request order directly from prompt and decode outputs and undoes the QKV column permutation in the same pass.
- The second uses a Triton kernel for both halves of the transform. It keeps the intermediate BF16 rounding.
- A separate trial uses another CUDA stream to run the small decode projection while preparing and computing the prompt projection. The output kernel waits for both streams.

The harness compares all live projection outputs and the code, scale, key and digest arrays at each eligible call, including the separate decode statements. A mismatching variant is excluded from the timing comparison. The comparison uses the same fixed challenge and model activations. It does not establish equivalence for every possible input or correctness of the underlying protocol.

## Reproduction

```sh
python3 packed_attention/run_pod.py plan \
  --gpu 'NVIDIA H100 80GB HBM3' --max-hours=0.35 --max-gpu-price=4.40 \
  --retry-minutes=8 --setup-max-minutes=12 \
  --benchmark-arg=--suite=request-long \
  --model-revision=a2856192dd7c25b842431f39c179a6c2c2f627d1 \
  --out packed_attention/runs/gap-h100 --env-file .env
```

With an approved budget, use `uv run --script packed_attention/run_pod.py run` with the same options and `--yes`. Choose a fresh output directory. A retry shares the same pod and hard time limit.
