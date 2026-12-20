# Inference benchmarks on H100 and B200

This branch preserves the experimental implementations and measurements for Llama 3.1 8B Instruct. The short runs include dense projections, causal attention and the vocabulary head. The long comparison applies the upstream 1,024-row threshold to dense projections. Both use vLLM 0.28.0 for the serving measurements.

**Coverage** is the fraction of useful matrix multiply-accumulates observed on the proof-of-useful-work path. Each multiply-accumulate multiplies two values and adds the result to an accumulator. We exclude padding, repeated rows and fully masked positions. For proof eligibility, the verifier replays individual rectangular blocks of the product, called tiles. The long runs did not measure how many tiles pass independent verification or how much work a remote verifier would accept.

| H100 workload | Result | Scope |
|---|---|---|
| 16 requests, 128 prompt tokens and 9 outputs each | 524.73 ms versus 141.96 ms for BF16 | 100% execution coverage. Independent replay checked every live attention tile and a sample of dense tiles. |
| 24 requests, 8,192 prompt tokens and 1,024 outputs each | The default plugin covered a median 19.41%. Waiting for free slots raised coverage to 75.25%. | The matched comparison covered 86.55% of prefill and 0.74% of decode. No decode-only step used the proof path. |
| Same long workload, separate profile | 22.802 s upstream with slot waiting, 26.726 s before optimization and 25.167 s after | The optimized implementation took 10.37% longer than the upstream control, which also ran PoUW. Both covered 75.25%. |

## Reports and code

Each source link opens a revision reconstructed from the saved experiment patch. The last source revision has the profiling driver. For the ordinary long benchmark, use the preceding revision. The branch is based on [`a0c910f`](https://github.com/pacifai/pouw/tree/a0c910f414196c5788dc5bc68aefcfde0ebb8e70) and predates the later changes to how the verifier accounts for query–key products.

| Report | Measurements | Source | Saved patch |
|---|---|---|---|
| [Integrated prefill](results/H100_RESULTS.md) | [JSON](results/measurements.json) | [`6768ad74`](https://github.com/pacifai/pouw/tree/6768ad74188891a1fdf0db4f7c39aeb3ca75dd8a) | [Diff](patches/integrated-b16.patch.gz) |
| [Prefix isolation](results/ISOLATION_RESULTS.md) | [JSON](results/isolation-measurements.json) | [`8e329c8c`](https://github.com/pacifai/pouw/tree/8e329c8c3c65b36b16f98d108b6435d49b7d185a) | [Diff](patches/isolation-b16.patch.gz) |
| [Fixed padding replay](results/FIXED_PADDING_REPLAY.md) | [JSON](results/fixed-padding-replay-20261217.json) | [`8e329c8c`](https://github.com/pacifai/pouw/tree/8e329c8c3c65b36b16f98d108b6435d49b7d185a) | [Diff](patches/isolation-b16.patch.gz) |
| [Per-request vLLM](results/VLLM_REQUEST_RESULTS.md) | [JSON](results/vllm-request-measurements.json) | [`218a9cf3`](https://github.com/pacifai/pouw/tree/218a9cf32578837bfcfd3d7fcb9cd875841bab9b) | [Diff](patches/vllm-requests-b16.patch.gz) |
| [CUDA graphs and profiling](results/VLLM_PROFILE_RESULTS.md) | [JSON](results/vllm-profile-measurements.json) | [`a24b9300`](https://github.com/pacifai/pouw/tree/a24b9300d2f7b36ddae0ad3e44809ea29757853d) | [Diff](patches/vllm-request-profile.patch.gz) |
| [Five serving configurations](results/VLLM_FIVE_RESULTS.md) | [JSON](results/vllm-five-measurements.json) | [`13bd7ec9`](https://github.com/pacifai/pouw/tree/13bd7ec97ac0d8b073813d4cd7c9f27dfdaa7c78) | [Diff](patches/vllm-five-way.patch.gz) |
| [Blackwell reproduction](results/PEARL_REPRODUCTION_RESULTS.md) | [JSON](results/pearl-reproduction-measurements.json) | [`3f0c49da`](https://github.com/pacifai/pouw/tree/3f0c49dac96ed77439922764fa99ca39aafa6636) | [Diff](patches/pearl-reproduction.patch.gz) |
| [Hadamard placement](results/ROTATION_AB_RESULTS.md) | [JSON](results/rotation-ab-measurements.json) | [`f2d0be47`](https://github.com/pacifai/pouw/tree/f2d0be47067394461eef7cecefc57e4ef20984ca) | [Diff](patches/rotation-ab.patch.gz) |
| [Hopper kernels and partial coverage](results/KERNEL_AB_RESULTS.md) | [JSON](results/kernel-ab-measurements.json) | [`573a51d7`](https://github.com/pacifai/pouw/tree/573a51d741270f5a8426d7ea6da7f839061bbf31) | [Diff](patches/kernel-ab.patch.gz) |
| [Long H100 comparison](results/LONG_H100_RESULTS.md) | [JSON](results/long-h100-measurements.json) | [`fa2d5f1a`](https://github.com/pacifai/pouw/tree/fa2d5f1a98dd185bb4a414a387b3ca020745a212) | [Diff](patches/long-h100.patch.gz) |
| [Long H100 profile](results/PROFILE_H100_RESULTS.md) | [JSON](results/profile-h100-measurements.json) | [`c6092d77`](https://github.com/pacifai/pouw/tree/c6092d77a41ac19a8254082618b90376920c9676) | [Diff](patches/profile-h100.patch.gz) |

## Check the records

From a full checkout of this branch, run the following with Git and Python 3.10 or newer. The checks run offline and need no GPU.

```sh
python3 -B docs/benchmarks/2026-12/verify.py
```

The script checks the saved files, the source manifests where per-file hashes were recorded, and the long-run medians, coverage and equivalence counts. The measurements include failed attempts and scope limitations. Personal budget balances, credentials and provider connection logs are excluded.

[Revision metadata](revisions.json) names the source and base for every run. Each compressed patch applies to the base revision listed there. The final profile patch applies on top of the long H100 comparison. All other patches apply directly to `a0c910f`. The fixed padding replay reuses the isolation implementation. [Benchmark instructions](../../../packed_attention/README.md) describe the GPU environment separately.
