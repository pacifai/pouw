# Attested inference benchmark plan

**Status.** The offline schedule checker and the historical reference
are available. No confidential H100 has run this benchmark. Neither
the checker nor the historical measurements attest to execution.

## Platform

The proposed platform is a single H100 with Intel TDX on
Google Cloud Confidential Space.
It supports the A3 High single-GPU shape through Spot or Flex-start.
The [deployment guide](https://docs.cloud.google.com/confidential-computing/confidential-space/docs/deploy-workloads)
lists quota and driver requirements. Check current availability before
provisioning. Ordinary Secure Cloud containers are unsuitable for this
comparison. [RunPod documents the absence of a confidential computing offering](https://www.runpod.io/articles/alternatives/datacrunch-verda).

## Experiment

Use the same pinned Llama 3.1 8B Instruct weights, tokenizer, native eager
BF16 inference code, attention implementation, sampling settings, prompt
bytes and forced token histories in all arms. Run one GPU per arm. Disable
prefix caching, speculation, dynamic model imports and arbitrary user code.

| Arm | Setup | What to measure |
|---|---|---|
| A | Ordinary A3 High | Matched service baseline |
| B | Confidential Space, receipts disabled | Confidential deployment cost relative to A |
| C | Same protected VM as B, accounting and verification enabled | Incremental accounting cost relative to B and total deployment cost relative to A |

B is a fixed benchmark control and receives no receipts. A production
policy would require a separate image without the B control. Interleave
B and C after warmup. Record the device identity, clock policy, image,
driver and runtime versions for each arm. A and B require different VM
configurations. A cross-VM difference includes platform variation. Do
not attribute it entirely to confidential computing.

Measure cold startup, attestation and model loading separately. Measure
steady-state end to end from client submission to returned predictions
and, in C, successful receipt verification. Report time to first token,
decode latency, tokens per second, wall time and paired B/C ratios.
Keep full-logit comparisons in a separate audit and report raw-bit and
top-1 agreement. Distinguish teacher-forced runs from free generation.

Use the [short batches](HOPPER.md) of 1, 2, 4, 8 and 16 requests, each
with 128 prompt tokens and nine predictions. Repeat the
[long benchmark](https://github.com/pacifai/pouw/blob/5c5616b35edcd0eb9ddeccb1b206f8fce5d247db/docs/benchmarks/2026-12-21-split-commitments.md)
with 24 requests, 8,192 prompt tokens and 1,024 predictions per request.
The first prediction comes from prefill. Count 1,023 decode inputs per
long request, including mixed steps and the shrinking final batch.

## What a receipt would need

1. A remote verifier checks the issuer, signature, audience, expiry and
   fresh challenge on the [workload token](https://docs.cloud.google.com/confidential-computing/confidential-space/docs/reference/token-claims).
   Pin the production image digest, entrypoint, permitted configuration,
   disabled debugging, TDX, GPU model, single-device identity and CC-On.
   Require device evidence as well as driver status. Google's GPU
   `cc_mode` claim alone describes the driver. Check a trusted manifest
   of model file hashes inside the approved workload before loading.
2. Bind the public key of a fresh in-guest signing key to the challenge
   using the [custom nonce mechanism](https://docs.cloud.google.com/confidential-computing/confidential-space/docs/connect-external-resources).
   The trusted image must restrict what it will execute and sign.
   A guest that accepts arbitrary commands is outside the experiment.
3. The runtime checks actual model calls and tensor shapes for all layers,
   fused attention and the head, checks actual input histories, and waits
   for successful GPU completion. Feed observed scheduler entries into
   [Plan.complete](attested_plan.py) in order. Require `finish()` before
   issuing a receipt. Never substitute the expected plan for observations.
4. Bind the device and execution session, challenge, sequence number,
   model, inputs, outputs and schedule digest to a single-use receipt.
   Reject missing, stale, duplicate or inconsistent evidence. Stop on a
   device change, unsupported route or reset. Record interrupted runs
   separately. Treat gaps as unaccounted.

This describes the proposed trust boundary. The signed receipt path,
container lockdown and live attestation still require implementation
and hardware validation.

## Capacity metrics

* **Scheduled work.** Reconstruct live matrix multiply-accumulates (MACs)
  by phase for QKV, output projection, gate/up, down, QK, PV and vocabulary
  head. Exclude padding, causally masked entries and head slots discarded
  by the scheduler. Fused attention counts are derived from the approved
  implementation and live shapes. The checker cannot observe physical
  operations inside a fused kernel.
* **Receipt coverage.** Divide verified complete-run MACs by all issued
  MACs, including abandoned attempts. Report by phase and operation as
  well as overall. A failed run contributes zero to the numerator.
* **Time coverage.** Report verified run intervals and gaps against the
  external observation window. Point-in-time attestation alone gives no
  guarantee of continuous exclusive ownership. Do not treat a heartbeat
  or an idle gap as proof of absence of other activity.
* **Logical throughput.** Divide twice the live MACs by elapsed seconds.
  Normalize to the dense BF16 peak for the actual device. The difference
  from peak includes memory stalls, scheduling and non-matrix work. It
  cannot be reported as free capacity.
* **Hardware utilization.** Leave this unavailable unless there is a
  separate authenticated device-wide measurement. [NVIDIA's CC-On
  policy](https://docs.nvidia.com/confidential-computing/virtual-machines/threat-model)
  blocks profiling counters. Never fall back to developer mode.

## Offline reference

These are the earlier native BF16 controls, without a confidential VM
or receipts. The short timings come from [arm A](HOPPER_RESULTS.md)
and the long timing from the linked long benchmark. Each row uses its
own measured time. For scale, use the [H100 SXM dense BF16 peak](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c)
of 989.4 TFLOP/s.

| Workload | Median generation | Logical TFLOP/s | Fraction of dense peak |
|---|---:|---:|---:|
| Short, batch 1 | 119.59 ms | 15.99 | 1.62% |
| Short, batch 2 | 115.90 ms | 33.01 | 3.34% |
| Short, batch 4 | 167.15 ms | 45.77 | 4.63% |
| Short, batch 8 | 172.96 ms | 88.47 | 8.94% |
| Short, batch 16 | 200.64 ms | 152.53 | 15.42% |
| Long, batch 24 | 23.777 s | 153.39 | 15.50% |

The long schedule has 1,048 steps and 1,823,609,827,885,056 live MACs.
The [reference calculation](capacity_reference.py) is CPU-only and
uses the Python standard library. Run from the repository root.

```sh
python3 -B scripts/native_bf16/capacity_reference.py
python3 -B -m unittest discover -s scripts/native_bf16 -p test_attested_plan.py
python3 -B -m unittest discover -s scripts/native_bf16 -p test_capacity_reference.py
```
