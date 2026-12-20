# Batch-16 Llama prefill on one H100

The benchmark uses 16 unpadded prompts of 128 tokens from the repository's prose fixtures. It computes all 128,256 logits at every position. All arms used the same pinned Llama 3.1 8B Instruct checkpoint and one fixed diagnostic job. This tests model execution on a single GPU. It excludes serving queues, network transport and decode.

## What the benchmark measures

Each paired sample measures the wall time from input IDs to synchronized logits. The protected path keeps proof inputs for all 136 linear and head calls and both attention products in every layer. A second timer includes taking ownership of all dense proofs' input data on the CPU. Initial weight setup, extension compilation, graph capture and independent CPU verification are separate.

The model plan contains 15,404,168,642,560 useful multiply-adds. It counts causal attention, all projections and the entire output head once. Coverage of that model workload is distinct from total GPU utilization. The benchmark checks the ordered launch plan. Its verifier checks every attention tile in the reference forward and one winning opening per dense launch. Repeats must match the reference activation keys, attention hashes and output logits. These checks cannot establish that all unsampled dense tiles satisfy the policy, authenticate each packed head independently or establish security for adversarial matrices.

## Timing

The tables use medians. Overheads use the median of the within-pair ratios. The reference and protected arms alternate order.

| Run | Pairs | BF16 ms | Protected ms | Forward overhead | Including host copies ms | Overhead including copies |
|---|---:|---:|---:|---:|---:|---:|
| Original, provisional | 6 | 59.87 | 1053.96 | +1660.8% | 1480.17 | +2380.7% |
| Retained inputs, provisional | 6 | 59.89 | 113.65 | +90.2% | 853.62 | +1330.5% |
| Revised, audited | 12 | 60.96 | 227.24 | +265.8% | 292.64 | +372.1% |

The revised timings span 59.7–63.6 ms for BF16, 117.8–260.0 ms for the protected forward, and 168.1–363.4 ms including host copies. The measurement retains every sample. The pairs are interleaved with CPU verification, which leaves the GPU idle for long intervals. The six back-to-back provisional pairs for the revised version had a median of 116.60 ms protected and 60.49 ms native.

The first two table rows are diagnostic only. They did not meet acceptance criteria. Retaining the original activation tensors eliminated a redundant GPU copy. The revised path also uses fixed rotations for dense layers, reciprocal PV scaling and batched transfers into pinned CPU memory. These changes were tested together. The overhead figures include the cost of keeping activation tensors alive. They exclude one-time preprocessing, CPU replay, network delivery and remote acceptance.

### The timing changed midway through the run

| Paired rounds | Native ms | Protected ms | Paired overhead | With dense host copies ms | CPU dense check seconds |
|---|---:|---:|---:|---:|---:|
| 1–6 | 60.67 | 121.15 | +100.5% | 171.87 | 38.91 |
| 7–12 | 62.85 | 258.21 | +311.6% | 339.28 | 71.43 |

No configuration changed between rounds. Both protected forward time and independent CPU replay time rose abruptly. The run did not measure the cause. The pooled median falls between the two groups and is a poor predictor of stable serving latency. The native control is the standard Hugging Face model. The protected arm uses an explicit loop, folded weights, packed attention, a chunked output head and proof capture. The difference includes all of these choices.

One separate GPU profile of the revised path measured 38.1 ms for packed attention including PV, 13.1 ms for QKV, 7.3 ms for the attention output projection, 20.9 ms for the gate and up projections, 21.0 ms for the down projections and 5.4 ms for the head. That separate forward took 126.7 ms. The profile preceded the slower rounds. It does not identify the source of the later slowdown.

## Proof outcomes

| Checks | Retained inputs | Revised |
|---|---:|---:|
| QK tiles | 98,304 / 98,304 | 98,304 / 98,304 |
| PV tiles | 131,004 / 131,072 | 131,072 / 131,072 |
| Reference dense openings | 133 / 136 | 136 / 136 |
| Timed dense openings | Disqualified | 1,632 / 1,632 |

The reference attention replay took 551.9 seconds and the reference dense checks took 47.4 seconds. The sum with the median host handoff time is approximately 599.6 seconds. This is a component sum for exhaustive local diagnostics. No network service was timed. Each timed repeat spent a median 55.0 seconds checking dense proofs on the host. Including the dense check and handoff, the median was 55.21 seconds per repeat. Repeats checked identical attention commitments against the previous exhaustive replay.

The original policy failures included 68 PV tiles and three sampled QKV openings in layers 0, 25 and 27, indexed from zero. The verifier counted too many skippable summands. The revised path used the same policy and job. It changes the committed representations. A verifier would need to bind them to the requested checkpoint and transformations.

## Cost

The runner verified termination at 2026-12-16T13:28:19.844221+00:00. The elapsed interval including provisioning and teardown was 48.4 minutes, an estimated $3.54 at the quoted $4.39/hour. Storage and tax are separate. This estimate uses wall time and is not an invoice.

## Causality

Each cell below is the number of positions where the top prediction changed among positions whose entire visible prefix was identical. The half-prompt intervention moves tokens 65–128 between prompts. The final-token intervention changes only token 128 in each prompt. The other-prompt intervention replaces the last prompt and compares all outputs for the other 15.

| Path | Half changed, 1,024 positions | Final token changed, 2,032 positions | Another prompt changed, 1,920 positions |
|---|---:|---:|---:|
| Native BF16 | 0 | 0 | 0 |
| Original integrated FP8 | 436 (42.6%) | 777 (38.2%) | 724 (37.7%) |
| Original PV alone | 138 (13.5%) | 293 (14.4%) | 0 |
| Revised rotation and scaling in BF16 PV | 14 (1.4%) | 33 (1.6%) | 0 |
| Revised FP8 PV alone | 41 (4.0%) | 86 (4.2%) | 0 |
| Revised FP8 dense projections with BF16 attention | 128 (12.5%) | 227 (11.2%) | 213 (11.1%) |
| Revised integrated FP8 | 133 (13.0%) | 275 (13.5%) | 250 (13.0%) |

With the revised integrated path, changing a single prompt changed at least one output in every other prompt. Four of the 15 untouched prompts changed their final next-token prediction. Mean total variation across their 1,920 next-token distributions was 0.1023. The final-token intervention averaged 0.1022 over earlier positions, with a 95th percentile of 0.2036. Total variation measures the fraction of probability mass that would have to move to turn one distribution into the other.

These comparisons measure sensitivity. They do not establish that the changed tokens can be recovered. The dense-only control reproduces cross-prompt dependence. Dense commitment and noise derivation use a matrix containing rows from the whole batch. Packed attention derives keys per sequence. In addition, the time rotation mixes positions before rounding. The controls have different activations in downstream layers, so their effects cannot be added.

## Accuracy

On 2,048 teacher-forced positions the measured next-token accuracy was 36.67% for BF16, 17.43% for the original integrated path and 35.06% for the revised integrated path. Mean negative log likelihood was 3.4373, 5.4959 and 3.4524 nats respectively. Agreement with BF16 rose from 28.27% to 89.55%. The revised PV-only control agreed with BF16 at 96.44% of positions.

The last position has no later prompt tokens. Here the revised model and BF16 agreed for 15 of 16 prompts and each got 8 of 16 next tokens right. The sample is too small to establish equivalent quality. The earlier positions are sensitive to future tokens, which complicates interpretation of all-position accuracy.

## Reproduction

The final run used the default settings in the attached patch, with the dense basis rotation, PV scaling and retained activation planes enabled. The local test suite passed 438 tests, with 19 skipped. Each revised forward returned all 2,048 positions and matched the planned 15,404,168,642,560 useful model multiply-adds. The first attempts that stopped during setup or diagnostic reporting are excluded from the audited pairs. The JSON records earlier timings separately with their verification status.

See the [method and tests](https://github.com/pacifai/pouw/blob/6768ad74188891a1fdf0db4f7c39aeb3ca75dd8a/packed_attention/INTEGRATED.md) and the [measurements](measurements.json) for the complete timing pairs, per-arm metrics, rejected proofs and counts. The implementation is in the isolated [patch](../patches/integrated-b16.patch.gz) based on commit `a0c910f`. The experiment does not modify the serving verifier or grant remote work credit.
