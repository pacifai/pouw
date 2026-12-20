# Where batch-16 PoUW spends time in vLLM

**Use CUDA graphs for both phases. Keep the original dense kernel for prefill.** In eight matched runs, graph replay cut median offline generation time from 2,310.5 ms to 937.8 ms. The median within-round speedup was 2.46×. A second kernel that overlaps memory loads helped decode in every pair, but it lost more time in prefill than it saved over eight decode steps.

## Timings on the H100

One NVIDIA H100 80 GB HBM3 ran offline vLLM 0.28.0 with the same Llama 3.1 8B Instruct checkpoint, 16 prompts of 128 tokens, and nine output tokens per request as [the earlier test](VLLM_REQUEST_RESULTS.md). Prefill includes the first sampled token. Each of the following eight steps produces another token for all 16 requests.

| Code path | Prefill | Decode per step | Nine engine steps | Full generate call |
|---|---:|---:|---:|---:|
| Native eager vLLM | 45.04 ms | 12.74 ms | 147.29 ms | 149.65 ms |
| Original per-request PoUW | 333.72 ms (7.39×) | 246.65 ms (19.41×) | 2,307.71 ms | 2,310.49 ms (15.48×) |
| PoUW with CUDA graphs | **317.00 ms (7.05×)** | 77.14 ms (6.09×) | **935.68 ms** | **937.84 ms (6.29×)** |
| Graphs plus overlapped dense loads | 373.20 ms (8.29×) | **75.53 ms (5.93×)** | 977.68 ms | 980.04 ms (6.55×) |

Times are medians across eight rounds without the stage timing markers. The decode measurement averages all eight steps inside each generation. Ratios are medians of paired ratios against native vLLM on this rental. The earlier 7.56× and 19.96× results used a different rental and six rounds. All four paths ran in the same engine here. Their order varied so each occupied each position twice.

The engine timings include the scheduler, actual model execution, GPU proof capture, sampling and synchronization. The outer timer measures the whole offline generation call. Both exclude model loading, graph setup, tokenization, text rendering, proof transfer and CPU verification. The native baseline uses eager BF16 with FlashAttention. Native graph capture, asynchronous scheduling, chunked prefill, prefix caching and network serving were disabled. Production vLLM with more optimizations could have a faster native baseline and a larger relative slowdown.

## What the two changes buy

**CUDA graphs.** Eager execution asks the CPU to launch thousands of small GPU operations. A graph records the sequence once and resubmits it in bulk with new inputs. All per-request commitments, cache writes, multiplies and corrections still run. Graphs saved a median 168.35 ms per decode step and 16.81 ms on prefill in matched rounds. This removed **72.4% of decode’s extra time above native** and **5.8% of prefill’s**. That is the measured effect of changing submission and scheduling, which includes shorter GPU idle gaps. The comparison cannot isolate time spent executing Python.

**Overlapped loads.** The alternative kernel keeps two shared-memory buffers and fetches the next 128 input coordinates while multiplying the current ones. It preserves the order of the arithmetic and the hash computation. It saved 2.46 ms per decode step in the median pair and lost 56.14 ms on prefill. The prefill loss is concentrated in the dense multiply-and-hash stage, which rose from 178 to 234 ms in the instrumented passes. No hardware-counter evidence establishes why it regressed.

The fastest measured complete call used graphs with the original kernel throughout. Combining the original prefill kernel with overlapped loads only on decode gives an **estimated 921.2 ms across the nine engine steps**, or 6.26× native. This combines matched phase timings from separate runs. We did not time that mixed configuration end to end. No extrapolation past context length 136 was tested.

Graph setup, including one first generation and its equivalence checks, took 4.41 s and 4.73 s for the two graph paths. These graphs specialize to this request schedule and cache geometry. One set contains nine model graphs and nine head graphs. Holding the second set raised allocated GPU memory by about 7.25 GB. A deployment would need to reuse captures, manage proof-buffer lifetimes, and bind new request challenges safely. A new commitment per invocation does not require building a graph for each request if the challenges can be supplied as live data, but that integration was outside this experiment.

## Where time goes

Independent CUDA event measurements cover every layer in prefill and decode steps 1, 4 and 8, with three repetitions at each position. These are **milliseconds with timing events enabled**. The events themselves add overhead, especially on decode. They can also expose idle gaps inside eager stages. Each cell is a median of the stage sums and the medians need not add to the total.

| Stage | Graph prefill | Eager decode | Graph decode | Decode with overlapped loads |
|---|---:|---:|---:|---:|
| Dense multiplication and tile hashing | 178.1 | 16.2 | 15.1 | 12.5 |
| Dense correction and rescaling | 49.4 | 12.2 | 5.9 | 5.9 |
| Dense rotation and encoding | 12.8 | 33.7 | 2.8 | 2.8 |
| Dense commitments and noise | 15.6 | 13.7 | 8.8 | 8.8 |
| Attention input packing and encoding | 12.9 | 54.9 | 8.7 | 8.7 |
| Attention commitments, factors and noise | 11.5 | 26.1 | 17.2 | 17.2 |
| Attention correction | 17.5 | 51.3 | 9.1 | 9.1 |
| Attention multiplication and hashing, QK and PV combined | 3.2 | 5.6 | 2.0 | 2.0 |
| Cache, centering, rotations, softmax, mixing and layout | 12.3 | 29.6 | 9.6 | 9.6 |
| Vocabulary head | 1.7 | 4.2 | 1.7 | 1.9 |
| Other model and engine work | 7.9 | 16.1 | 3.5 | 3.6 |
| Instrumented phase total | **322.9** | **263.8** | **84.5** | **82.0** |

**Prefill.** Dense multiplication plus hashing takes about 55% of the graph profile. The feed-forward gate and up projection accounts for 96.5 ms of that, and the down projection another 45.9 ms. Together these two kernels account for about 80% of dense multiplication time. The next experiment should concentrate there. A bigger tile or a different weight layout may improve reuse. Any variant has to retain the 128-coordinate accumulation windows, reduction order and independently keyed tile hashes. The profile cannot separate the cost of multiplication from hashing inside a fused kernel.

**Decode.** The attention path takes about 57% of the fastest decode profile. Only about 2 ms of the 82 ms instrumented step belongs to the actual attention multiplies and hashes. The attention path prepares both dynamic operands for QK and PV and handles two independently keyed halves per operation at context lengths 129–136. That gives four attention products per layer, even for a single query token. Single-token dense inputs also occupy four separately noised rows, with only one useful model row counted. No measured ablation here isolates the cost of those repeated rows.

## How much lower could it go?

The following are sensitivity calculations. They use the measured graph prefill and the graph plus overlapped-load decode implementation. For each phase, multiply each component’s share of the sum of the marked medians by the unmarked median, then reduce only the specified component times. The model assumes stable proportions and no new synchronization costs. The scenario ratios divide the resulting time by the native median.

| Hypothetical change | Prefill | Decode per step |
|---|---:|---:|
| Reduce time spent on correction, rescaling, attention packing and surrounding attention operations by 20–35% | 285–299 ms (6.34–6.64×) | 65–69 ms (5.09–5.45×) |
| Reduce those times by 25%, plus 1.5× faster prefill dense multiplication and hashing, plus 25% less decode attention commitment and noise time | 236 ms (5.24×) | 64 ms (5.02×) |
| Same, with 2× faster prefill dense multiplication and hashing | 207 ms (4.60×) | 64 ms (5.02×) |

The first row is a reasonable engineering target to test. The **5×** case requires several gains at once. The tested load-overlap kernel moved prefill in the wrong direction, so the 1.5× and 2× dense-kernel gains should be treated as stretch goals. Even eliminating all time for the two attention multiplication kernels would save only about 2 ms per decode step. These data offer no credible path to 5–10% overhead for the full workload.

The next low-risk changes are to fuse encoding and scale operations, apply the dense correction and rescaling without writing multiple full-size intermediates, and issue the two decode halves together while keeping separate operands, keys and hashes. Reuse scratch memory only after the proof data has been retained. Preserve the exact rounding steps and reject any mismatch in the recorded outputs. These proposals have no new cryptographic parameter. Their performance and bitwise equivalence still need testing.

## Checks and limitations

The ordered work manifest included 15,301,726,961,664 useful model multiply-adds and 36,992 separately keyed products. There were no missing products or silent fallbacks. Both optimized variants reproduced the eager PoUW logits, proof keys, tile hashes, encoded inputs and packed attention totals across the timed generations. For the profiled graph steps, the additional timing markers also preserved those values. Changing the final prompt changed that request's prediction scores and left the other 15 requests' scores and proof data identical through all nine steps. This checks request isolation under a fixed schedule. It permits dependencies between positions in the same prompt through the shared commitment and quantization.

The separate accuracy comparison supplied the true continuation after each prediction. Native and all three PoUW variants got 8/16 prefill and 50/128 decode predictions right. Native and PoUW chose the same top token on 133/144 predictions. Mean negative log likelihood increased by 0.04282 nats for PoUW. The fixture is small and was used during development.

The upstream CPU policy and hash replay took 673.54 seconds on one complete reference generation. All 262,144 executed attention tiles, 19,584 random dense openings and two additional corrected-weight checks passed. An opening supplies the operand rows needed to recompute a chosen tile and its hash. The random dense checks cover 0.139% of the 14,051,136 dense tiles. Checking every model product went through PoUW does not establish the eligibility of every unopened dense tile.

Neither optimization changes challenge derivation, the noise distribution, rank, the coverage definition or acceptance thresholds. The observations establish equivalence on this workload only. The diagnostic reuses a fixed master challenge and runs without a lottery target check or remote work credit. Packed attention hashes authenticate an aggregate across head groups. Independent correctness of each head, binding of cache and model inputs, robustness against adversarially chosen weights and a lower bound on GPU utilization remain open. No capacity guarantee follows from a latency measurement.

## Reproduction and rental

See the [method and implementation notes](https://github.com/pacifai/pouw/blob/a24b9300d2f7b36ddae0ad3e44809ea29757853d/packed_attention/REQUEST_PROFILE.md), [measurements and sensitivity calculations](vllm-profile-measurements.json), and [cumulative source patch against a0c910f](../patches/vllm-request-profile.patch.gz). The offline CPU suite completed with 84 passes and 15 skips. Both dense kernels compiled for Hopper. The 133 source files matched their upload hashes and the cumulative patch passed a clean application check.

The first host never accepted a connection. RunPod confirmed its termination before the replacement was rented. At $4.39 per hour the two rentals cost an estimated **$1.70** combined, including provisioning and CPU replay while the GPU remained rented. RunPod confirmed final shutdown at 14:57:04 UTC on December 17, 2026. Including the preceding vLLM experiment, estimated GPU cost was **$5.22**, with storage and tax separate.
