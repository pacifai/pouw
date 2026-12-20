# Per-request commitments in vLLM at batch 16

For Llama 3.1 8B Instruct, 16 requests of 128 prompt tokens each took **331.34 ms for prefill and 231.29 ms per decode step** using per-request Pearl commitments on one H100. That is 7.56× and 19.96× the respective native vLLM times. The eight decode steps account for about 85% of PoUW engine time. The run covered every planned model multiplication and passed all sampled checks. Most dense output tiles remain individually unchecked.

## Measurements

| Synchronous time for all 16 requests | Native vLLM | PoUW in vLLM | Median paired ratio | Extra time (%) |
|---|---:|---:|---:|---:|
| Prefill, through first sampled token | 43.80 ms | 331.34 ms | 7.56× | +655.9% |
| Decode, per step producing 16 tokens | 11.57 ms | 231.29 ms | 19.96× | +1,896.2% |
| Nine engine steps | 136.46 ms | 2,182.49 ms | 16.00× | +1,500.4% |
| Whole offline generate call | 138.19 ms | 2,184.31 ms | 15.81× | +1,481.2% |

Times are medians. Each paired ratio is the median of the six within-pair ratios. The decode time is averaged over eight one-token steps per batch before comparing arms. PoUW prefill ranged from 330.58 to 333.78 ms. The first PoUW decode average was 257.74 ms, followed by five ranging from 230.47 to 231.52 ms. The table keeps every sample. The slowdown persisted across decode positions. Taking each step separately, its median PoUW latency ranged from 229.91 to 231.85 ms.

This used the offline vLLM 0.28.0 scheduler, V2 GPU model runner, paged KV cache, row selection and greedy sampler. Each request generated nine tokens, one at prefill and eight at decode. Temporary hooks in the engine implemented PoUW. Both arms used one tensor-parallel rank, eager execution, synchronous scheduling, and no prefix caching or chunked prefill. The timers include GPU proof capture, matched output instrumentation and step synchronization. They exclude network transport, tokenization, text rendering, initialization and independent CPU verification. The generation used temperature zero and ignored EOS for a fixed length.

The [earlier 34.8× measurement](FIXED_PADDING_REPLAY.md) had a different runner, proof partition and output-head workload. It projected 2,048 positions through the vocabulary head, compared with 16 here. The new experiment changes several factors, so it does not isolate the speed improvement attributable to commitments alone. The decode path still uses four physical rows for a one-row request and two attention products of each kind for contexts longer than 128. This experiment measured total phase latency, without attributing it to individual kernels.

## Accuracy

The two accuracy runs fed each model the same correct next token after recording its prediction. This keeps the context identical even when predictions diverge. The separate timing trials used ordinary, unmodified greedy sampling.

| Prediction positions | Native correct | PoUW correct | Same top choice | Change in mean negative log likelihood |
|---|---:|---:|---:|---:|
| Prefill | 8/16 (50.00%) | 8/16 (50.00%) | 12/16 (75.00%) | −0.07364 nats |
| Decode | 50/128 (39.06%) | 50/128 (39.06%) | 121/128 (94.53%) | +0.05738 nats |
| Combined | 58/144 (40.28%) | 58/144 (40.28%) | 133/144 (92.36%) | +0.04282 nats |

The [fixed prose sample](https://github.com/pacifai/pouw/blob/218a9cf32578837bfcfd3d7fcb9cd875841bab9b/packed_attention/capture.py) is too small to infer a quality improvement or equivalence. In a separate intervention, changing one request left all 15 other requests’ logits, proof keys and tile hashes identical for all nine steps. That checks isolation within a fixed request order. Commitments include the entire available prefill of one request, so earlier positions within that request can still depend numerically on its suffix.

## What the coverage number means

All **15,301,726,961,664 useful multiply-adds** in the specified model matrix products went through the Pearl kernels. This covers all 32 layers and the output head with no ordinary BF16 fallback for a required product. Each multiply-add counts once. The engine checked the request order, token positions, cache geometry, operation order, tensor dimensions, and complete set of recorded products. An unexpected or missing product stops the run. On all six timed repeats, the proof keys, tile hashes and logits matched the reference exactly.

| Model work for the full generation | Useful multiply-adds | Share |
|---|---:|---:|
| Attention and feed-forward projections | 15,187,004,358,656 | 99.2503% |
| Vocabulary projection at selected positions | 75,648,466,944 | 0.4944% |
| Queries times keys (QK) | 19,537,068,032 | 0.1277% |
| Probabilities times values (PV) | 19,537,068,032 | 0.1277% |

This includes the lower triangle of prefill attention and every key visible at each decode step. There is no credit for padding, replicated rows, masking, transformations, or low-rank corrections. Non-matrix operations such as softmax, normalization and sampling are included in latency only.

A tile is a 4 × 64 block of output entries covered by a hash. The CPU reconstructed each request's commitments and checked the upstream tile eligibility rules and hash using the saved input data from one complete greedy generation.

| CPU checks | Prefill | All eight decode steps |
|---|---:|---:|
| QK, every executed tile | 98,304 | 16,384 |
| PV, every executed tile | 131,072 | 16,384 |
| Dense projections and head, one random tile per request per product | 2,176 | 17,408 |
| Additional checks of corrected weight columns | 2 | 0 |

That is **262,144/262,144 attention tiles** and **19,584 random dense checks out of 14,051,136 dense tiles** (0.139% by tile count), plus the two targeted checks. Every check passed. The dense sampling is stratified by product and request. It leaves the eligibility of the unsampled dense tiles unresolved. All six timing repeats share the same prompts and challenge, so they do not increase the number of independently replayed openings.

The local replay uses the upstream eligibility and hash checks without imposing a winning hash threshold. It takes 664.18 seconds, separately from generation. The experiment uses a fixed master challenge, independent commitments per request slot, product, decode step and attention partition, and shared model weights. It grants **zero remote work credit**. The benchmark assumes trustworthy local capture. A packed attention hash covers an aggregate across groups of heads, leaving each individual corrected output unproven. A remote verifier would also have to enforce fresh challenges and the connection between requests, the model, transformed operands and cache contents.

A per-request commitment here means committing to all 128 activation rows together for each prefill projection. The 16 requests can share one multiplication while keeping their noise and hashes separate. Each new decode step commits to its new inputs. Across the nine steps the engine recorded 36,992 separately keyed products.

These measurements cannot establish a lower bound on an adversary's GPU work or rule out spare capacity.

## What failed and what changed

1. The first run stopped on a CPU/GPU hash mismatch after reporting two rejected decode PV tiles and 17 rejected QKV samples. Its last dense progress count was 12,672. No failed sample was replaced. We found two static weight rows on which GPU preprocessing disagreed with the integer arithmetic used for verification. One mapped to the same 64-column block as the mismatch. The first error did not log the product identifier, so the attribution is tentative.
2. The second run prepared static weights with an integer cross-check at setup and recomputed the two affected rows and corrections. It also spread the fused QKV output channels across heads using a fixed permutation, undoing it before rotary position encoding, and used fixed public signs in unused decode value slots. All sampled dense checks and both extra checks passed. Six PV tiles still failed the upstream unpredictable-summands check in layer 28, all in the odd-position half of decode. This run failed the audit.
3. The final version mixes even and reversed odd positions for both inputs of decode PV. It computes the products of their sums and of their differences and averages the two results. This spreads a concentrated attention distribution across both products. Cross terms cancel in exact arithmetic. The same rule applies in every layer and request. The acceptance thresholds and master challenge were unchanged. Neither rejected attempt contributes to the timing medians.

The changes were developed on these same prompts. Eligibility on other prompts, longer sequences, fresh challenges or adversarial input matrices remains untested.

## Reproduction and cost

The [implementation notes](https://github.com/pacifai/pouw/blob/218a9cf32578837bfcfd3d7fcb9cd875841bab9b/packed_attention/VLLM_REQUESTS.md) describe the benchmark flags, transformations and scope. The [source patch](../patches/vllm-requests-b16.patch.gz) is cumulative against `a0c910f`. The [measurements](vllm-request-measurements.json) include all six timing pairs, the final replay, log hashes and the failed attempts’ progress. The CPU test suite for `packed_attention` had 80 passes and 15 skips. SHA-256 checks matched the source uploaded for the final attempt.

One H100 80 GB HBM3 rented at $4.39/hour ran all three attempts. RunPod confirmed termination at 13:30:59 UTC on December 17, 2026. The 2,886 seconds from launch request through confirmed termination cost an estimated **$3.52**, excluding storage and tax.
