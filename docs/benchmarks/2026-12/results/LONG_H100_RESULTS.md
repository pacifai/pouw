# Long Llama inference on one H100

**The earlier B200 result depended on which steps did PoUW.** On H100, waiting for a free slot let Pearl cover the same 75.25% of useful matrix work as the earlier B200 run. This added 4.5% to full generation, with 30.9% overhead on isolated prefill and zero mining on decode-only steps. Default Pearl covered a median 19.41% on H100. Both machines used the same 24 prompt token sequences and model revision.

Using Pearl’s row threshold, our optimized code covered 75.25% of useful matrix work and took 12.9% longer than native BF16. Running every dense projection on every step added 16.80 seconds, bringing coverage to 84.64% and overhead to 78.2% versus BF16. Causal attention and the vocabulary projection account for the remaining 15.36% of matrix work.

## Elapsed time

Each row reports medians from three runs. The first group uses Pearl FP8 with mining disabled as its reference. The second uses native BF16. A percentage is the change in median elapsed time for that column. Prefill is a separate call producing one output per request. Decode is the mean time per step for 999 steps each serving all 24 requests with only decode tokens, then the median across runs. Full generation is a separate wall measurement with all 1,024 outputs per request.

| Implementation | Prefill, s | Decode, ms per step | Full generation, s |
|---|---:|---:|---:|
| Pearl FP8, mining off | 3.77 | 19.50 | 23.76 |
| Stock Pearl | 4.08 (+8.3%) | 18.17 (-6.8%) | 23.17 (-2.5%) |
| Pearl, wait for slots | 4.94 (+30.9%) | 19.34 (-0.8%) | 24.84 (+4.5%) |
| Native BF16 | 5.17 | 20.00 | 25.72 |
| Ours, Pearl threshold | 7.06 (+36.7%) | 20.04 (+0.2%) | 29.03 (+12.9%) |
| Ours, every dense step | 7.07 (+36.7%) | 36.27 (+81.4%) | 45.84 (+78.2%) |

Stock Pearl’s apparent speedup came from faster unmined decode steps. There is no evidence that PoUW accelerates decode. GPU and host timing variation matters at this scale. The three full-generation changes for Pearl with slot waiting, paired with mining off in the same round, were +1.3%, +5.0%, +12.3%. The earlier B200 number was +7.33% from one pair.

### One common reference

All changes in the next table use Pearl FP8 with mining off. This includes the difference in the unmined implementations. Our code runs ordinary BF16 on steps below the threshold.

| Implementation | Prefill | Decode | Full generation |
|---|---:|---:|---:|
| Stock Pearl | +8.3% | -6.8% | -2.5% |
| Pearl, wait for slots | +30.9% | -0.8% | +4.5% |
| Native BF16 | +37.1% | +2.5% | +8.2% |
| Ours, Pearl threshold | +87.4% | +2.7% | +22.2% |
| Ours, every dense step | +87.4% | +86.0% | +92.9% |

At equal useful coverage, our version took 43.1% longer on pure prefill and 16.9% longer on full generation than Pearl with slot waiting. Our implementation rotates inputs and weights, uses separate request blocks, pads partial blocks and writes every tile digest. Pearl tests for hits. The timing comparison includes all of those differences.

## Actual coverage

Coverage weights each matrix product by its number of useful multiply-accumulates. We count all four dense projections in 32 layers, the two attention products up to the causal boundary, and one vocabulary projection per output token. Repeated rows, bucket padding, masking overhead, softmax and other non-matrix operations have no weight. The [reproduction guide](https://github.com/pacifai/pouw/blob/fa2d5f1a98dd185bb4a414a387b3ca020745a212/packed_attention/REQUEST_LONG.md) details the counters.

| Implementation | Standalone prefill | Prompt rows in full run | Decode rows in full run | Full run |
|---|---:|---:|---:|---:|
| Pearl FP8, mining off | 0.00% | 0.00% | 0.00% | 0.00% |
| Stock Pearl | 22.95% | 22.32% | 0.19% | 19.41% |
| Pearl, wait for slots | 86.66% | 86.55% | 0.74% | 75.25% |
| Native BF16 | 0.00% | 0.00% | 0.00% | 0.00% |
| Ours, Pearl threshold | 86.66% | 86.55% | 0.74% | 75.25% |
| Ours, every dense step | 86.66% | 86.66% | 71.32% | 84.64% |

Each full generation scheduled one pure prompt step, 24 mixed steps, 999 full decode steps and 24 partially drained decode steps. Coverage assigns each row of a mixed step to its own phase. Elapsed time for a mixed step stays together in the full generation measurement.

The 1,024-row threshold included 196,354 of 196,608 prompt rows and only 254 of 24,552 decode rows. The final small mixed step was below threshold. Our all-dense run executed all 134,144 scheduled projection calls, including every small step. Prompt work represented 86.82% of all matrix work. That is why a large overall work fraction can coexist with almost no decode coverage.

### Default slot behavior

| Round | Stock launches / 3,072 | Declined for busy slots | Prompt coverage | Decode coverage | Total coverage | Wait control launches |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 823 | 2,249 | 22.32% | 0.19% | 19.41% | 3,072 |
| 2 | 787 | 2,285 | 21.18% | 0.17% | 18.41% | 3,072 |
| 3 | 1,785 | 1,287 | 49.40% | 0.54% | 42.96% | 3,072 |

The stock plugin attempts all four projection types. A full completion or winner-check queue can cause it to serve a projection without PoUW. Every missing eligible call in these rounds corresponded to a failed slot acquisition. The wait control retries slot acquisition before launching a projection. The initial stock warmup triggered a guard after only 32 of 128 launches. We restarted the benchmark on the same pod with explicit counters for those declines and a separately labeled wait control.

## Next-token accuracy

One separate run per method used the same continuation tokens after each prediction. Actual model inputs and returned continuations matched the fixture token for token. The first output for each request is the prefill label. The other 1,023 positions per request are decode labels. Log loss is the average negative natural logarithm of the probability assigned to the correct next token. Lower is better.

| Implementation | Prefill correct | Prefill log loss | Decode correct | Decode log loss | Decode agreement with mining off |
|---|---:|---:|---:|---:|---:|
| Pearl FP8, mining off | 24/24 | 0.000052 | 24,541/24,552 (99.955%) | 0.002185 | 24,552/24,552 |
| Stock Pearl | 24/24 | 0.004656 | 24,552/24,552 (100.000%) | 0.008819 | 24,541/24,552 |
| Pearl, wait for slots | 24/24 | 0.007467 | 24,552/24,552 (100.000%) | 0.011469 | 24,541/24,552 |
| Native BF16 | 24/24 | 0.000065 | 24,531/24,552 (99.914%) | 0.002765 | 24,538/24,552 |
| Ours, Pearl threshold | 24/24 | 0.000033 | 24,538/24,552 (99.943%) | 0.002615 | 24,536/24,552 |
| Ours, every dense step | 24/24 | 0.000033 | 24,542/24,552 (99.959%) | 0.002200 | 24,535/24,552 |

**The prose repeats.** Models can copy earlier passages, so all methods are near the ceiling here. The 24 first-token labels are a small sample. This is a numerical comparison on the stated workload. It cannot establish quality on independent tasks. Stock covered 18.60% of matrix work in its accuracy pass. Both the wait control and the matched implementation covered 75.25%. Our dense implementation covered 84.64%.

## Timing variation and scope

| Implementation | Prefill range, s | Decode range, ms | Full generation range, s |
|---|---:|---:|---:|
| Pearl FP8, mining off | 3.76–3.78 | 19.21–20.13 | 23.49–24.53 |
| Stock Pearl | 4.05–4.50 | 17.92–18.65 | 22.45–23.47 |
| Pearl, wait for slots | 4.77–5.19 | 19.32–20.94 | 24.67–26.70 |
| Native BF16 | 5.16–5.19 | 19.67–20.02 | 25.41–25.77 |
| Ours, Pearl threshold | 7.01–7.06 | 19.78–20.13 | 28.79–29.14 |
| Ours, every dense step | 7.01–7.07 | 35.94–36.37 | 45.43–45.93 |

The benchmark ran on one H100 80 GB HBM3 with Llama 3.1 8B Instruct, vLLM 0.28.0, synchronous eager scheduling, chunked prefill limited to 8,192 tokens, FlashAttention and disabled prefix caching. Each run submitted 24 pretokenized prompts of length 8,192 together. Full runs greedily generated 1,024 tokens per request with EOS ignored. The two implementations ran in separate engine processes on the same GPU. Timings include Python monitoring. They exclude model loading, kernel warmup, static weight preparation, precomputed challenge keys, tokenization, transport and independent verification.

Counts confirm execution of the corresponding GPU paths. Stock enables hit detection. Our implementation computes a digest for each tile and recycles the buffers. These runs did not retain and replay all openings. The measurements do not certify proof validity, compute hardness, GPU utilization or protection against covert training.

The run used 26.84 minutes from the start of provisioning through verified termination. Estimated GPU cost was $1.96 at $4.39/hour. Storage and tax are separate. All 149 uploaded source hashes matched. CPU tests passed 105 checks with 16 skips. The [measurements](long-h100-measurements.json) contain each timing, all phase counters, model pins and source hashes. The [cumulative patch](../patches/long-h100.patch.gz) applies to `a0c910f`. See also the [earlier B200 results](PEARL_REPRODUCTION_RESULTS.md).
