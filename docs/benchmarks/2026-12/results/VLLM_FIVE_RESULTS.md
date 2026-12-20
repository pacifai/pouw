# Five ways to run batch-16 vLLM on an H100

**The fastest run covering every scheduled matrix product took 315.47 ms for prefill and 77.24 ms per decode step.** With CUDA graphs it took 934.87 ms to generate nine tokens for each of the 16 requests, 7.48× the native BF16 time. Both full-coverage implementations matched native's total of 58 correct predictions out of 144. They chose a different top token at 11 positions.

## Time and measured coverage

Each cell in the timing columns gives the median time and its ratio to native BF16. Each decode measurement averages eight steps before taking the median across eight generations. An entire decode step generates one token for each of the 16 requests. Total time includes the full offline `generate` call on token IDs, including prefill, sampling, eight decode steps and output collection. Ratios use unrounded figures.

| Implementation | Prefill | Per decode step | Entire generation | Prefill covered | Decode covered | All covered |
|---|---:|---:|---:|---:|---:|---:|
| Native BF16 | 44.10 ms (1.00×) | 9.90 ms (1.00×) | 125.06 ms (1.00×) | 0% | 0% | 0% |
| Stock Pearl | 132.64 ms (3.01×) | 11.90 ms (1.20×) | 229.18 ms (1.83×) | 99.700% | 0% | 93.412% |
| Pearl with mandatory dense mining and output head | 145.04 ms (3.29×) | 144.72 ms (14.62×) | 1,304.74 ms (10.43×) | 99.758% | 99.539% | 99.745% |
| Per-request commitments, dense and head | 269.50 ms (6.11×) | 68.45 ms (6.91×) | 818.62 ms (6.55×) | 99.758% | 99.539% | 99.745% |
| Per-request commitments, including attention | 329.09 ms (7.46×) | 191.05 ms (19.29×) | 1,863.17 ms (14.90×) | 100% | 100% | 100% |
| Control · stock FP8 with mining off | 34.13 ms (0.77×) | 12.02 ms (1.21×) | 131.64 ms (1.05×) | 0% | 0% | 0% |
| Control · full per-request with CUDA graphs | 315.47 ms (7.15×) | 77.24 ms (7.80×) | 934.87 ms (7.48×) | 100% | 100% | 100% |

### What accounts for the difference?

**Stock Pearl skipped every decode projection.** It mined all 128 dense projections at 2,048 prompt tokens. At decode, each step had only 16 live rows, below its 1,024-token cutoff. The trace recorded 1,024 ordinary FP8 projection calls across the eight decode steps of every generation. The output head and both attention multiplications also ran outside Pearl. A combined 93.41% coverage figure obscures the gap because prefill dominates the arithmetic in this short run.

**Enabling mining on the same FP8 plugin cost 98.52 ms in prefill.** It increased the median from 34.13 ms to 132.64 ms, a 3.89× ratio or 289% more time. It was slower in all eight pairs. The eight paired increases ranged from 86.64 to 103.20 ms. This workload does not reproduce a 5–10% mining overhead. The 5.3% difference between native and the FP8 control for the whole generation came with mining disabled. The experiment cannot establish performance on other models, batch shapes or serving engines.

**Mandatory mining made small decode steps expensive.** The patched Pearl plugin executed all 129 dense calls per step, including the output head. It processed 16 live rows in 64-row kernels, with four times as many physical rows as useful ones. The time rose from 11.90 to 144.72 ms per step. This comparison includes the output head, bucket settings and the requirement to wait for mining capacity. It cannot allocate the increase to any one of them.

**Adding both attention products to the per-request implementation cost 59.59 ms in prefill and 122.60 ms per decode step.** These are differences of medians with both implementations in eager mode. The additional products account for 0.242% and 0.461% of useful matrix work respectively. Replacing FlashAttention also brings packing, commitments to changing keys and values, transformations, correction and extra kernel launches. The code processes two blocks for contexts just over 128 positions. These costs do not scale with the share of useful multiply-adds.

**CUDA graphs recovered much of that time.** Replaying the full computation reduced decode time by 59.6% and total time by 49.8% relative to full eager execution. Every paired generation was faster, and the eight full graph runs took 934.20–936.37 ms. This comparison uses a graph only for the full implementation. Subtracting the dense eager result from the graph result would conflate two changes.

## Prediction accuracy

After recording the prediction at each position, the accuracy pass fed the true next token to every path. This keeps the token history identical even when predictions differ. The timing trials used each model's own greedy predictions. These are 16 fixed short prose prompts, with only 16 prefill predictions and 128 decode predictions. The eight timing repetitions provide no additional independent accuracy examples.

| Implementation | Prefill correct / 16 | Decode correct / 128 | All correct / 144 | Same top token as native / 144 | Mean loss, nats |
|---|---:|---:|---:|---:|---:|
| Native BF16 | 8 | 50 | 58 (40.28%) | 144 (100%) | 3.2216 |
| Stock Pearl | 4 | 38 | 42 (29.17%) | 59 (40.97%) | 5.0981 |
| Pearl with mandatory dense mining and output head | 4 | 31 | 35 (24.31%) | 57 (39.58%) | 5.0763 |
| Per-request commitments, dense and head | 8 | 51 | 59 (40.97%) | 135 (93.75%) | 3.2396 |
| Per-request commitments, including attention | 8 | 50 | 58 (40.28%) | 133 (92.36%) | 3.2645 |
| Control · stock FP8 with mining off | 8 | 50 | 58 (40.28%) | 138 (95.83%) | 3.2234 |
| Control · full per-request with CUDA graphs | 8 | 50 | 58 (40.28%) | 133 (92.36%) | 3.2645 |

Mean loss is the average negative natural logarithm of the probability assigned to the true next token. Lower is better. Equal numbers correct can conceal different predictions. In prefill the full model agreed with native on 12 of 16 top choices. It agreed on 121 of 128 during decode.

**The plugin quality drop deserves investigation.** I independently rescored the three plugin outputs on CPU in double precision. The input hashes, numbers correct and mean losses matched the GPU measurements. Switching the same FP8 plugin from mining off to stock mining changed 82 of 144 top choices, losing 20 correct predictions and gaining 4. Average loss increased for every prompt, including when restricted to decode positions. Stock and mandatory Pearl agreed on all 16 first predictions. The discrepancy was already present before any decode step.

Even though the stock plugin skipped mining at decode, the cached keys and values were computed during its mined prefill. Supplying the correct tokens thereafter leaves that cache in place. A useful follow-up is to compare the mined and ordinary projections on identical inputs one layer at a time, then measure decode with the same saved cache. This experiment cannot attribute the discrepancy to a particular kernel, rounding policy or transformation. The custom implementation also changes the numerical representation, including Hadamard rotations, so its accuracy difference cannot be attributed solely to separate commitments.

## What coverage means here

Per generation the model uses 14,336,684,720,128 useful multiply-adds in prefill and 965,042,241,536 across eight decode steps. The count includes the 32 layers of projections, the full vocabulary head on the last hidden state of each request, query times key and attention probabilities times value. It excludes positions forbidden by the causal mask, padding, proof work and operations outside these matrix products. Percentages weight by useful multiply-adds. They do not measure GPU utilization or elapsed time.

For Pearl, an observed call must have consumed a noisy multiplication with hit detection enabled to count. For per-request commitments, the benchmark checks the ordered inputs, keys and output tile hashes at each position. A tile is a small rectangular block of a product. The graph replay also reproduced the eager outputs and retained proof data byte for byte. Every reported percentage was constant over the eight timed generations and matched the separate accuracy run.

The benchmark measures which work went through these paths. It cannot certify the minimum physical work against a malicious prover. The plugin runs polled a private local job with a hard target. No lottery wins occurred. The custom paths used diagnostic challenges, reused across timing repetitions. None of these tests issued remote work credit. A deployment would still need fresh challenges, verifier integration and a separate way to account for spare capacity.

## Independent replay

For each custom path, a separate CPU implementation rebuilt commitments and checked the output hashes for one greedy generation. It opened a randomly chosen tile for every dense product, request and step. The eight vocabulary chunks count as eight products. The full path also opened every live attention tile. Two additional checks per path covered weight columns corrected during initialization.

| CPU checks | Dense and head | Including attention |
|---|---:|---:|
| Dense prefill samples | 2,176 | 2,176 |
| Dense decode samples | 17,408 | 17,408 |
| Extra weight checks | 2 | 2 |
| Query × key, prefill / decode | — | 98,304 / 16,384 |
| Probabilities × value, prefill / decode | — | 131,072 / 16,384 |
| Rejections or mismatches | 0 | 0 |
| CPU audit, excluded from inference | 230.29 s | 551.97 s |

Zero sampled failures leaves open the possibility of failures on unsampled dense tiles or other inputs. The checks are local. They do not establish eligibility for arbitrary matrices or guarantee that a remote verifier would accept every operation.

## Reproduction and limits

- One NVIDIA H100 80 GB HBM3, CUDA 13.0, vLLM 0.28.0 and Llama 3.1 8B Instruct at revision `a2856192dd7c25b842431f39c179a6c2c2f627d1`. The 16 requests had 128 input tokens and nine output tokens each. Prefill produced the first token. All steps kept the same 16 requests.
- The stock plugin used the [upstream Pearl Python code](https://github.com/pearl-research-labs/pearl/tree/9785d90bd4d98a52b804d4438328bff6d6ebfc1d/miner) from the pinned commit. The shared Rust library exposes a diagnostic tile hash. The mandatory path used the repository's strict dense and head patches. All three processes had 2 GiB of usable KV cache. The first two startup attempts stopped before measurement. I included the plugin workspace in the cache allowance and put Ninja on the executable search path for FlashInfer. No compilation warnings appeared between the first and last timed samples.
- All five primary paths used synchronous eager execution with prefix caching and chunked prefill disabled. The graph control captured the fixed-shape custom model and output head. The runs included route instrumentation, capture of model outputs and synchronization at each engine step. They excluded initialization, one-time graph capture, tokenization, network transport and CPU verification. These are offline vLLM timings. A fully optimized production baseline could differ.
- Stock and mining-off runs alternated in one process. Mandatory Pearl ran in a second process. Native and custom runs rotated order in a third. The same GPU ran all three sequentially. Only comparisons within a process are paired. The job and sample are fixed, so more prompts and independent challenges would be needed to characterize accuracy more generally.
- The rental lasted 1,489.7 seconds including setup, startup retries, benchmarks, CPU audits and termination. At the quoted $4.39/hour the estimate is $1.82 before storage and tax. RunPod termination was verified on December 17, 2026 at 15:59:48 UTC.
- The [measurement file](vllm-five-measurements.json) includes the per-step observations, accuracy metrics, independent CPU rescoring, source hashes and audit tallies. The [cumulative patch](../patches/vllm-five-way.patch.gz) applies to `a0c910f`. The [run guide](https://github.com/pacifai/pouw/blob/13bd7ec97ac0d8b073813d4cd7c9f27dfdaa7c78/packed_attention/REQUEST_FIVE.md) describes the settings and controls. All 136 uploaded source files matched the local copy. The local test suite passed 88 tests with 15 skips.
