# How a slow Pearl prefill can coexist with single-digit serving overhead

**The same public Pearl plugin on the same B200 added 601% to a short Llama prefill and 6.1–7.8% to a long Llama generation.** The two numbers measure different amounts of work. On the long requests the plugin mined the large groups of scheduled tokens, left small steps on ordinary FP8, and covered about 75% of the model's useful matrix multiply-adds. The small overhead says little about the cost of covering the whole model.

## What could be reproduced

[Pearl's 5.08% result](https://pearlresearch.ai/research/blog/proof-of-useful-work) used W7A7 integer inference on Llama 70B with four H200s. [Its December 11 FP8 chart](https://teapawt.org/prlnet/article/2131428748830339106) compares total throughput and per-user performance for GLM-5.3 on Blackwell. Pearl describes its serving stack and a version of the vLLM miner for which it planned to release reproduction code. The post gives no accuracy test set, scores, mining coverage or complete command line. I could not locate that recipe in the public repositories. Its internal version and the plugin in this experiment may differ.

The [GLM-5.3 checkpoint](https://huggingface.co/zai-org/GLM-5.3/blob/main/model.safetensors.index.json) lists about 756 GB of weights. The [public vLLM recipe](https://github.com/vllm-project/recipes/blob/main/models/zai-org/GLM-5.3.yaml) describes eight-GPU serving. This experiment used one B200 and the smaller checkpoints below. This reproduces an overhead range under specific conditions. It cannot confirm Pearl's exact throughput or quality claims.

The benchmark used the [published InferenceX single-turn dimensions](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/MODELS.md), 8,192 prompt tokens and 1,024 output tokens, and the three concurrency points on Pearl's pink curves. Those lengths are an assumption. Each trial submitted all requests at once using vLLM 0.28.0, one tensor-parallel rank, eager execution, synchronous scheduling, an 8,192-token step limit and chunked prefill. The prefix cache was off. The workload used pretokenized prose, with no network overhead. This differs from continuously replenished traffic. Throughput includes both input and output. Per-user speed is 1,024 divided by the 90th percentile of time to completion from submission. The baseline for every pair was the same FP8 plugin with mining disabled.

## Llama 3.1 8B Instruct

| Concurrent requests | Seconds off → on | Time added | Total tokens/s off → on | Throughput lost | p90 output tokens/s/user off → on | Work mined |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 16.32 → 17.52 | 7.33% | 13,553 → 12,627 | 6.83% | 62.88 → 58.57 | 75.25% |
| 32 | 17.41 → 18.47 | 6.08% | 16,935 → 15,964 | 5.74% | 58.96 → 55.57 | 75.25% |
| 48 | 21.40 → 23.07 | 7.81% | 20,674 → 19,175 | 7.25% | 48.01 → 44.52 | 75.46% |

There was one long pair at each concurrency, alternating order. Treat small differences between concurrency points cautiously. Every eligible projection actually ran the mining kernel with hit detection enabled. The measured counts were 3,072, 4,096 and 6,272. The 48-request run included an additional 1,129-row step that cleared the 1,024-row threshold. Mixed steps may contain decode tokens as well as prompt tokens. Attention products and the output head remained outside the plugin. The coverage denominator includes them, and excludes padding and causally masked positions.

### Why the fraction of time changed

With 16 short prompts of 128 tokens, five alternating timing pairs produced the following medians. The prompt hashes, Llama checkpoint and diagnostic challenge match the [earlier H100 experiment](VLLM_FIVE_RESULTS.md). The B200 test also changed the engine's capacity and enabled chunked prefill, so the comparison across GPU types does not isolate hardware.

| Short workload on B200 | Mining off | Mining on | Change |
|---|---:|---:|---:|
| Prefill, 2,048 input tokens | 19.36 ms | 135.77 ms | +601.1% |
| One decode step | 13.54 ms | 13.56 ms | +0.1% |
| Full generation, nine outputs per request | 129.02 ms | 245.52 ms | +90.3% |

At 24 concurrent long requests, 196,608 input tokens incurred 1.20 extra seconds, or roughly 6 microseconds of extra elapsed time per prompt token. In the short test, 2,048 input tokens incurred 116.4 extra milliseconds, about 57 microseconds each. These estimates divide elapsed time differences by input tokens. They include the effect of scheduling. Large scheduled groups amortize costs, and the long trial spreads them across 1,024 output tokens per request. Small decode steps pay no mining cost. Both effects make the full-generation percentage much smaller.

## The Llama quality gap is concentrated in the MLP down projection

With each prediction recorded before supplying the same correct next token, switching on stock mining changed 85 out of 144 top choices on the B200. Two full-mining passes bracketing the interventions gave the same accuracy, agreement and mean loss. The earlier H100 test gave 42 correct with mining and 58 without. Changing the hardware did not resolve the loss.

For this diagnosis only, I allowed mining in selected parts of Llama and kept the rest on Pearl's ordinary FP8 path. The down projection maps the feed-forward layer's 14,336 intermediate values back to the model's 4,096 hidden dimensions. It is separate from the layer that projects attention output.

| Which projections were allowed to mine | Correct / 144 | Same top choice as mining off / 144 | Change in mean loss, nats | Useful work mined |
|---|---:|---:|---:|---:|
| None | 58 | 144 | 0 | 0% |
| All stock-eligible | 39 | 59 | +1.8573 | 93.41% |
| Only query, key, value and attention output projections | 59 | 134 | −0.0160 | 17.96% |
| Only MLP gate and up projections | 59 | 136 | −0.0066 | 50.30% |
| Only MLP down projections | 37 | 57 | +1.9265 | 25.15% |
| Everything stock-eligible except MLP down projections | 57 | 133 | −0.0177 | 68.26% |
| Only layers 0–7 | 38 | 56 | +1.8480 | 23.35% |
| Only layers 8–15 | 56 | 107 | +0.2334 | 23.35% |
| Only layers 16–23 | 59 | 138 | +0.0020 | 23.35% |
| Only layers 24–31 | 58 | 141 | −0.0010 | 23.35% |

Loss measures the negative log probability assigned to the true token, averaged over 16 prefill predictions and 128 decode predictions. Lower is better. These figures come from the short workload. I did not score the long generated text. Neither the short prose sample nor one fixed job is sufficient to estimate general benchmark accuracy.

The two sets of tests independently implicate the down projections and the earliest layers. The exact intersection and offending channels remain untested. [Research on Llama 3.1 8B](https://www.cs.fsu.edu/anatomy-of-an-outlier-the-lifecycle-of-massive-activations-in-llama-3-1-sep-4/) reports unusually large activations early in the network. This makes outliers a plausible explanation. The measurements do not distinguish outliers from other sources of error in quantization, noising or correction.

For a coverage-preserving follow-up, I would apply a matching Hadamard transform to the inputs and weights of the down projections only, then compare each recovered product to a high-precision reference on the same activations. The omission experiments are diagnostic. Leaving out all the down projections would give up 25.15 percentage points of the already partial coverage on the short workload.

## Why GLM may behave differently

The [public Pearl plugin](https://raw.githubusercontent.com/pearl-research-labs/pearl/9785d90bd4d98a52b804d4438328bff6d6ebfc1d/miner/vllm-miner/README.md) keeps quantized routed experts on the checkpoint's original implementation. Even for eligible BF16 experts it describes mining the first gate/up multiplication. [GLM-5.3's configuration](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) specifies 78 layers, three initial dense layers, eight active routed experts per token, hidden width 6,144 and expert width 2,048. The [checkpoint index](https://huggingface.co/zai-org/GLM-5.3/blob/main/model.safetensors.index.json) contains FP8 scale tensors for the routed experts.

Across the 75 routed layers, the three expert projections alone account for about 22.65 billion multiply-adds per token, calculated as 75 × 8 × 3 × 6,144 × 2,048. Under the public plugin's documented path those quantized expert projections would remain outside mining, including the kind of operation that caused the largest accuracy loss here. That is a possible explanation for both differences. We have no trace of Pearl's actual GLM serving stack, so its coverage and quality remain unknown.

## What finished

The Llama phase completed, including the 17 accuracy passes, short timing pairs, warmups and all six long generations. The public Python plugin, mining client and GPU kernel sources were loaded from commit [9785d90](https://github.com/pearl-research-labs/pearl/tree/9785d90bd4d98a52b804d4438328bff6d6ebfc1d/miner). The shared Rust library includes a diagnostic hash export. The benchmark recorded live rows, successful noisy outputs and hit-enabled launches under a local fixed job. No lottery wins were observed. These are routing measurements. They do not establish proof acceptance, resistance to malicious inputs or how a GPU used spare time.

I also attempted [Qwen3-30B-A3B-FP8](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8) to test a smaller quantized mixture-of-experts model. The plugin first refused its unquantized router. I used the documented ignored-layer setting for those router weights alone, preserving them in the useful-work denominator. The weights then loaded, but FlashInfer's fused expert kernel spent over five minutes compiling. The rental deadline stopped the run during startup. **There are no Qwen timing or accuracy results.** The overall completion flag in the measurement file is false for that reason. The Llama results had already been downloaded before this retry.

RunPod termination was verified at 16:29:59 UTC on December 17, 2026. At the quoted $8.99/hour, 1,100 seconds cost approximately $2.75 before storage and tax. The local tests reported 90 passes and 15 skips. I checked the measured work against the matrix dimensions, recomputed timing ratios and accuracy summaries, and verified the source manifests for both attempts.

See the [raw observations and summaries](pearl-reproduction-measurements.json), [benchmark guide](https://github.com/pacifai/pouw/blob/3f0c49dac96ed77439922764fa99ca39aafa6636/packed_attention/PEARL_REPRO.md) and [cumulative code patch](../patches/pearl-reproduction.patch.gz) against `a0c910f`.
