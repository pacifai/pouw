# Per-request proofs in vLLM

The `--suite=request-vllm` benchmark uses the vLLM 0.28.0 offline engine and its V2 GPU model runner with one H100, one tensor-parallel rank and eager execution. The model is Llama 3.1 8B Instruct at revision `a2856192dd7c25b842431f39c179a6c2c2f627d1`. Run through `packed_attention/run_pod.py` with a fresh output folder and `--benchmark-arg=--suite=request-vllm`. Use the same model and runtime as in [the prefill benchmark](INTEGRATED.md).

## Serving path

The ordinary and proof-enabled arms call `LLM.generate` on the same engine, weights, tokenizer and prompt tokens. The native arm uses BF16 and FlashAttention. Both disable prefix caching, chunked prefill, async scheduling, speculative decoding and CUDA graphs. Both run with the same timing hooks and collect next-token logits. They exclude network requests, tokenization, text decoding and proof transport.

The experiment installs hooks for the duration of a proof-enabled call. It replaces the four fused linear projections and attention of each real Llama layer, and the projection inside the vocabulary processor. It leaves normalization, activation functions, rotary position embeddings, final-row selection, sampling, token scheduling and block allocation to vLLM. The attention hook writes the engine's paged key/value cache via the backend's update method and gathers from the scheduled block table. This is local instrumentation for this model and batch shape. It does not enable the normal Pearl RPC plugin, change vLLM on disk, or submit proofs to a server.

Each batch contains 16 independent 128-token prompts. Prefill produces the first next-token distribution. Eight more engine steps consume one token per request from the preceding step. The engine produces 144 predicted tokens across the batch. The head projects only the selected hidden states. It divides the vocabulary into eight chunks to fit the kernel. Its useful work is one vocabulary projection per request and step.

## Commitments

A fixed diagnostic master challenge derives a header per model product, step, partition and request slot. The previous weight key stays constant. Each dense prefill projection launches one multiplication with 2,048 rows. Within it each request has a separate commitment to its 128 activation rows, noise and keyed tile hashes. Its weight matrix and weight preparation are shared. For QKV the prepared weight rows follow the fixed permutation (97 × index) mod 6144. This distributes each group of 64 output columns across attention heads. Restore the original channel order immediately after correcting the multiplication, before applying vLLM's rotary embedding. The four-row Pearl minimum applies only to the output head and single-token decode projections. Each such request uses four separately noised copies, averaged after correction. Only one row is useful work.

For prefill, QK multiplies queries and keys, with the causal mask and fully masked tile omission rule from the earlier QK experiment. PV multiplies the softmax probabilities by the values after a time-axis rotation. Both use independent products per request. For decode at context lengths 129–136, split each request's cached keys and values by even and odd positions. Each half fits a 128-column kernel. Fixed public signs fill unused key slots. Only live positions enter the single softmax over both halves. Unused value slots receive the fixed sign table in reversed column order. The corresponding probabilities are zero before rotating. Exclude padding from useful work.

For decode PV, scale the probabilities and values inversely as in prefill. Reverse both odd-position arrays along the time axis. Denote the even and reversed odd arrays by P₀, P₁ and V₀, V₁. Compute both products below after applying the same orthogonal time rotation to the probabilities and values. Then average their corrected outputs.

```text
((P₀ + P₁)(V₀ + V₁) + (P₀ − P₁)(V₀ − V₁)) / 2 = P₀V₀ + P₁V₁
```

This spreads concentrated attention across both products. Cross terms cancel in exact arithmetic. Low-precision rounding and the change in committed inputs can change the logits. Every layer uses the same fixed rule. Padding, rotation and correction work add no useful multiply-adds.

## Verification and measurements

A missing model product, extra product, row mismatch, missing request, or unexpected shape is fatal. Every repeat checks outputs and all proof keys and digests against the reference greedy run. An additional batch changes one request and compares the other 15 requests across every step. This tests independence across requests, allowing numerical dependencies between positions of the same prompt. The fixed schedule does not establish invariance under arbitrary rebatching.

Timing uses synchronized engine steps and a separate outer generate timer, with six alternating pairs after warmup. The decode figure averages the eight one-token steps within a generation. Timings exclude verification on the CPU. Accuracy uses the same prose continuations for both arms. In a separate diagnostic run only, the sampler's chosen token is replaced by the ground-truth token after recording the predicted logits. The next step therefore gets identical token histories. Report prefill and decode separately. Do not interpret the small fixed fixture as a quality benchmark.

The CPU replays every executed attention tile for a complete greedy reference generation, plus a random opening per request per dense operation and step. These checks compare the upstream tile policy and hash without requiring every opening to win the lottery. Dense verification uses a cached, independently reconstructed weight commitment. It never substitutes a successful tile for a failed one. A policy rejection fails the audit. Coverage counts useful model matrix multiplications. It cannot establish that every unsampled tile is eligible, prove independent packed-head outputs, rule out all malicious shortcuts or account for unused GPU time. A production verifier would need fresh challenges and authenticated request, model, position and cache provenance. The diagnostic grants zero remote credit.
