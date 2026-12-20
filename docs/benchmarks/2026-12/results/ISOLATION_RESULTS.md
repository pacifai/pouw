# Isolating Pearl noise at batch 16

I tested Llama 3.1 8B Instruct prefill on a single H100 per run. All arms used the same 16 unpadded prompts, 128 input tokens each, 32 layers, 128,256 vocabulary outputs at every position, and a fixed diagnostic challenge. The result concerns these 2,048 teacher-forced predictions. It does not establish quality on a representative corpus, KV-cache decode, or behavior under all possible inputs.

## The first run

| Arm | Median forward | Paired ratio vs BF16 | Top-1 next-token accuracy | Top-1 agreement with BF16 | Next-token NLL |
|---|---:|---:|---:|---:|---:|
| Native BF16 | 60.85 ms | 1× | 36.67% | 100% | 3.43730 |
| A · integrated | 152.21 ms | 2.51× | 35.06% | 89.55% | 3.45243 |
| B · isolated, repeated visible keys | 2,082.75 ms | 34.17× | 36.13% | 90.77% | 3.43735 |

B took 13.70× as long as A, using median within-pair ratios. The NLL difference from BF16 was +0.000048 nats per prediction for B and +0.01513 for A. B averages four separately noised dense rows for each token, so the change in accuracy cannot be attributed solely to isolating the noise. All arms correctly predicted 8 of the 16 next tokens after the full prompt. A agreed with BF16 on 15 of those 16 predictions, B on 13.

Each run uses all six orders of the three arms. The clock runs from token IDs through synchronized logits, including GPU proof inputs and digests. Loading, job setup, CPU handoff, independent opening replay, network transport and serving are excluded. The measurements are end-to-end model forward times. The failed acceptance gate means they cannot be interpreted as throughput for accepted proofs.

### Causality

| Changed inputs | Unaffected positions | Native top-1 changes | A top-1 changes | B top-1 changes |
|---|---:|---:|---:|---:|
| Last 64 tokens of every request | 1,024 | 0 | 133 (12.99%) | 0 |
| Last token of every request | 2,032 | 0 | 275 (13.53%) | 0 |
| One other request | 1,920 | 0 | 250 (13.02%) | 0 |

On the unaffected positions, every B logit was exactly equal, as were all the corresponding jackpot keys and digests. Native BF16 also had zero logit difference. These checks fix the challenge and request slots. Assignment to a different slot or a new job changes the noise by design.

### First-run verification

Both model paths routed all 15,404,168,642,560 useful MACs through the planned products. The tests reject a missing projection, head chunk, attention product or incorrect shape. All timed repeats matched their respective reference forwards. The workload excludes the artificial padding and the extra copies of each dense row.

* For each protected arm the independent verifier accepted 136 of 136 sampled dense openings. B computes 48,144,384 dense tile digests per forward. Sampling cannot establish universal dense eligibility.
* The upstream CPU verifier processed all 131,072 B QK tiles and all 131,072 B PV tiles in 554.5 seconds. It admitted 129,646 QK tiles (98.91%) and every PV tile. The 1,426 QK rejections triggered the strict failure condition. No inference result was silently substituted and no remote work received credit.
* The saved examples include rejections in the first tile containing real causal work. Of the first few failures saved per layer, 100 were at the first token, 17 at the second and 5 at the third. This sample is biased toward early positions. The run did not record the full rejection coordinates or exact cause for every failure. The number of rejected tiles cannot be converted into an exact fraction of uncovered useful MACs from these logs.
* A's attention replay in this invocation was scheduled after B and did not run after the failure. The [earlier integrated benchmark](H100_RESULTS.md) separately replayed every reference attention tile for A on the same diagnostic workload.

## Fixed public padding follow-up

In the second run I changed only how B fills the masked key slots. A fixed table of public sign vectors replaces the cyclic key copies beyond each prefix. Softmax still excludes those positions, and none of the extra work counts. Changing the input commitment changes the noise, including on visible positions.

| Arm | Median forward | Paired ratio vs BF16 | Top-1 next-token accuracy | Top-1 agreement with BF16 | Next-token NLL |
|---|---:|---:|---:|---:|---:|
| Native BF16 | 60.48 ms | 1× | 36.67% | 100% | 3.43730 |
| A · integrated | 119.90 ms | 2.01× | 35.06% | 89.55% | 3.45243 |
| B · isolated, public key padding | 2,107.23 ms | 34.80× | 35.94% | 90.43% | 3.43889 |

Fixed-padding B took 17.55× as long as A on the second H100. A's median varied more across machines than B's, so the within-run comparison matters. B agreed with BF16 on 13 of the 16 final predictions and got 7 of 16 right. All three intervention results exactly matched the first run's top-1 change counts, again with identical unaffected logits, keys and digests for B.

The budget cutoff stopped the second CPU replay after layer 23 of 32 (indices 0–22). All 94,208 QK and 94,208 PV tiles replayed in those layers passed, versus 1,036 QK rejections for the same layers with cyclic padding. The last nine layers have 73,728 attention tiles still unverified. All 136 sampled dense openings passed. All 32 layers ran in the timed forwards. No one can infer 100% acceptance for this run from the checked subset.

## Interpretation

The isolated forward is expensive even before CPU verification. Each dense token uses the four rows required by one Pearl tile. This changes the logical dense product volume from 15.37 trillion to 61.48 trillion MACs. The attention code constructs independent 128-row banks at every token instead of sharing one bank over 128 token positions. The 131,072 attention products produce 20 GiB of B-side codes and scales per forward, before noise generation, correction and the other temporary tensors. These are counts from the shapes, not a profiler attribution. This prototype launches many eager kernels. Its timing is not a lower bound for other implementations.

The tests leave Pearl's FP8 rank, arithmetic, Merkle openings, digest and eligibility policy unchanged. A domain-separated BLAKE3 derivation gives each operation and request position its own header challenge. Preserving the local verification procedure does not prove the original hardness claim extends to the composed workload. A verifier would need to bind fresh challenges to requests, the checkpoint, transformations, padding and useful-work ledger. Repeated inputs and public padding are correlated. The packed proof authenticates an aggregate of head products. This experiment does not guarantee dense eligibility for adversarial matrices, prove a lower bound on GPU utilization or issue remote work credit.

The [implementation notes](https://github.com/pacifai/pouw/blob/8e329c8c3c65b36b16f98d108b6435d49b7d185a/packed_attention/ISOLATION.md), [machine-readable measurements](isolation-measurements.json), and [patch against a0c910f](../patches/isolation-b16.patch.gz) are local to this experiment. The full local packed-attention suite reported 74 passed and 15 skipped. Ruff passed.

## GPU cost

RunPod confirmed shutdown for each run. At $4.39 per hour the elapsed times imply approximately $3.54 for the earlier integrated test, $1.81 for cyclic isolation, and $1.12 for fixed padding. Total estimated GPU spend is $6.47 of the $6.60 cap, excluding storage and tax. This is a wall-clock estimate, independent of the provider's invoice.
