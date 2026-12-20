# Where Llama needs Hadamard rotation

**Keep rotation everywhere for this workload.** Restricting it to the MLP
down projections saved 3.09% of end-to-end time but produced ineligible
tiles in both attention products, the projection that produces queries,
keys and values, and the vocabulary head. Restoring both attention
rotations fixed the attention failures. The two dense failures persisted.
Only the fully rotated configuration passed all checks performed.

Llama 3.1 8B Instruct, vLLM 0.28.0, one H100 80 GB HBM3, 16 concurrent
requests, 128 prompt tokens per request and eight decode steps. This uses
the [per-request benchmark](https://github.com/pacifai/pouw/blob/f2d0be47067394461eef7cecefc57e4ef20984ca/packed_attention/ROTATION_AB.md) with its fixed
local job. The code runs both attention multiplications, every dense
projection in all 32 layers and the full output head. The Hadamard transform
mixes the coordinates of both operands before quantization. Removing it
does not disable any proof-producing multiplication.

## Latency

| Transform applied to | Prefill, ms | Prefill vs BF16 | Decode step, ms | Decode vs BF16 | Full generation, ms |
|---|---:|---:|---:|---:|---:|
| Native BF16 | 44.85 | 1.00× | 10.29 | 1.00× | 128.04 |
| All products | 317.64 | 7.08× | 78.37 | 7.61× | 946.08 |
| MLP down only | 312.40 | 6.97× | 75.45 | 7.33× | 916.83 |
| MLP down and both attention products | 312.93 | 6.98× | 77.30 | 7.51× | 933.76 |

These are medians of eight complete greedy generations per configuration
with CUDA graphs. Each decode number is the median of eight run averages,
each over eight steps for the whole batch. Generation includes request
handling and output collection. Weight preparation, kernel compilation,
graph capture and independent CPU checks are outside the timings.

The common BF16 denominator is the median of the 24 interleaved native
runs. All runs use vLLM's synchronous eager scheduler. Only the three PoUW
configurations replay the forward pass and output head as CUDA graphs.
Native decode fluctuated, especially in the first block, when four of eight
native runs took over 16 ms per step. Using the paired block medians gives
5.82×, 7.53× and 7.42× respectively. The raw graph times in the table are
the more direct comparison of the rotations.

Down-only saved 5.24 ms (1.65%) on prefill, 2.92 ms (3.73%) on decode and
29.26 ms (3.09%) for the batch versus rotating everywhere. The eight
full-generation times ranged from 938.91 to 950.99 ms with all rotations,
913.95 to 923.69 ms with down-only and 930.96 to 936.65 ms with down and
attention. The configurations ran in separate blocks on one host.
Small differences may reflect changes in load or temperature.

For completeness, the corresponding PoUW eager medians were
331.19 / 210.30 ms, 324.52 / 183.96 ms and 325.73 / 189.28 ms for
prefill / decode. Eager and graph execution matched byte for byte on all
retained proof inputs, keys, hashes, attention totals and logits.

## Next-token prediction

A separate accuracy pass supplies the true next token after recording
each prediction, keeping the history identical across configurations.
Top choice agreement counts matches with native BF16. Loss is the average
negative natural logarithm of the probability assigned to the true next
token, in nats. Lower is better.

| Transform applied to | Prefill correct / 16 | Decode correct / 128 | Correct / 144 | Agreement / 144 | Loss |
|---|---:|---:|---:|---:|---:|
| Native BF16 | 8 | 50 | 58 | 144 | 3.2216 |
| All products | 8 | 50 | 58 | 133 | 3.2645 |
| MLP down only | 7 | 54 | 61 | 131 | 3.2588 |
| MLP down and attention | 7 | 53 | 60 | 126 | 3.2180 |

There are only 16 prompts and 144 scored predictions. Eight repetitions
of the same generation do not increase the number of accuracy examples.
These results cannot establish which configuration has better model quality.

## Coverage and proof eligibility

All three variants captured 200 product records during prefill and 2,112
during decode. Every record covers 16 requests, with separate commitments.
The count of useful model multiply-adds was 14,336,684,720,128 for prefill
and 965,042,241,536 over eight decode steps. Both had 100% routing through
the PoUW code. This excludes causally masked positions, padding and the
extra operations introduced by the proof code. It measures the scheduled
model matrix products. It does not measure every operation on the GPU.

A tile is a small block of output entries. A tile is eligible when Pearl's
unchanged acceptance rule produces a hash for it. Every eligible tile
opened in this experiment had to match the GPU hash. Each audit used one
greedy generation per configuration and matched its logits, commitment
keys and tile hashes to the timed reference. No work was credited by a
remote verifier.

The audit independently replayed all 262,144 live attention tiles per
configuration. It used the same random sample of 19,584 of 14,051,136
dense tiles per configuration, one per request, product and step. This
samples products of different sizes at different rates. The fraction of
sampled tiles rejected is not an estimate of the fraction of useful
compute lost. Extra checks cover columns whose precomputed weight noise
needed a rounding correction.

### Rejected tiles

| Product and phase | Tiles checked per configuration | All rotations | Down only | Down and attention |
|---|---:|---:|---:|---:|
| Query × key, prefill | 98,304 | 0 | 3,483 | 0 |
| Query × key, decode | 16,384 | 0 | 165 | 0 |
| Probability × value, prefill | 131,072 | 0 | 296 | 0 |
| Probability × value, decode | 16,384 | 0 | 1,272 | 0 |
| **All live attention tiles** | **262,144** | **0** | **5,216** | **0** |
| Query/key/value projection, prefill | 512 | 0 | 32 | 32 |
| Query/key/value projection, decode | 4,096 | 0 | 254 | 253 |
| Vocabulary head, prefill | 128 | 0 | 2 | 2 |
| Vocabulary head, decode | 1,024 | 0 | 8 | 15 |
| Attention output, MLP gate/up and down, both phases | 13,824 | 0 | 0 | 0 |
| **Sampled dense tiles** | **19,584** | **0** | **296** | **302** |

The additional two, three and three weight checks respectively all passed.
No silent fallback or CPU/GPU hash mismatch occurred. The audit does not
establish universal dense eligibility, security against adversarial inputs
or the total utilization of the GPU.

For instance, the first rejected query × key tile in the down-only run
failed Pearl's test for unpredictable summands. Pearl classified 13,331
of 262,144 terms as skippable. The allowed maximum was 13,107. This is
the verifier's numerical criterion. It does not imply the benchmark
actually skipped those terms.

Restoring the two attention rotations changed attention eligibility from
98.01% to 100% in this trace. Query/key/value projections and the output
head are separate linear operations. They still produced ineligible tiles.
If pursuing a smaller set of rotations, test those two linear operations
alongside down and attention. Even eliminating all rotations except down
saved only 29 ms per generation here.

## Reproduction and scope

- [Benchmark procedure](https://github.com/pacifai/pouw/blob/f2d0be47067394461eef7cecefc57e4ef20984ca/packed_attention/ROTATION_AB.md)
- [Measurements and source hashes](rotation-ab-measurements.json)
- [Cumulative local patch against a0c910f](../patches/rotation-ab.patch.gz)

All 140 uploaded source files matched their recorded hashes. The benchmark
used Pearl revision `9785d90bd4d98a52b804d4438328bff6d6ebfc1d`.
The local test run had 94 passes and 15 skips. The H100 rental lasted
42 minutes 31 seconds including setup and CPU replay. The estimated GPU
charge at $4.39 per hour was $3.11 plus storage and tax. Termination
was verified at 18:14:44 UTC on December 17, 2026. This run covered
Llama on Hopper only.
