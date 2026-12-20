# Full matrix coverage on H100

**PoUW took 3,792.61 s through the final verdict, 160.45× the 23.64 s
native BF16 median.** The engine executed all 1,823,609,827,885,056 live
multiply-accumulates (MACs). The local verifier credited zero. All 122
windows contained at least one rejected probability–value (PV) opening.

Two different costs dominate. The engine spent 2,796.12 s waiting for
verification, 73.73% of elapsed time. Outside those waits it spent 996.49 s,
42.16× native generation. Within the profiled operations, attention added
936.60 s of the 970.98 s of extra CUDA event time. That is 96.46% of the
measured increase for 14.65 percentage points of live coverage.

## Measurement

The [measured source](https://github.com/pacifai/pouw/tree/f2ec56a4dc4cab0b3c9bb98cebc28b0d7939b8c9)
ran Llama 3.1 8B Instruct with vLLM 0.28.0 on one H100 80 GB HBM3.
Each of 24 requests had 8,192 prompt tokens and 1,024 teacher-forced
predictions. Both paths used the same engine and token histories. Native
generation took 23.647, 23.637 and 23.587 s. A separate native CUDA
profile took 24.886 s. All four native passes produced the same top
predictions. The PoUW measurement is one instrumented run. Both timers
exclude model loading, compilation and warmup. The local PoUW timer
includes synchronous proof construction and CPU verification. No network
proof transfer was timed.

The optimized engine checked 272 dense and 11 attention CUDA graphs twice
against eager execution with fresh inputs and keys before serving. The run
used 470,848 graph replays, the fused prompt rotation and row restoration,
and overlapping prompt and decode projections. All 114,458,048 planned
products ran across 1,048 steps. The [implementation guide](../../packed_attention/FULL_COVERAGE.md)
explains the graph boundaries, retained evidence and verifier scope.
The [3.70× short result](2026-12/results/KERNEL_AB_RESULTS.md) used a
different prompt length, batch size, output count and verification timer.

## Cost and coverage by operation

A coverage point is 1% of the scheduled live MACs, excluding padding and
masked positions. The prefill and decode columns add to the coverage
column before rounding. CUDA events bracket operations and include wait
time and gaps between launches. Worker CPU share is measured separately
from 58,030.42 core-seconds spent preparing and checking openings in
parallel. These times overlap.

| Operation | Prefill points | Decode points | Coverage points | BF16 CUDA s | PoUW CUDA s | Extra CUDA s | Worker CPU share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Query, key and value projection | 8.682 | 1.084 | 9.766 | 1.35 | 10.87 | 9.51 | 6.31% |
| Attention output projection | 5.788 | 0.723 | 6.511 | 0.89 | 7.27 | 6.37 | 4.23% |
| Gate and up projections | 40.517 | 5.060 | 45.577 | 4.82 | 11.16 | 6.34 | 29.86% |
| Down projection | 20.258 | 2.530 | 22.788 | 2.60 | 13.57 | 10.97 | 51.73% |
| Vocabulary head | 0.001 | 0.707 | 0.708 | 0.38 | 1.57 | 1.19 | 3.21% |
| Attention including QK and PV | 11.578 | 3.072 | 14.650 | 10.57 | 947.17 | 936.60 | 4.66% |

Native BF16 fuses attention. Its timer covers the joint operation. Within
PoUW, query–key (QK) through softmax took 393.90 s and PV through reduction
took 456.14 s. Each accounts for 7.325 coverage points. Shared layout and
cache handling took 97.13 s. Full-batch decode alone contributed 763.20 s
of extra attention time. The down projection is the largest CPU cost.
Removing a product would change scheduling, which openings get checked
and how many windows are needed. These measurements cannot predict
savings from a different coverage policy.

## Cost by serving step

Only the first step was entirely prefill. Mixed steps included 188,416
prompt inputs and 277 decode inputs. The last 24 steps drained the batch
to one active request. The wait column records time in synchronous
verification during each step. A step can wait for a preceding window.
The last column subtracts both that wait and native time from PoUW time.

| Step type | Steps | Decode inputs | Coverage points | BF16 s | PoUW s | Wait s | Extra s outside waits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill only | 1 | 0 | 3.618 | 0.21 | 42.81 | 26.48 | 16.12 |
| Mixed | 24 | 277 | 83.353 | 5.16 | 762.63 | 599.40 | 158.07 |
| Full decode | 999 | 23,976 | 12.867 | 17.91 | 2,764.75 | 1,959.21 | 787.62 |
| Draining decode | 24 | 299 | 0.163 | 0.35 | 200.88 | 189.57 | 10.96 |

Generation took 3,771.09 s, including 2,774.67 s of waits inside steps.
The final verdict took a further 21.52 s after generation. Engine timing
also includes small amounts of work between steps. All nine cache reuse
events completed without mismatched operand roots.

## Quality and verification

The first prediction of each request counts as prefill. All remaining
predictions count as decode, including those in mixed steps. Accuracy
compares top-1 predictions with the supplied next tokens. NLL is mean
negative log likelihood in nats per token. The fixed passages repeat.
The scores describe this fixture only.

| Phase | Predictions | BF16 correct | PoUW correct | Top-1 agreement | BF16 NLL | PoUW NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill | 24 | 24 | 24 | 24 | 0.000065 | 0.000045 |
| Decode | 24,552 | 24,531 | 24,543 | 24,535 | 0.002765 | 0.001919 |

| Phase | Share of live MACs | Worker CPU share | Draws | Numerical rejections | Estimated eligible | Credited MACs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill | 86.824% | 22.04% | 104,791 | 227 | 99.791% | 0 |
| Decode | 13.176% | 77.96% | 433,717 | 1,525 | 99.661% | 0 |
| Total | 100% | 100% | 538,508 | 1,752 | 99.773% | 0 |

The verifier drew 4,414 positions per window, weighted by live MACs.
For each phase the eligibility estimate subtracts the rejected MACs
estimated in each window from scheduled MACs. The 538,210 distinct
openings yielded 536,458 matches and 1,752 numerical policy rejections.
PV accounted for 1,582, QK for 168 and the QKV projection for two.
All 122 windows contained a PV rejection, 91 contained a QK rejection
and two contained a QKV rejection. There were no missing or malformed
proofs, digest or root mismatches, or missed deadlines. The longest
commitment and opening delays were 10.12 s and 36.43 s.

The experimental verifier assigns zero credit to a window with any
unresolved opening. A numerical rejection on a dynamic attention product
leaves an unresolved opening. The long suite records the rejection category.
It does not diagnose each numerical rule. The smaller 4 × 256 check,
with five predictions per request, passed all 8,776 distinct openings
and earned 99.00% credit after the statistical deduction.

## Reproduction

Use the [bounded H100 plan](../../packed_attention/FULL_COVERAGE.md#reproduction)
at the measured revision. The [ledger check](../../scripts/long_verification/verify.py)
reconstructs the workload and checks the accounting. The [timing breakdown](../../scripts/long_verification/tradeoffs.py)
groups the same ledger by operation, step and verification window. A recorded
ledger cannot authenticate itself or replace the original proof bodies.
