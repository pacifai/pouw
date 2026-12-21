# Full H100 run with split commitments

**The local verifier audited 100% of scheduled matrix work and credited
84.02%.** Dense projections and the vocabulary head earned all of that
credit. Both attention groups earned zero. The latest sampled proof arrived
35.03 seconds after job issuance. Increasing the
opening deadline from 60 to 120 seconds would have added no credit here.

The run took **7,053.04 seconds through the last verdict, 296.64× the
matched BF16 median**. The two paths disagreed on 22 of 24,552 decode
predictions and agreed on all 24 prefill predictions.

## Credit by phase and product

The denominator for each row is that group's scheduled live
multiply-accumulates (MACs). The verifier reconstructed the full
1,823,609,827,885,056 MAC schedule without padding or causally masked
positions. The engine used the corrected FP8 outputs for inference
throughout. Decode includes the 277 decode rows in mixed steps and 299
rows as the batch drained.

| Group | Commitments passing | Estimated eligible | Credited MACs (trillions) | Credited / scheduled |
| --- | ---: | ---: | ---: | ---: |
| Prefill dense + head | 24/24 | 100.000% | 1,358.481 | 99.000% |
| Prefill query–key (QK) | 0/24 | 99.699% | 0 | 0% |
| Prefill probability–value (PV) | 0/24 | 97.095% | 0 | 0% |
| **All prefill** | **24/72** | **99.786%** | **1,358.481** | **85.799%** |
| Decode dense + head | 111/121 | 99.999% | 173.758 | 94.303% |
| Decode QK | 0/121 | 99.781% | 0 | 0% |
| Decode PV | 0/121 | 97.481% | 0 | 0% |
| **All decode** | **111/363** | **99.680%** | **173.758** | **72.316%** |
| **Total** | **135/435** | **99.772%** | **1,532.239** | **84.022%** |

Numerical eligibility estimates the fraction of work meeting the
numerical checks from 1,920,090 draws weighted by MACs within each
commitment. Credit uses actual verifier decisions. Each commitment
requires every selected opening to resolve. An unresolved opening
removes that commitment's entire credit. The split kept the other groups
independent. There were 119 windows with some credit and zero windows
where every group passed.

Of 1,893,598 distinct openings, 18,370 received numerical policy
rejections. QK accounted for 1,526 and PV for 16,833. Each of the
145 commitments for each attention group had a rejection. The remaining
11 rejections came from the combined query, key and value projection in
10 decode commitments. There were no late, invalid or mismatched openings
and no disclosed zero leaves.

Dense plus head earned 98.444% of its own MACs across phases. The missing
15.978 percentage points across the full workload break down as follows.

| Source of lost credit | Percentage points of full workload |
| --- | ---: |
| QK and PV commitments | 14.650 |
| Failed decode dense + head commitments | 0.479 |
| Statistical deduction on passing commitments | 0.849 |

## What a longer deadline changes

The 3.5-hour limit covered setup, the smoke test and the long run. The
verifier still required commitments within 15 seconds and proof delivery
within 60 seconds. Both intervals start at job issuance. Every commitment
arrived within 10.26 seconds. The worker recorded delivery after writing
the encoded proof, before checking it on the CPU.

| Window contents | Windows | Median last receipt | Latest receipt | Median time through verdict |
| --- | ---: | ---: | ---: | ---: |
| Prefill only | 2 | 21.87 s | 24.01 s | 57.99 s |
| Mixed | 22 | 26.77 s | 35.03 s | 96.90 s |
| Decode only | 99 | 13.66 s | 18.61 s | 48.73 s |

The [offline comparison](../../scripts/long_verification/deadlines.py)
kept the same commitments, draws, recorded receipts and worker results.
All five cutoffs (60, 75, 90, 105 and 120 seconds) gave 135 passing
commitments and 84.0223% credit. Only the 60-second policy ran live.
The 22 mixed windows included six failures of decode dense + head.
Four more occurred in the 99 decode-only windows.

The [earlier partial run](2026-12-20-split-commitments.md) recorded late
proofs. That ledger discarded their underlying outcomes. The credit
recoverable under another deadline is unknown for that run. The hosts
and sampled proofs differed. Both runs used the same verifier deadlines.
A longer delivery window increases the time a verifier might have to
retain pending claims. The [two deadlines](../../packed_attention/FULL_COVERAGE.md#opening-deadlines)
have different implications for attributing work to a time interval.

## Time and accuracy

The [measured benchmark](https://github.com/pacifai/pouw/tree/ba1d53faa6134e21e256e44fcbe791bd84d630c7)
used one H100 80 GB HBM3 and Llama 3.1 8B Instruct. All 24 requests
had 8,192 prompt tokens and 1,024 teacher-forced predictions.
The ledger covers 114,458,048 products in 1,048 steps. Native BF16 took
23.746, 23.777 and 23.909 seconds. Both paths exclude loading and warmup.
The split measurement includes synchronous local proof checks. It
does not measure network transport.

The engine spent 6,031.05 seconds in proof preparation and verification
waits, 85.51% of elapsed time. Outside those waits it spent 1,021.99
seconds, 42.98× the native median. The latter is a timing breakdown
within this run. Removing checks would change the schedule.

| Step type | Steps | BF16 seconds | PoUW seconds | Included wait seconds |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 1 | 0.21 | 116.62 | 97.22 |
| Mixed | 24 | 5.19 | 2,040.21 | 1,867.48 |
| Full decode | 999 | 18.02 | 4,500.76 | 3,683.77 |
| Draining decode | 24 | 0.35 | 355.21 | 342.49 |

A step may wait on an earlier window. Generation took 7,012.83 seconds
including work between steps. The last verdict added 40.21 seconds.
The table below uses CUDA events from the PoUW run and a separate
native profile. These durations can overlap CPU time. BF16 fuses
attention, so the two attention products share a baseline.

| Operation | Share of live MACs | BF16 CUDA s | PoUW CUDA s | Extra CUDA s |
| --- | ---: | ---: | ---: | ---: |
| Query, key and value projection | 9.766% | 1.34 | 12.60 | 11.26 |
| Attention output projection | 6.511% | 0.90 | 7.76 | 6.86 |
| Gate and up projections | 45.577% | 4.93 | 11.99 | 7.06 |
| Down projection | 22.788% | 2.61 | 14.43 | 11.82 |
| Vocabulary head | 0.708% | 0.38 | 1.63 | 1.25 |
| Attention including QK and PV | 14.650% | 10.59 | 961.07 | 950.48 |

The first prediction of each request counts as prefill. Each path sees
the same token history. Correctness compares the top prediction with the
supplied next token. The passages repeat, so these scores describe this
fixture only.

| Phase | Predictions | BF16 correct | PoUW correct | Top predictions matching BF16 |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 24 | 24 | 24 | 24 |
| Decode | 24,552 | 24,531 | 24,541 | 24,530 |

The separate four-request smoke test earned 98.76% credit. Seven of
nine commitments passed. Both failures were PV numerical rejections.

## Reproduction

The first command only prints a plan. For a retrieved ledger, run the
remaining commands with the [offline reader](../../scripts/long_verification/verify.py)
on this branch. Offline checks reconstruct the workload and recorded accounting.
They cannot authenticate the ledger or recheck the original proof bodies.
Local credit does not establish user traffic, inference integrity or a
bound on unused GPU capacity.

```sh
python3 -B packed_attention/run_pod.py plan \
  --benchmark-arg=--suite=full-long --split-commitments \
  --pouw-prefill=all --pouw-decode=all --pouw-output=pouw \
  --max-hours=3.5 --max-gpu-price=4.40 --gpu 'NVIDIA H100 80GB HBM3' \
  --model-revision=a2856192dd7c25b842431f39c179a6c2c2f627d1
python3 -B scripts/long_verification/verify.py "$LEDGER"
python3 -B scripts/long_verification/tradeoffs.py --summary "$LEDGER"
python3 -B scripts/long_verification/deadlines.py "$LEDGER"
```

Long ledger SHA-256
`40de87ed6c87980de1bd830bbd39bc1912083b3806ea3ed728b95ad9535cd7cd`.
