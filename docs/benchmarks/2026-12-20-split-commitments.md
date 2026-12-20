# Split commitments on H100

**The local verifier credited 716,430,791,692,016 multiply-accumulates
(MACs), all from dense projections and the vocabulary head.** This is
**39.29% of the full schedule** and **40.73% of the audited work**. The
time limit stopped the run during decode. We have verdicts for all prefill
work and 73.01% of decode work, or 96.44% of scheduled MACs overall.

Splitting preserved credit in 73 of 89 windows even though no window
passed every check. Query–key (QK) and probability–value (PV) attention
each earned zero. A second issue affected dense credit. In windows
containing both prefill and decode, many proofs arrived late.

## Credited work

Each active group in a window had its own commitment and 4,414 draws.
The verifier checked the sampled proofs locally. MACs count live work
only, excluding padding and positions hidden by the causal mask.
The scheduled denominator includes the unprocessed decode tail.
MAC counts below are rounded to the nearest whole MAC.

| Phase and group | Commitments passing | Audited MACs | Credited MACs | Credit / audited | Credit / scheduled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill dense + head | 11/24 | 1,372,203,119,542,272 | 591,850,950,460,471 | 43.13% | 43.13% |
| Prefill QK | 0/24 | 105,566,001,168,384 | 0 | 0% | 0% |
| Prefill PV | 0/24 | 105,566,001,168,384 | 0 | 0% | 0% |
| **All prefill** | **11/72** | **1,583,335,121,879,040** | **591,850,950,460,471** | **37.38%** | **37.38%** |
| Decode dense + head | 65/87 | 135,022,238,498,816 | 124,579,841,231,545 | 92.27% | 67.61% |
| Decode QK | 0/87 | 20,203,968,872,448 | 0 | 0% | 0% |
| Decode PV | 0/87 | 20,203,968,872,448 | 0 | 0% | 0% |
| **All decode** | **65/261** | **175,430,176,243,712** | **124,579,841,231,545** | **71.01%** | **51.85%** |
| **Both phases** | **76/333** | **1,758,765,298,122,752** | **716,430,791,692,016** | **40.73%** | **39.29%** |

Across phases, dense plus head earned 46.03% of its own scheduled MACs.
This group has a shared verdict. The ledger cannot assign independent
credit to the head or to individual projections. The [joint run](2026-12-20-full-coverage.md)
used different roots and samples and completed the entire schedule.
Its zero-credit result is a separate measurement.

## Why credit was withheld

The 15-second commitment deadline and 60-second opening deadline both
start at job issuance. All commitments arrived within 10.38 seconds.
The last opening in each mixed window arrived after 60 seconds. Only
groups with an unresolved opening lost their credit.

| Window contents | Windows | Median last opening | Prefill dense + head passing | Decode dense + head passing | Credit / audited decode MACs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill only | 2 | 48.15 s | 2/2 | — | — |
| Mixed | 22 | 73.55 s | 9/22 | 3/22 | 3.59% |
| Decode only | 65 | 26.45 s | — | 62/65 | 72.66% |

The split protected dense work from failed attention openings. It still
shared the opening deadline and worker pool. Mixed windows required
26,484 draws each and a median 8.90 GB of encoded proofs. Decode-only
windows required 13,242 draws and a median 4.45 GB. All 13 failed
prefill dense commitments and 19 of the 22 failed decode dense
commitments had late openings. The other three had a numerical rejection
in the combined query, key and value projection.

Every decode-only window had a numerical rejection in **each** attention
group despite all its openings arriving on time. No opening was recorded
as invalid or as a root or digest mismatch. The verifier records a late
opening as `late` even when a numerical check also fails on that opening.
Overall numerical eligibility is therefore unknown.

| Outcome | Commitments | Share of all scheduled MACs |
| --- | ---: | ---: |
| Credited after deduction | 76 | 39.2864% |
| Statistical deduction on those same commitments | — | 0.3968% |
| Late openings only among recorded failures | 116 | 53.5905% |
| Numerical rejections only | 137 | 2.9658% |
| Both failure types in one commitment | 4 | 0.2047% |
| Unaudited decode tail | — | 3.5558% |

Failed rows count the entire work of the affected commitments. A single
unresolved draw zeroes that commitment. There were no disclosed zero
leaves. Each successful commitment earned about 99% of its MACs after
the [statistical deduction](../../packed_attention/FULL_COVERAGE.md#independent-commitments).
The guarantee applies separately to each commitment.

## Measurement and limits

The [measured revision](https://github.com/pacifai/pouw/tree/7464a1090579b583f758f9b9633c15e5382941ed)
used Llama 3.1 8B Instruct on one H100 80 GB HBM3. The schedule had
24 requests, each with 8,192 prompt tokens and 1,024 teacher-forced
predictions. All products were selected in both phases. Corrected FP8
outputs fed inference. Warmup checked 272 dense and 11 attention CUDA
graphs twice each. The separate 4-request smoke test passed all nine
commitments and earned 99.00% credit.

The 2.5-hour cap included setup and the smoke test. After 763 of 1,048
steps and four layers of the next step, the last verdict recorded
42.14 seconds left in the budget. The runner stopped before the next window, which
requires at least 80 seconds remaining. All 89 sealed windows have
verdicts covering 83,590,312 products and 1,469,862 draws.
The interval from verifier readiness to the budget stop was 7,905.97 s,
including 7,118.84 s in synchronous proof preparation and verification
waits. The run produced no final accuracy or matched end-to-end slowdown.

These are local compute-accounting results. The network verifier uses a
separate protocol. Credit alone cannot establish correct inference,
the source of attention operands or total GPU utilization.

## Recheck the accounting

The plan command is offline. For a retrieved partial ledger, use the
second command and check `complete_run`, `pending_seal` and
`commitment_groups`. The reader reconstructs scheduled MACs and checks
verdict arithmetic. Replaying individual proofs requires the original
operands and proof bodies.

```sh
python3 -B packed_attention/run_pod.py plan \
  --benchmark-arg=--suite=full-long --split-commitments \
  --pouw-prefill=all --pouw-decode=all --pouw-output=pouw \
  --max-hours=2.5 --max-gpu-price=4.40 --gpu 'NVIDIA H100 80GB HBM3' \
  --model-revision=a2856192dd7c25b842431f39c179a6c2c2f627d1
python3 -B scripts/long_verification/verify.py --partial "$LEDGER"
```

Long ledger SHA-256
`060f33e94da07887e4600d08ef5f980619b009492b1d53a13ab8ae9e62126118`.
