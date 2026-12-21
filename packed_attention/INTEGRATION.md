# Integrating the long PoUW benchmark

Use [`packed_attention.full_run`](full_run.py) for a single-H100 experiment
with the **local** verifier. Start with the default coverage policy to
exercise every matrix product. Use `bf16-shadow` to test compatibility with
native outputs. **Use `--split-commitments` for independent group credit.**
The completed split run earned credit for dense projections and the head.
Neither attention group earned credit.
Check completion and the individual verdicts before counting work.

## Preview coverage offline

From the repository root, use Python 3.12 or later. These commands require
only the standard library. They neither allocate a GPU nor read credentials.

```sh
python3 -m packed_attention.full_run --plan
python3 -m packed_attention.full_run --plan --split-commitments
python3 -m packed_attention.full_run --plan \
  --pouw-prefill=dense,head --pouw-decode=dense,head --pouw-output=bf16-shadow
```

The preview returns JSON for the small check and the long workload.
A multiply-accumulate (MAC) multiplies two numbers and adds the result to
a running sum. Each phase uses its own live MACs as the denominator.
Padding and causally hidden positions contribute zero. Decode includes
decode rows in mixed batches and the final single-request step.

| Prefill selection | Decode selection | Prefill selected | Decode selected | Whole workload selected |
| --- | --- | ---: | ---: | ---: |
| `all` | `all` | 100% | 100% | 100% |
| `dense,head,qk` | `dense,head,qk` | 93.33% | 88.34% | 92.68% |
| `all` | `none` | 100% | 0% | 86.82% |
| `dense,head` | `dense,head` | 86.67% | 76.68% | 85.35% |
| `dense` | `dense` | 86.66% | 71.32% | 84.64% |

These are **planned shares** for 24 requests with 8,192 prompt tokens and
1,024 predictions each. The two phase flags accept any subset of `qkv`,
`o`, `gate_up`, `down`, `head`, `qk` and `pv`. The alias `dense` selects the
first four. `attention` selects both query–key (QK) and probability–value
(PV) products. The [routing rules](FULL_COVERAGE.md#choose-which-products-to-cover)
cover mixed batches and individual attention products.

Use [`--split-commitments`](FULL_COVERAGE.md#independent-commitments)
to get independent credit for dense plus head, QK and PV, separately for
prefill and decode. The flag leaves the coverage selection unchanged.
Omitting it reproduces the joint accounting used in the historical runs.

- **`--pouw-output=pouw`** feeds corrected FP8 results into inference for
  selected products. Skipped products earn zero. An omitted required
  product or missing proof evidence stops the run.
- **`--pouw-output=bf16-shadow`** feeds native BF16 results into inference
  and performs the selected FP8 work separately. It checks every prediction's
  logit bytes against a native reference and stops on a mismatch.
  `selected_output_fraction` is zero. Only the extra FP8 work can earn credit.

Selective coverage and shadow mode have CPU tests. Their H100
latency, quality and credit remain unmeasured. Changing coverage can
change the model outputs, the number of verification windows and which
proofs are drawn. Subtracting operation times cannot predict the new total.

## Measured H100 tradeoffs

The [completed split run](../docs/benchmarks/2026-12-21-split-commitments.md)
audited all scheduled MACs and earned **84.02% credit**. It took
7,053.04 seconds through the final verdict, 296.64× the matched 23.78 s
BF16 median. Waiting for proof preparation and verification accounted
for 85.51% of elapsed time. Both paths got 24/24 prefill predictions
correct. In decode, PoUW got 24,541/24,552 correct and BF16 got
24,531/24,552 correct. They disagreed on 22 predictions.

| Phase | Audited / scheduled | Dense + head credit / scheduled dense + head | QK credit | PV credit | Total credit / scheduled phase |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 100% | 99.00% | 0% | 0% | 85.80% |
| Decode, including mixed steps | 100% | 94.30% | 0% | 0% | 72.32% |
| Both | 100% | 98.44% | 0% | 0% | 84.02% |

All openings arrived within 35.04 seconds. Increasing the 60-second
cutoff would have added no credit. The [earlier partial run](../docs/benchmarks/2026-12-20-split-commitments.md)
had late submissions in mixed windows and stopped during decode. Its
39.29% credit includes the unaudited tail in the denominator.

### Historical joint run

The [completed joint run](../docs/benchmarks/2026-12-20-full-coverage.md) used
the all-product implementation before the selection switches were added.
Time includes synchronous proof checks through the last verdict. The
BF16 control is the median of three runs. Both exclude setup and warmup.

| Long run | Elapsed | Prefill correct | Decode correct | Decode top predictions changed vs BF16 | Executed coverage | Credited |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native BF16 | 23.64 s | 24/24 | 24,531/24,552 | Reference | 0% | 0% |
| All products, joint | 3,792.61 s (160.45×) | 24/24 | 24,543/24,552 | 17/24,552 | 100% | 0% |

The local verifier estimated **99.773% numerical eligibility** from
sampled proofs. A window groups several launches for one credit decision.
Every one of 122 windows contained a rejected PV opening, so every window
earned zero. Attention accounted for 14.65% of live MACs
and 96.46% of extra GPU event time. Waiting for verification took 2,796.12 s.
The [operation and step breakdown](../docs/benchmarks/2026-12-20-full-coverage.md#cost-and-coverage-by-operation)
explains where the times overlap.

### Historical generation timings

The following measurements exclude CPU verification. Compare rows within
the same workload only. The partial paths used earlier implementations.
Their times do not measure the new live verifier or establish work credit.

| Workload and path | Generation vs BF16 | Correct | Changed vs BF16 | Total coverage | Decode coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short, gate/up prefill only | 142.56 ms (+1.94%) | 58/144 | 3/144 | 50.30% | 0% |
| Short, all products | 524.73 ms (3.70×) | 58/144 | 11/144 | 100% | 100% |
| Long, dense on steps with ≥1,024 rows | 29.03 s (+12.9%) | 24,538/24,552 | 17/24,552 | 75.25% | 0.74% |
| Long, dense on every step | 45.84 s (+78.2%) | 24,542/24,552 | 21/24,552 | 84.64% | 71.32% |

[Short](../docs/benchmarks/2026-12/results/KERNEL_AB_RESULTS.md) counts
all nine predictions for 16 prompts of 128 tokens. The +1.94% figure is
the median of paired changes. [Long](../docs/benchmarks/2026-12/results/LONG_H100_RESULTS.md)
counts decode predictions only. All 24 first predictions agreed. The
[recorded data](../docs/benchmarks/2026-12/results/long-h100-measurements.json)
use `quality.decode.agree.native` for agreement with BF16.

Accuracy uses the supplied next token. Agreement compares each top
prediction with BF16. The quality passes supplied the same token history
to both models after every prediction. They cannot measure how errors
compound in free generation. The long text repeats, so its high accuracy
does not establish general model quality.

## Run a small integration check

The [CPU test command](README.md#reproduction) exercises routing and
accounting. For an existing GPU host, use a single H100 80 GB with CUDA
13, vLLM 0.28.0, the [patched upstream checkout](../patches/UPSTREAM)
under `/opt/upstream` and Llama 3.1 8B Instruct under `/root/model`.
The [offline host plan](FULL_COVERAGE.md#reproduction) prints the exact
setup command including the checkpoint revision. Preserve the download
metadata alongside the weights. The runner checks the revision at startup.

On that prepared host, from the repository root, this runs only four
requests with 256 prompt tokens and five predictions each. The latest
split smoke test earned 98.76% credit across two windows. The long run
earned less.

```sh
export PYTHONPATH="$PWD/src:$PWD:/opt/upstream/miner/vllm-miner/src"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_PLUGINS=""
export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 CUDA_HOME=/usr/local/cuda MAX_JOBS=8
/opt/upstream/.venv/bin/python -m packed_attention.full_run \
  --model /root/model --out runs/first-check --seconds 900 --smoke-only --split-commitments
```

Use a fresh `--out` for each independent measurement. Reusing it resumes
completed stages for the same policy. Omit `--smoke-only` to include the
long stage and supply a time budget for both stages. `--seconds` controls
admission of new verification windows. It does not shut down a host or
impose a hard billing limit.

## Read the result

The runner prints a JSONL ledger path for each stage. Set `LEDGER` to that
path. After a RunPod download, look under `<output>/runs/packed/` and
check the first record's `mode` for `smoke` or `long`.

```sh
python3 scripts/long_verification/tradeoffs.py --summary "$LEDGER"
python3 scripts/long_verification/tradeoffs.py "$LEDGER" > "$LEDGER.tradeoffs.json"
```

For a completed split run with [late opening diagnostics](FULL_COVERAGE.md#opening-deadlines),
use `python3 scripts/long_verification/deadlines.py "$LEDGER"` to compare
delivery cutoffs offline. Only the 60-second row is live credit.

For an interrupted run, use
`python3 scripts/long_verification/verify.py --partial "$LEDGER"`.
Check `complete_run` before reporting end-to-end results. In each split
group, divide `credited_macs` by `audited_macs` for credit on the measured
portion, provided that denominator is positive. The reported
`credited_fraction` keeps unaudited work in the denominator.

For a completed run, read these fields from the tradeoff report's JSON.

| Field | Interpretation |
| --- | --- |
| `policy` | Confirm the two product lists and output mode before comparing runs. |
| `comparison.accuracy.decode` | Compare `pouw_accuracy`, `bf16_accuracy` and `agreement`. Prefill has the same fields. |
| `end_to_end.multiple` | Elapsed time through the final verdict divided by matched BF16 time. |
| `coverage.coverage_points` | Audited MACs as a percentage of all scheduled MACs. Phase contributions in this JSON use the whole workload denominator. |
| `estimated_eligible_fraction` | Work estimated to pass numerical checks divided by audited work. A null value means unknown. |
| `credited_fraction` | Credit divided by all scheduled MACs, including skipped products in the denominator. |
| `commitment_groups` | Split runs only. For example, `decode/dense` includes decode projections and head. `credited_macs` sums their commitment verdicts. `credited_fraction` uses that group's scheduled work and `credited_workload_fraction` uses the whole workload. |
| `output_accounting` | Keep `credited_output_macs` separate from `credited_shadow_macs`. |
| `logit_check` | Present only for shadow mode. Includes matched rows, dtype, byte count and comparison time. |

For a split run, read `commitment_groups.total` for the total decision
count and credit. The group, phase and overall subtotals overlap. A
zero count of fully successful windows can coexist with positive credit.

The offline reader checks recorded accounting. It cannot authenticate
a log or replay missing proof bodies. The [network verifier](FULL_COVERAGE.md#two-verifier-scopes)
uses a separate protocol and does not accept these long ledgers. The
benchmark alone cannot establish the origin of attention inputs, bind
proofs to user traffic or bound unused GPU capacity.
