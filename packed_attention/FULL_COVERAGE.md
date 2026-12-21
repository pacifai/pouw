# Reviewing full matrix coverage on Hopper

The [integration guide](INTEGRATION.md) gives an offline preview, the
measured accuracy and cost of each workload, and a prepared-host check.

The short benchmark measures generation speed. The long experiment asks
how much work a verifier can credit when it checks proofs during serving.
Both use the adapted [Hopper dense kernel](request_sm90.py). Their timers
and verification procedures differ.

## Where to start

| Suite | Code and scope |
| --- | --- |
| [`request-kernel-ab`](REQUEST_KERNEL_AB.md) | [Compare four configurations](request_kernel_ab.py) at batch 16. The `both` configuration uses the adapted dense kernel and [fused attention](request_attention.py) with rotations on every product. |
| [`request-long`](PROFILE_LONG.md) | [Profile long serving](long_profile.py) with a matched projection schedule, including the fused rotation and decode overlap trials. |
| `paired-replay` | [Capture](paired_capture.py) and [check](paired_finish.py) paired dense samples from upstream and the custom path. The profiler and replay have separate retry markers. |
| `full-long` | [Serve](full_engine.py) 24 prompts of 8,192 tokens with 1,024 outputs each. Check dense projections, the vocabulary head, query–key (QK) and probability–value (PV) attention products in prefill, mixed steps and decode. |
| `pv-diagnostic` | Run the same [long harness](full_run.py) with 96 outputs. Record [PV observations](pv_observe.py) and the [upstream numerical checks](../src/pouw/upstream/policy.py) for rejected openings. |

The [short H100 result](../docs/benchmarks/2026-12/results/KERNEL_AB_RESULTS.md)
was **524.73 ms versus 141.96 ms for BF16, or 3.70×**. That generation call
used 128 prompt tokens and nine outputs per request. Its timer included GPU
proof capture and excluded evidence transfer and CPU verification. The
fixed-challenge CUDA graph replay earned no remote work credit.

## What runs in the long suites

Both `full-long` and `pv-diagnostic` use the same [engine](full_engine.py).
The archived long runs already used the optimized dense kernel, fused
attention packing and fused correction. The [optimized long H100 run](../docs/benchmarks/2026-12-20-full-coverage.md)
measures the graph and row changes below with live proofs.

| Work | Current execution |
| --- | --- |
| Prompt projections | [Fuse row selection with the signed Hadamard transform](full_rows.py), then restore request and QKV channel order together. These varying input shapes run eagerly. |
| Decode projections | Replay per-layer [CUDA graphs](full_graphs.py) for 16 or 32 padded rows. Mixed steps run decode on a second stream, then wait before joining the outputs. |
| Vocabulary head | Replay all eight projection chunks, including the smaller last chunk. |
| QK and PV | Replay the packed product for each scheduled shape. Page lookup, centering, the causal softmax across banks and the final reduction remain outside capture. |

The short run can replay an entire fixed model step. Long serving must
still check cache ownership, update the schedule, issue keys and retain
proofs on every call. Each replay refreshes its operands and keys. PV
operands retained for later openings have independent storage. The short
prefill kernel's diagonal mask cannot be applied to all long QK banks.
The long path still forms the complete digest grid within each scheduled
bank and uses absolute positions to count live work.

At startup, the engine compares fused prompt launches with the original
row operations. It checks each captured graph twice with different
inputs and keys against eager execution, including output bytes, proof
planes, roots and digests. A mismatch stops the run. The `full_warm`
event records graph counts and prompt shapes. `full_generation` reports
`graph_replays` by shape after checking the counts against the schedule.
An unexpected shape or a missing replay fails the run.

## Choose which products to cover

`full-long` defaults to every product in both phases, with the corrected
PoUW results feeding the model. The [selection](full_policy.py) applies to
the smoke test and the long run. The first prediction for each request
belongs to prefill. Subsequent predictions belong to decode, including
decode rows scheduled in the same step as prompt rows.

| Option | Values |
| --- | --- |
| `--pouw-prefill`, `--pouw-decode` | `all`, `none`, or a comma-separated list of `qkv`, `o`, `gate_up`, `down`, `head`, `qk`, `pv` |
| `--pouw-output` | `pouw` or `bf16-shadow` |

`dense` expands to the first four projections. `attention` expands to QK
and PV. The vocabulary head is separate. Unknown names, overlapping
selections and an empty selection across both phases fail before launch.
The runner always measures an ordinary BF16 control.

This offline plan selects every dense projection and the vocabulary head
in both phases, or **85.35% of live matrix operations**. It preserves the
native inference path and runs those proofs separately.

```sh
python3 -B packed_attention/run_pod.py plan \
  --benchmark-arg=--suite=full-long --max-hours=1.5 --max-gpu-price=4.40 \
  --model-revision=a2856192dd7c25b842431f39c179a6c2c2f627d1 \
  --pouw-prefill=dense,head --pouw-decode=dense,head --pouw-output=bf16-shadow
```

The `long_plan` field reports selected and scheduled multiply-accumulates
(MACs). A MAC multiplies two numbers and adds the result to a running sum.
The ledger binds the selection and output mode into the session. It requires
every selected operation, rejects extra proofs and opens windows only for
selected work. Skipped products earn zero. Coverage and credit use the full
schedule as their denominator. Eligibility estimates describe the selected
work. Changing the selection can change the windows, samples, credit and
elapsed time. A prior profile cannot predict a new run by subtraction.

In `pouw` mode the model uses corrected FP8 results for selected operations
and ordinary projections for the rest. Selecting only one attention product
uses a grouped BF16 multiplication for its unproved partner. A phase with
neither uses native fused attention. In mixed steps that need both paths,
native attention runs once on the batch and the selected rows use the
packed results. The key cache stays unrotated throughout such runs. QK
proofs rotate the gathered keys again, including during proof reconstruction.

### Match native BF16 outputs

`bf16-shadow` uses the original vLLM projections, attention and vocabulary
head for all outputs. Alongside them it runs the selected FP8 kernels on
the native layer inputs. PV uses probabilities computed by the separate
attention path. Native attention owns the cache. Shadow kernels can read
it but cannot replace the stored keys or values.

The control captures an extra untimed reference pass after the normal
trials and profile. The engine checks the step, request, prediction index,
dtype, shape and SHA-256 digest of the original logit bytes before sampling.
This covers 24,576 predictions with 128,256 logits each in the long run.
Unused sampler slots are excluded. A mismatch stops the run. The timed
shadow run includes the host transfers and checks. `logit_check.check_seconds`
includes waiting for the GPU and overlaps device time.

This experiment tests output equality on the same teacher-forced histories.
The FP8 proofs account for separate work. They give **zero credit for native
BF16 products**, even when every logit matches. Both offline reports split
the two paths in `output_accounting`. Neither path establishes inference
integrity. The switches affect only the local long benchmark.

## Matched BF16 baseline

The [native control](full_control.py) runs before the proof hooks are
installed on the same vLLM instance. After warmup, it measures three
teacher-forced generations and selects the median by elapsed time.
Both paths use the same prompts, target tokens and schedule. Each step
must match the expected requests and token positions, including decode
rows in mixed batches and the final single-request step.

The [offline ledger check](../scripts/long_verification/verify.py) divides
elapsed time through the last proof verdict by the median BF16 generation
time. Both exclude model loading and warmup. PoUW includes synchronous
proof assembly and CPU verification. For each phase the report includes
top-1 agreement with BF16, target accuracy and mean negative log likelihood.
The fixed input passages repeat, so these metrics describe this workload
only. The first prediction belongs to prefill. The rest belong to decode.
Earlier runs without a matched control retain their original report format.

## Timing and work breakdown

For a complete ledger, run the [breakdown](../scripts/long_verification/tradeoffs.py)
from the repository root.

```sh
python3 -B scripts/long_verification/tradeoffs.py "$LEDGER"
```

The breakdown counts live MACs for each product and divides by the expected
MACs for the whole workload. These coverage points add up to 100 across
distinct products when all products are selected. The same work also appears grouped by schedule step
and by prefill or decode. A mixed step includes both phases.

The engine measures elapsed time by step type. A step can block to verify
an earlier window. The ledger times those waits and the final check after
generation separately. A window can cover several steps. Each commitment
in the window receives a separate verdict.

CUDA events bracket operations in the live PoUW run and a separate fourth
BF16 run. These intervals include stream waits and gaps between launches.
Native attention runs as one operation. The PoUW profile separates QK
through softmax, PV through reduction, and shared cache and layout work.
Each CPU worker also records its process time per opening, including any
tree construction, proof encoding and verification. Worker times run in
parallel and exclude staging. Adding worker seconds to CUDA or elapsed
seconds would double count time. The breakdown describes where this run
spent time. Savings from omitting a product need a separate comparison.

## Two verifier scopes

The [network verifier](../src/pouw/verifier/commitments.py) implements
[ADR 0015](../docs/decisions/0015-qk-compute-budget.md) for packed causal
QK on 128-token prefill. The operator sets a process-wide allowance in
`qk_batches`, which defaults to zero. Those products earn compute-only
credit. They make no claim about the model that produced the inputs.

The [long verifier](full_ledger.py) runs in the serving experiment's process
and uses a separate transcript, `pouw/experimental/long-live/v1/` for
joint commitments and `pouw/experimental/long-live/v2/` for split ones. Its
results describe this local experiment. The network verifier does not
accept long transcripts. The long timer includes synchronous opening and
CPU checking.

1. **Coverage** counts live multiply-accumulates (MACs) in the
   [expected schedule](full_layout.py). The engine rejects missing or
   reordered operations. [Paged attention](full_attention.py) counts only
   positions allowed by the causal mask. Padding and future positions earn
   no work. Both long suites first exercise a four-request smoke test.
2. **Eligibility** estimates the share of work passing upstream's numerical
   rules. Each window commits all its digests. The verifier draws 4,414
   positions per commitment weighted by live MACs, then [checks the selected output
   blocks](full_worker.py). The selection uses the commitment, without a
   mining difficulty cutoff. The estimate comes from sampled openings.
3. **Credit** is the work left after the verifier applies its acceptance
   rules. A dense numerical rejection disclosed against a committed zero
   digest permits a statistical deduction. A rejected dynamic attention
   opening, a mismatched proof or an unresolved pick leaves the affected
   commitment with zero credit. The ledger records the causes separately.

## Independent commitments

Pass `--split-commitments` to `full-long` for separate results for dense
projections plus the head, QK and PV in each of prefill and decode.
The default joint mode preserves the earlier experiment. The
[partition](full_split.py) follows the selected schedule before sampling.
The head can launch both phases at once. Each commitment binds just its
own rows' evidence and opens them with the original launch indices.

Each nonempty group has its own root, draw population, deadline checks
and statistical deduction. The root binds the session, window, job,
phase and family. The verifier receives every root before selecting any
openings. A mixed window with all six groups uses 26,484 draws. The
window digest records the ordered set of roots for the offline check.
It does not decide which openings to request.

The groups share the same clock and 15-second commitment deadline. The
worker pool submits the encoded proofs to temporary files before verifying
them. Receipt time follows the write of each complete proof. The 60-second
opening deadline still runs from job issuance. A late commitment submission
can affect every group in a window. A rejected PV opening affects only
that phase's PV credit. The offline reader rejects missing groups, wrong
draw counts, mismatched roots between records and incorrect credit totals.

The report sums credits across groups. A window can earn credit even when
its `complete` field is false. The per-commitment statistical discount
remains the same. A guarantee across an entire run with many commitments
would need to account for their number. Old joint logs cannot be rescored
as independent commitments because the roots and samples change.

The [complete split H100 measurement](../docs/benchmarks/2026-12-21-split-commitments.md)
earned credit in 119 of 123 windows despite no fully successful window.
Dense projections and the head earned 84.02% of the full schedule.
Neither attention group earned credit. The [previous partial run](../docs/benchmarks/2026-12-20-split-commitments.md)
stopped during decode and had late openings.

### Opening deadlines

The rental limit controls how long the host can run. Changing it leaves
both proof deadlines intact. The commitment cutoff limits when the prover
can bind the work to a job. The opening cutoff limits how long the verifier
waits for the selected evidence. Both run from issuance. With a commitment
received at 10 seconds and a 60-second cutoff, 50 seconds remain for proof
delivery. The local bench records delivery after the proof is written.
CPU verification can finish later.

Split ledgers from the instrumented runner preserve the worker outcomes
and draw counts hidden by the `late` status. For a complete run, compare
opening limits offline with the same roots, draws and receipt times.

```sh
python3 -B scripts/long_verification/deadlines.py "$LEDGER"
```

Only the 60-second row reports live credit. The other rows estimate how
many MACs the same trace would have earned with more time for delivery.
The reader checks the original ledger first and rejects missing diagnostics.
A commitment needs every opening on time, so its last receipt determines
timeliness. Extending the cutoff cannot resolve numerical rejections or
mismatches. The local benchmark already waits for all checks and measures
no network transit. This comparison cannot predict speed or scheduling
changes under a different policy.

For capacity accounting, keep the original job interval and leave pending
claims uncredited. A longer delivery window increases the possible delay
before a decision and the amount of pending state. The separate network
verifier checks [commitments and openings](../src/pouw/verifier/commitments.py)
against [related limits](../src/pouw/verifier/jobs.py). Its retention
period is four times the maximum job age. Raising the job age also widens
the commitment interval. A change limited to opening delivery would need
its own cutoff, verifier-side receipt timestamps and retention through the
last on-time check.

## H100 measurements before long graph replay

| Workload | Executed live MACs | Distinct numerical rejections | Root mismatches | Windows earning credit |
| --- | ---: | ---: | ---: | ---: |
| 1,024 outputs, before the cache fix | 100% | 1,405 | 3 | 0 / 115 |
| 96 outputs, after the cache fix | 100% | 427 | 0 | 0 / 40 |

The second run estimated **99.83% eligibility overall** and **99.66% in
decode**. All 427 rejections involved the upstream unpredictable-summands
check. PV accounted for 390, QK for 36 and the combined query, key and
value projection for one. Every window had a rejected PV opening. The
later [optimized 1,024-output run](../docs/benchmarks/2026-12-20-full-coverage.md)
also used the cache fix. It recorded zero root mismatches and zero credited work.

Of the 3,676 seconds end to end in the 1,024-output run, about 1,025
seconds elapsed between issuing jobs and sealing their commitments, 45
seconds went to assembling openings and 2,603 seconds elapsed from
assembly through the verification verdicts. Compare window counts as
well as elapsed time when rerunning. Faster serving can change the
number of windows and therefore the total number of checks.

## Reproduction

From the repository root, [run the CPU tests](README.md#reproduction)
or inspect a GPU plan offline. Planning reads no credentials and rents
no GPU.

```sh
python3 -B packed_attention/run_pod.py plan \
  --gpu 'NVIDIA H100 80GB HBM3' --max-hours=1.5 --max-gpu-price=4.40 \
  --benchmark-arg=--suite=full-long \
  --model-revision=a2856192dd7c25b842431f39c179a6c2c2f627d1
```

For the diagnostic plan, use `--benchmark-arg=--suite=pv-diagnostic` and
`--max-hours=0.75`. Each stage has its own timestamped JSONL ledger.
Supply the ledger for the target workload, keeping its matching
`.observations.ndjson` file beside it for diagnostic analysis.

```sh
python3 -B scripts/long_verification/tradeoffs.py --summary "$LEDGER"
python3 -B scripts/long_verification/verify.py "$LEDGER"

# For a diagnostic ledger with its observations
python3 -B scripts/long_verification/analyze.py "$LEDGER"
python3 -B scripts/long_verification/work.py "$LEDGER"
python3 -B scripts/long_verification/breakdown.py "$LEDGER"
```

These scripts check recorded accounting and summarize the outcomes.
Rechecking proofs would require the original proof bodies and operands.
Keep local ledgers and the resulting CSVs under `runs/`. The separate
[benchmark archive](../docs/benchmarks/2026-12/) contains the earlier
11 comparisons and their source revisions.
