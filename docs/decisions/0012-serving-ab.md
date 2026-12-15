# 0012: Measure transport and completion handoff during serving

**Status:** transport, handoff, and polling/lease-limit experiments complete

## Question

Does compact proof transport improve serving speed or proof coverage? Does
releasing GPU completion resources before CPU commitment construction and
submission improve either measure? The experiments keep the arithmetic,
noise, verification policy, target probability, and work-credit rules fixed.
They do not change the underlying cryptographic assumptions or establish an
authenticated capacity bound against preprocessing, planted shortcuts, or
covert training. The coverage measurements describe these honest runs.

## CPU submission measurement

`scripts/benchmark_proof_rpc.py` starts two real verifier processes and sends
the same unique winning proofs to each over Unix sockets. It alternates which
process receives each proof first. Measurement includes proof encoding, JSON,
RPC, normal verification, and acknowledgement. Proof generation is excluded.
Two submissions warm each verifier's root cache before 20 measured pairs.

On the local ARM64 CPU Docker image, with synthetic weights of shape
(4096, k), 64 activation rows, and one PyTorch thread:

| k | Full submission median | Compact submission median | Median paired change |
|---:|---:|---:|---:|
| 4096 | 30.12 ms | 31.81 ms | +3.23% |
| 14336 | 97.77 ms | 106.00 ms | +6.77% |

All submissions passed. The paired percentage is the median of each pair's
relative difference, not the ratio of the two marginal medians. This CPU
measurement establishes neither a GPU serving benefit nor a GPU regression.
The prototype's extra encoding and restoration work can outweigh reduced
local transmission cost.

## Serving comparisons

The main experiment compared compact transport, then CPU handoff. A padding
candidate remains a separate experiment and was omitted from this run.
Use one H100 and one checkout throughout each comparison session.
The model is the existing Llama 3.1 8B checkpoint; the self-check is skipped
in every arm, and the baseline already uses four padding buckets:
2048, 4096, 6144, and 8192 rows. Completion and winner-check limits were both
eight. Atomic polling was disabled throughout the main experiment.

- Compact: ordinary proofs versus compact proofs.
- Queue: full/compact proofs crossed with ordinary/detached CPU handoff.
- Padding: the existing four buckets versus a new four-bucket candidate,
  with the other switches fixed. Choose the candidate using the preceding
  runs' batch shapes, and report GPU memory as well as padding.

The default workloads use 200 prompts of 2048 tokens, 64 output tokens, both all at
once and at three prompts per second. Paired arms use the same request seed
and reverse order between repetitions. Each server warms up with eight
prompts and drains proofs before the measured requests. Installation and
kernel compilation are excluded from serving timings.
Prefix caching remains enabled, and warmup and measurement reuse the same
seed. These are comparisons with a warm cache, not cold-cache serving tests.
The runner's `--ab-prompts` option changes the measured prompt count in every
arm; report that count when comparing a longer follow-up experiment.

The default target probability is 1e-9. A separately labelled 2e-8 stress
experiment can expose proof-path bottlenecks more quickly, but its overhead
must not be presented as the production-rate overhead. Counts of proofs are
random, so report actual counts alongside serving times.

Record request and token throughput, p50/p95 latency, accepted and late proofs,
real noisy multiplication coverage, padding, queue timing, and GPU memory.
Coverage is the share of multiply-adds in modeled decoder matrix multiplications
(transformer projections, output head, and attention) assigned to noisy calls,
using their unpadded rows. Its denominator excludes padding, normalization,
activations, softmax, sampling, and memory work. It is diagnostic telemetry,
not a measure of all GPU work or authenticated workload evidence.
A higher throughput caused by skipping more noisy work is not an improvement
in capacity accounting.

## Main GPU findings

The completed experiment ran 12 compact-transport arms (three paired repeats
at each load) and 16 handoff arms (two four-arm repeats at each load), on one
H100 80GB HBM3. Every arm used 200 requests, 2048 input tokens, 64 output
tokens, and the production target probability of 1e-9. The prompt-heavy load
is limited by its three requests per second; its throughput is not a measure
of maximum serving capacity.

There were 5,599 successful measured requests out of 5,600, and 64 accepted proofs out
of 65 submissions. No proof was rejected for lateness. All coverage partitions
reconciled. These counts do not authenticate the coverage telemetry or prove
that the work was performed on the reported GPU.

The raw logs also contain two measured sender-side winner drops before
submission, both with CPU handoff disabled: a replaced job in
`compact-saturated-r2-full` at 01:14:02 UTC, and a stale/not-queued winner in
`compact-saturated-r3-compact` at 01:33:49 UTC. These losses are additional to
the submitted-proof totals. Zero verifier lateness rejections describes only
the proofs that reached verification.

### Compact transport

Matched matrix-shape samples reduced the encoded proof payload by
92.67–93.18%. These are ASCII proof bytes, including the compact prefix but
excluding the JSON envelope. The current Python encoder first serializes the
ordinary proof, decodes and edits its wire representation, and encodes it
again. Its encoding wall time was higher in the matched samples. The local
Unix-socket experiment does not measure a bandwidth-limited remote verifier.

The table shows median paired changes for compact versus full transport;
brackets give the observed minimum and maximum across three repeats. These
are descriptive ranges, not confidence intervals. Noisy coverage changes are
percentage points of real modeled inference multiply-adds, excluding padding.
TTFT is time to the first output token.

| Load | Output tokens/s change | p95 TTFT change | p95 end-to-end change | Noisy coverage change |
|---|---:|---:|---:|---:|
| Saturated | −3.67% [−6.41, +0.88] | +3.50% [−1.49, +6.84] | +3.81% [−0.84, +6.78] | +0.008 pp [−0.411, +2.286] |
| Prompt-heavy | −0.026% [−0.878, −0.022] | −2.90% [−6.14, +12.92] | +8.39% [−7.40, +9.50] | +0.053 pp [−0.622, +0.494] |

The prompt-heavy compact arm in repeat two completed 199/200 requests. Its
client logged `aiohttp.client_exceptions.ServerDisconnectedError: Server disconnected`
while awaiting HTTP response headers. No matching measured-window server
exception was found; the cause is unknown. The all-data table retains this
outcome. A sensitivity calculation excluding that pair leaves two repeats:
median throughput −0.024%, p95 TTFT −4.52%, and p95 end-to-end latency +0.49%
(range −7.40% to +8.39%). Exclusion does not establish that the transport was
unrelated to the failure.

The saturated full arms produced zero accepted proofs and one inadmissible
candidate, versus two accepted compact proofs. Prompt-heavy full and compact
arms produced 12 and nine accepted proofs respectively. This sparse, unequal
proof exposure and changing noisy-work share limit attribution of small
serving differences. The experiment confirms payload savings, but does not
establish a consistent serving-speed benefit.

### CPU handoff

Queue effects must be conditioned on the transport. The following cells are
median paired changes from handoff off to on across two repeats; throughput
and coverage brackets give their observed ranges. All 3,200 requests in this
phase succeeded, and all 41 submitted proofs were accepted.

| Load | Transport | Output tokens/s change | p95 TTFT change | p95 end-to-end change | Noisy coverage change |
|---|---|---:|---:|---:|---:|
| Saturated | Full | −4.18% [−6.92, −1.45] | +5.14% | +4.43% | −3.884 pp [−4.270, −3.499] |
| Saturated | Compact | −0.74% [−2.96, +1.47] | −1.01% | +0.71% | +3.313 pp [+2.884, +3.742] |
| Prompt-heavy | Full | +0.009% [+0.002, +0.016] | +2.17% | +3.81% | +1.162 pp [+0.363, +1.962] |
| Prompt-heavy | Compact | +0.011% [−0.013, +0.036] | −3.76% | +6.26% | +0.141 pp [−0.673, +0.954] |

No general handoff improvement is established. The saturated coverage
crossover also follows position in the four-arm sequence: full/both occupy
the outer positions in both orders, while compact/queue occupy the middle
positions. With two reversed-order repeats, a transport/handoff interaction
cannot be distinguished from a nonlinear order effect. Proof counts and
matrix shapes also differ across arms. Large completion-limit fallback
occurred even in runs without proof submissions, motivating a separate test
of polling and admission limits.

### Timing and provenance

Client throughput and latency use vLLM's benchmark timing. Coverage and GPU
samples use the outer command window, which includes client startup and
setup probes. Saturated command windows were about 21 seconds while actual
benchmark traffic lasted about ten seconds; their 0% median GPU utilization
includes idle startup and must not be interpreted as active serving
utilization. No multiply-adds-per-second estimate combines these mismatched
windows. Proof encoding, RPC, and total durations are wall times, not CPU
utilization measurements; RPC includes verification and acknowledgement.

Buffered step and matrix-call logs are flushed using a tiny request after
the measured window. Those extra forwards are excluded from coverage. The
first valid arm used an external flush; subsequent arms used the equivalent
runner hook. A separate aborted pilot is excluded from all comparisons.
The raw-log audit found all 16 kernel variants ready before measurement and
all visible JIT compilation before the windows. It found no measured-window
out-of-memory, mining-disable, ownership, or queue exceptions across 28 arms.

The original harness stopped between arms 20 and 21 after an SSH loss. The eight
remaining arms resumed after a pause on the same GPU, whose UUID was checked;
request settings and the original watchdog deadline were retained. No arm
straddled that restart. `runs/approved-ab/combined-live-summary.json` combines
the original 20 records with the eight recovery records in execution order,
with input hashes and the recovery note. Both source summaries remain intact.
The final `runs/approved-ab/merged/summary.json` is recomputed from all 28 raw
arm directories; its client, proof, and coverage results match the live merge.
`scripts/analyze_serving_ab.py` produces per-arm results, paired effects,
observed ranges, and a separately labelled request-failure sensitivity.
Raw proof timing groups preserve workload, exact matrix shape, transport,
handoff, atomic polling, and lease limit. Runs containing rejected proofs are
separated from fully accepted runs; the metrics lack IDs for exact verdict
joins.

The final full CPU suite passed 240 tests, with four real-weight-fixture tests
skipped and no failures. A separate earlier focused run passed 54 tests;
these counts are not additive. All eight patches, 0002–0009, applied cleanly
in order to the pinned upstream checkout. Ruff and formatting checks passed.
Synthetic analyzer checks covered factorial comparisons, incomplete data,
request failures, proof grouping, and memory forwarding.

## Polling and lease-limit follow-up

The `poll-slots` phase tests polling and admission under production-rate
stochastic wins with four arms:
full, atomic, slots, and atomic-slots. All use full transport with CPU handoff
disabled. Atomic polling retains the GIL for the small host atomic read;
slots raises both completion and winner-check limits from eight to 16.
It completed eight arms on a separate H100 instance, with 1,000 saturated
requests per arm at the same 1e-9 target. The two repeats reverse arm order.
Input and output lengths remain 2048 and 64 tokens. All 8,000 measured
requests succeeded; 18 of 20 submitted proofs were accepted. The analysis
uses this session's own controls, without pooling absolute timings with the
200-request main experiment.

The table gives median paired changes across two repeats, with observed
minimum and maximum in brackets. These small samples support descriptive
comparisons, not significance claims.

| Change | Fixed setting | Output tokens/s change | p95 TTFT change | p95 end-to-end change | Noisy coverage change |
|---|---|---:|---:|---:|---:|
| Atomic polling off → on | 8 leases | +0.04% [−1.28, +1.36] | −0.11% | +0.004% | +0.678 pp [−0.568, +1.923] |
| Atomic polling off → on | 16 leases | −1.01% [−2.26, +0.25] | +1.13% | +1.09% | −0.154 pp [−1.095, +0.787] |
| Both limits 8 → 16 | Atomic polling off | −6.09% [−6.90, −5.28] | +7.00% | +6.43% | +9.033 pp [+6.439, +11.626] |
| Both limits 8 → 16 | Atomic polling on | −7.02% [−10.23, −3.81] | +8.38% | +7.65% | +8.201 pp [+7.794, +8.608] |

Atomic polling did not show a consistent improvement. Higher limits increased
modeled noisy coverage and reduced completion-limit fallback in both repeats,
with lower serving throughput and higher latency. Median fallback reductions
were 9.27 pp with atomic polling off and 8.37 pp with it on. This is an
admission outcome weighted by multiply-adds, not GPU busy time. Noisy coverage
remained about 23–27% at 16 leases, versus 15–17% at eight.

The extra buffers also take memory from the model's key/value cache:

| Completion and winner limits | Mining reservation | KV memory after reservation | KV-cache tokens |
|---|---:|---:|---:|
| 8 | 6.75 GiB | 34.05 GiB | 278,960 |
| 16 | 11.75 GiB | 29.05 GiB | 238,000 |

Every arm had the same 40.80 GiB available before reservation. Raising both
limits consumed exactly 5 GiB more and reduced KV capacity by 40,960 tokens,
or 14.68%. The older "Available KV cache memory" line precedes this
reservation and is not the final capacity. Padding overhead was 0.60–0.81%
of real modeled multiply-adds at eight leases, versus 1.55–2.76% at 16.
This experiment measures the combined configuration change; it does not
separate the effects of greater noisy work, padding, and reduced KV capacity.

Both rejected proofs came from the non-atomic 16-lease arms, one in each
repeat. Both had shape (m, n, k) = (8192, 6144, 4096), and the verifier
reported `The jackpot is not admissible`; their job ages were 1.986 and
1.244 seconds. There were no verifier lateness rejections. A separate
sender-side winner drop in `poll-slots-saturated-r1-full` at 03:30:56 UTC
reported a replaced job before submission. An accepted warmup proof in
repeat two is excluded from the measured totals. These observations do not
identify the cause of inadmissibility or establish a zero-loss submission path.

All 16 kernel variants were ready before every measurement, and all visible
JIT compilation preceded the windows. The raw audit found no measured
exceptions, out-of-memory, ownership, or queue errors. The one recorded
`EngineDeadError` block followed shutdown and occurred after the proof drain.
The first non-atomic 16-lease arm had an isolated setup delay before vLLM
started; it preceded readiness and measurement and did not recur in repeat two.
The final summary is recomputed from
`runs/20261206-032232/runs/benchmark-ab`, with client, proof, coverage, and
memory fields matching the final live summary. All eight raw proof logs are
included, keeping rejected-run timing populations separate. Its analysis is
stored separately from the main experiment.

## Handoff boundary

The dense hit reader synchronizes, copies data into owned CPU storage, and
rearms the persistent hit signal. The optional handoff releases winner and
completion leases after that step. A separate bounded CPU queue performs the
activation commitment and submission handoff. The original completion token
remains pending until CPU work finishes, so job draining and shutdown retain
their synchronization. Mixture-of-experts callbacks retain their original
path because they access additional GPU tensors.

The ordinary admission gate reads the lease pools, not the pending-token
count. Tests must show that a new call can acquire both real pools while the
CPU continuation is blocked, while drain-idle remains false. Also test
saturation, exceptions, and exactly-once completion.

## Running

On a prepared GPU host:

```sh
PYTHONPATH=src python scripts/benchmark_serving_ab.py plan --phase compact
PYTHONPATH=src python scripts/benchmark_serving_ab.py run --phase compact --out /root/runs/compact --max-minutes 60
PYTHONPATH=src python scripts/benchmark_serving_ab.py run --phase queue --out /root/runs/queue --max-minutes 90
```

Each phase needs a distinct output directory when run separately. Inspect
the plan and first phase's results before choosing the padding candidate.
The harness never provisions a machine. The RunPod wrapper can run it with
a maximum lifetime and GPU quote ceiling, and fetches partial results before
terminating the pod. Account credentials and explicit rental approval are
required before provisioning.

The prepared rental command is:

```sh
uv run runpod/record.py --benchmark-ab compact,queue --max-hours 4 --ab-max-minutes 150 --max-gpu-price 5
```

It refuses a GPU quote above $5/hour and uses a four-hour local deadline,
starting before provisioning, plus a retrying in-pod stop timer. The intended
GPU maximum is $20; disk storage and taxes are additional. These watchdogs
depend on the provider's control plane and do not guarantee a billing cap
during an outage. Normal completion retrieves results and verifies termination.
The runner reserves ten minutes of the remaining lifetime for result retrieval;
setup delays can therefore leave later experiment phases unfinished.
Set `RUNPOD_API_KEY` and `POUW_SSH_KEY` in the ignored repository `.env` before
running. The latter is a path to the SSH key registered with the account.

## Limitations

A lottery candidate can fail upstream's jackpot-admissibility policy even
when its proof parses and its Merkle openings authenticate. The policy
checks entry liveness, minimum noise, unpredictable summands, and row noise
coverage. `zk-pow/src/v4/api/verify.rs` returns "The jackpot is not admissible"
when a gate in `jackpot_policy.rs` rejects, before comparing the ticket with
the target. Upstream's original submission code filters this exact result
without treating it as a generic proof-construction error.

These experiments skip that local self-check, so the verifier performs the
filtering. Count such candidates as rejected and assign them no work. The
message alone does not establish a rounding error or buffer race, or identify
which policy gate failed. That diagnosis needs the encoded proof and job
header for `diagnose_jackpot_policy_v4`; the timing runs do not record those
payloads.
