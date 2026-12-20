# 0013: Require complete matrix coverage before comparing serving costs

**Status:** CPU-tested components prepared; attention proof scope pending; no GPU rerun yet

This status describes the original serving audit. The separate
[long benchmark](../../packed_attention/INTEGRATION.md) measures the
all-product path with a local verifier. Selective experiments report
their omissions and do not satisfy the full-coverage requirement below.

## Requirement

Every matrix multiplication in the measured inference must execute through
the proof-enabled computation. That includes all transformer projections,
the output head, both attention products, and small decode batches. A
resource shortage must wait within a deadline or fail the request. It must
not silently select ordinary multiplication.

The earlier serving runs do not meet this requirement. Their timings remain
measurements of a partially protected workload. The new complete-coverage
audit rejects all eight earlier polling/slot-limit runs.

Execution coverage and verification sampling are different. The entire
claimed workload must execute the protected computation, while the verifier
can sample proofs according to the protocol. A log showing complete routing
is diagnostic evidence from an honest run, not an authenticated capacity bound.

## Implemented components

Patch 0010 adds opt-in strict dense dispatch, bounded backpressure outside
the launch locks, fresh job selection after waiting, explicit failures for
unavailable or unsupported paths, and small batches through padded kernels.
Startup profiling and compilation have explicitly scoped exemptions; serving
requests do not inherit those exemptions.

Patch 0011 adds an opt-in output-head adapter for an untied BF16 checkpoint.
It declares the head's exact encoded weights and keeps ordinary proof
verification. Head buckets are separate from transformer buckets to avoid a
large logits-buffer reservation per completion slot. Added or padded
vocabularies, tied embeddings, and unsupported source formats are rejected.
The noisy output is used for sampling. This changes the head's numerical
path from its previous BF16 implementation; numerical error requires GPU
measurement before accepting serving results.

The coverage audit now checks both modeled operation totals and rows for
each expected transformer layer and the output head. Missing, excess,
unrecognized, or ordinary work fails the audit. The benchmark option
`--require-full-coverage` stops after a failing arm and preserves its logs.
It is an audit requirement, not an implementation of missing attention
support. Attention remains explicitly uncovered until the actual backend
and proof path are integrated.

## Attention boundary

Llama's query-key product has inner dimension 128. The existing H100 proof
format requires at least 1024, aligned to 512. Padding can satisfy that
format, but all added rows, columns, inner-dimension work, and causal-mask
overcomputation must be counted separately from useful inference work.
CPU tests found admissible unchanged V4 proofs for zero-padded query-key
inputs, causal probability-value inputs, and one-real-row batches. These
tests establish format compatibility, not GPU correctness or a new hardness
result.

The unregistered `src/pouw/upstream/attention_*.py` prototype computes query-key scores, causal softmax,
and probability-value outputs in the real dataflow. The matrix callback's
outputs are consumed by the next operation; it does not run shadow work
beside ordinary attention. GPU dynamic-B state must remain immutable until
its launch's proof is complete. The current prototype has no remote
attention-proof acceptance or work credit.

The existing verifier matches B against fixed model weights, while attention
has two changing operands. Two claims must be distinguished before choosing
the attention submission protocol:

- **Fresh-work accounting:** a valid Pearl proof establishes costly work on
  committed operands, conditional on Pearl's existing assumptions. It does
  not establish that those operands are the Q/K/V values of this inference.
- **Inference-bound attention:** additionally establish the origin of the
  attention operands and their connection to earlier model outputs. The
  current Pearl proof commits its two inputs, not the model's complete output
  dataflow. Accepting a prover-supplied B root alone does not provide this claim.

The prototype leaves remote acceptance of dynamic operands disabled.
The local attention experiment measures only the packed query-key product.

## Requirements for a serving comparison

GPU validation must precede timings: real proof replay, numerical comparisons
with reference attention and logits, causal/cache layout checks, complete
coverage, no ordinary fallback, bounded completion ownership, and no missing
measured requests. Any missing proof backend or failed coverage check stops
the experiment. Start with one to 16 requests; calibrate the measured prompt
count from those timings. The earlier 1000-request cadence is not an estimate
for strict attention.

After that gate passes, run compact transport first, followed by completion
and winner limits of eight versus 16. Both arms must have the same complete
coverage and workload. Unknown dynamic operands cannot use the known-weight
payload omission. Preserve all verifier policy checks and report padding,
proof counts, throughput, latency, and post-reservation KV capacity.

The optional GPU smoke test runs two-token attention on 64 cached tokens
twice, separating cold compilation in its JSON output. It skips the model
download. It exercises arithmetic and proof generation locally and awards
no remote work credit. A complete serving comparison remains open.
