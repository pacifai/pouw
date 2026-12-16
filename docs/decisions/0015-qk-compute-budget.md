# 0015. Bounded compute credit for packed QK

**Status** Accepted for the packed prefill prototype. Replaces the operand
registration rule in [ADR 0014](0014-causal-qk.md).

## Decision

The verifier can account for work on two prover-chosen matrices without
knowing either input in advance. This is the fresh-work claim in
[ADR 0013](0013-full-matrix-coverage.md). A packed query–key (QK)
commitment earns compute credit only. Ordinary products still require a
declared weight matrix.

The verifier operator sets two numbers for a run. `qk_batches` limits the
number of accepted QK commitments across all jobs, clients and GPU IDs.
It defaults to zero. `qk_products_per_batch` fixes the exact number of
distinct products per commitment, from 1 to 1,024. Its default of 512
corresponds to 16 sequences across 32 layers. The prover cannot change
either value. The verifier requires committed tiles for this mode.

Each accepted QK commitment consumes one batch under the same lock used
for duplicate checks. A rejected commitment consumes nothing. Abandoning
openings or waiting for a job to expire never returns a batch. A missing
opening still leaves the commitment with zero credit. The limit is in
memory. A restart or second verifier gets a separate allowance. Operators
must divide the intended total across processes and restarts.

## What is checked

The verifier checks that every key belongs to the job. The sampling hash
binds the job header, the ordered products with their keys, dimensions
and operand roots, the causal layout and the root of the retained tile
hashes. For the fixed 512 × 128 × 1,024 geometry the verifier derives
192 retained tiles per product and checks both full operand openings for
each pick. The same product under the same job cannot count again in
either layout. The upstream FP8 policy and the statistical discount from
[ADR 0010](0010-picks-per-commitment.md) still apply.

At the default size a batch can claim at most 25,769,803,776 multiply-adds
before the discount. The summary separates total, declared-weight and
compute-only credit. The historical `useful_macs` and
`credited_useful_macs` fields count positions visible under the causal mask.
They say nothing about whether an inference consumed those positions.

## Limits

The estimate relies on the cost of producing eligible FP8 tile hashes
even for adversarially chosen inputs, including any shared work across
products. Sampling alone cannot establish this cost. A compatible training
product could itself earn compute credit. For a bound on work tied to
declared weights, use the declared-weight subtotal alone.

The allowance bounds the volume of these claims. It provides no evidence
that a particular request, layer, attention head or GPU produced them.
An independent frontend request count could inform the allowance. Binding
the operands to model execution would require additional evidence.
