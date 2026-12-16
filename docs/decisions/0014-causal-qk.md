# 0014. Causal packed query–key commitments

**Status** [ADR 0015](0015-qk-compute-budget.md) replaces the trusted
operand requirement. The tile geometry and sampling rules still apply.

## Decision

For a fixed, unpadded 128-token prefill, a query at position t can use
only keys 0 through t. Four packed rows share that position. Each proof
tile covers four rows by 64 keys. Keep a tile exactly when its first key
is at most t. This includes a tile with only one visible key. Cached
decoding, different sequence lengths and arbitrary attention masks are
outside this layout.

The verifier fixes the ordered products by calling
`CommittedTilesVerifier.expect_qk(job, products)` once for that job.
Each product includes the shape (512, 128, 1024), the two roots for each
operand and a listed key. The roots must come from independent trusted
data, such as pinned inputs for a replay. A caller must never register
claims taken from an incoming commitment. There is no registration RPC.
Unregistered jobs cannot accept dynamic attention inputs. The standard
serving launcher has no trusted source of those roots today.

`commitTiles` carries a top-level `layout` of `packed-qk-causal-128-v1`
and the exact ordered products. The commitment digest has a separate
domain for this layout. Its Merkle tree contains 192 leaves per product
in row-major order. Queries 0–63 contribute one tile each and 64–127
contribute two. The prover cannot supply a mask. Cleared rectangular
storage is excluded before building the tree. The verifier rejects
inadmissible QK openings and requires the complete rows of both operands
at the expected coordinates.

Commitments without a layout retain their original encoding, full grid
and declared-weight checks. The winning-tile protocol stays unchanged.

## Accounting

Each retained tile represents 4 × 64 × 1024 multiply-adds. One product
contains 50,331,648 of these, including 33,816,576 useful multiply-adds.
The 64 skipped tiles contribute zero. Picks and statistical work credit
use only the retained work, following [ADR 0009](0009-committed-tiles.md)
and [ADR 0010](0010-picks-per-commitment.md). A commitment with any
outstanding pick receives zero credit. The lower bound for useful
work subtracts all mixed-tile overcompute from the discounted work
and clamps the result at zero.

## Limits

The geometry makes the omitted region deterministic. It does not prove
the origin of Q or K, the individual head results, the probability–value
product, or how freed GPU capacity was used. The full-coverage requirement
in [ADR 0013](0013-full-matrix-coverage.md) still applies. Production use
requires trusted operand bindings. Changing the grid provides no new
hardness result for the retained work.
