# 0012: Filtered tiles lower a commitment's credit

**Status:** accepted

## Context

Two kinds of opened tile prove no useful work, though the prover computed them
honestly. Upstream's filter ignores a tile that was easy to compute, about one
in a hundred. A GPU also multiplies batches of fixed sizes, and no request
asked for the tiles of the rows that fill a batch up. There are two kinds of
them: the plugin adds zeros, and vLLM adds rows to reach its CUDA graph's size,
which hold what earlier steps left there.

Neither is cheating, so neither refuses a commitment. But a prover could pad
on purpose, or craft easy activations.

## Decision

The verifier marks such a tile as filtered. When the last pick is opened, it
credits the commitment's work less the largest share of false and filtered
work that 2^64 tries could have hidden behind the picks. With no filtered pick
that leaves the proven share, 99% by default. With 44 of 4,414 picks filtered
it leaves 96.9%.

A tile is padding if every 8-bit code of its four rows of `A` is zero.
`patches/0012` has the plugin write zeros into vLLM's added rows too, before it
quantizes a batch. vLLM marks them before every step, for its
mixture-of-experts layers. Their output is never read, and no real row changes.

## Evidence

`tests/test_check.py`, under line 7: rows whose noise is too small for
upstream's filter, a half-padded batch, a batch of padding alone, and padding
that shares Merkle leaves with real rows. `tests/test_plugin_patches.py`: the
rows that vLLM marks reach the noise as zeros, and the others unchanged. That
the marks are right in a replayed graph needs a GPU.

## Consequences

- Padding lowers the credit by a little more than its share, because the bound
  allows for the prover's tries.
- Rows of anything but zeros count, however small. The verifier can't tell a
  real request from a made-up one, so a prover without `patches/0012` still
  earns credit for vLLM's added rows. It gains nothing over sending itself
  requests: each such tile costs a full multiplication by a declared matrix.
- A tile that holds one real row counts whole, so up to three rows of padding
  in each multiplication earn credit.

## Alternatives considered

- Credit the proven share of the work whatever was filtered. A prover would
  earn as much for padding as for requests.
- Leave the filtered picks out and credit the measured rest. A prover could
  commit again until its picks show less padding than there is.
