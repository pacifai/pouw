# 0012: Filtered tiles lower a commitment's credit

**Status:** accepted

## Context

Two kinds of opened tile prove no useful work, though the prover computed them
honestly. Upstream's filter ignores a tile that was easy to compute, about one
in a hundred. The plugin also fills each batch with rows of zeros up to a
fixed size, and no request asked for the tiles of that padding.

Neither is cheating, so neither refuses a commitment. But a prover could pad
on purpose, or craft easy activations.

## Decision

The verifier marks such a tile as filtered. When the last pick is opened, it
credits the commitment's work less the largest share of false and filtered
work that 2^64 tries could have hidden behind the picks. With no filtered pick
that leaves the proven share, 99% by default. With 44 of 4,414 picks filtered
it leaves 96.9%.

A tile is padding if every 8-bit code of its four rows of `A` is zero.

## Evidence

`tests/test_check.py`, under line 7: rows whose noise is too small for
upstream's filter, a half-padded batch, a batch of padding alone, and padding
that shares Merkle leaves with real rows.

## Consequences

- Padding lowers the credit by a little more than its share, because the bound
  allows for the prover's tries.
- Rows of anything but zeros count, however small. The verifier can't tell a
  real request from a made-up one.

## Alternatives considered

- Credit the proven share of the work whatever was filtered. A prover would
  earn as much for padding as for requests.
- Leave the filtered picks out and credit the measured rest. A prover could
  commit again until its picks show less padding than there is.
