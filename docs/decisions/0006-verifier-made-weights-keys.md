# 0006: Weights keys that outlast activations keys

**Status:** accepted

## Context

Adding noise to a weight matrix and hashing it is slow, and the matrix doesn't
change. Upstream's library lets the weights' noise come from an older key than
the activations' noise: any of the last four complete block headers before the
activations key's. On a blockchain those are the latest blocks.

## Decision

The beacon makes the headers up. It adds a weights key every 300 seconds
(`w_interval_s`) that names the one before it, and lists the keys of the last
four intervals with each activations key. A claim may use any listed key and
no other. The verifier checks the list itself, because upstream's library
follows the chain of headers back to any key, however old.

## Evidence

- `tests/test_beacon.py`: when keys change and expire, and upstream's own
  client reading them.
- `tests/test_check.py`, under line 2: a listed older key is accepted, and an
  expired or made-up one is refused before any weight is hashed.
- On an H100 on 2026-12-03, a three-minute run crossed five weights keys, and
  all 194 of its tiles recomputed. The plugin prepared its weights for each
  new key while it served with the old one.

## Consequences

- The prover and the verifier prepare the weights once for many activations
  keys.
- A prover can prepare its noisy weights and both sides' noise bases before an
  activations key exists. That a tile still costs its full multiply-adds
  afterward rests on upstream's filter
  ([0012](0012-filtered-tiles-lower-the-credit.md)).
