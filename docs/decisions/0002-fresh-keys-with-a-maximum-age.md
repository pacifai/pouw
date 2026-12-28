# 0002: Fresh activations keys with a maximum age

**Status:** accepted. The limit applies to commitments since
[0009](0009-commit-then-open.md).

## Context

A recomputed tile shows that a multiplication happened. To count it as work of
a given time, the verifier has to know that it wasn't done earlier.

## Decision

The beacon issues a new activations key every 5 seconds (`a_interval_s`). The
key holds 32 fresh random bytes, and seeds the activations' noise and every
tile's hash. A commitment counts only if it arrives at most 15 seconds after
its key was issued (`max_key_age_s`).

The age counts from the whole second in the key. The openings may follow for
ten more minutes, since recomputing a commitment's 4,414 tiles takes about 330
seconds of one core. A transcript's openings have no deadline.

## Evidence

`tests/test_check.py`, under line 1: a late commitment, a key from elsewhere,
and a key from before the clock stepped back are refused. A commitment at the
limit is accepted.

## Consequences

- Credited work was done at most 15 seconds before its commitment arrived.
- A longer interval makes each opening stand for more work, and dates the work
  more coarsely. It also gives a prover more time to try commitments
  ([0010](0010-proven-share.md)).
- A commitment that waits behind openings on the same connection ages, so a
  prover sends its commitments on a connection of their own.
