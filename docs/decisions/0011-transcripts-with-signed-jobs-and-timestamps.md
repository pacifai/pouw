# 0011: Transcripts checked from a file, with signed jobs and timestamps

**Status:** accepted as a prototype on the CPU prover

## Context

With committed tiles ([ADR 0009](0009-committed-tiles.md)) the prover needs
no answer from the verifier, but the verifier still has to be online: its
clock decides that a commitment arrived within the job's maximum age, and it
knows a job because it issued it.

Two facts carry that decision: the job is one that was issued at a known
time, and the commitment existed within the maximum age of that time. Both
can be signed when they happen and checked later.

## Decision

A beacon issues the jobs. It signs each job's header, the weights keys the
job lists, and the time it issued the job. On request it also signs a
timestamp: a commitment's 32-byte digest and the time the digest arrived.
The signatures are Ed25519, under one key, with a different prefix for each
kind. The beacon keeps nothing about the digests it signs.

The prover writes a transcript, a file with one call on each line, as it
would send them to a verifier. A `commitTiles` line carries the signed job
and the timestamp of the commitment's digest. `openTile` lines follow at any
time.

`check-transcript` reads the file with the beacon's public key and no
connection to anything. A job counts as issued if the beacon signed it. A
commitment is aged at its timestamp, which has to be within the maximum job
age of the job's issue time, by the verifier's own setting. Every other
check, and the credit, are those of committed tiles. An opening has no
deadline.

## Evidence

From `tests/test_transcript.py` and `tests/test_beacon.py`, with the CPU
prover:

- A transcript read decades after its job's issue time earns its committed
  work less the share the picks could hide. Read a second time by the same
  verifier, it earns nothing more.
- A commitment stamped a second after the maximum age, or before its job's
  issue time, is refused, and so are its openings.
- A timestamp with its time changed, of another commitment, by another key,
  with no signature, or left out is refused.
- A job with its issue time changed, with no signature, signed by another
  key, or from a beacon with another target is refused. So is a job whose
  signed bytes are split differently between the header and a weights key.
- Lines that are no commitment or opening leave the verdicts unchanged.
- Upstream's client reads a signed job.

## Consequences

- No verifier runs while the prover works. The timestamp request is the one
  message that has to leave the prover on time.
- The maximum job age no longer has to cover the openings, so it can stay
  short. The tries a prover can make at a commitment
  ([ADR 0010](0010-hidden-share-setting.md)) have to fit in it, as before.
  Timestamps of commitments the prover never shows give it nothing: it knows
  a commitment's picks before it asks for a timestamp.
- The beacon's key and clock are trusted as the verifier's were. Whoever
  holds the key can sign a job with a past issue time and give a prover
  unlimited tries.
- A verifier refuses a multiplication committed twice only within what it
  has read. Nothing in a transcript names its prover, so the same transcript
  can be shown to two verifiers, or by two provers.
- The verdict log holds the time of the check. The time a commitment was
  stamped is not in it.
- Openings are checked one at a time.

## Alternatives considered

- A signature on each weights key by itself. The job's signature covers the
  keys it lists, which is what the verifier checks, so one signature serves.
- The `ecdsa` package, which upstream's packages already install. It is
  pure Python, and its authors state that it does not protect against side
  channels. The beacon signs digests a prover chooses, as often as it asks,
  so its signing time is the prover's to measure.
- A log of stamped digests kept by the beacon, in place of signed
  timestamps. The prover would then need no answer at all, and the verifier
  would see commitments that were stamped and never shown. It makes the
  verifier depend on the beacon's file.
