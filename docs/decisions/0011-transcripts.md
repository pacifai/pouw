# 0011: Transcripts checked later, with the beacon's signatures

**Status:** accepted

## Context

The prover needs no answer from the verifier
([0009](0009-commit-then-open.md)). Two facts still need someone online while
it works: that the keys are the beacon's, and that the commitment existed
while its key was fresh.

## Decision

The beacon signs both. It signs each set of keys it issues, and on request a
commitment's 32-byte digest with the time it saw it. The signatures are
Ed25519, with a different prefix for each kind.

The prover appends its commitments and openings to a file, one call on each
line. `check-transcripts` reads such files with the beacon's public key, and
runs the same checks as a live verifier. The two differ in one part,
`verifier/key_source.py`.

## Evidence

- `tests/test_transcript.py`: an old transcript is credited. Late, early,
  forged, borrowed and missing timestamps are refused, and so are keys that
  the beacon didn't sign. A multiplication in two transcripts is credited
  once.
- `tests/test_beacon.py`: what each signature covers.
- `tests/test_cli.py`: the commands from a beacon to a credited transcript.

## Consequences

- Whoever holds the beacon's key can date keys and commitments as they like.
  The verifier trusts that key and clock.
- A multiplication is credited once within one run of `check-transcripts`.
  Nothing in a transcript names its prover, so two verifiers that don't
  compare notes can both credit it.
- The beacon keeps no record of what it stamps.
