# 0006: Verifier-made headers that key the weight side

**Status:** accepted

## Context

Upstream's fp8 proofs key the two sides of a multiplication separately. The
activation side's noise and every tile's hash come from the job's header. The
weight side's noise and Merkle roots come from a complete header that came
before the job's, which upstream calls an ancestor. A prover can then prepare
its noisy weights once and reuse them across jobs.

Upstream's verify function accepts an ancestor only if a chain of at most four
headers links it to the job: the job's header names its parent's hash, and
each header names the one before it. On a blockchain those are the latest
blocks. The verifier has no chain.

## Decision

The verifier makes the headers up, and calls them weights keys. It adds a new
one every 300 seconds (`weights_key_interval_s`), which names the one before
it. Each job's header names the newest key, and the job lists the keys made
in the last four intervals. A proof may key its weights with any key its job
lists, and with no other: the verifier checks the list itself, because
upstream's verify function accepts any key the job's header leads back to
within four headers, however old. Every GPU ID's jobs share the same keys.

The job's random value moves from the header's previous-block-hash field,
which now names the newest key, to its Merkle-root field. The header no
longer holds a hash of the GPU ID. Each GPU ID's job already has its own
random value, and the verifier credits a proof by the job it used, so the
hash added nothing.

Every weights key and every job's header holds 32 random bytes from the
operating system (`os.urandom`), and the first key holds 32 more in place of
an earlier key's hash. No header repeats or can be guessed, so a proof
recorded under one job matches no later job.

## Evidence

- In `tests/test_jobs.py`, upstream's own client parses a job from the
  verifier's socket, and finds its parent and the keys it may keep.
- In `tests/test_verifier.py`, a proof keyed by an older listed key is
  accepted, and one keyed by a made-up key, or by a key older than the job
  lists, is rejected before any weight hashing. So is a proof keyed by an
  expired key that upstream's verify function still accepts.
- On an H100 on 2026-12-03, the plugin accepted the jobs and every honest
  proof passed. With a new key every 45 seconds, a three-minute run crossed
  five key changes, its jobs listed up to four keys, and all 194 proofs
  passed. The plugin prepared its weights for each new key on the CPU while
  it went on serving with the old one.

## Consequences

- The verifier hashes the declared weights once for each weights key, however
  many jobs and GPU IDs use it.
- Less of a multiplication depends on the job's random value than in the
  7-bit scheme. From a weights key alone, before any job exists, a prover can
  prepare its noisy weights and both sides' noise bases. The job adds only the
  activation side's commitment and its 32 noise coefficients per row. That a
  tile still costs its full multiply-adds after the job arrives rests on
  upstream's acceptance rule for winning tiles, which requires enough rounding
  error that the product can't be assembled from parts computed early. The
  verifier applies that rule through upstream's verify function and doesn't
  check the argument behind it.

## Alternatives considered

- Patch the chain check out of upstream's verify function. Rejected:
  [ADR 0001](0001-replace-the-gateway.md) keeps that function unchanged.
- One key that is never replaced. A very large `weights_key_interval_s` gives
  this. The default follows upstream, which reuses prepared weights for at
  most four blocks.
- Separate keys for each GPU ID. Rejected: each key costs the verifier a pass
  of weight hashing and the prover a preparation of its weights.
