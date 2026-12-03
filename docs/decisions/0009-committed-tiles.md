# 0009: Committed tiles, picked by the verifier

**Status:** accepted as a prototype on the CPU prover

## Context

In the dynamic mode a tile is proven when its own hash meets the target. The
count of proofs then estimates the work only if hashes can't be steered, and
the estimate carries the luck of the draw: about 3% after an hour of an
H100's full load.

The protocol's other mode takes the pick away from the hash. The prover
commits to every tile's hash before the verifier chooses which to check.

## Decision

With `committed_tiles = true` in the settings file, the verifier takes two
calls of its own in place of the proof submission:

- `commitTiles`: under a job, the prover lists the multiplications it ran,
  each by its shape, the Merkle roots of both matrices, and its weights key,
  and sends one Merkle root over every tile's hash, in the order listed and
  row by row within a multiplication. The verifier checks the job, the
  weights key, and that each weight matrix is a declared one, and refuses a
  multiplication already committed under the job, and a commitment of more
  tiles than an H100 computes in about a minute. Tiles are counted and
  placed by arithmetic, so a claim costs the verifier the same whatever its
  size. It then picks each tile with the chance the target gives it, with
  its own random bits, and returns the picks.
- `revealTile`: for each pick, the prover sends the tile's proof and the
  Merkle path of its hash. The verifier recomputes the hash with upstream's
  code and accepts the tile only if the hash and path lead to the committed
  root. A pick's proof has to arrive within the maximum job age of the
  verifier's reply.

A tile that upstream's acceptance rule rejects has no hash. It is committed
as zeros and earns nothing.

The picks are a random sample of every committed tile. If each of them is
proven, then with 99% confidence at most ln(100) divided by the number of
proven picks with a hash of the committed tiles are false, and `summarize`
credits the rest in full, scaled by the share of picks that had a hash. One
pick of an accepted commitment that is never proven shows that some
committed tiles are false, and the log is credited nothing. A rejected proof
can be sent again within the time, and lines that answer no accepted
commitment don't count either way, so a stranger on the socket can't erase a
prover's credit.

Upstream's verify function returns only pass or fail, so `patches/0005` adds
a function that returns the tile's hash. It leaves the verify function
unchanged.

## Evidence

All from `tests/test_commitments.py`, with the CPU prover. No GPU prover
commits tiles.

- With every pick proven, the committed work is credited less the allowance.
- A commitment of false hashes fails its first pick and credits nothing, and
  so does one unproven pick. Stray lines leave the credit unchanged.
- A proof of another tile than the one picked, a pick sent twice, a late
  pick, a multiplication committed twice, and a weight matrix with one code
  changed are each refused.

## Consequences

- For the same number of proofs, the estimate's error shrinks from a
  two-sided spread to a one-sided allowance: 900 picks, all with hashes,
  give 0.5% where 900 winning tiles give about 3%. The share of tiles
  without a hash is itself estimated from the picks, and was about 1% of
  winning tiles on an H100.
- The log is the unit that one unproven pick voids. Nothing in the verifier
  defines a period or a prover beyond that yet.
- The prover has to keep every tile's hash and the activations behind them
  until the picks arrive. For Llama 3.1 8B that is about 5,400 tiles per
  token, 170 KB of hashes and 1.1 MB of encoded activations, by arithmetic
  from the layer shapes. It is unmeasured on a GPU.
- Upstream's kernels report only winning tiles. Writing out every tile's
  hash at serving speed needs a change to those kernels, which is not done.
- The recorder, the session file, and the relay's cheats cover only the
  dynamic mode.

## Alternatives considered

- Credit each proven pick with its tile's work divided by its chance, as the
  dynamic mode does. It needs no rule for a failed pick, but keeps the
  dynamic mode's spread.
- Recover the hash by bisecting on the target with upstream's verify
  function as it is. It needs no patch, but takes dozens of verify calls for
  each tile.
