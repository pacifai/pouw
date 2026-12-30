# 0009: A hash of the commitment picks the tiles to open

**Status:** accepted. The CPU prover does all of it. The GPU writes the
hashes, and `src/pouw/committer.py` commits to them, which hasn't run beside a
GPU yet.

## Context

A verifier can't recompute everything, so it checks a sample. The prover must
not know the sample before it has fixed its results. The verifier could draw
it and send it back, and then the prover would wait for the answer and hold
everything until it comes.

## Decision

Under each activations key, the prover commits to all its work at once: one
Merkle root over every tile's hash, and a claim for each multiplication with
its shape, the Merkle roots of both matrices, and its weights key. A hash of
the key, the root and the claims then picks the tiles. The prover derives the
picks itself and sends the openings with no round trip.

- **Picks follow the work.** Each draw picks one multiply-add, and the tile it
  belongs to. If draws followed tiles, a prover could put false tiles where a
  tile holds the most work.
- **An opening** holds the tile's rows of `A` with their Merkle paths, and the
  tile's hash with its path to the committed root. It leaves out the rows of
  `B`, 94% of the bytes, because the verifier has the declared matrix.
- **The tree over the hashes** is a keyed BLAKE3 hash of them all, which is
  itself a Merkle tree. A leaf holds the hashes of 32 tiles, so an opening
  shows those next to its own too, one more kilobyte. A loaded H100 hashes up
  to 300 million tiles in five seconds, by arithmetic, and a tree with a leaf
  for each would take minutes to build in Python.
- **Line 3.** A multiplication may be claimed once under a key. A commitment
  that repeats one is refused whole, so an honest prover leaves repeats out.
- **Line 6.** The verifier recomputes the tile's hash and requires that one,
  with a path that leads to the committed root. It takes any hash for a tile
  that the filter ignores, because a GPU hashes every tile before it can know
  which those are.
- **All or nothing.** A commitment with one pick left unopened earns nothing.
  Every commitment is judged alone.

## Evidence

`tests/test_check.py` runs each of these against the verifier, and
`tests/test_commitment.py` tests the picks: made-up hashes, a true hash that
wasn't committed, a tile that wasn't picked, another tile than the one picked,
a tile opened twice, a multiplication committed twice, a missing opening, and
false tiles that every pick misses.

## Consequences

- An opening is 23 KB at an inner dimension of 4,096 and 73 KB at 14,336,
  before base64. For Llama 3.1 8B, a commitment's 4,414 openings are about 160
  MB and 5.4 minutes of one core.
- The number of openings doesn't grow with the commitment, so a large one
  costs least for its work.
- The prover holds each tile's hash and the activations until it commits:
  about 12 GB for each second of a loaded H100, by arithmetic.
- The verifier sees four rows of activations for each opened tile.

## Alternatives considered

- Picks drawn by the verifier. It needs a tenth of the openings, but the
  prover waits, and one missing opening has to void more than its own
  commitment, or a prover would drop the ones that picked a false tile.
