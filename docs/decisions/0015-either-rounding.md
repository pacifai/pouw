# 0015: A tile is right with either rounding of a row's norm

**Status:** accepted. What happens to any other wrong tile is a setting,
`wrong_tile_voids`

## Context

The noise added to a row is scaled by the row's root mean square, rounded to
one of 32 steps between two powers of two. Upstream computes it in two ways.
The GPU adds up the squares in fp32, and the proof library in exact integers
(pearl-research-labs/pearl#424). Their sums differ by less than one part in
100,000. When the exact value lies that close to the boundary between two
steps, the two can round to different steps. The noise then differs, and so
does the hash of every tile that holds the row.

The prover did nothing wrong, but the verifier recomputed another hash. One
such tile among 4,414 picks refused an honest commitment. A row of weights
that rounds this way does it under every key.

## Decision

The verifier's library (`patches/0006`) gives the tile's hash for each step
that a row's norm can round to: the nearest one, and the one beyond the
boundary if the exact value is within 2^-17 of it. The committed hash has to
be one of them.

A tile that matches neither is wrong. By default it voids its commitment, as
CHECK says. With `wrong_tile_voids = false`, the filter ignores it, as it does
a tile that was easy to compute
([record 0012](0012-filtered-tiles-lower-the-credit.md)).

## What a cheating prover gains

**From either rounding, nothing.** A second hash needs the same multiplication
of the same matrices, with noise at most 3% larger or smaller. The filter
judges the tile with the noise that it was computed with. A made-up hash is as
unlikely to match two hashes as one.

**From `wrong_tile_voids = false`, no credit for work it didn't do.** A picked
tile with a wrong hash counts against the credit as a filtered one, and the
credit is the work left after the largest false share that 2^64 tries could
have hidden. What the prover does gain is that being caught costs little. With
a quarter of its tiles false it loses that quarter and a margin, not the whole
commitment.

## Evidence

`tests/test_check.py`: rows whose exact mean square lies closer to a boundary
than fp32 can tell, on the side that it rounds away from. A commitment to the
other hash is credited in full, and a made-up hash of the same tile is
refused. With `wrong_tile_voids = false`, a prover with a quarter of its tiles
false earns less than the work it did.

That this is the only honest difference needs a GPU. `scripts/gpu_test.py`
counts the tiles that only the second rounding explains, and those that
neither does.

## Consequences

- About one tile in twenty has a row near a boundary, and takes the verifier
  up to twice as long.
- The verifier accepts tiles that upstream's library refuses. Once upstream
  makes the two sums agree, this can go.

## Alternatives considered

- Count every wrong tile as filtered, whatever the reason. It needs no
  knowledge of the GPU's rounding, but each honest difference lowers the
  credit, two of 4,414 picks from 99% to 98.8%, and a false tile no longer
  voids anything. The setting keeps it at hand, in case a GPU shows
  differences that this record doesn't explain.
- Add up in fp32 in the GPU's order. It gives one hash for a tile, but it has
  to follow every change to the order in upstream's kernels.
