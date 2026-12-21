# 0009: Committed tiles, picked by the commitment's hash

**Status:** accepted as a prototype on the CPU prover

## Context

In the dynamic mode a tile is proven when its own hash meets the target. The
count of proofs then estimates the work only if hashes can't be steered, and
the estimate carries the luck of the draw: about 3% after an hour of an
H100's full load.

The protocol's other mode takes the pick away from the tile's hash. The
prover commits to every tile's hash, with one Merkle root, before anything
chooses which tiles to check.

Something has to make the choice after the root is fixed. The verifier can
make it with its own random bits and send it back, which is a round trip the
prover waits on. Or a hash of the commitment can make it, the Fiat-Shamir
construction, and then the prover never waits: it sends the commitment and
the opened tiles one way, as it sends winning tiles in the dynamic mode.

## Decision

The commitment's hash picks the tiles. With `committed_tiles = true` in the
settings file, the verifier takes two calls in place of the proof submission,
and the prover needs the answer to neither:

- `commitTiles`: under a job, the prover lists the multiplications it ran,
  each by its shape, the Merkle roots of both matrices, and its weights key,
  and sends one Merkle root over every tile's hash, in the order listed and
  row by row within a multiplication. The verifier checks the job, its age,
  the weights key, and that each weight matrix is a declared one. It refuses
  a multiplication already committed under the job, a commitment of more
  tiles than an H100 computes in about five minutes, and more than 256
  commitments or 65,536 multiplications under one job. Tiles are counted and
  placed by arithmetic, and the picks are drawn only at a commitment's first
  opening, so a claim costs the verifier the same whatever its size.
- `openTile`: for each picked tile, the prover sends the tile's proof and the
  Merkle path of its hash. The verifier recomputes the hash with upstream's
  code and accepts the opening only if the hash and path lead to the
  committed root. An opening has to arrive while the verifier still keeps
  the job, four maximum job ages after issuing it.

No check compares a committed tile's hash with the target. The job's header
still carries the target in its `nbits` field, because upstream's header
format has the field and the header's bytes seed the tile hashes.

A proof opens 4 rows of activations and 64 rows of weights, and the weight
rows are 94% of its bytes. The verifier holds the declared
weights, so `openTile` also takes a proof encoded with the weight rows and
their paths left out. The verifier puts back the rows of the declared matrix
the commitment named, with paths from its own Merkle trees, and hands
upstream's code a whole proof. Upstream's library is unchanged; the encoding
is pouw's, cut from upstream's by the layout of the pinned commit. A whole
proof is taken as before.

The picks are draws from a hash of the job's header, the root, and the listed
multiplications. Each draw picks one tile, as likely as its share of the
commitment's multiply-adds, so a tile of a wider matrix is picked more often.
Both sides compute them the same way.

A prover that knows its picks before sending anything can retry. It changes
one false leaf, which changes the root and the picks, at the cost of the
hashes on one path of the tree, and sends only a commitment whose picks miss
its false tiles. The number of draws answers that: 4,414 at the default
`max_hidden_share` of 1%, at which a commitment can hold 1% of false work
only if the prover makes 2^64 tries
([ADR 0010](0010-hidden-share-setting.md)). The tries have to fit in the
job's maximum age, because the job is part of the hash.

A tile that upstream's acceptance rule rejects has no hash. It is committed
as zeros and earns nothing, and a prover could also retry for picks that show
few of them. A GPU prover hashes every tile before it can apply the rule, so
`openTile` also takes the leaf the prover committed for such a tile, in a
`leaf` field, and checks the path from it. The tile earns nothing either way. `summarize` therefore credits each commitment its work less the
largest share of work, false or without a hash, that 2^64 tries could hide
behind the picks the log shows. With no pick lacking a hash that is 1% at
the default. With 1% of the picks lacking one it is 3.1%. A commitment with a
pick left unopened is credited nothing, and each commitment is judged alone.

Upstream's verify function returns only pass or fail, so `patches/0006` adds
a function that returns the tile's hash. It leaves the verify function
unchanged.

## Evidence

All from `tests/test_commitments.py`, with the CPU prover. No GPU prover
commits tiles.

- The prover and the verifier derive the same picks, and a different root or
  claim gives different ones. Of two multiplications with equal tiles, the
  one with four times the inner dimension gets 80% of the draws.
- With every pick opened, a commitment is credited its work less the share
  the picks could hide.
- A commitment with a quarter of its leaves false, retried until its picks
  miss them, passes every opening. At the test's 20 draws it is credited 11%
  of its work, less than the 75% it did.
- A commitment of false hashes fails its first opening, and a commitment
  with one unopened pick is credited nothing while another keeps its credit.
  Stray lines leave the credit unchanged.
- A proof sent without its weight rows comes back byte for byte from the
  verifier's own trees, at under a tenth of the size, and opens its pick.
  Truncated or made-up bytes in its place are refused.
- A proof of another tile than the one picked, a pick opened twice, a late
  commitment, a late opening, a multiplication committed twice, a commitment
  past the cap, and a weight matrix with one code changed are each refused.

An adversarial review of this version shaped four parts. Draws follow work,
because draws that follow tiles let a prover put its false tiles where a
tile's work is largest: with Llama 3.1 8B's two inner dimensions, 1% of
tiles could hide 3.4% of the work. The verifier keeps nothing for a
commitment until its first opening, and caps commitments under a job,
because a commitment costs its sender nothing. An opening names its
commitment in the log only once the verifier knows it, because a made-up
name of another type stopped `summarize` from reading the log.

## Consequences

Gained over picks made by the verifier:

- The prover waits for nothing. It can drop every unpicked tile's
  activations the moment it closes a commitment.
- The verifier keeps no secret and draws no random bits. Anyone who sees a
  commitment can recompute its picks.
- A commitment stands alone. With verifier-made picks, a prover can abandon
  a commitment whose picks hit a false tile, so one unopened pick has to
  void a whole period of commitments, and that period was undefined. Here
  abandoning is one of the 2^64 tries already counted.
- The credit is a bound, where the dynamic mode gives an estimate with a
  spread of about 3% an hour.

Lost:

- About ten times the openings. The verifier's own picks would bound false
  tiles at 1% with 99% confidence after 460 of them; the commitment's hash
  needs 4,414. The count doesn't grow with the commitment, so large
  commitments are cheaper per tile.
- An opening without its weight rows is 23 KB at an inner dimension of
  4,096 and 73 KB at 14,336, against 356 KB and 1.2 MB with them, measured
  before base64. For Llama 3.1 8B a commitment at the default is then about
  160 MB of openings and 5.4 minutes of one laptop core, at 74 ms an
  opening, measured at both inner dimensions and weighted by their shares
  of the work. Upstream's recomputation is nearly all of that time, and it
  holds Python's global interpreter lock, so more threads don't shorten it.
- To put weight rows back, the verifier builds a matrix's Merkle trees once
  for each weights key, 0.01 s to 0.11 s a matrix on a laptop, and keeps
  them for the keys that live jobs list, one more than a single job lists.
  It keeps only their hashes, one
  sixteenth of the matrix's bytes: about 0.55 GB for all of Llama 3.1 8B
  under one key, by arithmetic. Upstream's functions for hashing part of a
  tree build them; its tree class would hold a second copy of each matrix.
- False work below what the picks can hide is never caught. With verifier-made picks,
  a prover with 0.1% false work in every commitment survives one with
  chance 63% at 460 picks and ten in a row with chance 1%. Here it retries
  about a hundred times and passes every commitment. The credit subtracts
  what the picks can hide, so it gains less than it loses.
- The bound rests on how many commitments a prover can hash within the
  maximum job age. 2^64 is a choice, not a measurement, and a longer job
  gives more time.

Unchanged:

- An opening that fails costs the verifier a tile's recomputation and
  leaves its pick open, as a losing proof costs it in the dynamic mode.
  Nothing on the socket says who sent it, so a flood of them, or of
  commitments up to the cap, can keep an honest prover's openings out.
- The verifier has to be reachable while the job is kept, as in the dynamic
  mode. Checking a commitment from a file long after, with no verifier
  online when it was made, needs jobs from a public source of randomness
  and is not built.
- The default job times, 15 s of maximum age and 60 s kept, are far too
  short for a commitment of 4,414 openings. The mode needs longer jobs, and
  no setting for them has been tried. By arithmetic from an H100's measured
  noisy rate, one loaded H100 keeps 33 verifier cores busy with 10-second
  jobs, 5 with one-minute jobs, and 1 with five-minute jobs.
- The prover has to keep every tile's hash and the activations behind them
  until it closes the commitment. For Llama 3.1 8B that is about 5,400 tiles
  per token, 170 KB of hashes and 1.1 MB of encoded activations, by
  arithmetic from the layer shapes: about 12 GB for each second of a loaded
  H100. A prover that can't hold that has to compute a picked tile again,
  which needs the GPU to repeat a multiplication bit for bit. Neither is
  measured on a GPU.
- An opening shows the verifier four rows of activations in the clear, as
  a proof does in the dynamic mode, and a commitment opens thousands.
- Upstream's kernels report only winning tiles. Writing out every tile's
  hash at serving speed needs a change to those kernels, which is not done.
- The recorder, the session file, and the relay's cheats cover only the
  dynamic mode.

## Alternatives considered

- Picks made by the verifier, returned in the answer to `commitTiles`. The
  first prototype did this. It needs a tenth of the openings and catches
  small, repeated falsehood over time, but the prover waits on the verifier
  and holds everything until the answer, the verifier holds a deadline for
  each commitment, and one unopened pick has to void more than its own
  commitment. A verifier that is online can still add picks of its own to a
  commitment; that is left out until something needs it.
- Credit each opened pick with its tile's work divided by its chance, as the
  dynamic mode does. It needs no rule for an unopened pick, but keeps the
  dynamic mode's spread.
- Recover the hash by bisecting on the target with upstream's verify
  function as it is. It needs no patch, but takes dozens of verify calls for
  each tile.
