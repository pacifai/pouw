# 0014: Tiles of mixture-of-experts layers

**Status:** accepted

## Context

A mixture-of-experts layer sends each row of activations to a few of its
experts. Upstream's plugin stacks the experts' gate and up matrices into one
`B`, and multiplies each expert's part by the rows of `A` that went to it. A
routing table lists those rows, expert by expert. Upstream hashes the table
and its offsets into the noise of `A`, and an opened tile shows them.

Upstream adds this noise on a B200 or a B300 alone.

## Decision

- A claim can carry a routing: the table's length through each expert, and its
  Merkle root under the activations key. Both are part of the claim's digest.
- The tiles of such a claim are counted expert by expert. An expert's rows of
  `A` that fill no whole tile earn nothing.
- The opened tile has to show the claimed routing, and the rows of `A` that the
  table lists where the picked tile is. Upstream's library checks the table's
  Merkle paths, and that an expert takes no row twice.
- An expert's tiles are accepted in the B200's format, and other tiles in the
  H100's.
- The verifier declares one stacked matrix for each layer, in the plugin's
  order of rows, and a claim has to give the number of experts in it.
- The digest of every claim now starts with its number of experts, 0 for a
  dense one, so commitments from earlier versions have other digests.

## Evidence

- `tests/test_experts.py`: an honest commitment is credited. Another expert's
  tile, another routing, a changed table, a row listed twice for an expert, a
  made-up hash, and a dense matrix claimed as experts or the reverse are
  refused.
- `tests/test_plugin_patches.py`: an fp8 checkpoint is declared with the same
  values that the plugin's own code reads from it, for both kinds of scales.
- `tests/test_commitment.py`: an expert's tiles cover its whole blocks once.

All of it ran against the CPU prover. No GPU has opened an expert's tile here.

## Consequences

- The credit shows that the work was done, not that the model's router chose
  the experts. A prover that sends rows to other experts does as much work and
  earns as much.
- Most of these models are published in fp8. The verifier turns such a
  checkpoint into bf16 as the plugin does, and `power_of_two_scales` has to say
  whether the server's kernels quantize it again first.
- A server with several GPUs gives each a part of the experts. The verifier
  declares the whole stack only, so such a server can't claim its tiles yet.
- The second multiplication of an expert, by its down matrix, isn't covered.
- An opening shows every row number that went to the tile's expert.
