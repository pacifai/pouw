# 0001: Upstream's library recomputes tiles, and pouw takes the gateway's place

**Status:** accepted

## Context

Upstream's vLLM plugin already does the GPU's part: the noise, the noisy
multiplication, and the tile hashes. It asks a separate process, the gateway,
for the keys to compute under. Upstream's gateway belongs to a blockchain.

## Decision

pouw answers the plugin's request for keys in the gateway's place. The
verifier recomputes each opened tile with upstream's own proof library, which
rebuilds the noise and repeats the GPU's arithmetic bit for bit.

Upstream's code changes only through small patches in `patches/`, against one
pinned commit. None changes how a tile is hashed or recomputed.

## Consequences

- pouw doesn't have to argue that arithmetic of its own is right. The keys,
  the weights, the commitment and the credit are pouw's to check.
- Upstream's message formats and field names stay, inside `src/pouw/upstream/`.
- Each move of the pin needs every patch checked again.

## Alternatives considered

- Kernels and a library of our own. The protocol's security would then rest on
  new code.
- A fork of upstream. Every difference weakens the claim that the tiles are
  upstream's.
