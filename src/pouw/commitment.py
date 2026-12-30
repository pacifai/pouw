"""COMMIT, the protocol's Algorithm 5: a commitment to every tile computed under an activations key, and its picks.

A commitment is the Merkle root of the tiles' hashes, and a claim for each
multiplication. A hash of the activations key, the root and the claims picks
the tiles that the prover has to open, so the prover learns them only once it
has committed.

A prover can change a false tile's hash and commit again until the picks miss
its false tiles. The number of picks is sized so that it needs more than
2^GRINDING_BITS tries, each about a hundred hashes, to hide more than a small share.
"""

from __future__ import annotations

import base64
import math
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate

from blake3 import blake3

from .upstream import GPU_TILE, HASH_BYTES, ActivationsKey, OpenableProduct, WeightsKey

SIZE_BYTES = 8
PICK_BYTES = 16
# A busy GPU's small batches make about 100,000 multiplications in the five seconds of a key.
MAX_CLAIMS = 1 << 17
MAX_ROWS = 1 << 24
# Commitments that a prover is taken to be able to try while an activations key is fresh, as a power of two.
GRINDING_BITS = 64
COMMITMENT, PICK = b"pouw tile commitment", b"pouw tile pick"
BISECTIONS = 60


def picks_for(proven_share: float) -> int:
    """Draws after which a commitment with less than proven_share of its work true passes one try in 2^GRINDING_BITS.

    Such a commitment passes fewer than proven_share^picks of its tries.
    """
    return math.ceil(GRINDING_BITS * math.log(2) / -math.log(proven_share))


@dataclass(frozen=True)
class Claim:
    """One multiplication of a commitment: A is m x k, B is n x k, and the Merkle roots fix both."""

    m: int
    n: int
    k: int
    a_roots: tuple[bytes, bytes]
    b_roots: tuple[bytes, bytes]
    weights_key: WeightsKey

    @classmethod
    def read(cls, claim: object) -> Claim:
        """Raises ValueError, KeyError, or TypeError for a malformed claim."""
        m, n, k = (claim[name] for name in ("m", "n", "k"))
        if not all(type(size) is int and 0 < size <= MAX_ROWS for size in (m, n, k)):
            raise ValueError("sizes out of range")
        a_roots, b_roots = (tuple(bytes.fromhex(root) for root in claim[name]) for name in ("a_roots", "b_roots"))
        if [[len(root) for root in roots] for roots in (a_roots, b_roots)] != [[HASH_BYTES] * 2] * 2:
            raise ValueError("each matrix has two 32-byte roots")
        read = cls(m, n, k, a_roots, b_roots, WeightsKey(base64.b64decode(claim["weights_key"], validate=True)))
        if not read.tiles:
            raise ValueError("a multiplication with no whole tile")
        return read

    @classmethod
    def of(cls, product: OpenableProduct) -> Claim:
        return cls(*product.shape, product.a_roots, product.b_roots, product.weights_key)

    def to_dict(self) -> dict:
        return {
            "m": self.m,
            "n": self.n,
            "k": self.k,
            "a_roots": [root.hex() for root in self.a_roots],
            "b_roots": [root.hex() for root in self.b_roots],
            "weights_key": base64.b64encode(self.weights_key.raw).decode("ascii"),
        }

    def packed(self) -> bytes:
        sizes = b"".join(size.to_bytes(SIZE_BYTES, "little") for size in (self.m, self.n, self.k))
        return sizes + b"".join(self.a_roots + self.b_roots) + self.weights_key.raw

    @property
    def digest(self) -> bytes:
        return blake3(self.packed()).digest()

    @property
    def tiles(self) -> int:
        return (self.m // GPU_TILE.rows) * (self.n // GPU_TILE.cols)

    @property
    def tile_work(self) -> int:
        """Multiply-adds of one tile."""
        return GPU_TILE.outputs * self.k

    @property
    def work(self) -> int:
        return self.tiles * self.tile_work

    def corner(self, tile: int) -> tuple[int, int]:
        """The first row of A and of B of this multiplication's tile, counted row by row."""
        row, col = divmod(tile, self.n // GPU_TILE.cols)
        return row * GPU_TILE.rows, col * GPU_TILE.cols


@dataclass(frozen=True)
class Commitment:
    activations_key: ActivationsKey
    root: bytes
    claims: tuple[Claim, ...]

    @classmethod
    def read(cls, activations_key: ActivationsKey, commitment: dict) -> Commitment:
        """Raises ValueError for a malformed commitment."""
        try:
            root = bytes.fromhex(commitment["root"])
            claims = tuple(Claim.read(claim) for claim in commitment["claims"])
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"malformed commitment: {e}") from e
        if len(root) != HASH_BYTES or not 0 < len(claims) <= MAX_CLAIMS:
            raise ValueError(f"malformed commitment: it takes one 32-byte root and 1 to {MAX_CLAIMS} claims")
        return cls(activations_key, root, claims)

    def to_dict(self) -> dict:
        return {"root": self.root.hex(), "claims": [claim.to_dict() for claim in self.claims]}

    @cached_property
    def _tiles_through(self) -> list[int]:
        return list(accumulate(claim.tiles for claim in self.claims))

    @cached_property
    def _work_through(self) -> list[int]:
        return list(accumulate(claim.work for claim in self.claims))

    @property
    def tiles(self) -> int:
        return self._tiles_through[-1]

    @property
    def work(self) -> int:
        return self._work_through[-1]

    @cached_property
    def digest(self) -> bytes:
        """A hash of everything the prover fixes by committing. It names the commitment and picks its tiles."""
        claims = b"".join(claim.packed() for claim in self.claims)
        return blake3(COMMITMENT + self.activations_key.raw + self.root + claims).digest()

    def picks(self, count: int) -> Counter[int]:
        """The tiles to open, and how often each was picked: count draws, each tile as likely as its share of the work.

        A draw is a multiply-add, counted through the claims in order, and picks the tile it belongs to.
        """
        draws = (blake3(PICK + self.digest + i.to_bytes(SIZE_BYTES, "little")).digest() for i in range(count))
        return Counter(self._tile_of(int.from_bytes(draw[:PICK_BYTES], "little") % self.work) for draw in draws)

    def _tile_of(self, multiply_add: int) -> int:
        at = bisect_right(self._work_through, multiply_add)
        claim = self.claims[at]
        within = multiply_add - (self._work_through[at] - claim.work)
        return self._tiles_through[at] - claim.tiles + within // claim.tile_work

    def tile(self, index: int) -> tuple[Claim, int, int]:
        """The claim that a tile belongs to, and its first rows of A and of B. Tiles run through the claims in order."""
        at = bisect_right(self._tiles_through, index)
        claim = self.claims[at]
        return claim, *claim.corner(index - (self._tiles_through[at] - claim.tiles))


def unproven_share(filtered: int, picks: int) -> float:
    """The largest share of false or filtered work that picks showing only `filtered` such tiles could hide.

    That is the share for which they are one try in 2^GRINDING_BITS. The
    chance that draws of a share p show a share q or less is at most
    exp(-draws * KL(q, p)), where KL is the relative entropy of two coins.
    """
    seen, budget = filtered / picks, GRINDING_BITS * math.log(2) / picks

    def divergence(p: float) -> float:
        kept = (1 - seen) * math.log((1 - seen) / (1 - p)) if seen < 1 else 0.0
        return kept + (seen * math.log(seen / p) if seen else 0.0)

    low, high = seen, 1.0
    for _ in range(BISECTIONS):
        middle = (low + high) / 2
        low, high = (middle, high) if middle < 1 and divergence(middle) <= budget else (low, middle)
    return high
