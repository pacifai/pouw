"""The hash of every tile that a prover computed under an activations key, and the Merkle tree that commits to them."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Buffer, Iterable
from itertools import accumulate

import numpy as np
from blake3 import blake3

from .upstream import HASH_BYTES, LEAF_BYTES, MerkleTree

KEY = blake3(b"pouw tile hashes").digest()
# A leaf holds the hashes of 32 tiles in a row, so that a tree over a busy GPU's hundreds of millions stays quick.
TILES_PER_LEAF = LEAF_BYTES // HASH_BYTES


class TileHashes:
    """Commits to the tiles' hashes, given in pieces of any number of tiles, and shows which one a tile has."""

    def __init__(self, pieces: Iterable[Buffer] = ()):
        self._pieces: list[np.ndarray] = []
        # Where each piece ends, in bytes.
        self._ends: list[int] = []
        self._tree = MerkleTree([], KEY)
        self.add(pieces)

    def add(self, pieces: Iterable[Buffer]) -> None:
        new = [np.frombuffer(piece, np.uint8) for piece in pieces]
        ends = accumulate((piece.size for piece in new), initial=self._ends[-1] if self._ends else 0)
        self._ends += [*ends][1:]
        self._pieces += new
        self._tree.add(new)

    def __len__(self) -> int:
        """The number of pieces."""
        return len(self._pieces)

    @property
    def root(self) -> bytes:
        return self._tree.root

    def open(self, tile: int) -> dict[str, object]:
        """The hashes in the tile's leaf, and the path from there to the root."""
        index = tile // TILES_PER_LEAF
        return {"tile_hashes": self._leaf(index).hex(), "path": [node.hex() for node in self._tree.path([index])]}

    def _leaf(self, index: int) -> bytes:
        leaf, at = b"", index * LEAF_BYTES
        while len(leaf) < LEAF_BYTES and at < self._ends[-1]:
            piece = bisect_right(self._ends, at)
            start = at - (self._ends[piece] - self._pieces[piece].size)
            part = self._pieces[piece][start : start + LEAF_BYTES - len(leaf)].tobytes()
            leaf, at = leaf + part, at + len(part)
        return leaf.ljust(LEAF_BYTES, b"\0")

    @staticmethod
    def committed(opening: dict, tile: int, tiles: int, root: bytes) -> bytes | None:
        """The hash that a root over so many tiles commits the tile to, or None if the opening doesn't lead to the root.

        Raises ValueError, KeyError, or TypeError for a malformed opening.
        """
        leaf, path = bytes.fromhex(opening["tile_hashes"]), [bytes.fromhex(node) for node in opening["path"]]
        if len(leaf) != LEAF_BYTES:
            raise ValueError(f"a leaf has {LEAF_BYTES} bytes")
        index, leaves = tile // TILES_PER_LEAF, -(-tiles // TILES_PER_LEAF)
        if not MerkleTree.leads_to(root, KEY, index, leaves, leaf, path):
            return None
        return leaf[tile % TILES_PER_LEAF * HASH_BYTES :][:HASH_BYTES]
