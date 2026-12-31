"""Merkle trees as upstream hashes them: a keyed BLAKE3 hash, which is itself such a tree over its data's chunks."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import cached_property

import numpy as np
from blake3 import blake3
from pearl_blake3 import MerkleProof, chunk_cvs, parent_cvs, root_cv

HASH_BYTES = 32
# The leaf size of the trees over a declared matrix and over the tiles' hashes.
LEAF_BYTES = 1024
# How much is hashed in one call.
JOINED_BYTES = 32 << 20


class MerkleTree:
    """The hashes of a tree over data given piece by piece. The caller keeps the data, and supplies the leaves it opens.

    Zeros fill the last leaf.
    """

    def __init__(self, pieces: Iterable[np.ndarray], key: bytes, leaf_bytes: int = LEAF_BYTES):
        self._key, self._leaf_bytes = key, leaf_bytes
        self._leaf_hashes: list[bytes] = []
        self._hashed_leaves, self._held = 0, b""
        self.add(pieces)

    def add(self, pieces: Iterable[np.ndarray]) -> None:
        """Hashes more data. The tree above it is built when its root or a path is first asked for."""
        for some in self._at_once(pieces):
            size = sum(len(piece) for piece in some)
            # At least one byte stays held, since the only leaf of a tree is hashed otherwise than one of several.
            whole = max(0, (size - 1) // self._leaf_bytes) * self._leaf_bytes
            self._held = self._cut(some, size - whole)
            if whole:
                self._leaf_hashes.append(chunk_cvs(b"".join(some), self._key, self._hashed_leaves, self._leaf_bytes))
                self._hashed_leaves += whole // self._leaf_bytes
        self.__dict__.pop("_layers", None)

    @staticmethod
    def _cut(some: list[memoryview], size: int) -> bytes:
        """Takes the last size bytes off some."""
        cut = b""
        while len(cut) < size:
            piece = some.pop()
            keep = max(0, len(piece) - (size - len(cut)))
            cut = piece[keep:].tobytes() + cut
            if keep:
                some.append(piece[:keep])
        return cut

    def _at_once(self, pieces: Iterable[np.ndarray]) -> Iterator[list[memoryview]]:
        """What is held and the next pieces, many at once, since a call can take a millisecond to wake its threads."""
        some, size = [], 0
        for piece in pieces:
            some.append(np.ascontiguousarray(piece).reshape(-1).view(np.uint8).data)
            size += piece.nbytes
            if size >= JOINED_BYTES:
                yield [memoryview(self._held), *some]
                some, size = [], 0
        if some:
            yield [memoryview(self._held), *some]

    @property
    def leaves(self) -> int:
        return self._hashed_leaves + 1

    @property
    def _last_leaf(self) -> bytes:
        return self._held.ljust(self._leaf_bytes, b"\0")

    @cached_property
    def _layers(self) -> list[np.ndarray]:
        """Every level of hashes below the root, from the leaves up."""
        last = chunk_cvs(self._last_leaf, self._key, self._hashed_leaves, self._leaf_bytes)
        layers = [self._nodes(b"".join([*self._leaf_hashes, last]))]
        while len(layers[-1]) > 2:
            below = layers[-1]
            paired = len(below) // 2 * 2
            parents = parent_cvs(below[0:paired:2].tobytes(), below[1:paired:2].tobytes(), self._key)
            layers.append(np.concatenate([self._nodes(parents), below[paired:]]))
        return layers

    @property
    def root(self) -> bytes:
        if self.leaves == 1:
            return blake3(self._last_leaf, key=self._key).digest()
        left, right = self._layers[-1]
        return root_cv(left.tobytes(), right.tobytes(), self._key)

    @staticmethod
    def _nodes(raw: bytes) -> np.ndarray:
        return np.frombuffer(raw, np.uint8).reshape(-1, HASH_BYTES)

    def path(self, leaves: Iterable[int]) -> list[bytes]:
        """Level by level, the neighbor of each node on the way from the leaves to the root that they don't give."""
        path, nodes = [], set(leaves)
        for layer in self._layers:
            neighbors = (node ^ 1 for node in sorted(nodes) if node ^ 1 not in nodes)
            path += [layer[neighbor].tobytes() for neighbor in neighbors if neighbor < len(layer)]
            nodes = {node // 2 for node in nodes}
        return path

    @staticmethod
    def leads_to(root: bytes, key: bytes, index: int, leaves: int, leaf: bytes, path: list[bytes]) -> bool:
        """Whether leaf, at index of a tree of so many leaves, leads to root through path."""
        try:
            return MerkleProof([leaf], [index], root, path, leaves).verify(key)
        except ValueError:
            return False
