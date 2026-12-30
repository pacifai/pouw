"""The declared weights' side of an opening: rows of B with their Merkle paths, from the tree's hashes alone.

An opening leaves the weight rows out, since the verifier holds the declared
matrix. This module puts them back as upstream encodes them: a matrix has two
planes, its 8-bit codes and its bf16 scales, each with a Merkle tree of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from pearl_blake3 import MerkleTree as UpstreamTree

from .keys import WeightsKey
from .merkle_tree import HASH_BYTES, LEAF_BYTES, MerkleTree
from .quantized_matrix import QuantizedMatrix


@dataclass(frozen=True)
class OpenedPlane:
    """The rows opened in one plane of a matrix, with the hashes that lead to its root, as upstream encodes them."""

    leaves: tuple[bytes, ...]
    leaf_indices: tuple[int, ...]
    total_leaves: int
    root: bytes
    siblings: tuple[bytes, ...]
    rows: tuple[int, ...]

    INT_BYTES = 8

    @classmethod
    def read(cls, raw: bytes, start: int) -> tuple[OpenedPlane, int]:
        """The plane encoded at start, and where it ends. Raises ValueError for bytes that hold none."""
        at = start

        def take(length: int) -> bytes:
            nonlocal at
            if not 0 <= length <= len(raw) - at:
                raise ValueError("an opened plane runs past the end")
            at += length
            return raw[at - length : at]

        def number() -> int:
            return int.from_bytes(take(cls.INT_BYTES), "little")

        def items(size: int) -> list[bytes]:
            packed = take(number() * size)
            return [packed[i : i + size] for i in range(0, len(packed), size)]

        count = number()
        if count * cls.INT_BYTES > len(raw) - at:
            raise ValueError("an opened plane lists more leaves than there are bytes")
        leaves = tuple(take(number()) for _ in range(count))
        leaf_indices = tuple(int.from_bytes(i, "little") for i in items(cls.INT_BYTES))
        total_leaves, root = number(), take(HASH_BYTES)
        siblings = tuple(items(HASH_BYTES))
        rows = tuple(int.from_bytes(i, "little") for i in items(cls.INT_BYTES))
        return cls(leaves, leaf_indices, total_leaves, root, siblings, rows), at

    def packed(self) -> bytes:
        def number(n: int) -> bytes:
            return n.to_bytes(self.INT_BYTES, "little")

        def numbers(ns: tuple[int, ...]) -> bytes:
            return number(len(ns)) + b"".join(map(number, ns))

        leaves = number(len(self.leaves)) + b"".join(number(len(leaf)) + leaf for leaf in self.leaves)
        siblings = number(len(self.siblings)) + b"".join(self.siblings)
        return (
            leaves + numbers(self.leaf_indices) + number(self.total_leaves) + self.root + siblings + numbers(self.rows)
        )

    def row(self, index: int, row_bytes: int, leaf_bytes: int) -> bytes:
        """One opened row. A leaf can hold parts of several rows."""
        leaves, start = dict(zip(self.leaf_indices, self.leaves)), index * row_bytes
        first, last = start // leaf_bytes, (start + row_bytes - 1) // leaf_bytes
        return b"".join(leaves[i] for i in range(first, last + 1))[start - first * leaf_bytes :][:row_bytes]

    def without_leaves(self) -> OpenedPlane:
        return replace(self, leaves=(), leaf_indices=(), siblings=())


class PlaneTree:
    """One plane's Merkle tree as upstream hashes it. The plane supplies the leaves."""

    def __init__(self, plane: np.ndarray, key: bytes):
        self._shape = plane.shape[0], plane.shape[1] * plane.itemsize
        self._bytes = np.ascontiguousarray(plane).reshape(-1).view(np.uint8)
        self._tree = MerkleTree([self._bytes], key)

    def open(self, rows: range) -> OpenedPlane:
        """The leaves that hold rows, with the sibling hashes that lead from them to the root."""
        leaves = UpstreamTree.compute_leaf_indices_from_rows(list(rows), self._shape, LEAF_BYTES)
        data, siblings = tuple(map(self._leaf, leaves)), tuple(self._tree.path(leaves))
        return OpenedPlane(data, tuple(leaves), self._tree.leaves, self._tree.root, siblings, tuple(rows))

    def _leaf(self, index: int) -> bytes:
        start = index * LEAF_BYTES
        return self._bytes[start : start + LEAF_BYTES].tobytes().ljust(LEAF_BYTES, b"\0")


class WeightTree:
    """The Merkle trees of a declared matrix under a weights key."""

    def __init__(self, B: QuantizedMatrix, key: WeightsKey):
        self._planes = [PlaneTree(plane, key.merkle_key) for plane in (B.codes, B.scales)]

    def open(self, rows: range) -> list[OpenedPlane]:
        """The rows of the codes and of the scales, each with its path to the plane's root."""
        return [plane.open(rows) for plane in self._planes]
