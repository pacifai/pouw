"""The declared weights' side of an opening: rows of B with their Merkle paths, from the tree's hashes alone.

An opening leaves the weight rows out, since the verifier holds the declared
matrix. This module puts them back as upstream encodes them: a matrix has two
planes, its 8-bit codes and its bf16 scales, each with a Merkle tree of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from blake3 import blake3
from pearl_blake3 import MerkleTree, chunk_cvs, parent_cvs, root_cv

from .keys import WeightsKey
from .quantized_matrix import LEAF_BYTES, QuantizedMatrix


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
    HASH_BYTES = 32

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
        total_leaves, root = number(), take(cls.HASH_BYTES)
        siblings = tuple(items(cls.HASH_BYTES))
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
    """One plane's Merkle tree as upstream hashes it, kept as its hashes only. The plane supplies the leaves."""

    HASH = OpenedPlane.HASH_BYTES

    def __init__(self, plane: np.ndarray, key: bytes):
        self._rows, self._row_bytes = plane.shape[0], plane.shape[1] * plane.itemsize
        self._bytes = np.ascontiguousarray(plane).reshape(-1).view(np.uint8)
        padded = self._bytes.tobytes() + bytes(-self._bytes.size % LEAF_BYTES)
        if len(padded) <= LEAF_BYTES:
            self._layers = [blake3(padded, key=key).digest()]
            return
        self._layers = [chunk_cvs(padded, key, 0, LEAF_BYTES)]
        while (count := len(self._layers[-1]) // self.HASH) > 2:
            below, pairs = self._layers[-1], count // 2 * 2 * self.HASH
            nodes = [below[i : i + self.HASH] for i in range(0, pairs, self.HASH)]
            unpaired = below[pairs:]
            self._layers.append(parent_cvs(b"".join(nodes[::2]), b"".join(nodes[1::2]), key) + unpaired)
        self._layers.append(root_cv(self._layers[-1][: self.HASH], self._layers[-1][self.HASH :], key))

    def open(self, rows: range) -> OpenedPlane:
        """The leaves that hold rows, with the sibling hashes that lead from them to the root."""
        leaves = MerkleTree.compute_leaf_indices_from_rows(list(rows), (self._rows, self._row_bytes), LEAF_BYTES)
        data = tuple(self._leaf(i) for i in leaves)
        total = len(self._layers[0]) // self.HASH
        return OpenedPlane(data, tuple(leaves), total, self._layers[-1], tuple(self._siblings(leaves)), tuple(rows))

    def _leaf(self, index: int) -> bytes:
        start = index * LEAF_BYTES
        return self._bytes[start : start + LEAF_BYTES].tobytes().ljust(LEAF_BYTES, b"\0")

    def _siblings(self, leaves: list[int]) -> list[bytes]:
        """Level by level, the neighbor of each node on the way up that the opened leaves don't give."""
        siblings, nodes, width = [], set(leaves), len(self._layers[0]) // self.HASH
        for layer in self._layers[:-1]:
            for node in sorted(nodes):
                neighbor = node ^ 1
                if neighbor not in nodes and neighbor < width:
                    siblings.append(layer[neighbor * self.HASH : (neighbor + 1) * self.HASH])
            nodes, width = {node // 2 for node in nodes}, (width + 1) // 2
        return siblings


class WeightTree:
    """The Merkle trees of a declared matrix under a weights key."""

    def __init__(self, B: QuantizedMatrix, key: WeightsKey):
        self._planes = [PlaneTree(plane, key.merkle_key) for plane in (B.codes, B.scales)]

    def open(self, rows: range) -> list[OpenedPlane]:
        """The rows of the codes and of the scales, each with its path to the plane's root."""
        return [plane.open(rows) for plane in self._planes]
