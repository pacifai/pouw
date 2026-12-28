"""A Merkle tree over a list of hashes, for committing to every tile's hash under a job."""

from __future__ import annotations

from blake3 import blake3

LEAF, NODE = b"pouw tile leaf", b"pouw tile node"


class MerkleTree:
    """Commits to a list of 32-byte hashes with one root, and shows that one of them sits at an index.

    An unpaired node at the end of a level moves up unchanged, so the list's
    length fixes the tree's shape.
    """

    def __init__(self, leaves: list[bytes]):
        self.levels = [[blake3(LEAF + leaf).digest() for leaf in leaves]]
        while len(self.levels[-1]) > 1:
            below = self.levels[-1]
            pairs = [below[i : i + 2] for i in range(0, len(below), 2)]
            self.levels.append([blake3(NODE + p[0] + p[1]).digest() if len(p) == 2 else p[0] for p in pairs])

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

    def path(self, index: int) -> list[bytes]:
        """The sibling hashes from the leaf at index up to the root."""
        siblings = []
        for level in self.levels[:-1]:
            if index ^ 1 < len(level):
                siblings.append(level[index ^ 1])
            index //= 2
        return siblings

    @staticmethod
    def root_of(leaf: bytes, index: int, count: int, path: list[bytes]) -> bytes | None:
        """The root of a tree of count leaves with leaf at index, from its path, or None if the path doesn't fit."""
        node, siblings = blake3(LEAF + leaf).digest(), list(path)
        while count > 1:
            if index ^ 1 < count:
                if not siblings:
                    return None
                sibling = siblings.pop(0)
                if len(sibling) != len(node):
                    return None
                node = blake3(NODE + (node + sibling if index % 2 == 0 else sibling + node)).digest()
            index, count = index // 2, (count + 1) // 2
        return None if siblings else node
