import os

import pytest

from pouw.merkle_tree import MerkleTree


@pytest.mark.parametrize("count", [1, 2, 3, 5, 8, 13, 64])
def test_every_leaf_opens_to_the_root_and_nothing_else_does(count):
    leaves = [os.urandom(32) for _ in range(count)]
    tree = MerkleTree(leaves)
    for i, leaf in enumerate(leaves):
        path = tree.path(i)
        assert MerkleTree.root_of(leaf, i, count, path) == tree.root
        assert MerkleTree.root_of(os.urandom(32), i, count, path) != tree.root
        assert MerkleTree.root_of(leaf, (i + 1) % count, count, path) != tree.root or count == 1
        assert MerkleTree.root_of(leaf, i, count, [*path, bytes(32)]) is None
        if path:
            assert MerkleTree.root_of(leaf, i, count, path[:-1]) is None
            assert MerkleTree.root_of(leaf, i, count, [path[0][:-1], *path[1:]]) is None


def test_a_leaf_cannot_stand_in_for_a_node():
    leaves = [os.urandom(32) for _ in range(4)]
    tree = MerkleTree(leaves)
    assert MerkleTree.root_of(tree.levels[1][0], 0, 2, [tree.levels[1][1]]) != tree.root
