"""The Merkle tree over the tiles' hashes: every hash is shown to be the committed one, and no other is."""

import os

import numpy as np
import pytest
from pearl_blake3 import MerkleTree as UpstreamTree

from pouw.tile_hashes import KEY, TileHashes


@pytest.mark.parametrize("tiles", [1, 2, 31, 32, 33, 64, 65, 96, 160, 1000])
def test_every_tile_opens_to_its_committed_hash_and_to_no_other(tiles):
    hashes = [os.urandom(32) for _ in range(tiles)]
    committed = TileHashes(hashes)
    for tile in {0, tiles // 2, tiles - 1}:
        opening = committed.open(tile)
        assert TileHashes.committed(opening, tile, tiles, committed.root) == hashes[tile]
        leaf = bytearray.fromhex(opening["tile_hashes"])
        leaf[tile % 32 * 32] ^= 1
        path = opening["path"]
        wrong = [
            ({**opening, "tile_hashes": leaf.hex()}, tile),
            ({**opening, "path": [*path, "00" * 32]}, tile),
            ({**opening, "path": [*path[:-1], "00" * 31]}, tile),
        ]
        if path:
            next_leaf = (tile + 32) % (32 * -(-tiles // 32))
            wrong += [({**opening, "path": path[:-1]}, tile), (opening, next_leaf)]
        for changed, at in wrong:
            assert TileHashes.committed(changed, at, tiles, committed.root) is None
    assert TileHashes([*hashes[:-1], os.urandom(32)]).root != committed.root


def test_pieces_of_any_size_give_the_tree_of_the_whole_as_upstream_hashes_it():
    whole = np.random.default_rng(0).integers(0, 256, 32 * 1000, dtype=np.uint8)
    cuts = [0, 32, 1024, 1056, 5 * 1024, 5 * 1024, 20 * 1024 + 64, whole.size]
    pieces = TileHashes([whole[start:end] for start, end in zip(cuts, cuts[1:])])
    padded = whole.tobytes().ljust(-(-whole.size // 1024) * 1024, b"\0")
    assert pieces.root == TileHashes([whole]).root == bytes(UpstreamTree(padded, KEY).root)
    assert [pieces.open(tile) for tile in range(0, 1000, 7)] == [TileHashes([whole]).open(t) for t in range(0, 1000, 7)]


def test_hashes_added_in_steps_give_the_same_tree():
    whole = np.random.default_rng(1).integers(0, 256, 32 * 200, dtype=np.uint8)
    steps = TileHashes()
    for start, end in ((0, 1), (1, 32), (32, 33), (33, 150), (150, 200)):
        steps.add([whole[32 * start : 32 * end]])
        so_far = TileHashes([whole[: 32 * end]])
        assert steps.root == so_far.root and steps.open(end - 1) == so_far.open(end - 1)
