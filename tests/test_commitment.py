"""The commitment: what it covers, the tiles it picks, and how much false work the picks could miss."""

from dataclasses import replace

import pytest
from helpers import PICKS, K, M

from pouw.commitment import GRINDING_BITS, Claim, Commitment, picks_for, unproven_share
from pouw.setup.settings import MAX_PROVEN_SHARE, Settings
from pouw.upstream import GPU_TILE, ActivationsKey, WeightsKey

KEY, ROOTS = WeightsKey(bytes(WeightsKey.BYTES)), (bytes(32), bytes(32))


def _claim(m, n, k):
    return Claim(m, n, k, ROOTS, ROOTS, KEY)


def _commitment(*claims, root=bytes(32), key=bytes(ActivationsKey.BYTES)):
    return Commitment(ActivationsKey(key), root, claims)


def test_picks_follow_from_the_key_the_root_and_the_claims():
    claim = _claim(M, 1 << 20, K)
    commitment = _commitment(claim)
    others = [
        _commitment(claim, key=b"\1" + bytes(ActivationsKey.BYTES - 1)),
        _commitment(claim, root=b"\1" + bytes(31)),
        _commitment(replace(claim, a_roots=(bytes(32), b"\1" + bytes(31)))),
        _commitment(replace(claim, weights_key=WeightsKey(b"\1" + bytes(WeightsKey.BYTES - 1)))),
    ]
    assert commitment.picks(PICKS) == _commitment(claim).picks(PICKS)
    assert all(other.picks(PICKS) != commitment.picks(PICKS) for other in others)
    assert len({commitment.digest, *(other.digest for other in others)}) == 5


def test_a_tile_is_picked_as_often_as_its_share_of_the_work():
    narrow, wide = _claim(M, 256, K), _claim(M, 256, 4 * K)
    commitment = _commitment(narrow, wide)
    picks = commitment.picks(4000)
    assert picks.total() == 4000 and all(0 <= tile < commitment.tiles for tile in picks)
    of_wide = sum(times for tile, times in picks.items() if tile >= narrow.tiles)
    assert of_wide / 4000 == pytest.approx(0.8, abs=0.03)


def test_tiles_and_draws_fall_in_the_right_claim():
    claims = _claim(4, 64, K), _claim(8, 192, 2 * K), _claim(4, 128, K)
    commitment = _commitment(*claims)
    assert [commitment.tile(i)[0] for i in range(commitment.tiles)] == [c for c in claims for _ in range(c.tiles)]
    assert commitment.tile(1)[1:] == (0, 0) and commitment.tile(6)[1:] == (4, 128)
    firsts = [0, claims[0].work, claims[0].work + claims[1].work]
    assert [commitment._tile_of(work) for work in firsts] == [0, 1, 7]
    assert commitment._tile_of(commitment.work - 1) == commitment.tiles - 1


def test_tiles_cover_each_whole_block_of_the_product_once():
    claim = _claim(66, 200, K)
    corners = [claim.corner(tile) for tile in range(claim.tiles)]
    assert corners == [(r, c) for r in range(0, 64, GPU_TILE.rows) for c in range(0, 192, GPU_TILE.cols)]
    assert claim.work == 64 * 192 * K


def test_a_commitment_reads_back_as_written():
    commitment = _commitment(_claim(M, 256, K), _claim(M, 512, 2 * K))
    assert Commitment.read(commitment.activations_key, commitment.to_dict()) == commitment


def test_each_proven_share_takes_the_picks_the_protocol_lists():
    assert [picks_for(share) for share in (0.95, Settings().proven_share, 0.999, MAX_PROVEN_SHARE)] == [
        865,
        4414,
        44340,
        443593,
    ]


def test_a_commitment_with_every_pick_true_earns_the_proven_share():
    for proven_share in (0.1, 0.9, 0.99, 0.999):
        picks, hidden = picks_for(proven_share), 1 - proven_share
        assert proven_share**picks <= 2.0**-GRINDING_BITS < proven_share ** (picks - 1)
        assert unproven_share(0, picks) == pytest.approx(hidden, rel=0.01)
    assert unproven_share(44, 4414) == pytest.approx(0.0307, abs=0.0005)
    assert unproven_share(PICKS, PICKS) == 1
