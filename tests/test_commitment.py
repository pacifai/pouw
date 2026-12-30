"""The commitment: what it covers, the tiles it picks, and how much false work the picks could miss."""

from dataclasses import replace

import pytest
from helpers import PICKS, K, M

from pouw.commitment import GRINDING_BITS, Claim, Commitment, picks_for, unproven_share
from pouw.setup.settings import MAX_PROVEN_SHARE, Settings
from pouw.upstream import GPU_TILE, ActivationsKey, Routing, WeightsKey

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


def test_tiles_of_experts_cover_each_whole_block_of_every_expert_s_rows_once():
    # Four experts of 200 rows of B each, which 9, 0, 3 and 12 rows of A went to.
    claim = replace(_claim(16, 800, K), routing=Routing((9, 9, 12, 24), bytes(32)))
    corners = [claim.corner(tile) for tile in range(claim.tiles)]
    first = [(entry, col) for entry in (0, 4) for col in (0, 64, 128)]
    last = [(entry, col) for entry in (12, 16, 20) for col in (600, 664, 728)]
    assert corners == first + last
    assert claim.work == 5 * 192 * GPU_TILE.rows * K


def test_the_routing_is_part_of_the_claim():
    claim = replace(_claim(M, 256, K), routing=Routing((32, 64), bytes(32)))
    others = [
        _claim(M, 256, K),
        replace(claim, routing=Routing((32, 60), bytes(32))),
        replace(claim, routing=Routing((32, 64), b"\1" + bytes(31))),
    ]
    assert len({_commitment(c).digest for c in (claim, *others)} | {c.digest for c in (claim, *others)}) == 8


def test_malformed_routing_is_refused():
    claim = replace(_claim(M, 256, K), routing=Routing((32, 64), bytes(32))).to_dict()
    assert Claim.read(claim).experts == 2
    root = bytes(32).hex()
    for offsets in ([], [32, 16], [-4, 32], [M + 1, M + 1], [32, 64, 96], [32, 64.0], [True, 64], ["a", "b"], 7, None):
        with pytest.raises((ValueError, TypeError)):
            Claim.read({**claim, "routing": {"offsets": offsets, "root": root}})
    for routing in ({}, 7, [], {"offsets": [32, 64]}, {"offsets": [32, 64], "root": "00"}):
        with pytest.raises((ValueError, TypeError, KeyError)):
            Claim.read({**claim, "routing": routing})
    with pytest.raises(ValueError, match="no whole tile"):
        Claim.read({**claim, "routing": {"offsets": [3, 6], "root": root}})


def test_a_commitment_reads_back_as_written():
    expert = replace(_claim(M, 256, K), routing=Routing((32, 64), bytes(32)))
    commitment = _commitment(_claim(M, 256, K), _claim(M, 512, 2 * K), expert)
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
