"""CHECK, line by line: an honest prover earns its credit, and one that misbehaves in one way doesn't.

The weights are small random matrices named like a Llama checkpoint, so the
tests run in seconds. tests/test_real_weights.py repeats the main cases on
real tensors.
"""

import base64
import os
import threading
from dataclasses import replace

import numpy as np
import pytest
import torch
from helpers import (
    GATE_UP,
    MAX_KEY_AGE_S,
    O_PROJ,
    OPENING_WINDOW_S,
    PICKS,
    TILES,
    W_INTERVAL_S,
    K,
    M,
    N,
    issue,
    multiplied,
    new_issuer,
    new_verifier,
    open_all,
    random_weights,
)
from pearl_mining import CommonParams, HashId, MerkleProof, MoeParams, MoeWitness, OperandParams, PlainProofV4

from pouw.commitment import Claim, Commitment, unproven_share
from pouw.prover import FILTERED_HASH, Prover, random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.tile_hashes import TileHashes
from pouw.upstream import (
    GPU_FORMAT,
    GPU_TILE,
    GpuType,
    Keys,
    NoisyProduct,
    OpenedTile,
    QuantizedMatrix,
    WeightsKey,
    gpu_format,
)
from pouw.verifier import check
from pouw.verifier.check import MAX_REASON_CHARS, Check, Rejection, Verifier
from pouw.verifier.key_source import IssuedKeys


@pytest.fixture(scope="module")
def checkpoint():
    return {
        O_PROJ: random_weights(seed=1),
        "model.layers.0.mlp.gate_proj.weight": random_weights((128, K), 2),
        "model.layers.0.mlp.up_proj.weight": random_weights((128, K), 3),
        "model.layers.1.self_attn.o_proj.weight": random_weights(seed=4),
    }


@pytest.fixture(scope="module")
def declared(checkpoint):
    return DeclaredWeights.quantize(checkpoint).matrices


@pytest.fixture
def verifier(checkpoint):
    return new_verifier(checkpoint)


@pytest.fixture
def honest(verifier, declared):
    """A prover that has multiplied by one declared matrix, and not committed yet."""
    return multiplied(issue(verifier), declared[O_PROJ])


# An honest prover


@pytest.mark.parametrize("name", ["model.layers.1.self_attn.o_proj.weight", GATE_UP])
def test_honest_commitment_is_credited_the_proven_share_of_its_work(verifier, declared, name):
    prover = multiplied(issue(verifier), declared[name])
    committed = verifier.commit(prover.commit())
    assert committed.accepted and committed.matrices == [name]
    assert committed.tiles == TILES and committed.work == TILES * GPU_TILE.outputs * K

    opened = open_all(verifier, prover)
    assert 0 < len(opened) < TILES and all(o.accepted and o.matrix == name for o in opened)
    assert sum(o.times_picked for o in opened) == PICKS
    assert [o.credit is None for o in opened] == [True] * (len(opened) - 1) + [False]
    filtered = sum(o.times_picked for o in opened if o.filtered)
    assert opened[-1].credit == pytest.approx(committed.work * (1 - unproven_share(filtered, PICKS)))
    # With nothing filtered, the picks pass one try in 2^64 for any commitment that is less true than this.
    assert filtered or opened[-1].credit == pytest.approx(committed.work * 2 ** (-64 / PICKS))


def test_b200s_tiles_are_credited_by_a_verifier_that_is_set_to_it_and_an_h100s_are_not(checkpoint, declared):
    verifier = new_verifier(checkpoint, gpu_type="B200")
    keys, b200 = issue(verifier), gpu_format("B200", activations_leaf=128)
    prover = multiplied(keys, declared[O_PROJ], format=b200)
    h100 = multiplied(keys, declared[O_PROJ], seed=8)
    assert verifier.commit(prover.commit()).accepted and verifier.commit(h100.commit()).accepted
    assert all(o.reason == "format differs from the GPU's: gpu_type" for o in open_all(verifier, h100))
    opened = open_all(verifier, prover)
    assert all(o.accepted for o in opened) and opened[-1].credit > 0


def test_one_missing_opening_leaves_its_commitment_alone_without_credit(verifier, declared):
    keys = issue(verifier)
    lazy, honest = multiplied(keys, declared[O_PROJ]), multiplied(keys, declared[O_PROJ], seed=8)
    assert verifier.commit(lazy.commit()).accepted and verifier.commit(honest.commit()).accepted
    assert all(o.accepted and o.credit is None for o in map(verifier.open, lazy.openings()[1:]))
    assert open_all(verifier, honest)[-1].credit > 0


# Line 1: a fresh activations key from the beacon


def test_commitment_is_due_while_its_key_is_fresh_and_its_openings_while_the_key_is_remembered(verifier, declared):
    late = multiplied(issue(verifier, 1000), declared[O_PROJ])
    on_time = multiplied(late.keys_message, declared[O_PROJ], seed=8)
    refused = verifier.commit(late.commit(), now=1000 + MAX_KEY_AGE_S + 1)
    assert refused.check == Check.FRESH_KEY and refused.reason.startswith("stale activations key")
    assert verifier.commit(on_time.commit(), now=1000 + MAX_KEY_AGE_S).accepted

    first, second, *_ = on_time.openings()
    issue(verifier, 1000 + MAX_KEY_AGE_S + OPENING_WINDOW_S)
    assert verifier.open(first).accepted
    issue(verifier, 1000 + 2 * (MAX_KEY_AGE_S + OPENING_WINDOW_S))
    assert verifier.commit(late.commit()).check == Check.FRESH_KEY
    # The next commitment makes the verifier forget what it kept for forgotten keys.
    other = multiplied(issue(verifier), declared[O_PROJ])
    verifier.commit(other.commit())
    assert verifier.open(second).reason == "unknown commitment"
    assert set(verifier._committed) == {other.keys.activations_key}


def test_key_that_the_beacon_did_not_issue_is_refused(verifier, declared):
    elsewhere = multiplied(issue(new_verifier({})), declared[O_PROJ])
    refused = verifier.commit(elsewhere.commit())
    assert refused.check == Check.FRESH_KEY and refused.reason.startswith("unknown activations key")


def test_key_issued_before_the_clock_stepped_back_is_refused(verifier, declared):
    prover = multiplied(issue(verifier, 3600), declared[O_PROJ])
    assert verifier.commit(prover.commit(), now=1800).check == Check.FRESH_KEY


# Line 2: declared weights


@pytest.mark.parametrize("plane", ["codes", "scales"])
def test_one_changed_weight_is_refused(verifier, declared, plane):
    # The tiles recompute, with the matrix the prover used. That matrix is not the declared one.
    planes = {"codes": declared[O_PROJ].codes.copy(), "scales": declared[O_PROJ].scales.copy()}
    planes[plane][100, 20] ^= 1
    prover = multiplied(issue(verifier), QuantizedMatrix(**planes))
    assert verifier.commit(prover.commit()).check == Check.DECLARED_WEIGHTS


def test_undeclared_shape_is_refused_without_hashing_a_matrix(verifier):
    prover = multiplied(issue(verifier), QuantizedMatrix.quantize(random_weights((192, K), 9)))
    refused = verifier.commit(prover.commit())
    assert refused.check == Check.DECLARED_WEIGHTS and "192 x 1024" in refused.reason
    assert not verifier.weights._names._values


def test_older_weights_key_is_accepted_while_it_is_listed(verifier, declared):
    issue(verifier, 0)
    prover = multiplied(issue(verifier, W_INTERVAL_S), declared[O_PROJ], key_age=1)
    assert len(prover.keys.weights_keys) == 2
    assert verifier.commit(prover.commit(), now=W_INTERVAL_S).accepted
    assert all(o.accepted for o in open_all(verifier, prover))


def test_weights_key_that_is_not_listed_is_refused(verifier, declared):
    expired = Keys.read(issue(verifier, 0)).weights_keys[0]
    issue(verifier, W_INTERVAL_S)
    now = 4 * W_INTERVAL_S
    keys = issue(verifier, now)
    # Upstream's library would still recompute tiles under the expired key.
    listed = [*keys["ancestor_headers"], base64.b64encode(expired.raw).decode()]
    assert len(set(listed)) == len(listed)
    with_expired = multiplied({**keys, "ancestor_headers": listed}, declared[O_PROJ], key_age=-1).commit()
    made_up, key = multiplied(keys, declared[O_PROJ]).commit(), WeightsKey.new(None, 0, os.urandom)
    made_up["claims"][0]["weights_key"] = base64.b64encode(key.raw).decode()
    for commitment in (with_expired, made_up):
        refused = verifier.commit(commitment, now=now)
        assert refused.check == Check.DECLARED_WEIGHTS and refused.reason.startswith("weights key is not one")


def test_tensor_parallel_shard_is_declared_and_the_whole_matrix_is_not(checkpoint, declared):
    verifier = new_verifier(checkpoint, tensor_parallel=2)
    gate, up = (checkpoint[f"model.layers.0.mlp.{part}_proj.weight"] for part in ("gate", "up"))
    held = QuantizedMatrix.quantize(np.concatenate([gate[64:], up[64:]]))
    assert verifier.commit(multiplied(issue(verifier), held).commit()).matrices == [f"{GATE_UP}, shard 2 of 2"]
    whole = verifier.commit(multiplied(issue(verifier), declared[GATE_UP]).commit())
    assert whole.check == Check.DECLARED_WEIGHTS


# Line 3: new work


def test_multiplication_is_committed_once_under_a_key(verifier, declared):
    keys, matrices = issue(verifier), (declared[O_PROJ], declared[GATE_UP])
    assert verifier.commit(multiplied(keys, *matrices).commit()).accepted
    # The same multiplication again: alone, and beside a new one.
    alone, beside = multiplied(keys, matrices[0]), multiplied(keys, matrices[0], declared[O_PROJ])
    for repeat in (alone, beside):
        assert verifier.commit(repeat.commit()).check == Check.NEW_WORK
    # Under the next key it is new work.
    assert verifier.commit(multiplied(issue(verifier, 10**9), matrices[0]).commit(), now=10**9).accepted


def test_multiplication_claimed_twice_in_one_commitment_is_refused(verifier, honest):
    commitment = honest.commit()
    commitment["claims"] *= 2
    assert verifier.commit(commitment).check == Check.NEW_WORK


def test_commitments_under_one_key_are_capped(verifier, declared, monkeypatch):
    monkeypatch.setattr(check, "MAX_COMMITMENTS_PER_KEY", 1)
    keys = issue(verifier)
    assert verifier.commit(multiplied(keys, declared[O_PROJ]).commit()).accepted
    refused = verifier.commit(multiplied(keys, declared[O_PROJ], seed=8).commit())
    assert refused.check == Check.TOO_MANY and "commitments under one key" in refused.reason


def test_multiplications_under_one_key_are_capped(verifier, declared, monkeypatch):
    monkeypatch.setattr(check, "MAX_CLAIMS_PER_KEY", 1)
    keys = issue(verifier)
    assert verifier.commit(multiplied(keys, declared[O_PROJ]).commit()).accepted
    refused = verifier.commit(multiplied(keys, declared[O_PROJ], seed=8).commit())
    assert refused.check == Check.TOO_MANY and "multiplications under one key" in refused.reason


# Lines 5 and 6: every picked tile recomputes to its committed hash


def test_made_up_tile_hash_is_refused(verifier, honest):
    honest.tile_hashes = [os.urandom(32) for _ in honest.tile_hashes]
    assert verifier.commit(honest.commit()).accepted
    for opened in open_all(verifier, honest):
        assert opened.credit is None
        assert opened.filtered or opened.reason == "the tile's hash is not the recomputed one"


def test_true_hash_that_was_not_committed_is_refused(verifier, honest):
    true = TileHashes(honest.tile_hashes)
    honest.tile_hashes = [os.urandom(32) for _ in honest.tile_hashes]
    assert verifier.commit(honest.commit()).accepted
    opening = honest.openings()[0]
    refused = verifier.open({**opening, **true.open(opening["tile"])})
    assert refused.check == Check.TILE_HASH and refused.reason == "the tile's hash is not the committed one"


def test_false_tile_that_every_pick_misses_costs_more_credit_than_it_claims(checkpoint, declared):
    # A prover may change a false hash and commit again until the picks miss its false tile.
    verifier = new_verifier(checkpoint, picks=400)
    prover = multiplied(issue(verifier), declared[O_PROJ], picks=400)
    for tries in range(1, 100_000):
        prover.tile_hashes[0] = os.urandom(32)
        commitment = prover.commit()
        if 0 not in prover.commitment.picks(400):
            break
    committed, opened = verifier.commit(commitment), open_all(verifier, prover)
    assert committed.accepted and all(o.accepted for o in opened)
    assert 0.8 * committed.work < opened[-1].credit < committed.work * (1 - 1 / TILES)


def _rows_next_to_a_rounding_boundary(count):
    """Rows whose mean square is below a boundary of upstream's rounding by less than a GPU's fp32 sums can tell."""
    boundary = (129.5 / 128) ** 2
    rows = np.random.default_rng(0).standard_normal((1 << 12, K), dtype=np.float32)
    rows *= np.sqrt(boundary / np.square(rows, dtype=np.float64).mean(axis=1, keepdims=True)).astype(np.float32)
    A = QuantizedMatrix.quantize(rows)
    codes, scales = A.codes.reshape(len(rows), -1, 8), A.scales
    squares = np.square(codes, dtype=np.float64).sum(axis=2) * A.planes()[1].to(torch.float64).numpy() ** 2
    chosen, gaps = [], []
    for row in range(count):
        # Another row's block of eight codes, in place of this row's, moves the sum closest to the boundary.
        gap = boundary - (squares[row].sum() - squares[row] + squares) / K
        other, block = np.unravel_index(np.where(gap > 0, gap, np.inf).argmin(), gap.shape)
        new_codes, new_scales = codes[row].copy(), scales[row].copy()
        new_codes[block], new_scales[block] = codes[other, block], scales[other, block]
        chosen.append((new_codes.reshape(-1), new_scales))
        gaps.append(gap[other, block])
    assert max(gaps) < 2**-24
    return chosen


def test_tile_that_the_gpu_rounds_otherwise_is_right_with_either_hash(verifier, declared):
    A = random_activations(M, K, seed=7)
    for row, (codes, scales) in zip((0, 17), _rows_next_to_a_rounding_boundary(2)):
        A.codes[row], A.scales[row] = codes, scales
    prover = Prover(issue(verifier), PICKS)
    prover.multiply(A, declared[O_PROJ])
    ((claim, product),) = prover.products.items()
    hashes = [product.open(*claim.corner(tile)).recompute_hashes(product.activations_key) for tile in range(TILES)]
    # Each of the four tiles in either row has a hash for each rounding, unless the filter ignores it.
    otherwise = [hashes[row // GPU_TILE.rows * (N // GPU_TILE.cols) + column] for row in (0, 17) for column in range(4)]
    assert all(len(each) > 1 for each in otherwise) and any(len(set(each)) > 1 for each in otherwise)
    assert sum(map(len, hashes)) < 1.6 * TILES
    # What a GPU commits to: its own rounding of the two rows, which the library alone would refuse.
    prover.tile_hashes = [each[-1] or FILTERED_HASH for each in hashes]
    committed, opened = verifier.commit(prover.commit()), open_all(verifier, prover)
    assert all(o.accepted for o in opened) and opened[-1].credit == pytest.approx(
        committed.work * (1 - unproven_share(sum(o.times_picked for o in opened if o.filtered), PICKS))
    )
    # Any other hash of such a tile is still wrong.
    prover = Prover(issue(verifier), PICKS)
    prover.multiply(A, declared[GATE_UP])
    prover.tile_hashes = [os.urandom(32) for _ in prover.tile_hashes]
    verifier.commit(prover.commit())
    assert not any(o.accepted for o in open_all(verifier, prover) if not o.filtered)


def test_wrong_tiles_can_be_set_to_lower_the_credit_and_void_nothing(checkpoint, declared):
    # A quarter of the tiles are false, and the credit falls below the work that was done.
    picks = 400
    verifier = new_verifier(checkpoint, picks=picks, wrong_tile_voids=False)
    prover = multiplied(issue(verifier), declared[O_PROJ], picks=picks)
    false = range(0, TILES, 4)
    for tile in false:
        prover.tile_hashes[tile] = os.urandom(32)
    committed, opened = verifier.commit(prover.commit()), open_all(verifier, prover)
    assert all(o.accepted for o in opened) and {o.tile for o in opened if o.filtered} >= {*false}
    assert 0.3 * committed.work < opened[-1].credit < 0.75 * committed.work
    # The hash still has to be the committed one.
    prover = multiplied(issue(verifier), declared[O_PROJ], picks=picks, seed=8)
    verifier.commit(prover.commit())
    refused = verifier.open({**prover.openings()[0], "tile_hashes": "00" * 1024})
    assert refused.reason == "the tile's hash is not the committed one"


def test_only_a_picked_tile_is_opened_and_only_once(verifier, honest):
    verifier.commit(honest.commit())
    picked = honest.openings()
    unpicked = next(tile for tile in range(TILES) if tile not in honest.commitment.picks(PICKS))
    assert verifier.open(honest.open(unpicked)).check == Check.PICKED_TILE
    other = {**picked[0], "opened_tile": honest.open((picked[0]["tile"] + 4) % TILES)["opened_tile"]}
    assert verifier.open(other).reason == "the opening shows another tile than the one picked"
    assert verifier.open(picked[0]).accepted
    assert verifier.open(picked[0]).check == Check.PICKED_TILE


def test_tile_opened_twice_at_once_counts_once(verifier, honest):
    name = verifier.commit(honest.commit()).commitment
    accepted, tile = verifier._picked_tile(name, honest.openings()[0]["tile"])
    verifier._take(accepted, tile, False)
    with pytest.raises(Rejection, match="already opened"):
        verifier._take(accepted, tile, False)


def _rebuilt(opened, **changed):
    plain = opened.plain
    parts = {name: getattr(plain, name) for name in ("ancestor_header", "common", "a", "b", "ancestor_chain")}
    parts |= {name: getattr(plain, name) for name in ("values_a", "values_b", "scales_a", "scales_b")}
    return OpenedTile(PlainProofV4(**{**parts, **changed}))


def test_opening_in_another_format_is_refused_before_its_tile_is_recomputed(verifier, declared, honest, monkeypatch):
    # The GPU type sets how upstream's library recomputes the tile, and the prover writes it.
    other_gpu = multiplied(honest.keys_message, declared[O_PROJ], format=replace(GPU_FORMAT, gpu_type=GpuType.B200))
    verifier.commit(honest.commit())
    opening = honest.openings()[0]
    claim, *corner = honest.commitment.tile(opening["tile"])
    opened = honest.products[claim].open(*corner)
    common, a, b = opened.plain.common, opened.plain.a, opened.plain.b
    other_gpu.commit()
    forged = {
        "gpu_type": other_gpu.open(opening["tile"])["opened_tile"],
        "noise_rank": _rebuilt(opened, common=CommonParams(common.k, 16, common.quant, common.device)).encode(),
        "weights_leaf": _rebuilt(opened, b=OperandParams(b.num_rows, HashId.Blake3Chunk512, b.tile_size)).encode(),
        "tile": _rebuilt(opened, a=OperandParams(a.num_rows, a.hash_id, 2 * a.tile_size)).encode(),
    }
    monkeypatch.setattr(OpenedTile, "recompute_hashes", lambda *_: pytest.fail("recomputed the tile"))
    for field, encoded in forged.items():
        refused = verifier.open({**opening, "opened_tile": encoded})
        assert refused.reason == f"format differs from the GPU's: {field}"


def test_output_layer_as_large_as_llamas_is_checked_like_any_matrix():
    # 128,256 tokens by 4,096: the largest matrix a verifier for Llama 3.1 8B holds.
    part = QuantizedMatrix.quantize(random_weights((256, 4096)))
    whole = QuantizedMatrix(np.tile(part.codes, (501, 1)), np.tile(part.scales, (501, 1)))
    whole.codes[-1] = part.codes[0]
    verifier = Verifier(IssuedKeys(new_issuer()), DeclaredWeights({"lm_head.weight": whole}), PICKS, MAX_KEY_AGE_S)
    keys = issue(verifier)
    product = NoisyProduct(Keys.read(keys), random_activations(4, 4096, seed=7), whole)
    claim = Claim(*product.shape, product.a_roots, product.b_roots, product.weights_key)
    assert (claim.n, claim.tiles) == (128256, 2004)
    # Hashing every tile would take minutes, so the test opens the last one, whichever tiles were picked.
    hashes = [bytes(32)] * claim.tiles
    last = product.open(0, 128256 - GPU_TILE.cols)
    hashes[-1] = last.recompute_hashes(product.activations_key)[0]
    committed_hashes = TileHashes(hashes)
    commitment = Commitment(product.activations_key, committed_hashes.root, (claim,))
    committed = verifier.commit({"keys": keys, **commitment.to_dict()})
    assert committed.accepted and committed.matrices == ["lm_head.weight"]
    accepted = verifier._accepted[committed.commitment]
    accepted.unopened[claim.tiles - 1] += 1
    opened = verifier.open(
        {
            "commitment": committed.commitment,
            "tile": claim.tiles - 1,
            "opened_tile": last.encode(),
            **committed_hashes.open(claim.tiles - 1),
        }
    )
    assert opened.accepted and opened.matrix == "lm_head.weight" and not opened.filtered


@pytest.mark.parametrize("leaf", [128, 256, 512])
def test_activations_hashed_in_smaller_leaves_earn_the_same_credit(verifier, declared, leaf):
    # The plugin hashes the activations of a smaller batch in smaller leaves. The last 32 rows are padding.
    batch = np.random.default_rng(7).standard_normal((M, K), dtype=np.float32)
    batch[32:] = 0
    prover = Prover(issue(verifier), PICKS)
    prover.multiply(
        QuantizedMatrix.quantize(batch), declared[O_PROJ], format=replace(GPU_FORMAT, activations_leaf=leaf)
    )
    committed, opened = verifier.commit(prover.commit()), open_all(verifier, prover)
    assert committed.accepted and all(o.accepted for o in opened)
    assert all(o.filtered for o in opened if prover.commitment.tile(o.tile)[1] >= 32)
    filtered = sum(o.times_picked for o in opened if o.filtered)
    assert 0 < filtered < PICKS
    assert opened[-1].credit == pytest.approx(committed.work * (1 - unproven_share(filtered, PICKS)))


def test_activations_leaf_size_that_the_tree_does_not_have_is_refused(verifier, honest):
    verifier.commit(honest.commit())
    opening = honest.openings()[0]
    claim, *corner = honest.commitment.tile(opening["tile"])
    opened = honest.products[claim].open(*corner)
    a = opened.plain.a
    forged = _rebuilt(opened, a=OperandParams(a.num_rows, HashId.Blake3Chunk512, a.tile_size))
    refused = verifier.open({**opening, "opened_tile": forged.encode()})
    assert refused.check == Check.TILE_HASH and refused.reason.startswith("the tile doesn't recompute")


def test_mixture_of_experts_tile_is_refused(verifier, honest):
    verifier.commit(honest.commit())
    opening, leaf = honest.openings()[0], HashId.Blake3Chunk1024
    claim, *corner = honest.commitment.tile(opening["tile"])
    witness = MoeWitness(0, [M], bytes(32), MerkleProof([bytes(1024)], [0], bytes(32), [], 1))
    moe = _rebuilt(honest.products[claim].open(*corner), moe=MoeParams(1, leaf, leaf), moe_witness=witness)
    refused = verifier.open({**opening, "opened_tile": moe.encode()})
    assert refused.reason == "mixture-of-experts tiles are not supported"


def test_changed_activation_is_refused(verifier, honest):
    verifier.commit(honest.commit())
    opening = honest.openings()[0]
    raw = bytearray(base64.b64decode(opening["opened_tile"]))
    # The first leaf of A's codes follows the format and shape, no newer keys, and the leaves' count and size.
    raw[8 + 136 + 8 + 16] ^= 1
    refused = verifier.open({**opening, "opened_tile": base64.b64encode(raw).decode()})
    assert refused.check == Check.TILE_HASH and refused.reason.startswith("the tile doesn't recompute")


# Line 7: the filter


def test_easy_tiles_earn_nothing_whatever_hash_the_prover_committed():
    # Every row of A and of B points the same way, so each sum is large and most products are too small to matter.
    direction = random_weights((1, K))
    verifier = new_verifier({O_PROJ: np.repeat(direction, N, axis=0)})
    easy = Prover(issue(verifier), PICKS)
    easy.multiply(QuantizedMatrix.quantize(np.repeat(direction, M, axis=0)), verifier.weights.matrices[O_PROJ])
    assert set(easy.tile_hashes) == {FILTERED_HASH}
    # A GPU hashes these tiles too, and commits to what it got.
    easy.tile_hashes = [os.urandom(32) for _ in easy.tile_hashes]
    assert verifier.commit(easy.commit()).accepted
    opened = open_all(verifier, easy)
    assert all(o.accepted and o.filtered for o in opened) and opened[-1].credit == 0


def test_rows_with_too_little_noise_earn_nothing_and_void_nothing():
    # One activation holds nearly all of each row, so the noise added to the row is too small.
    rows, k = 16, 14336
    down_proj = "model.layers.0.mlp.down_proj.weight"
    verifier, peaky = new_verifier({down_proj: random_weights((64, k))}), np.zeros((rows, k), dtype=np.float32)
    peaky[:, 5] = 1000
    peaky[:, 6:] = np.random.default_rng(7).standard_normal((rows, k - 6))
    quiet = Prover(issue(verifier), PICKS)
    quiet.multiply(QuantizedMatrix.quantize(peaky), verifier.weights.matrices[down_proj])
    assert set(quiet.tile_hashes) == {FILTERED_HASH}
    quiet.tile_hashes = [os.urandom(32) for _ in quiet.tile_hashes]
    assert verifier.commit(quiet.commit()).accepted
    opened = open_all(verifier, quiet)
    assert all(o.accepted and o.filtered for o in opened) and opened[-1].credit == 0


def test_padding_earns_nothing_and_the_rest_of_the_batch_is_credited(verifier, declared):
    # The plugin fills a batch of 32 rows up to 64 with zeros.
    batch = np.random.default_rng(7).standard_normal((M, K), dtype=np.float32)
    batch[32:] = 0
    padded = Prover(issue(verifier), PICKS)
    padded.multiply(QuantizedMatrix.quantize(batch), declared[O_PROJ])
    committed, opened = verifier.commit(padded.commit()), open_all(verifier, padded)
    assert all(o.accepted for o in opened)
    padding = [o for o in opened if padded.commitment.tile(o.tile)[1] >= 32]
    assert padding and all(o.filtered for o in padding)
    filtered = sum(o.times_picked for o in opened if o.filtered)
    assert opened[-1].credit == pytest.approx(committed.work * (1 - unproven_share(filtered, PICKS)))
    assert opened[-1].credit < committed.work * (1 - filtered / PICKS)


def test_single_row_earns_credit_for_its_tiles(verifier, declared):
    # One request's row takes a whole tile's four rows, and the other three are zeros.
    batch = np.zeros((GPU_TILE.rows, K), dtype=np.float32)
    batch[0] = np.random.default_rng(7).standard_normal(K, dtype=np.float32)
    single = Prover(issue(verifier), PICKS)
    single.multiply(QuantizedMatrix.quantize(batch), declared[O_PROJ])
    committed, opened = verifier.commit(single.commit()), open_all(verifier, single)
    assert all(o.accepted and not o.filtered for o in opened)
    assert opened[-1].credit == pytest.approx(committed.work * (1 - unproven_share(0, PICKS)))


def test_batch_of_padding_alone_earns_nothing(verifier, declared):
    padding = Prover(issue(verifier), PICKS)
    padding.multiply(QuantizedMatrix.quantize(np.zeros((M, K), dtype=np.float32)), declared[O_PROJ])
    verifier.commit(padding.commit())
    opened = open_all(verifier, padding)
    assert all(o.accepted and o.filtered for o in opened) and opened[-1].credit == 0


def test_padding_is_told_from_rows_that_share_its_leaves():
    # A row of 1,536 codes ends inside a leaf of 1,024 bytes.
    k, batch = 1536, np.ones((16, 1536), dtype=np.float32)
    batch[4:8] = 0
    batch[12:15] = 0
    B = QuantizedMatrix.quantize(random_weights((64, k)))
    product = NoisyProduct(new_issuer().issue(), QuantizedMatrix.quantize(batch), B)
    assert [product.open(row, 0).is_padding for row in (0, 4, 8, 12)] == [False, True, False, False]


# Requests that are no commitment or opening


@pytest.mark.parametrize("params", [None, [], {}, {"keys": None}, {"keys": {"incomplete_header_bytes": "AAAA"}}])
def test_malformed_keys_are_refused(verifier, params):
    assert verifier.commit(params).check in (Check.MALFORMED, Check.FRESH_KEY)


def test_malformed_commitment_is_refused(verifier, honest):
    commitment = honest.commit()
    claim = commitment["claims"][0]
    a_roots, b_roots = claim["a_roots"], claim["b_roots"]
    changes = [{"root": "zz"}, {"root": "00" * 31}, {"claims": []}, {"claims": [{"m": -1}]}, {"claims": 7}]
    changes += [{"claims": [{**claim, "n": 32}]}]
    changes += [{"claims": [{**claim, "a_roots": a_roots[:1], "b_roots": a_roots[1:] + b_roots}]}]
    for change in changes:
        refused = verifier.commit({**commitment, **change})
        assert refused.check == Check.MALFORMED and refused.reason.startswith("malformed commitment")


def test_malformed_opening_is_refused_without_building_a_weight_tree(verifier, honest, monkeypatch):
    verifier.commit(honest.commit())
    opening = honest.openings()[0]
    encoded = opening["opened_tile"]
    monkeypatch.setattr(verifier.weights, "tree", lambda *_: pytest.fail("built a weight tree"))
    for garbage in (None, 42, "", "!!", "AAAA", encoded[: len(encoded) // 2]):
        assert verifier.open({**opening, "opened_tile": garbage}).check == Check.MALFORMED
    for name in ("feed", [], {}, None):
        assert verifier.open({"commitment": name, "tile": 0}).check == Check.PICKED_TILE
    for params in (None, []):
        assert verifier.open(params).check == Check.MALFORMED


def test_malformed_path_is_refused(verifier, honest):
    verifier.commit(honest.commit())
    opening = honest.openings()[0]
    hashes, path = opening["tile_hashes"], opening["path"]
    for change in (
        {"path": None},
        {"path": ["zz"]},
        {"tile_hashes": None},
        {"tile_hashes": "zz"},
        {"tile_hashes": hashes[:-2]},
    ):
        assert verifier.open({**opening, **change}).check == Check.MALFORMED
    for change in ([], [*path, "00" * 32], ["00"]):
        assert verifier.open({**opening, "path": change}).check == Check.TILE_HASH


def test_panic_in_upstream_s_library_is_a_refusal(verifier, honest, monkeypatch):
    class PanicException(BaseException):
        pass

    def panic(*args):
        raise PanicException("index out of bounds")

    verifier.commit(honest.commit())
    monkeypatch.setattr("pouw.upstream.opened_tile.tile_hashes_v4", panic)
    refused = verifier.open(honest.openings()[0])
    assert refused.check == Check.TILE_HASH and refused.reason.endswith("upstream panicked: index out of bounds")


def test_long_reason_is_cut():
    assert len(Rejection(Check.TILE_HASH, "x" * 10_000).reason) == MAX_REASON_CHARS


def test_openings_checked_at_once_credit_the_commitment_once(verifier, honest):
    verifier.commit(honest.commit())
    verdicts = []
    threads = [
        threading.Thread(target=lambda opening=opening: verdicts.append(verifier.open(opening)))
        for opening in honest.openings()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert all(v.accepted for v in verdicts) and sum(v.credit is not None for v in verdicts) == 1
