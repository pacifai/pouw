"""CHECK on mixture-of-experts tiles: an honest prover earns its credit, and one that changes the routing doesn't.

B stacks the gate and up matrices of four experts, and the router sends each
row of A to two of them, so an expert's tiles take rows of A that needn't be neighbours.
"""

import base64
import os
from dataclasses import replace

import numpy as np
import pytest
from helpers import (
    EXPERTS_GATE_UP,
    EXPERTS_PER_ROW,
    O_PROJ,
    PICKS,
    K,
    M,
    chosen_routing,
    expert_weights,
    issue,
    multiplied,
    new_verifier,
    open_all,
    random_routing,
    random_weights,
)
from pearl_mining import MerkleProof, MoeWitness, PlainProofV4

from pouw.commitment import Claim, unproven_share
from pouw.prover import Prover, random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import EXPERT_FORMAT, GPU_FORMAT, GPU_TILE, Keys, NoisyProduct, OpenedTile, QuantizedMatrix
from pouw.verifier.check import Check

EXPERTS = 4
ROUTING = chosen_routing(EXPERTS)


@pytest.fixture(scope="module")
def checkpoint():
    return {O_PROJ: random_weights(seed=1), **expert_weights(EXPERTS)}


@pytest.fixture(scope="module")
def declared(checkpoint):
    return DeclaredWeights.quantize(checkpoint, experts_per_row=EXPERTS_PER_ROW).matrices


@pytest.fixture
def verifier(checkpoint):
    return new_verifier(checkpoint)


@pytest.fixture
def honest(verifier, declared):
    return multiplied(issue(verifier), declared[EXPERTS_GATE_UP], routing=ROUTING)


def _opened(prover, tile):
    claim, *corner = prover.commitment.tile(tile)
    return prover.products[claim].open(*corner)


def _claiming(keys, product):
    """A prover that claims a product with made-up tile hashes."""
    prover = Prover(keys, PICKS)
    claim = Claim(*product.shape, product.a_roots, product.b_roots, product.weights_key, product.routing)
    prover.products[claim] = product
    prover.tile_hashes = [os.urandom(32) for _ in range(claim.tiles)]
    return prover


# An honest prover


def test_honest_expert_commitment_is_credited_the_proven_share_of_its_work(verifier, honest, declared):
    assert any(len(rows) % GPU_TILE.rows for rows in ROUTING), "an expert should have rows that fill no tile"
    committed = verifier.commit(honest.commit())
    assert committed.accepted and committed.matrices == [EXPERTS_GATE_UP]
    expert_rows = declared[EXPERTS_GATE_UP].shape[0] // EXPERTS
    tiles = sum(len(rows) // GPU_TILE.rows for rows in ROUTING) * (expert_rows // GPU_TILE.cols)
    assert committed.tiles == tiles and committed.work == tiles * GPU_TILE.outputs * K

    opened = open_all(verifier, honest)
    assert all(o.accepted and o.matrix == EXPERTS_GATE_UP for o in opened)
    filtered = sum(o.times_picked for o in opened if o.filtered)
    assert opened[-1].credit == pytest.approx(committed.work * (1 - unproven_share(filtered, PICKS)))


def test_every_expert_s_tiles_recompute(honest):
    honest.commit()
    shown = {}
    for tile in range(honest.commitment.tiles):
        opened = _opened(honest, tile)
        assert opened.recompute_hash(honest.keys.activations_key) in (None, honest.tile_hashes[tile])
        rows, cols = opened.rows
        shown.setdefault(cols[0] // (honest.commitment.claims[0].n // EXPERTS), set()).update(rows)
    assert shown == {
        expert: set(rows[: len(rows) // GPU_TILE.rows * GPU_TILE.rows]) for expert, rows in enumerate(ROUTING)
    }


def test_expert_and_dense_layers_share_a_commitment(verifier, declared):
    prover = multiplied(issue(verifier), declared[O_PROJ])
    A = random_activations(M, K, 9)
    prover.multiply(A, declared[EXPERTS_GATE_UP], routing=chosen_routing(EXPERTS, A))
    committed, opened = verifier.commit(prover.commit()), open_all(verifier, prover)
    assert committed.matrices == [O_PROJ, EXPERTS_GATE_UP]
    assert all(o.accepted for o in opened) and {o.matrix for o in opened} == {O_PROJ, EXPERTS_GATE_UP}


def test_padding_that_was_routed_earns_nothing(verifier, declared):
    batch = np.random.default_rng(7).standard_normal((M, K), dtype=np.float32)
    batch[32:] = 0
    A = QuantizedMatrix.quantize(batch)
    # Beside its own rows, every expert takes half of the padding, which the router can't tell apart.
    routing = [
        [row for row in rows if row < 32] + list(range(32 + expert % 2, M, 2))
        for expert, rows in enumerate(chosen_routing(EXPERTS, A))
    ]
    prover = Prover(issue(verifier), PICKS)
    prover.multiply(A, declared[EXPERTS_GATE_UP], routing=routing)
    committed, opened = verifier.commit(prover.commit()), open_all(verifier, prover)
    assert all(o.accepted for o in opened)
    filtered = sum(o.times_picked for o in opened if o.filtered)
    assert 0 < filtered < PICKS
    assert opened[-1].credit == pytest.approx(committed.work * (1 - unproven_share(filtered, PICKS)))


# Lines 2 and 3: the declared experts, and new work


def test_experts_claimed_as_a_dense_matrix_and_a_dense_matrix_as_experts_are_refused(verifier, declared):
    keys = issue(verifier)
    dense = multiplied(keys, declared[EXPERTS_GATE_UP])
    experts = multiplied(keys, declared[O_PROJ], routing=ROUTING)
    pairs = multiplied(keys, declared[EXPERTS_GATE_UP], routing=random_routing(2))
    for prover, reason in ((dense, "stacks 4 experts, not 0"), (experts, "stacks 0 experts, not 4")):
        refused = verifier.commit(prover.commit())
        assert refused.check == Check.DECLARED_WEIGHTS and refused.reason.endswith(reason)
    assert verifier.commit(pairs.commit()).reason.endswith("stacks 4 experts, not 2")


def test_same_experts_out_of_order_are_not_the_declared_ones(verifier, declared):
    B = declared[EXPERTS_GATE_UP]
    order = np.roll(np.arange(B.shape[0]), B.shape[0] // EXPERTS)
    swapped = QuantizedMatrix(B.codes[order], B.scales[order], EXPERTS)
    refused = verifier.commit(multiplied(issue(verifier), swapped, routing=ROUTING).commit())
    assert refused.check == Check.DECLARED_WEIGHTS


def test_routing_is_committed_once_with_the_same_activations_and_another_routing_is_new_work(verifier, declared):
    keys, B = issue(verifier), declared[EXPERTS_GATE_UP]
    first, again = (multiplied(keys, B, routing=ROUTING) for _ in range(2))
    other = multiplied(keys, B, routing=random_routing(EXPERTS))
    # The routing enters the noise, so the other product was multiplied from the start.
    assert not set(first.tile_hashes) & set(other.tile_hashes)
    assert verifier.commit(first.commit()).accepted
    assert verifier.commit(again.commit()).check == Check.NEW_WORK
    assert verifier.commit(other.commit()).accepted


# The router's choice


def test_rows_sent_to_experts_that_the_router_did_not_choose_earn_nothing(verifier, declared):
    prover = multiplied(issue(verifier), declared[EXPERTS_GATE_UP], routing=random_routing(EXPERTS))
    assert verifier.commit(prover.commit()).accepted
    opened = open_all(verifier, prover)
    refused = [o for o in opened if not o.accepted]
    assert refused and all(o.check == Check.ROUTER for o in refused) and all(o.credit is None for o in opened)


def test_one_row_given_to_another_expert_is_refused_where_it_is_opened(verifier, declared):
    rows = [list(expert) for expert in ROUTING]
    router = verifier.weights.routers[EXPERTS_GATE_UP]
    behind = router.behind(random_activations(M, K, 7), 0)
    moved = int(behind.argmax())
    assert behind[moved] > 8 and moved not in rows[0]
    source = next(rows for rows in rows[1:] if moved in rows)
    source.remove(moved)
    rows[0] = sorted([*rows[0], moved])
    prover = multiplied(issue(verifier), declared[EXPERTS_GATE_UP], routing=rows)
    prover.commit()
    # Every pick is one of the tiles that hold the row.
    claim = prover.commitment.claims[0]
    per_row = claim.n // EXPERTS // GPU_TILE.cols
    held = rows[0].index(moved) // GPU_TILE.rows * per_row
    assert held + per_row <= claim.tiles, "the row should be in a whole tile"
    opened = _opened(prover, held)
    assert moved in opened.rows[0]
    assert not router.chooses(opened.activations, 0)
    others = _opened(prover, held - per_row if held else held + per_row)
    assert router.chooses(others.activations, 0)


def test_opening_shows_the_rows_of_activations(honest):
    honest.commit()
    A = random_activations(M, K, 7)
    for tile in (0, honest.commitment.tiles - 1):
        opened = _opened(honest, tile)
        rows = opened.rows[0]
        assert (opened.activations.codes == A.codes[rows]).all()
        assert (opened.activations.scales == A.scales[rows]).all()


# Lines 5 and 6: the picked tile, and its rows


def test_tile_of_another_expert_or_of_other_rows_is_refused(verifier, honest):
    verifier.commit(honest.commit())
    opening = honest.openings()[0]
    entry = honest.commitment.tile(opening["tile"])[1]
    # An opening leaves out its rows of B, so tiles that take the same rows of A have the same one.
    others = [tile for tile in range(honest.commitment.tiles) if honest.commitment.tile(tile)[1] != entry]
    for tile in others:
        refused = verifier.open({**opening, "opened_tile": honest.open(tile)["opened_tile"]})
        assert refused.reason == "the opening shows another tile than the one picked"


def test_opening_with_another_routing_than_the_claim_s_is_refused(verifier, honest, declared):
    # The same activations and as many rows for each expert, with one row given to the other expert of a pair.
    rows = [list(expert) for expert in ROUTING]
    here, there = (next(r for r in rows[a] if r not in rows[b]) for a, b in ((0, 1), (1, 0)))
    rows[0] = sorted({*rows[0], there} - {here})
    rows[1] = sorted({*rows[1], here} - {there})
    other = multiplied(honest.keys_message, declared[EXPERTS_GATE_UP], routing=rows)
    other.commit()
    verifier.commit(honest.commit())
    claims = honest.commitment.claims[0], other.commitment.claims[0]
    assert claims[0].a_roots == claims[1].a_roots and claims[0].routing.offsets == claims[1].routing.offsets
    for opening in honest.openings():
        refused = verifier.open({**opening, "opened_tile": other.open(opening["tile"])["opened_tile"]})
        assert refused.reason == "the opening shows another tile than the one picked"


def test_routing_table_changed_in_the_opening_is_refused(verifier, honest):
    # The opening keeps the claimed root, and lists the rows of the expert's first tile where the picked tile's are.
    verifier.commit(honest.commit())
    claim = honest.commitment.claims[0]
    opening = next(o for o in honest.openings() if honest.commitment.tile(o["tile"])[1] not in _first_entries(claim))
    _, entry, col = honest.commitment.tile(opening["tile"])
    first = claim.routing.entries(col // (claim.n // EXPERTS)).start
    witness = _opened(honest, opening["tile"]).plain.moe_witness
    decoy = honest.products[claim].open(first, col)
    leaves = [bytearray(leaf) for leaf in witness.routing.leaf_data]
    for i, row in enumerate(decoy.rows[0]):
        leaves[0][4 * (entry + i) : 4 * (entry + i + 1)] = row.to_bytes(4, "little")
    routing = MerkleProof(
        [bytes(leaf) for leaf in leaves],
        witness.routing.leaf_indices,
        witness.routing.root,
        witness.routing.siblings,
        witness.routing.total_leaves,
    )
    names = ("ancestor_header", "common", "a", "b", "ancestor_chain", "moe")
    names += ("values_a", "values_b", "scales_a", "scales_b")
    parts = {name: getattr(decoy.plain, name) for name in names}
    changed = MoeWitness(witness.w, witness.offsets, witness.offsets_root, routing)
    forged = OpenedTile(PlainProofV4(**parts, moe_witness=changed))
    refused = verifier.open({**opening, "opened_tile": forged.encode()})
    assert refused.check == Check.TILE_HASH and refused.reason.startswith("the tile doesn't recompute")


def _first_entries(claim):
    return {claim.routing.entries(expert).start for expert in range(claim.experts)}


def test_row_listed_twice_for_an_expert_is_refused(verifier, declared, monkeypatch):
    # The second tile would repeat the first one's rows, and its multiplications.
    monkeypatch.setattr("miner_base.block_submission._validate_routing_witness", lambda *_: None)
    keys, routing = issue(verifier), [list(range(4)) * 2] * EXPERTS
    product = NoisyProduct(Keys.read(keys), random_activations(M, K, 7), declared[EXPERTS_GATE_UP], routing=routing)
    prover = _claiming(keys, product)
    assert verifier.commit(prover.commit()).accepted
    for opened in open_all(verifier, prover):
        assert opened.check == Check.TILE_HASH and "strictly increasing" in opened.reason


def test_made_up_hash_of_an_expert_s_tile_is_refused(verifier, honest):
    honest.tile_hashes = [os.urandom(32) for _ in honest.tile_hashes]
    assert verifier.commit(honest.commit()).accepted
    for opened in open_all(verifier, honest):
        assert opened.credit is None
        assert opened.filtered or opened.reason == "the tile's hash is not the recomputed one"


def test_expert_tile_in_the_dense_format_is_refused(verifier, declared):
    product = multiplied(issue(verifier), declared[EXPERTS_GATE_UP], routing=ROUTING, format=GPU_FORMAT)
    verifier.commit(product.commit())
    assert verifier.open(product.openings()[0]).reason == "format differs from the GPU's: gpu_type"


def test_dense_tile_opened_for_an_expert_s_is_refused(verifier, honest, declared):
    verifier.commit(honest.commit())
    opening = honest.openings()[0]
    col = honest.commitment.tile(opening["tile"])[2]
    dense = NoisyProduct(honest.keys, random_activations(M, K, 7), declared[EXPERTS_GATE_UP], format=EXPERT_FORMAT)
    refused = verifier.open({**opening, "opened_tile": dense.open(0, col).encode()})
    assert refused.reason == "the opening shows another tile than the one picked"


def test_routing_that_the_opening_does_not_show_is_malformed(verifier, honest):
    verifier.commit(honest.commit())
    opening = honest.openings()[0]
    raw = base64.b64decode(opening["opened_tile"])
    assert verifier.open({**opening, "opened_tile": base64.b64encode(raw[:-40]).decode()}).check == Check.MALFORMED


def test_product_opens_the_rows_that_the_routing_lists(honest):
    honest.commit()
    claim = honest.commitment.claims[0]
    table = [row for rows in ROUTING for row in rows]
    for tile in (0, claim.tiles - 1):
        _, entry, col = honest.commitment.tile(tile)
        opened = _opened(honest, tile)
        assert opened.rows == (table[entry : entry + 4], list(range(col, col + 64)))
        assert opened.rows_of_a(entry, 4) == table[entry : entry + 4]
    assert replace(claim, routing=None).experts == 0
