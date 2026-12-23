"""Committed tiles: the prover commits to every tile's hash, and the commitment's hash picks the tiles to open."""

import json
import os
import threading
import time
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from miner_base.commitment import commit_planes
from safetensors.torch import save_file

from pouw.cli import main
from pouw.hash_tree import HashTree
from pouw.json_rpc import stop_server
from pouw.prover.cpu_prover import TileCommitter, prove, random_activations
from pouw.setup import declared_weights
from pouw.setup.declared_weights import DeclaredWeights
from pouw.setup.protocol_settings import ProtocolSettings
from pouw.upstream import (
    GPU_TILE,
    WEIGHTS_KEYS_PER_JOB,
    CommittedProduct,
    EncodedMatrix,
    JobHeader,
    Proof,
    Target,
    WeightsKey,
    WeightTree,
)
from pouw.verifier import commitments
from pouw.verifier.commitments import (
    GRINDING_BITS,
    NO_HASH,
    WITHOUT_WEIGHT_ROWS,
    Commitment,
    CommitmentCall,
    CommittedTilesVerifier,
    ProductClaim,
    picks_for,
)
from pouw.verifier.jobs import JobIssuer
from pouw.verifier.service import VerifierService
from pouw.verifier.summary import CommittedWork

K, M, WIN = 1024, 64, 1 / 4
TILES = (M // GPU_TILE.rows) * (256 // GPU_TILE.cols)
NAME = "model.layers.0.self_attn.o_proj.weight"
# Few enough that a commitment opens about a quarter of its tiles.
PICKS = 20


@pytest.fixture(scope="module")
def weights():
    return np.random.default_rng(1).standard_normal((256, K), dtype=np.float32) * 0.02


@pytest.fixture
def verifier(weights):
    issuer = JobIssuer(Target.for_win_probability(WIN, K), interval_s=60, max_age_s=60, weights_key_interval_s=300)
    return CommittedTilesVerifier(issuer, DeclaredWeights.encode({NAME: weights}), picks=PICKS)


class Direct:
    """Calls the verifier in process, and keeps the lines its service would log."""

    def __init__(self, verifier, now=None):
        self.verifier, self.now, self.log = verifier, now, []

    def call(self, method, params):
        verdict = (self.verifier.commit if method == CommitmentCall.COMMIT else self.verifier.open)(params, self.now)
        self.log.append(asdict(verdict))
        return asdict(verdict)

    def call_each(self, method, params):
        return [self.call(method, one) for one in params]


def _tiles(verifier, B, seed=7):
    """Every tile's proof and hash of one multiplication under the current job, and the claim that names it."""
    job = verifier.issuer.current()
    product = CommittedProduct(job.header, job.weights_keys, random_activations(M, K, seed=seed), B)
    proofs = [product.proof(row, col) for row, col in product.tile_corners()]
    hashes = [proof.tile_hash(job.header)[0] or NO_HASH for proof in proofs]
    claim = ProductClaim(*proofs[0].shape, proofs[0].activation_roots, proofs[0].weight_roots, proofs[0].weights_key)
    return job, proofs, hashes, claim


def _committed(verifier, B, leaves=None, seed=7, client=None, now=None):
    """A commitment to every tile of one multiplication: the client, the verdict, the proofs, and the tree."""
    job, proofs, hashes, claim = _tiles(verifier, B, seed)
    tree = HashTree(leaves or hashes)
    client = client or Direct(verifier, now)
    verdict = client.call(
        CommitmentCall.COMMIT,
        {"mining_job": job.message().to_dict(), "root": tree.root.hex(), "products": [claim.to_dict()]},
    )
    picked = sorted(set(Commitment(job.header, tree.root, (claim,)).picks(PICKS)))
    return client, {**verdict, "picked": picked}, proofs, tree


def _open(client, verdict, proofs, tree, index, proof=None, leaf=None):
    params = {
        "commitment": verdict["commitment"],
        "index": index,
        "plain_proof": (proof or proofs[index]).encode(),
        "path": [sibling.hex() for sibling in tree.path(index)],
    }
    if leaf is not None:
        params["leaf"] = leaf.hex()
    return client.call(CommitmentCall.OPEN, params)


def _open_all(client, verdict, proofs, tree):
    return [_open(client, verdict, proofs, tree, index) for index in verdict["picked"]]


def test_every_pick_opened_credits_the_committed_work_less_what_picks_could_hide(verifier):
    client = Direct(verifier)
    job = verifier.issuer.current().message().to_dict()
    B = verifier.weights.matrices[NAME]
    result = TileCommitter(client, job, PICKS).prove(random_activations(M, K, seed=7), B)
    assert result["committed"] and result["tiles"] == TILES
    assert 0 < result["picked"] == result["opened"] < TILES
    commit = client.log[0]
    assert commit["work"] == TILES * GPU_TILE.outputs * K and commit["weights"] == [NAME]

    work = CommittedWork(client.log)
    without_hash = work.bad_draws[commit["commitment"]]
    assert sum(opening["draws"] for opening in client.log[1:]) == commit["picks"] == PICKS
    assert work.credited() == pytest.approx(commit["work"] * (1 - CommittedWork.bad_share(without_hash, PICKS)))
    assert 0 < work.credited() < commit["work"]
    assert "fully opened: 1" in work.summary()

    # Lines that answer none of the log's commitments leave its credit alone.
    for name in ("feed", [], {}, None):
        assert client.call(CommitmentCall.OPEN, {"commitment": name, "index": 0})["commitment"] is None
    client.log.append(asdict(verifier.check("", job)))
    assert CommittedWork(client.log).credited() == work.credited()


def test_picks_follow_from_the_job_the_root_and_the_claims(verifier):
    B = verifier.weights.matrices[NAME]
    job, _, hashes, claim = _tiles(verifier, B)
    commitment = Commitment(job.header, HashTree(hashes).root, (claim,))
    verdict = _committed(verifier, B)[1]
    assert verdict["commitment"] == commitment.digest().hex() and verdict["picks"] == PICKS
    assert len(commitment.picks(PICKS)) == PICKS and all(0 <= tile < TILES for tile in commitment.picks(PICKS))
    other_root = Commitment(job.header, HashTree(hashes[::-1]).root, (claim,))
    other_claim = Commitment(job.header, commitment.root, (replace(claim, m=M + 4),))
    assert len({tuple(c.picks(PICKS)) for c in (commitment, other_root, other_claim)}) == 3


def test_a_tile_is_picked_as_often_as_its_share_of_the_work():
    key, roots = WeightsKey(bytes(108)), (bytes(32), bytes(32))
    narrow, wide = ProductClaim(M, 256, K, roots, roots, key), ProductClaim(M, 256, 4 * K, roots, roots, key)
    commitment = Commitment(JobHeader(bytes(76)), bytes(32), (narrow, wide))
    picks = commitment.picks(4000)
    assert all(0 <= tile < narrow.tiles + wide.tiles for tile in picks)
    assert sum(tile >= narrow.tiles for tile in picks) / len(picks) == pytest.approx(0.8, abs=0.03)
    assert commitment.tile(narrow.tiles) == (wide, 0, 0)


def test_default_hidden_share_takes_the_picks_the_decision_record_lists():
    assert [picks_for(share) for share in (0.05, ProtocolSettings().max_hidden_share, 0.001)] == [865, 4414, 44340]


def test_more_picks_leave_less_false_work_hidden_from_a_prover_with_two_to_the_grinding_bits_tries():
    for picks, hidden in ((PICKS, 0.891), (460, 0.092), (4414, 0.01), (44_340, 0.001)):
        assert (1 - hidden) ** picks == pytest.approx(2.0**-GRINDING_BITS, rel=0.2)
        assert CommittedWork.bad_share(0, picks) == pytest.approx(hidden, rel=0.01)
    assert CommittedWork.bad_share(44, 4414) == pytest.approx(0.0307, abs=0.0005)
    assert CommittedWork.bad_share(PICKS, PICKS) == 1


def test_false_hash_fails_its_pick_and_credits_nothing(verifier):
    client, verdict, proofs, tree = _committed(verifier, verifier.weights.matrices[NAME], [os.urandom(32)] * TILES)
    assert verdict["accepted"] and verdict["picks"]
    result = _open(client, verdict, proofs, tree, verdict["picked"][0])
    assert not result["accepted"]
    assert result["check"] == "committed_tiles" and result["reason"] == "the tile's hash is not the committed one"
    assert CommittedWork(client.log).credited() == 0


def test_commitment_retried_until_its_picks_miss_the_false_tiles_passes_and_earns_less_than_it_did(verifier):
    B = verifier.weights.matrices[NAME]
    job, proofs, hashes, claim = _tiles(verifier, B)
    false = set(range(TILES // 4))
    for tries in range(1, 100_000):
        leaves = [os.urandom(32) if i in false else leaf for i, leaf in enumerate(hashes)]
        if not false & set(Commitment(job.header, HashTree(leaves).root, (claim,)).picks(PICKS)):
            break
    assert tries > 1
    client, verdict, proofs, tree = _committed(verifier, B, leaves)
    assert all(opening["accepted"] for opening in _open_all(client, verdict, proofs, tree))
    assert 0 < CommittedWork(client.log).credited() < verdict["work"] * (1 - len(false) / TILES)


def test_tile_without_a_hash_opens_against_any_committed_leaf_and_earns_nothing(verifier, monkeypatch):
    B = verifier.weights.matrices[NAME]
    job, proofs, hashes, claim = _tiles(verifier, B)
    made_up = [os.urandom(32) for _ in hashes]
    monkeypatch.setattr(Proof, "tile_hash", lambda self, header: (None, ""))
    client, verdict, proofs, tree = _committed(verifier, B, leaves=made_up)
    first, second = verdict["picked"][:2]
    assert _open(client, verdict, proofs, tree, first)["reason"] == "the tile's hash is not the committed one"
    opened = _open(client, verdict, proofs, tree, first, leaf=made_up[first])
    assert opened["accepted"] and opened["hashed"] is False
    monkeypatch.undo()
    refused = _open(client, verdict, proofs, tree, second, leaf=made_up[second])
    assert refused["reason"] == "the tile's hash is not the committed one"


def test_unopened_pick_credits_nothing_for_its_commitment_alone(verifier):
    B = verifier.weights.matrices[NAME]
    client, verdict, proofs, tree = _committed(verifier, B)
    for index in verdict["picked"][1:]:
        assert _open(client, verdict, proofs, tree, index)["accepted"]
    assert CommittedWork(client.log).credited() == 0
    _, other, proofs, tree = _committed(verifier, B, seed=8, client=client)
    assert _open_all(client, other, proofs, tree)[-1]["completes"]
    work = CommittedWork(client.log)
    assert work.credited() == work.credit(other["commitment"]) > 0 and work.complete == {other["commitment"]}


def test_only_a_picked_tile_is_taken_and_only_once(verifier):
    client, verdict, proofs, tree = _committed(verifier, verifier.weights.matrices[NAME])
    unpicked = next(i for i in range(TILES) if i not in verdict["picked"])
    assert _open(client, verdict, proofs, tree, unpicked)["check"] == "committed_tiles"
    picked = verdict["picked"][0]
    other = _open(client, verdict, proofs, tree, picked, proof=proofs[unpicked])
    assert other["reason"] == "proof is of another tile than the one picked"
    assert _open(client, verdict, proofs, tree, picked)["accepted"]
    assert not _open(client, verdict, proofs, tree, picked)["accepted"]
    _open_all(client, verdict, proofs, tree)
    assert CommittedWork(client.log).credited() > 0


def test_opening_without_its_weight_rows_gets_them_from_the_declared_matrix(verifier):
    B = verifier.weights.matrices[NAME]
    client, verdict, proofs, tree = _committed(verifier, B)
    whole, light = verdict["picked"][:2]
    # A tile of other rows of A: tiles of the same rows differ only in the weight rows, which the verifier supplies.
    bare = next(i for i in verdict["picked"][2:] if proofs[i].rows != proofs[light].rows)
    assert _open(client, verdict, proofs, tree, whole)["accepted"]

    def open_without_weight_rows(index, encoded):
        path = [sibling.hex() for sibling in tree.path(index)]
        params = {"commitment": verdict["commitment"], "index": index, WITHOUT_WEIGHT_ROWS: encoded, "path": path}
        return client.call(CommitmentCall.OPEN, params)

    encoded = proofs[light].encode_without_weight_rows()
    assert len(encoded) < len(proofs[light].encode()) / 10
    for garbage in ("", "AAAA", encoded[: len(encoded) // 2], proofs[light].encode()[:400], 7):
        result = open_without_weight_rows(light, garbage)
        assert not result["accepted"] and result["check"] == "valid_proof"
    other = open_without_weight_rows(light, proofs[bare].encode_without_weight_rows())
    assert other["reason"] == "proof is of another tile than the one picked"
    assert open_without_weight_rows(light, encoded)["accepted"]
    # The rows come from the declared matrix whatever the opening carries, so a whole proof serves too.
    assert open_without_weight_rows(bare, proofs[bare].encode())["accepted"]


def test_opening_that_is_no_proof_builds_no_weight_tree(verifier, monkeypatch):
    client, verdict, proofs, tree = _committed(verifier, verifier.weights.matrices[NAME])
    monkeypatch.setattr(verifier.weights, "tree", lambda key, name: pytest.fail("built a weight tree"))
    for garbage in ("", "AAAA"):
        params = {"commitment": verdict["commitment"], "index": verdict["picked"][0], WITHOUT_WEIGHT_ROWS: garbage}
        assert client.call(CommitmentCall.OPEN, params)["check"] == "valid_proof"


def test_weight_rows_left_out_of_a_proof_come_back_byte_for_byte(verifier):
    job, proofs, _, claim = _tiles(verifier, verifier.weights.matrices[NAME])
    tree = WeightTree(verifier.weights.matrices[NAME], claim.weights_key)
    for index in (0, TILES - 1):
        _, _, col = Commitment(job.header, bytes(32), (claim,)).tile(index)
        encoded = proofs[index].encode_without_weight_rows()
        restored = Proof.decode_with_weight_rows(encoded, lambda: tree, range(col, col + GPU_TILE.cols))
        assert restored.encode() == proofs[index].encode()
        with pytest.raises(ValueError):
            Proof.decode(encoded)


def test_weight_trees_are_kept_for_the_keys_live_jobs_list(verifier):
    weights, keys = verifier.weights, [WeightsKey(bytes([i]) * 108) for i in range(WEIGHTS_KEYS_PER_JOB + 2)]
    first = weights.tree(keys[0], NAME)
    assert weights.tree(keys[0], NAME) is first
    for key in keys[1:]:
        weights.tree(key, NAME)
    assert len(weights._trees) == WEIGHTS_KEYS_PER_JOB + 1 and keys[0] not in weights._trees


def test_weight_tree_asked_for_by_many_threads_is_built_once(verifier, monkeypatch):
    built = []
    monkeypatch.setattr(declared_weights, "WeightTree", lambda matrix, key: built.append(key) or time.sleep(0.05))
    key = WeightsKey(bytes(108))
    threads = [threading.Thread(target=verifier.weights.tree, args=(key, NAME)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert built == [key]


@pytest.mark.parametrize("shape", [(3, 96), (1, 1024), (2, 1024), (5, 1000), (64, 1024), (129, 2048)])
def test_tree_of_hashes_opens_rows_as_upstream_s_tree_does(shape):
    rng, key = np.random.default_rng(shape[0]), WeightsKey(bytes(108))
    codes = rng.integers(-128, 128, shape, dtype=np.int8)
    scales = rng.integers(0, 1 << 16, (shape[0], shape[1] // 8), dtype=np.uint16)
    matrix = EncodedMatrix(codes, scales)
    ours = WeightTree(matrix, key)
    theirs = commit_planes(matrix.planes(), key.merkle_key, 1024)
    for rows in (range(1), range(shape[0] - 1, shape[0]), range(shape[0])):
        for mine, upstream in zip(ours.open(rows), theirs.open(list(rows))):
            proof = upstream.proof
            assert mine.root == bytes(proof.root) and mine.total_leaves == proof.total_leaves
            assert mine.leaf_indices == tuple(proof.leaf_indices)
            assert mine.leaves == tuple(bytes(leaf) for leaf in proof.leaf_data)
            assert mine.siblings == tuple(bytes(sibling) for sibling in proof.siblings)


def test_tiles_are_counted_and_placed_without_listing_them():
    key = WeightsKey(bytes(108))
    ragged = ProductClaim(66, 200, K, (b"", b""), (b"", b""), key)
    assert [ragged.corner(i) for i in range(ragged.tiles)] == GPU_TILE.corners(66, 200)
    huge = ProductClaim(1 << 24, 28672, 4096, (b"", b""), (b"", b""), key)
    assert huge.tiles == (1 << 22) * 448 and huge.corner(huge.tiles - 1) == ((1 << 24) - 4, 28672 - 64)


def test_commitment_of_too_many_tiles_is_refused(verifier, monkeypatch):
    monkeypatch.setattr(commitments, "MAX_TILES", TILES - 1)
    verdict = _committed(verifier, verifier.weights.matrices[NAME])[1]
    assert not verdict["accepted"] and "tiles in one commitment" in verdict["reason"]


def test_commitment_is_due_within_the_maximum_job_age_and_openings_while_the_job_is_kept(verifier):
    issuer, B = verifier.issuer, verifier.weights.matrices[NAME]
    issued = issuer.current().issued_at
    late = _committed(verifier, B, now=issued + issuer.max_age_s + 1)[1]
    assert not late["accepted"] and late["check"] == "on_time"
    client, verdict, proofs, tree = _committed(verifier, B, now=issued + issuer.max_age_s)
    first, second = verdict["picked"][:2]
    client.now = issued + issuer.keep_s
    assert _open(client, verdict, proofs, tree, first)["accepted"]
    client.now = issued + issuer.keep_s + 1
    result = _open(client, verdict, proofs, tree, second)
    assert not result["accepted"] and result["check"] == "on_time"


def test_a_multiplication_is_committed_once_per_job(verifier):
    B = verifier.weights.matrices[NAME]
    assert _committed(verifier, B)[1]["accepted"]
    again = _committed(verifier, B)[1]
    assert not again["accepted"] and again["check"] == "new_tile"


def test_other_weights_are_refused_at_the_commitment(verifier):
    honest = verifier.weights.matrices[NAME]
    codes = honest.codes.copy()
    codes[0, 0] ^= 1
    verdict = _committed(verifier, EncodedMatrix(codes, honest.scales))[1]
    assert not verdict["accepted"] and verdict["check"] == "declared_weights" and not verdict["picks"]


def test_commitments_under_one_job_are_capped(verifier, monkeypatch):
    monkeypatch.setattr(commitments, "MAX_COMMITMENTS_PER_JOB", 1)
    B = verifier.weights.matrices[NAME]
    client = _committed(verifier, B)[0]
    verdict = _committed(verifier, B, seed=8, client=client)[1]
    assert not verdict["accepted"] and "commitments under one job" in verdict["reason"]


def test_multiplications_under_one_job_are_capped(verifier, monkeypatch):
    monkeypatch.setattr(commitments, "MAX_PRODUCTS_PER_JOB", 1)
    B = verifier.weights.matrices[NAME]
    client = _committed(verifier, B)[0]
    verdict = _committed(verifier, B, seed=8, client=client)[1]
    assert not verdict["accepted"] and "multiplications under one job" in verdict["reason"]


def test_tiles_and_draws_fall_in_the_right_multiplication():
    job = JobIssuer(
        Target.for_win_probability(WIN, K), interval_s=60, max_age_s=60, weights_key_interval_s=300
    ).current()
    key, roots = job.weights_keys[0], (bytes(32), bytes(32))
    products = tuple(ProductClaim(m, 64 * n, k, roots, roots, key) for m, n, k in ((4, 1, K), (8, 3, 2 * K), (4, 2, K)))
    commitment = Commitment(job.header, bytes(32), products)
    assert [commitment.tile(i)[0] for i in range(commitment.tiles)] == [p for p in products for _ in range(p.tiles)]
    assert commitment.tile(1)[1:] == (0, 0) and commitment.tile(6)[1:] == (4, 128)
    firsts = [0, products[0].work, products[0].work + products[1].work]
    assert [commitment._tile_of(w) for w in firsts] == [0, 1, 7]
    assert commitment._tile_of(commitment.work - 1) == commitment.tiles - 1


def test_multiplication_with_no_whole_tile_is_refused(weights):
    issuer = JobIssuer(Target.for_win_probability(WIN, K), interval_s=60, max_age_s=60, weights_key_interval_s=300)
    verifier = CommittedTilesVerifier(issuer, DeclaredWeights.encode({NAME: weights[:32]}), picks=PICKS)
    job = issuer.current()
    claim = ProductClaim(M, 32, K, (bytes(32), bytes(32)), (bytes(32), bytes(32)), job.weights_keys[0])
    verdict = verifier.commit({"mining_job": job.message().to_dict(), "root": "00" * 32, "products": [claim.to_dict()]})
    assert not verdict.accepted and verdict.reason == "a multiplication with no whole tile"


@pytest.mark.parametrize("params", [None, {}, {"root": "zz"}, {"root": "00" * 32, "products": [{"m": -1}]}])
def test_malformed_commitment_is_refused(verifier, params):
    job = verifier.issuer.current().message().to_dict()
    verdict = verifier.commit(params and {"mining_job": job, **params})
    assert not verdict.accepted and verdict.check in ("issued_job", "committed_tiles")


def test_claim_whose_roots_are_not_two_for_each_matrix_is_refused(verifier):
    job, _, hashes, claim = _tiles(verifier, verifier.weights.matrices[NAME])
    uneven = {
        **claim.to_dict(),
        "a_roots": [claim.a_roots[0].hex()],
        "b_roots": [r.hex() for r in claim.a_roots[1:] + claim.b_roots],
    }
    params = {"mining_job": job.message().to_dict(), "root": HashTree(hashes).root.hex(), "products": [uneven]}
    verdict = verifier.commit(params)
    assert not verdict.accepted and verdict.check == "committed_tiles"


def test_winning_proof_is_refused_when_tiles_are_committed(verifier):
    job = verifier.issuer.current()
    proof, _ = prove(job.header, job.weights_keys, random_activations(M, K, seed=7), verifier.weights.matrices[NAME])
    verdict = verifier.check(proof.encode(), job.message().to_dict())
    assert not verdict.accepted and "commit" in verdict.reason


def test_cpu_prover_commits_over_the_socket(verifier, weights, tmp_path, capsys):
    file, settings = tmp_path / "w.safetensors", tmp_path / "settings.toml"
    save_file({NAME: torch.from_numpy(weights).to(torch.bfloat16)}, str(file))
    settings.write_text("max_hidden_share = 0.9\n")
    assert picks_for(0.9) == PICKS
    sock, log = str(tmp_path / "gw.sock"), tmp_path / "log.jsonl"
    prove_once = ["prove", "--weights", str(file), "--matrix", NAME, "--socket", sock, "--proofs", "1", "--m", str(M)]
    server = VerifierService(verifier, log).start(sock)
    try:
        main(prove_once)
        main([*prove_once, "--commit-tiles", "--settings", str(settings)])
    finally:
        stop_server(server)
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{"')]
    refused = next(line for line in printed if "proof" in line)
    committed = next(line for line in printed if "multiplication" in line)
    assert refused["accepted"] is False and "commit" in refused["reason"]
    assert committed["committed"] and 0 < committed["opened"] == committed["picked"]
    main(["summarize", str(log)])
    assert "credited multiply-adds" in capsys.readouterr().out
