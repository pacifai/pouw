"""Committed tiles: the prover commits to every tile's hash, and the verifier picks the tiles to prove."""

import json
import os
from dataclasses import asdict

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from pouw.cli import main
from pouw.hash_tree import HashTree
from pouw.json_rpc import stop_server
from pouw.prover.cpu_prover import TileCommitter, prove, random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import GPU_TILE, CommittedProduct, EncodedMatrix, Target, WeightsKey
from pouw.verifier import commitments
from pouw.verifier.commitments import NO_HASH, CommitmentCall, CommittedTilesVerifier, ProductClaim
from pouw.verifier.jobs import JobIssuer
from pouw.verifier.service import VerifierService
from pouw.verifier.summary import CONFIDENCE, CommittedWork

K, M, WIN = 1024, 64, 1 / 4
TILES = (M // GPU_TILE.rows) * (256 // GPU_TILE.cols)
NAME = "model.layers.0.self_attn.o_proj.weight"


@pytest.fixture(scope="module")
def weights():
    return np.random.default_rng(1).standard_normal((256, K), dtype=np.float32) * 0.02


@pytest.fixture
def verifier(weights):
    issuer = JobIssuer(Target.for_win_probability(WIN, K), interval_s=60, max_age_s=60, weights_key_interval_s=300)
    return CommittedTilesVerifier(issuer, DeclaredWeights.encode({NAME: weights}))


class Direct:
    """Calls the verifier in process, and keeps the lines its service would log."""

    def __init__(self, verifier, now=None):
        self.verifier, self.now, self.log = verifier, now, []

    def call(self, method, params):
        verdict = (self.verifier.commit if method == CommitmentCall.COMMIT else self.verifier.reveal)(params, self.now)
        self.log.append(asdict(verdict))
        return asdict(verdict)


def _committed(verifier, B, leaf=None, A=None):
    """A commitment to every tile of one multiplication: the client, the answer, the proofs, and the tree."""
    job = verifier.issuer.current()
    A = random_activations(M, K, seed=7) if A is None else A
    product = CommittedProduct(job.header, job.weights_keys, A, B)
    proofs = [product.proof(row, col) for row, col in product.tile_corners()]
    tree = HashTree([leaf or proof.tile_hash(job.header)[0] or NO_HASH for proof in proofs])
    claim = ProductClaim(*proofs[0].shape, proofs[0].activation_roots, proofs[0].weight_roots, proofs[0].weights_key)
    client = Direct(verifier)
    answer = client.call(
        CommitmentCall.COMMIT,
        {"mining_job": job.message().to_dict(), "root": tree.root.hex(), "products": [claim.to_dict()]},
    )
    return client, answer, proofs, tree


def _reveal(client, answer, proofs, tree, index, proof=None):
    params = {
        "commitment": answer["commitment"],
        "index": index,
        "plain_proof": (proof or proofs[index]).encode(),
        "path": [sibling.hex() for sibling in tree.path(index)],
    }
    return client.call(CommitmentCall.REVEAL, params)


def test_every_pick_proven_credits_the_committed_work_less_an_allowance(verifier):
    client = Direct(verifier)
    job = verifier.issuer.current().message().to_dict()
    B = verifier.weights.matrices[NAME]
    result = TileCommitter(client, job).prove(random_activations(M, K, seed=7), B)
    assert result["committed"] and result["tiles"] == TILES
    assert 0 < result["picks"] == result["proven"] < TILES
    commit = client.log[0]
    assert commit["work"] == TILES * GPU_TILE.outputs * K and commit["weights"] == [NAME]

    work = CommittedWork(client.log)
    allowance = np.log(1 / (1 - CONFIDENCE)) / result["picks"]
    assert work.credited() == pytest.approx(commit["work"] * max(0, 1 - allowance))
    assert "unproven: 0" in work.summary()

    # Lines that answer none of the log's commitments leave its credit alone.
    client.call(CommitmentCall.REVEAL, {"commitment": "feed", "index": 0})
    client.log.append(asdict(verifier.check("", job)))
    assert CommittedWork(client.log).credited() == work.credited()


def test_picks_differ_between_commitments(verifier):
    B = verifier.weights.matrices[NAME]
    picks = [tuple(_committed(verifier, B, A=random_activations(M, K, seed))[1]["picks"]) for seed in range(4)]
    assert len(set(picks)) > 1


def test_false_hash_fails_its_pick_and_credits_nothing(verifier):
    client, answer, proofs, tree = _committed(verifier, verifier.weights.matrices[NAME], leaf=os.urandom(32))
    assert answer["accepted"] and answer["picks"]
    result = _reveal(client, answer, proofs, tree, answer["picks"][0])
    assert not result["accepted"]
    assert result["check"] == "committed_tiles" and result["reason"] == "the tile's hash is not the committed one"
    assert CommittedWork(client.log).credited() == 0


def test_unproven_pick_credits_nothing(verifier):
    client, answer, proofs, tree = _committed(verifier, verifier.weights.matrices[NAME])
    for index in answer["picks"][1:]:
        assert _reveal(client, answer, proofs, tree, index)["accepted"]
    assert CommittedWork(client.log).credited() == 0


def test_only_a_picked_tile_is_taken_and_only_once(verifier):
    client, answer, proofs, tree = _committed(verifier, verifier.weights.matrices[NAME])
    unpicked = next(i for i in range(TILES) if i not in answer["picks"])
    assert _reveal(client, answer, proofs, tree, unpicked)["check"] == "committed_tiles"
    picked = answer["picks"][0]
    other = _reveal(client, answer, proofs, tree, picked, proof=proofs[unpicked])
    assert other["reason"] == "proof is of another tile than the one picked"
    assert _reveal(client, answer, proofs, tree, picked)["accepted"]
    assert not _reveal(client, answer, proofs, tree, picked)["accepted"]
    for index in answer["picks"][1:]:
        _reveal(client, answer, proofs, tree, index)
    assert CommittedWork(client.log).credited() > 0


def test_tiles_are_counted_and_placed_without_listing_them():
    key = WeightsKey(bytes(108))
    ragged = ProductClaim(66, 200, K, (b"", b""), (b"", b""), key)
    assert [ragged.corner(i) for i in range(ragged.tiles)] == GPU_TILE.corners(66, 200)
    huge = ProductClaim(1 << 24, 28672, 4096, (b"", b""), (b"", b""), key)
    assert huge.tiles == (1 << 22) * 448 and huge.corner(huge.tiles - 1) == ((1 << 24) - 4, 28672 - 64)


def test_commitment_of_too_many_tiles_is_refused(verifier, monkeypatch):
    monkeypatch.setattr(commitments, "MAX_TILES", TILES - 1)
    answer = _committed(verifier, verifier.weights.matrices[NAME])[1]
    assert not answer["accepted"] and "tiles in one commitment" in answer["reason"]


def test_late_proof_of_a_pick_is_rejected(verifier):
    client, answer, proofs, tree = _committed(verifier, verifier.weights.matrices[NAME])
    client.now = verifier.issuer.current().issued_at + 2 * verifier.issuer.max_age_s + 1
    result = _reveal(client, answer, proofs, tree, answer["picks"][0])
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
    answer = _committed(verifier, EncodedMatrix(codes, honest.scales))[1]
    assert not answer["accepted"] and answer["check"] == "declared_weights" and not answer["picks"]


@pytest.mark.parametrize("params", [None, {}, {"root": "zz"}, {"root": "00" * 32, "products": [{"m": -1}]}])
def test_malformed_commitment_is_refused(verifier, params):
    job = verifier.issuer.current().message().to_dict()
    verdict = verifier.commit(params and {"mining_job": job, **params})
    assert not verdict.accepted and verdict.check in ("issued_job", "committed_tiles")


def test_winning_proof_is_refused_when_the_verifier_picks(verifier):
    job = verifier.issuer.current()
    proof, _ = prove(job.header, job.weights_keys, random_activations(M, K, seed=7), verifier.weights.matrices[NAME])
    verdict = verifier.check(proof.encode(), job.message().to_dict())
    assert not verdict.accepted and "commit" in verdict.reason


def test_cpu_prover_commits_over_the_socket(verifier, weights, tmp_path, capsys):
    file = tmp_path / "w.safetensors"
    save_file({NAME: torch.from_numpy(weights).to(torch.bfloat16)}, str(file))
    sock, log = str(tmp_path / "gw.sock"), tmp_path / "log.jsonl"
    server = VerifierService(verifier, log).start(sock)
    try:
        main(["prove", "--weights", str(file), "--matrix", NAME, "--socket", sock, "--proofs", "1", "--m", str(M)])
        main(
            [
                "prove",
                "--weights",
                str(file),
                "--matrix",
                NAME,
                "--socket",
                sock,
                "--proofs",
                "1",
                "--m",
                str(M),
                "--commit-tiles",
            ]
        )
    finally:
        stop_server(server)
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{"')]
    refused = next(line for line in printed if "proof" in line)
    committed = next(line for line in printed if "multiplication" in line)
    assert refused["accepted"] is False and "commit" in refused["reason"]
    assert committed["committed"] and committed["proven"] == committed["picks"]
    main(["summarize", str(log)])
    assert "credited multiply-adds" in capsys.readouterr().out
