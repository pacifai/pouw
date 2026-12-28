"""Each test makes the prover misbehave in one way and checks the verifier's verdict.

The weights are small random matrices named like a Llama checkpoint, so the
tests run in seconds. tests/test_real_weights.py repeats the honest case on
real tensors from a Llama checkpoint.
"""

import base64
import json
import os
import socket
import time

import numpy as np
import pytest
from helpers import KEY_S, NAME, K, M, commit, new_verifier, open_all, open_tile, random_weights, tiles_of
from pearl_mining import CommonParams, HashId, MerkleProof, MoeParams, MoeWitness, OperandParams, PlainProofV4

from pouw import json_rpc
from pouw.beacon.issuer import KEEP_MAX_AGES, Keys
from pouw.cli import _tcp, main
from pouw.json_rpc import stop_server
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import (
    GPU_FORMAT,
    GPU_TILE,
    ActivationsKey,
    GpuType,
    OpenedTile,
    QuantizedMatrix,
    TileFormat,
    WeightsKey,
)
from pouw.verifier.checks import MAX_REASON_CHARS, Verdict
from pouw.verifier.service import VerifierService

GATE_UP = "model.layers.0.mlp.gate_up_proj.weight"


@pytest.fixture(scope="module")
def checkpoint():
    return {
        NAME: random_weights(seed=1),
        "model.layers.0.mlp.gate_proj.weight": random_weights((128, K), 2),
        "model.layers.0.mlp.up_proj.weight": random_weights((128, K), 3),
        "model.layers.1.self_attn.o_proj.weight": random_weights(seed=4),
    }


@pytest.fixture(scope="module")
def declared(checkpoint):
    return DeclaredWeights.encode(checkpoint)


@pytest.fixture
def verifier(checkpoint):
    return new_verifier(checkpoint)


@pytest.fixture
def recomputed(monkeypatch):
    """The proofs whose tile upstream's library recomputed."""
    calls, real = [], OpenedTile.tile_hash
    monkeypatch.setattr(OpenedTile, "tile_hash", lambda proof, header: calls.append(proof) or real(proof, header))
    return calls


def _rebuilt(proof, **changed):
    p = proof.plain
    parts = {name: getattr(p, name) for name in ("ancestor_header", "common", "a", "b", "ancestor_chain")}
    parts |= {name: getattr(p, name) for name in ("values_a", "values_b", "scales_a", "scales_b")}
    return OpenedTile(PlainProofV4(**{**parts, **changed}))


@pytest.mark.parametrize("name", ["model.layers.1.self_attn.o_proj.weight", GATE_UP])
def test_accepted_commitment_names_the_declared_matrix_it_used(verifier, declared, name):
    client, verdict, proofs, tree = commit(verifier, declared.matrices[name])
    assert verdict["accepted"] and verdict["weights"] == [name]
    assert all(opening["accepted"] and opening["weight"] == name for opening in open_all(client, verdict, proofs, tree))


@pytest.mark.parametrize("plane", ["codes", "scales"])
def test_one_changed_weight_is_refused(verifier, declared, plane):
    # The proofs are consistent with the matrix the prover used, but that matrix is not the declared one.
    honest = declared.matrices[NAME]
    planes = {"codes": honest.codes.copy(), "scales": honest.scales.copy()}
    planes[plane][100, 20] ^= 1
    _, verdict, _, _ = commit(verifier, QuantizedMatrix(**planes))
    assert not verdict["accepted"] and verdict["check"] == "declared_weights" and not verdict["picks"]
    assert verdict["reason"].startswith("weight matrix is not")


def test_opening_in_another_format_is_refused_before_its_tile_is_recomputed(verifier, declared, recomputed):
    # The GPU type sets how upstream's library recomputes the tile, and the prover writes it.
    job, B = verifier.issuer.current(), declared.matrices[NAME]
    client, verdict, proofs, tree = commit(verifier, B, job=job)
    index = verdict["picked"][0]
    honest = proofs[index]
    common, a = honest.plain.common, honest.plain.a
    other_gpu = TileFormat(**{**vars(GPU_FORMAT), "gpu_type": GpuType.B200})
    forged = {
        "gpu_type": tiles_of(job, B, format=other_gpu)[0][index],
        "noise_rank": _rebuilt(honest, common=CommonParams(common.k, 16, common.quant, common.device)),
        "merkle_leaves": _rebuilt(honest, a=OperandParams(a.num_rows, HashId.Blake3Chunk512, a.tile_size)),
        "tile": _rebuilt(honest, a=OperandParams(a.num_rows, a.hash_id, 2 * a.tile_size)),
    }
    recomputed.clear()
    for field, proof in forged.items():
        refused = open_tile(client, verdict, proofs, tree, index, proof=proof)
        assert not refused["accepted"] and refused["check"] == "valid_proof"
        assert refused["reason"] == f"format differs from the GPU prover's: {field}"
    assert not recomputed


def test_mixture_of_experts_opening_is_refused(verifier, declared):
    client, verdict, proofs, tree = commit(verifier, declared.matrices[NAME])
    index, leaf = verdict["picked"][0], HashId.Blake3Chunk1024
    witness = MoeWitness(0, [M], bytes(32), MerkleProof([bytes(1024)], [0], bytes(32), [], 1))
    moe = _rebuilt(proofs[index], moe=MoeParams(1, leaf, leaf), moe_witness=witness)
    refused = open_tile(client, verdict, proofs, tree, index, proof=moe)
    assert refused["check"] == "valid_proof" and refused["reason"].startswith("MoE proofs")


def test_opening_with_a_changed_activation_is_refused(verifier, declared):
    client, verdict, proofs, tree = commit(verifier, declared.matrices[NAME])
    index = verdict["picked"][0]
    raw = bytearray(base64.b64decode(proofs[index].encode()))
    # The first opened leaf of A follows the job's parameters, the newer keys' length, and the leaves' count and size.
    raw[OpenedTile.NEWER_KEYS_LENGTH.stop + 16] ^= 1
    changed = OpenedTile.decode(base64.b64encode(bytes(raw)).decode())
    refused = open_tile(client, verdict, proofs, tree, index, proof=changed)
    assert refused["check"] == "valid_proof" and refused["reason"].startswith("proof verification failed")


def test_undeclared_shape_is_refused(verifier):
    _, verdict, _, _ = commit(verifier, QuantizedMatrix.encode(random_weights((192, K), 9)))
    assert verdict["check"] == "declared_weights" and verdict["reason"] == f"no declared matrix has shape 192 x {K}"


def test_weights_keyed_by_an_older_listed_key_are_accepted(verifier, declared):
    issuer = verifier.issuer
    issuer.current(now=0)
    job = issuer.current(now=KEY_S)
    assert len(job.weights_keys) == 2
    client, verdict, proofs, tree = commit(verifier, declared.matrices[NAME], job=job, key_age=1, now=KEY_S)
    assert proofs[0].weights_key == job.weights_keys[1]
    assert verdict["accepted"] and all(opening["accepted"] for opening in open_all(client, verdict, proofs, tree))


def test_weights_keyed_by_a_key_the_job_does_not_list_are_refused(verifier, declared):
    issuer, now = verifier.issuer, 4 * KEY_S
    expired = issuer.current(now=0).weights_keys[0]
    issuer.current(now=KEY_S)
    job = issuer.current(now=now)
    assert expired not in job.weights_keys
    made_up = WeightsKey.new(None, issued_at=0, random_bytes=os.urandom)
    for keys in [(*job.weights_keys, expired), (made_up,)]:
        how = {"weights_keys": keys, "key_age": len(keys) - 1}
        verdict = commit(verifier, declared.matrices[NAME], job=job, now=now, **how)[1]
        assert verdict["check"] == "valid_proof" and verdict["reason"] == "weights key is not one the job lists"
    assert not verifier.weights._roots


def test_tensor_parallel_shard_is_named_and_the_whole_matrix_is_refused(checkpoint, declared):
    verifier = new_verifier(checkpoint, tensor_parallel=2)
    gate, up = (checkpoint[f"model.layers.0.mlp.{p}_proj.weight"] for p in ("gate", "up"))
    held = QuantizedMatrix.encode(np.concatenate([gate[64:], up[64:]]))
    assert commit(verifier, held)[1]["weights"] == [f"{GATE_UP}, shard 2 of 2"]
    assert commit(verifier, declared.matrices[GATE_UP])[1]["check"] == "declared_weights"


def test_long_rejection_reason_is_cut():
    assert len(Verdict(False, "").reject("valid_proof", "x" * 10_000).reason) == MAX_REASON_CHARS


def test_forgotten_job_drops_its_commitments(verifier, declared):
    issuer, B = verifier.issuer, declared.matrices[NAME]
    job = issuer.current(now=0)
    client, verdict, proofs, tree = commit(verifier, B, job=job, now=1)
    assert verdict["accepted"] and verifier._open and verifier._committed

    client.now = KEEP_MAX_AGES * issuer.max_age_s + 1
    issuer.current(now=client.now)
    assert not verifier._open and not verifier._committed
    assert open_tile(client, verdict, proofs, tree, verdict["picked"][0])["reason"] == "unknown commitment"
    assert commit(verifier, B, job=job, client=client)[1]["check"] == "issued_job"


def test_job_not_issued_here_is_refused(verifier, declared):
    # Right format and weights keys, but never handed out.
    issued = verifier.issuer.current()
    job = Keys(ActivationsKey.new(issued.weights_keys[0], time.time(), os.urandom), time.time(), issued.weights_keys)
    verdict = commit(verifier, declared.matrices[NAME], job=job)[1]
    assert verdict["check"] == "issued_job" and verdict["reason"].startswith("unknown job")


def test_job_from_before_a_backward_clock_step_is_replaced_and_refused(verifier, declared):
    issuer = verifier.issuer
    job = issuer.current(now=3600)
    replacement = issuer.current(now=0)
    assert replacement != job and not set(replacement.weights_keys) & set(job.weights_keys)
    assert commit(verifier, declared.matrices[NAME], job=job, now=1800)[1]["check"] == "on_time"


def test_edited_job_is_refused(verifier, declared):
    message = verifier.issuer.current().message().to_dict()
    keys = message["ancestor_headers"]
    edits = [{"ancestor_headers": []}, {"ancestor_headers": keys * 2}, {"ancestor_headers": None}]
    for edited in [*edits, {"target": message["target"] * 2}]:
        verdict = commit(verifier, declared.matrices[NAME], message={**message, **edited})[1]
        assert verdict["check"] == "issued_job" and verdict["reason"].startswith("job fields differ")


@pytest.mark.parametrize("message", [None, "job", {}, {"incomplete_header_bytes": None}])
def test_malformed_job_is_refused(verifier, message):
    verdict = verifier.commit({"keys": message})
    assert verdict.check == "issued_job" and verdict.reason.startswith("malformed job")


@pytest.mark.parametrize("encoded", [None, 42, "!!", "AAAA"])
def test_malformed_proof_is_refused(verifier, declared, encoded):
    client, verdict, _, _ = commit(verifier, declared.matrices[NAME])
    params = {"commitment": verdict["commitment"], "index": verdict["picked"][0], "plain_proof": encoded, "path": []}
    refused = verifier.open(params)
    assert refused.check == "valid_proof" and refused.reason.startswith("malformed proof")


def test_upstream_panic_is_a_refusal(verifier, declared, monkeypatch):
    class PanicException(BaseException):
        pass

    def panic(*args):
        raise PanicException("index out of bounds")

    job = verifier.issuer.current()
    proof = tiles_of(job, declared.matrices[NAME])[0][0]
    monkeypatch.setattr("pouw.upstream.opened_tile.tile_hash_v4", panic)
    assert proof.tile_hash(job.header) == (None, "upstream panicked: index out of bounds")


def test_over_long_request_closes_the_connection(verifier, tmp_path, monkeypatch):
    monkeypatch.setattr(json_rpc, "MAX_REQUEST_BYTES", 1000)
    sock = str(tmp_path / "gw.sock")
    server = VerifierService(verifier).start(sock)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(sock)
            s.sendall(b"x" * 1010)
            reply = s.makefile("rb")
            assert json.loads(reply.readline())["error"]["code"] == -32600
            assert reply.readline() == b""
    finally:
        stop_server(server)


def test_tiles_cover_each_output_exactly_once():
    # A commitment's work assumes this: the tiles of a multiplication partition its output matrix.
    m, n = 64, 1024
    covered = [
        (r + dr, c + dc)
        for r, c in GPU_TILE.corners(m, n)
        for dr in range(GPU_TILE.rows)
        for dc in range(GPU_TILE.cols)
    ]
    assert len(covered) == len(set(covered)) == m * n


def test_tcp_defaults_to_localhost():
    assert _tcp("5000") == ("127.0.0.1", 5000)
    assert _tcp("0.0.0.0:5000") == ("0.0.0.0", 5000)


def test_verifier_refuses_remote_tcp_without_the_flag(tmp_path):
    with pytest.raises(SystemExit, match="--allow-remote"):
        main(["verify", "--weights", str(tmp_path / "none.safetensors"), "--tcp", "0.0.0.0:5000"])
