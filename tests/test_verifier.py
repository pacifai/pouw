"""Each test makes the CPU prover behave one way and checks the verifier's verdict.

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
from pearl_mining import (
    CommonParams,
    HashId,
    IncompleteBlockHeader,
    MerkleProof,
    MoeParams,
    MoeWitness,
    OperandParams,
    PlainProofV4,
)

from pouw import json_rpc
from pouw.json_rpc import RpcClient, stop_server
from pouw.prover.cpu_prover import prove, random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import (
    GPU_FORMAT,
    GPU_TILE,
    EncodedMatrix,
    GpuType,
    JobHeader,
    JobMessage,
    PluginCall,
    Proof,
    ProofFormat,
    Target,
    TileShape,
    WeightsKey,
)
from pouw.upstream.target import HASH_SPACE
from pouw.verifier.checks import MAX_REASON_CHARS, Rejection, Submission, Verdict, Verifier
from pouw.verifier.jobs import KEEP_MAX_AGES, Job, JobIssuer
from pouw.verifier.service import VerifierService

K = 1024  # inner dimension: the smallest upstream's verify accepts
M = 64  # activation rows: 16 tiles' worth
WIN = 1 / 4  # loose target, so the CPU prover finds a winning tile quickly
KEY_S = 300
O_PROJ = "model.layers.0.self_attn.o_proj.weight"


def _weights(shape, seed):
    return np.random.default_rng(seed).standard_normal(shape, dtype=np.float32) * 0.02


@pytest.fixture(scope="module")
def checkpoint():
    return {
        O_PROJ: _weights((256, K), 1),
        "model.layers.0.mlp.gate_proj.weight": _weights((128, K), 2),
        "model.layers.0.mlp.up_proj.weight": _weights((128, K), 3),
        "model.layers.1.self_attn.o_proj.weight": _weights((256, K), 4),
    }


@pytest.fixture(scope="module")
def declared(checkpoint):
    return DeclaredWeights.encode(checkpoint)


@pytest.fixture
def verifier(declared):
    issuer = JobIssuer(Target.for_win_probability(WIN, K), interval_s=60, max_age_s=60, weights_key_interval_s=KEY_S)
    return Verifier(issuer, DeclaredWeights(declared.matrices))


@pytest.fixture
def upstream_verify_calls(monkeypatch):
    calls = []
    real = Proof.wins
    monkeypatch.setattr(Proof, "wins", lambda proof, *args: calls.append(proof) or real(proof, *args))
    return calls


def _job(verifier):
    job = verifier.issuer.current()
    return job, job.message().to_dict()


def _prove(job, B, **kw):
    proof, _ = prove(job.header, job.weights_keys, random_activations(M, K, seed=7), B, seed=11, **kw)
    assert proof is not None
    return proof


def _rebuilt(proof, **changed):
    p = proof.plain
    parts = {name: getattr(p, name) for name in ("ancestor_header", "common", "a", "b", "ancestor_chain")}
    parts |= {name: getattr(p, name) for name in ("values_a", "values_b", "scales_a", "scales_b")}
    return Proof(PlainProofV4(**{**parts, **changed}))


def test_compact_target_round_trip():
    for value in [1 << 200, (1 << 230) + 12345, 0x7FFFFF << 100]:
        assert Target.from_bits(Target(value).bits).value <= value
        assert Target.from_bits(Target(value).bits).value > value * 0.99


@pytest.mark.parametrize("p", [0, 1, -0.5, 2, float("nan")])
def test_win_probability_outside_zero_to_one_is_refused(p):
    with pytest.raises(ValueError, match="between 0 and 1"):
        Target.for_win_probability(p, K)


def test_honest_proof_is_accepted(verifier, declared):
    job, job_dict = _job(verifier)
    name = "model.layers.1.self_attn.o_proj.weight"
    verdict = verifier.check(_prove(job, declared.matrices[name]).encode(), job_dict)
    assert verdict.accepted, verdict.reason
    assert verdict.weight == name
    assert verdict.win_probability == pytest.approx(WIN, rel=0.01)


def test_accepted_proof_stands_for_the_hash_space_over_the_target(verifier, declared):
    job, job_dict = _job(verifier)
    verdict = verifier.check(_prove(job, declared.matrices[O_PROJ]).encode(), job_dict)
    assert verdict.work == pytest.approx(HASH_SPACE / job.target.value)
    assert verdict.work == pytest.approx(GPU_TILE.outputs * K / WIN, rel=0.01)


def test_tiles_win_as_often_as_the_target_says(declared):
    # Fixed headers, so the same 256 tiles are tried on every run.
    target = Target.for_win_probability(WIN, K)
    key = WeightsKey(bytes(108))
    header = JobHeader(bytes(IncompleteBlockHeader(1, key.hash, bytes(32), 0, target.bits).to_bytes()))
    wins = [
        prove(header, (key,), random_activations(M, K, seed), declared.matrices[O_PROJ], max_tiles=1, seed=seed)[0]
        for seed in range(256)
    ]
    won = sum(proof is not None for proof in wins)
    assert abs(won - 256 * target.win_probability(K)) < 3 * (256 * WIN * (1 - WIN)) ** 0.5


def test_proof_against_fused_tensor_names_it(verifier, declared):
    job, job_dict = _job(verifier)
    name = "model.layers.0.mlp.gate_up_proj.weight"
    verdict = verifier.check(_prove(job, declared.matrices[name]).encode(), job_dict)
    assert verdict.accepted, verdict.reason
    assert verdict.weight == name


@pytest.mark.parametrize("plane", ["codes", "scales"])
def test_one_changed_weight_is_rejected(verifier, declared, plane):
    # Upstream's verify passes (the proof is consistent with the matrix the prover
    # used), but that matrix is not the declared one.
    job, job_dict = _job(verifier)
    honest = declared.matrices[O_PROJ]
    planes = {"codes": honest.codes.copy(), "scales": honest.scales.copy()}
    planes[plane][100, 20] ^= 1
    verdict = verifier.check(_prove(job, EncodedMatrix(**planes)).encode(), job_dict)
    assert not verdict.accepted
    assert verdict.check == "declared_weights"
    assert verdict.reason.startswith("weight matrix is not")


def test_losing_tile_is_rejected(verifier, declared):
    job, job_dict = _job(verifier)
    verdict = verifier.check(_prove(job, declared.matrices[O_PROJ], want_win=False).encode(), job_dict)
    assert not verdict.accepted
    assert verdict.check == "valid_proof"
    assert verdict.reason.startswith("proof verification failed")


@pytest.mark.parametrize(
    "format, field",
    [
        (ProofFormat(**{**vars(GPU_FORMAT), "gpu_type": GpuType.B200}), "gpu_type"),
        (ProofFormat(**{**vars(GPU_FORMAT), "tile": TileShape(4, 128)}), "tile"),
    ],
)
def test_proof_upstream_accepts_in_another_format_is_rejected(verifier, declared, upstream_verify_calls, format, field):
    # The GPU type sets how upstream's verify recomputes the tile, and the prover writes it.
    job, job_dict = _job(verifier)
    proof = _prove(job, declared.matrices[O_PROJ], format=format)
    assert len(upstream_verify_calls) and upstream_verify_calls.clear() is None
    verdict = verifier.check(proof.encode(), job_dict)
    assert not verdict.accepted
    assert verdict.check == "valid_proof"
    assert verdict.reason == f"format differs from the GPU prover's: {field}"
    assert verdict.work == 0 and not upstream_verify_calls


def test_other_noise_rank_and_leaf_size_are_rejected_before_verify(verifier, declared, upstream_verify_calls):
    job, job_dict = _job(verifier)
    honest = _prove(job, declared.matrices[O_PROJ])
    upstream_verify_calls.clear()
    common, a = honest.plain.common, honest.plain.a
    forged = {
        "noise_rank": _rebuilt(honest, common=CommonParams(common.k, 16, common.quant, common.device)),
        "merkle_leaves": _rebuilt(honest, a=OperandParams(a.num_rows, HashId.Blake3Chunk512, a.tile_size)),
    }
    for field, proof in forged.items():
        verdict = verifier.check(proof.encode(), job_dict)
        assert verdict.check == "valid_proof"
        assert verdict.reason == f"format differs from the GPU prover's: {field}"
    assert not upstream_verify_calls


def test_mixture_of_experts_proof_is_rejected(verifier, declared):
    job, job_dict = _job(verifier)
    honest = _prove(job, declared.matrices[O_PROJ])
    leaf = HashId.Blake3Chunk1024
    witness = MoeWitness(0, [M], bytes(32), MerkleProof([bytes(1024)], [0], bytes(32), [], 1))
    verdict = verifier.check(_rebuilt(honest, moe=MoeParams(1, leaf, leaf), moe_witness=witness).encode(), job_dict)
    assert not verdict.accepted
    assert verdict.check == "valid_proof"
    assert verdict.reason.startswith("MoE proofs")


def test_undeclared_shape_is_rejected_before_verify(verifier, upstream_verify_calls):
    job, job_dict = _job(verifier)
    proof = _prove(job, EncodedMatrix.encode(_weights((192, K), 9)))
    upstream_verify_calls.clear()
    verdict = verifier.check(proof.encode(), job_dict)
    assert not verdict.accepted
    assert verdict.check == "declared_weights"
    assert verdict.reason == f"no declared matrix has shape 192 x {K}"
    assert not upstream_verify_calls


def test_weights_keyed_by_an_older_listed_key_are_accepted(verifier, declared):
    issuer = verifier.issuer
    issuer.current(now=0)
    job = issuer.current(now=KEY_S)
    assert len(job.weights_keys) == 2
    proof = _prove(job, declared.matrices[O_PROJ], key_age=1)
    assert proof.weights_key == job.weights_keys[1]
    verdict = verifier.check(proof.encode(), job.message().to_dict(), now=KEY_S)
    assert verdict.accepted, verdict.reason


def test_weights_keyed_by_an_expired_key_upstream_still_accepts_are_rejected(verifier, declared, upstream_verify_calls):
    issuer = verifier.issuer
    expired = issuer.current(now=0).weights_keys[0]
    issuer.current(now=KEY_S)
    job = issuer.current(now=4 * KEY_S)
    assert expired not in job.weights_keys
    A, B = random_activations(M, K, seed=7), declared.matrices[O_PROJ]
    proof, _ = prove(job.header, (*job.weights_keys, expired), A, B, seed=11, key_age=2)
    assert proof is not None and upstream_verify_calls.clear() is None
    verdict = verifier.check(proof.encode(), job.message().to_dict(), now=4 * KEY_S)
    assert not verdict.accepted
    assert verdict.check == "valid_proof"
    assert verdict.reason == "weights key is not one the job lists"
    assert not upstream_verify_calls


def test_weights_keyed_by_a_key_the_job_does_not_reach_are_rejected(verifier, declared):
    issuer = verifier.issuer
    oldest = issuer.current(now=0).weights_keys[0]
    for i in range(1, 5):
        job = issuer.current(now=i * KEY_S)
    assert oldest not in job.weights_keys
    made_up = WeightsKey.new(None, job.target.bits, issued_at=0, random_bytes=os.urandom)
    for keys in [(*job.weights_keys, oldest), (made_up,)]:
        A, B = random_activations(M, K, seed=7), declared.matrices[O_PROJ]
        proof, _ = prove(job.header, keys, A, B, max_tiles=1, want_win=False, key_age=len(keys) - 1)
        verdict = verifier.check(proof.encode(), job.message().to_dict(), now=4 * KEY_S)
        assert not verdict.accepted
        assert verdict.check == "valid_proof"
    assert not verifier.weights._roots


def test_tile_hash_is_returned_whether_or_not_the_tile_wins(verifier, declared):
    job, _ = _job(verifier)
    B = declared.matrices[O_PROJ]
    hashes = {}
    for want_win in (True, False):
        proof = _prove(job, B, want_win=want_win)
        tile_hash, problem = proof.tile_hash(job.header)
        assert len(tile_hash) == 32 and not problem
        hashes[want_win] = int.from_bytes(tile_hash, "little")
        raw = bytearray(base64.b64decode(proof.encode()))
        raw[Proof.a_leaf_offset(raw)] ^= 1
        forged = Proof.decode(base64.b64encode(bytes(raw)).decode())
        assert forged.tile_hash(job.header)[0] is None and forged.tile_hash(job.header)[1]
    bound = job.target.value * GPU_TILE.outputs * K
    assert hashes[True] <= bound < hashes[False]


def test_first_opened_leaf_of_a_is_found_in_the_proof_bytes(verifier, declared):
    issuer = verifier.issuer
    issuer.current(now=0)
    job = issuer.current(now=KEY_S)
    A = random_activations(M, K, seed=7)
    for key_age in (0, 1):
        proof, _ = prove(
            job.header, job.weights_keys, A, declared.matrices[O_PROJ], max_tiles=1, want_win=False, key_age=key_age
        )
        if proof is None:
            continue
        raw = base64.b64decode(proof.encode())
        at = Proof.a_leaf_offset(raw)
        assert raw[at : at + K] == A.codes[proof.rows[0]].tobytes()


def test_proof_from_a_tensor_parallel_shard_names_it(checkpoint, declared):
    issuer = JobIssuer(Target.for_win_probability(WIN, K), interval_s=60, max_age_s=60, weights_key_interval_s=KEY_S)
    verifier = Verifier(issuer, DeclaredWeights.encode(checkpoint, tensor_parallel=2))
    job, job_dict = _job(verifier)

    name = "model.layers.0.mlp.gate_up_proj.weight"
    gate, up = (checkpoint[f"model.layers.0.mlp.{p}_proj.weight"] for p in ("gate", "up"))
    held = EncodedMatrix.encode(np.concatenate([gate[64:], up[64:]]))
    verdict = verifier.check(_prove(job, held).encode(), job_dict)
    assert verdict.accepted, verdict.reason
    assert verdict.weight == f"{name}, shard 2 of 2"

    verdict = verifier.check(_prove(job, declared.matrices[name]).encode(), job_dict)
    assert not verdict.accepted
    assert verdict.check == "declared_weights"


def test_replayed_proof_is_rejected_before_verify(verifier, declared, upstream_verify_calls):
    job, job_dict = _job(verifier)
    proof = _prove(job, declared.matrices[O_PROJ])
    first = verifier.check(proof.encode(), job_dict)
    assert first.accepted and (first.row, first.col) == (proof.rows[0], proof.cols[0])
    upstream_verify_calls.clear()
    verdict = verifier.check(proof.encode(), job_dict)
    assert not verdict.accepted
    assert verdict.check == "new_tile"
    assert not upstream_verify_calls


def test_two_copies_checked_together_are_accepted_once(verifier, declared):
    job, job_dict = _job(verifier)
    proof = _prove(job, declared.matrices[O_PROJ]).encode()
    s = [Submission(Verdict(False, ""), time.time(), job, Proof.decode(proof), b"digest") for _ in range(2)]
    for copy in s:
        verifier._check_new_tile(copy)
    verifier._claim_tile(s[0])
    with pytest.raises(Rejection, match="duplicate"):
        verifier._claim_tile(s[1])


def test_long_rejection_reason_is_cut():
    assert len(Verdict(False, "").reject("valid_proof", "x" * 10_000).reason) == MAX_REASON_CHARS


def test_forgotten_job_drops_its_tiles(verifier, declared):
    issuer = verifier.issuer
    job = issuer.current(now=0)
    proof = _prove(job, declared.matrices[O_PROJ]).encode()
    assert verifier.check(proof, job.message().to_dict(), now=1).accepted
    assert job.header.raw in verifier._seen_tiles

    later = KEEP_MAX_AGES * issuer.max_age_s + 1
    issuer.current(now=later)
    assert job.header.raw not in verifier._seen_tiles
    assert verifier.check(proof, job.message().to_dict(), now=later).check == "issued_job"


def test_job_not_issued_here_is_rejected(verifier, declared):
    # Right format, target, and weights keys, but never handed out.
    issued = verifier.issuer.current()
    header = JobHeader.new(issued.weights_keys[0], issued.target.bits, time.time(), os.urandom)
    job = Job(header, issued.target, time.time(), issued.weights_keys)
    proof = _prove(job, declared.matrices[O_PROJ]).encode()
    verdict = verifier.check(proof, job.message().to_dict())
    assert not verdict.accepted
    assert verdict.check == "issued_job"
    assert verdict.reason.startswith("unknown job")


def test_stale_job_is_rejected(verifier, declared):
    job, job_dict = _job(verifier)
    proof = _prove(job, declared.matrices[O_PROJ]).encode()
    verdict = verifier.check(proof, job_dict, now=job.issued_at + verifier.issuer.max_age_s + 1)
    assert not verdict.accepted
    assert verdict.check == "on_time"


def test_job_from_before_a_backward_clock_step_is_replaced_and_rejected(verifier, declared):
    issuer = verifier.issuer
    job = issuer.current(now=3600)
    proof = _prove(job, declared.matrices[O_PROJ]).encode()
    replacement = issuer.current(now=0)
    assert replacement != job and not set(replacement.weights_keys) & set(job.weights_keys)
    verdict = verifier.check(proof, job.message().to_dict(), now=1800)
    assert not verdict.accepted
    assert verdict.check == "on_time"


def test_job_that_was_not_recorded_is_not_issued(verifier):
    def disk_full(job):
        raise OSError("disk full")

    verifier.issuer.on_new_job = disk_full
    with pytest.raises(OSError):
        verifier.issuer.current()
    assert not verifier.issuer._issued and not verifier.issuer._current


def test_easier_target_than_issued_is_rejected(verifier, declared):
    job, job_dict = _job(verifier)
    proof = _prove(job, declared.matrices[O_PROJ]).encode()
    verdict = verifier.check(proof, {**job_dict, "target": job.target.value * 2})
    assert not verdict.accepted
    assert verdict.check == "issued_job"
    assert verdict.reason.startswith("job fields differ")


def test_edited_weights_keys_are_rejected(verifier, declared):
    job, job_dict = _job(verifier)
    proof = _prove(job, declared.matrices[O_PROJ]).encode()
    for edited in ([], job_dict["ancestor_headers"] * 2, None):
        verdict = verifier.check(proof, {**job_dict, "ancestor_headers": edited})
        assert not verdict.accepted
        assert verdict.check == "issued_job"
        assert verdict.reason.startswith("job fields differ")


@pytest.mark.parametrize(
    "params, check",
    [
        (lambda j, p: ["not", "an", "object"], "issued_job"),
        (lambda j, p: {"plain_proof": p}, "issued_job"),
        (lambda j, p: {"plain_proof": p, "mining_job": "job"}, "issued_job"),
        (lambda j, p: {"plain_proof": p, "mining_job": {**j, "incomplete_header_bytes": None}}, "issued_job"),
        (lambda j, p: {"plain_proof": p, "mining_job": {**j, "incomplete_header_bytes": "!!"}}, "issued_job"),
        (lambda j, p: {"mining_job": j}, "valid_proof"),
        (lambda j, p: {"plain_proof": 42, "mining_job": j}, "valid_proof"),
        (lambda j, p: {"plain_proof": "!!", "mining_job": j}, "valid_proof"),
        (lambda j, p: {"plain_proof": p[: len(p) // 2], "mining_job": j}, "valid_proof"),
    ],
)
def test_malformed_submission_is_rejected(verifier, declared, params, check):
    job, job_dict = _job(verifier)
    proof = _prove(job, declared.matrices[O_PROJ]).encode()
    verdict = verifier.check_submission(params(job_dict, proof))
    assert not verdict.accepted
    assert verdict.check == check


def test_upstream_panic_is_a_losing_verdict(verifier, declared, monkeypatch):
    class PanicException(BaseException):
        pass

    def panic(*args):
        raise PanicException("index out of bounds")

    job, _ = _job(verifier)
    proof = _prove(job, declared.matrices[O_PROJ])
    monkeypatch.setattr("pouw.upstream.proofs.verify_plain_proof_for_cert_version", panic)
    assert proof.wins(job.header) == (False, "upstream panicked: index out of bounds")


def test_over_the_socket(verifier, declared, tmp_path):
    sock = str(tmp_path / "gw.sock")
    server = VerifierService(verifier).start(sock)
    try:
        client = RpcClient(sock)
        job_dict = client.call(PluginCall.GET_JOB)
        job = JobMessage.from_dict(job_dict)
        A = random_activations(M, K, seed=3)
        proof, _ = prove(job.header, job.listed_weights_keys(), A, declared.matrices[O_PROJ], seed=5)
        result = client.call(PluginCall.SUBMIT_PROOF, {"plain_proof": proof.encode(), "mining_job": job_dict})
        assert result == {"accepted": True, "reason": "ok"}
        result = client.call(PluginCall.SUBMIT_PROOF, {"mining_job": job_dict})
        assert result["accepted"] is False
        client.close()
    finally:
        stop_server(server)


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
    # The work estimate assumes this: one tile is 4 x 64 outputs, and the tiles
    # of a multiplication partition its output matrix.
    m, n = 64, 1024
    covered = [
        (r + dr, c + dc)
        for r, c in GPU_TILE.corners(m, n)
        for dr in range(GPU_TILE.rows)
        for dc in range(GPU_TILE.cols)
    ]
    assert len(covered) == len(set(covered)) == m * n
