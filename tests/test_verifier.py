"""Each test makes the CPU prover behave one way and checks the verifier's verdict.

The weights are small synthetic int7 matrices named like a Llama checkpoint, so
the tests run in seconds. tests/test_real_weights.py repeats the honest case on
a real tensor from the int7 Llama checkpoint.
"""

import base64
import json
import os
import socket
import time
from dataclasses import asdict

import numpy as np
import pytest
from pearl_mining import PlainProof

from pouw import json_rpc
from pouw.json_rpc import RpcClient, stop_server
from pouw.prover.cpu_prover import prove, random_activations
from pouw.setup.declared_weights import DeclaredWeights, fuse_like_vllm
from pouw.upstream import GPU_TILE, JobHeader, PluginCall, Proof, Target, TileShape
from pouw.verifier.checks import MAX_REASON_CHARS, Rejection, Submission, Verdict, Verifier
from pouw.verifier.jobs import KEEP_MAX_AGES, Job, JobIssuer
from pouw.verifier.service import VerifierService

K = 2048  # inner dimension: the library requires at least 16x the noise rank (128)
M = 128  # activation rows: one GEMM tile's worth of tokens
WIN = 1 / 50  # loose target, so the CPU prover finds a winning tile quickly


def _int7(shape, seed):
    return np.random.default_rng(seed).integers(-63, 64, size=shape, dtype=np.int8)


@pytest.fixture(scope="module")
def checkpoint():
    return {
        "model.layers.0.self_attn.o_proj.weight": _int7((512, K), 1),
        "model.layers.0.mlp.gate_proj.weight": _int7((256, K), 2),
        "model.layers.0.mlp.up_proj.weight": _int7((256, K), 3),
        "model.layers.1.self_attn.o_proj.weight": _int7((512, K), 4),
    }


@pytest.fixture
def verifier(checkpoint):
    issuer = JobIssuer(Target.for_win_probability(WIN, K), interval_s=60, max_age_s=60, weights_key_interval_s=300)
    return Verifier(issuer, DeclaredWeights(fuse_like_vllm(dict(checkpoint))))


def _job(verifier):
    job = verifier.issuer.current()
    return job, job.message().to_dict()


def _prove(job, Bt, **kw):
    proof, _ = prove(job.header, random_activations(M, K, seed=7), Bt, seed=11, **kw)
    assert proof is not None
    return proof


def test_compact_target_round_trip():
    for value in [1 << 200, (1 << 230) + 12345, 0x7FFFFF << 100]:
        assert Target.from_bits(Target(value).bits).value <= value
        assert Target.from_bits(Target(value).bits).value > value * 0.99


@pytest.mark.parametrize("p", [0, 1, -0.5, 2, float("nan")])
def test_win_probability_outside_zero_to_one_is_refused(p):
    with pytest.raises(ValueError, match="between 0 and 1"):
        Target.for_win_probability(p, K)


def test_honest_proof_is_accepted(verifier, checkpoint):
    job, job_dict = _job(verifier)
    Bt = checkpoint["model.layers.1.self_attn.o_proj.weight"]
    verdict = verifier.check(_prove(job, Bt).encode(), job_dict)
    assert verdict.accepted, verdict.reason
    assert verdict.weight == "model.layers.1.self_attn.o_proj.weight"
    assert 0 < verdict.win_probability < 1


def test_proof_against_fused_tensor_names_it(verifier, checkpoint):
    job, job_dict = _job(verifier)
    Bt = np.concatenate(
        [checkpoint["model.layers.0.mlp.gate_proj.weight"], checkpoint["model.layers.0.mlp.up_proj.weight"]]
    )
    verdict = verifier.check(_prove(job, Bt).encode(), job_dict)
    assert verdict.accepted, verdict.reason
    assert verdict.weight == "model.layers.0.mlp.gate_up_proj.weight"


def test_one_changed_weight_is_rejected(verifier, checkpoint):
    # The library's verify passes (the proof is consistent with the matrix the prover
    # used), but that matrix is not the declared one.
    job, job_dict = _job(verifier)
    Bt = checkpoint["model.layers.0.self_attn.o_proj.weight"].copy()
    Bt[100, 200] = Bt[100, 200] + 1 if Bt[100, 200] < 63 else Bt[100, 200] - 1
    verdict = verifier.check(_prove(job, Bt).encode(), job_dict)
    assert not verdict.accepted
    assert verdict.check == "declared_weights"


def test_losing_tile_is_rejected(verifier, checkpoint):
    job, job_dict = _job(verifier)
    Bt = checkpoint["model.layers.0.self_attn.o_proj.weight"]
    verdict = verifier.check(_prove(job, Bt, want_win=False).encode(), job_dict)
    assert not verdict.accepted
    assert verdict.check == "valid_proof"
    assert verdict.reason.startswith("proof verification failed")


def test_smaller_tile_is_rejected(verifier, checkpoint):
    # Upstream's verify accepts a 2 x 16 tile, which wins as often per output as
    # the GPU's 2 x 64 tile, so crediting it as a full tile would count 4x the work.
    job, job_dict = _job(verifier)
    Bt = checkpoint["model.layers.0.self_attn.o_proj.weight"]
    verdict = verifier.check(
        _prove(job, Bt, tile=TileShape(GPU_TILE.noise_rank, GPU_TILE.rows, GPU_TILE.cols[:16])).encode(), job_dict
    )
    assert not verdict.accepted
    assert verdict.check == "valid_proof"
    assert verdict.reason.startswith("tile pattern")
    assert verdict.work == 0


@pytest.mark.parametrize("n, k", [(512, 1 << 22), (7, K)])
def test_undeclared_shape_is_rejected_before_verify(verifier, checkpoint, n, k):
    # With k = 2^22, upstream's verify would allocate about 1.8 GB before its own checks.
    job, job_dict = _job(verifier)
    honest = _prove(job, checkpoint["model.layers.0.self_attn.o_proj.weight"])
    p = honest.plain
    forged = Proof(PlainProof(p.m, n, k, p.noise_rank, p.a, p.bt, None))
    verdict = verifier.check(forged.encode(), job_dict)
    assert not verdict.accepted
    assert verdict.check == "declared_weights"
    assert verdict.reason.startswith("no declared matrix has shape")


def test_zero_noise_rank_is_rejected_before_verify(verifier, checkpoint):
    # Upstream's verify divides by the rank.
    job, job_dict = _job(verifier)
    honest = _prove(job, checkpoint["model.layers.0.self_attn.o_proj.weight"])
    p = honest.plain
    forged = Proof(PlainProof(p.m, p.n, p.k, 0, p.a, p.bt, None))
    verdict = verifier.check(forged.encode(), job_dict)
    assert not verdict.accepted
    assert verdict.check == "valid_proof"
    assert verdict.reason.startswith("tile pattern")


def test_verdict_stays_small_whatever_the_proof_lists(verifier, checkpoint, monkeypatch):
    job, job_dict = _job(verifier)
    proof = _prove(job, checkpoint["model.layers.0.self_attn.o_proj.weight"]).encode()
    monkeypatch.setattr(Proof, "rows", property(lambda self: list(range(0, 400_000, 8))))
    monkeypatch.setattr(Proof, "has_tile", lambda self, tile: True)
    monkeypatch.setattr(Proof, "wins", lambda self, header: (False, "rows differ: " + "9" * 10_000))
    verdict = verifier.check(proof, job_dict)
    assert not verdict.accepted and verdict.row == 0
    assert len(verdict.reason) == MAX_REASON_CHARS
    assert len(json.dumps(asdict(verdict))) < 1000


def test_replayed_proof_is_rejected_before_verify(verifier, checkpoint, monkeypatch):
    job, job_dict = _job(verifier)
    proof = _prove(job, checkpoint["model.layers.0.self_attn.o_proj.weight"]).encode()
    assert verifier.check(proof, job_dict).accepted
    monkeypatch.setattr(Proof, "wins", lambda self, header: pytest.fail("upstream's verify ran on a replay"))
    verdict = verifier.check(proof, job_dict)
    assert not verdict.accepted
    assert verdict.check == "new_tile"


def test_two_copies_checked_together_are_accepted_once(verifier, checkpoint):
    job, _ = _job(verifier)
    proof = _prove(job, checkpoint["model.layers.0.self_attn.o_proj.weight"])
    copies = [Submission(Verdict(False, ""), time.time(), job, proof, b"digest") for _ in range(2)]
    for copy in copies:
        verifier._check_new_tile(copy)
    verifier._claim_tile(copies[0])
    with pytest.raises(Rejection, match="duplicate"):
        verifier._claim_tile(copies[1])


def test_forgotten_job_drops_its_tiles(verifier, checkpoint):
    issuer = verifier.issuer
    job = issuer.current(now=0)
    proof = _prove(job, checkpoint["model.layers.0.self_attn.o_proj.weight"]).encode()
    assert verifier.check(proof, job.message().to_dict(), now=1).accepted
    assert job.header.raw in verifier._seen_tiles

    later = KEEP_MAX_AGES * issuer.max_age_s + 1
    issuer.current(now=later)
    assert job.header.raw not in verifier._seen_tiles
    assert verifier.check(proof, job.message().to_dict(), now=later).check == "issued_job"


def test_job_not_issued_here_is_rejected(verifier, checkpoint):
    # Right format, target, and weights keys, but never handed out.
    issued = verifier.issuer.current()
    header = JobHeader.new(issued.weights_keys[0], issued.target.bits, time.time(), os.urandom)
    job = Job(header, issued.target, time.time(), issued.weights_keys)
    proof = _prove(job, checkpoint["model.layers.0.self_attn.o_proj.weight"]).encode()
    verdict = verifier.check(proof, job.message().to_dict())
    assert not verdict.accepted
    assert verdict.check == "issued_job"
    assert verdict.reason.startswith("unknown job")


def test_stale_job_is_rejected(verifier, checkpoint):
    job, job_dict = _job(verifier)
    proof = _prove(job, checkpoint["model.layers.0.self_attn.o_proj.weight"]).encode()
    verdict = verifier.check(proof, job_dict, now=job.issued_at + verifier.issuer.max_age_s + 1)
    assert not verdict.accepted
    assert verdict.check == "on_time"


def test_job_from_before_a_backward_clock_step_is_replaced_and_rejected(verifier, checkpoint):
    issuer = verifier.issuer
    job = issuer.current(now=3600)
    proof = _prove(job, checkpoint["model.layers.0.self_attn.o_proj.weight"]).encode()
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


def test_easier_target_than_issued_is_rejected(verifier, checkpoint):
    job, job_dict = _job(verifier)
    proof = _prove(job, checkpoint["model.layers.0.self_attn.o_proj.weight"]).encode()
    verdict = verifier.check(proof, {**job_dict, "target": job.target.value * 2})
    assert not verdict.accepted
    assert verdict.check == "issued_job"
    assert verdict.reason.startswith("job fields differ")


def test_edited_weights_keys_are_rejected(verifier, checkpoint):
    job, job_dict = _job(verifier)
    proof = _prove(job, checkpoint["model.layers.0.self_attn.o_proj.weight"]).encode()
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
    ],
)
def test_malformed_submission_is_rejected(verifier, checkpoint, params, check):
    job, job_dict = _job(verifier)
    proof = _prove(job, checkpoint["model.layers.0.self_attn.o_proj.weight"]).encode()
    verdict = verifier.check_submission(params(job_dict, proof))
    assert not verdict.accepted
    assert verdict.check == check


def test_upstream_panic_is_a_losing_verdict(verifier, checkpoint):
    job, _ = _job(verifier)
    p = _prove(job, checkpoint["model.layers.0.self_attn.o_proj.weight"]).plain
    zero_rank = Proof(PlainProof(p.m, p.n, p.k, 0, p.a, p.bt, None))
    ok, message = zero_rank.wins(job.header)
    assert not ok
    assert message.startswith("upstream panicked")


def test_over_the_socket(verifier, checkpoint, tmp_path):
    sock = str(tmp_path / "gw.sock")
    server = VerifierService(verifier).start(sock)
    try:
        client = RpcClient(sock)
        job_dict = client.call(PluginCall.GET_JOB)
        header = base64.b64decode(job_dict["incomplete_header_bytes"])
        Bt = checkpoint["model.layers.0.self_attn.o_proj.weight"]
        proof, _ = prove(JobHeader(header), random_activations(M, K, seed=3), Bt, seed=5)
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
    # The README's work estimate assumes this: one tile is 2 x 64 outputs, and
    # the tiles of a GEMM partition its output matrix.
    m, n = 256, 4096
    covered = [
        (r + dr, c + dc)
        for r in GPU_TILE.starts(GPU_TILE.rows, m)
        for c in GPU_TILE.starts(GPU_TILE.cols, n)
        for dr in GPU_TILE.rows
        for dc in GPU_TILE.cols
    ]
    assert len(covered) == len(set(covered)) == m * n
