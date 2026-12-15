"""The patched sender changes transport only and records optional bounded timings."""

import json

import numpy as np
import pytest
from miner_base import block_submission
from miner_base.block_submission import OpenedBlockInfo, submit_opened_block
from miner_base.gateway_client import MiningClient
from miner_base.protocol import Device, MiningConfiguration
from miner_base.settings import MinerSettings
from pearl_gateway.comm.dataclasses import MiningJob

from pouw.prover.cpu_prover import prove, random_activations
from pouw.upstream import EncodedMatrix, Target
from pouw.upstream.known_weights import PREFIX, KnownWeightsProof
from pouw.verifier.jobs import JobIssuer


class Client:
    def __init__(self):
        self.sent = []

    def submit_plain_proof(self, proof, job):
        self.sent.append(("full", proof.to_base64(), job))

    def submit_encoded_proof(self, proof, job):
        self.sent.append(("encoded", proof, job))


@pytest.fixture(scope="module")
def submission():
    k = 1024
    weights = EncodedMatrix.encode(np.random.default_rng(1).standard_normal((256, k), dtype=np.float32) * 0.02)
    activations = random_activations(64, k, seed=7)
    issuer = JobIssuer(Target.for_win_probability(0.5, k), 60, 60, 300)
    job = issuer.current(now=0)
    proof, _ = prove(job.header, job.weights_keys, activations, weights, seed=11)
    assert proof is not None
    a_codes, a_scales = activations.planes()
    b_codes, b_scales = weights.planes()
    opened = OpenedBlockInfo(
        a_row_indices=proof.rows,
        b_column_indices=proof.cols,
        a_codes=a_codes,
        a_scales=a_scales,
        b_codes=b_codes,
        b_scales=b_scales,
        mining_config=MiningConfiguration(device=Device.HOPPER, common_dim=k, rank=32, tile_rows=4, tile_cols=64),
    )
    return opened, MiningJob.from_dict(job.message().to_dict()), proof, weights


def test_sender_settings_default_off_and_environment(monkeypatch):
    monkeypatch.delenv("MINER_COMPACT_KNOWN_WEIGHTS", raising=False)
    monkeypatch.delenv("MINER_PROOF_METRICS_PATH", raising=False)
    assert not MinerSettings().compact_known_weights
    assert MinerSettings().proof_metrics_path is None
    monkeypatch.setenv("MINER_COMPACT_KNOWN_WEIGHTS", "true")
    monkeypatch.setenv("MINER_PROOF_METRICS_PATH", "/tmp/proof-metrics.jsonl")
    settings = MinerSettings()
    assert settings.compact_known_weights
    assert settings.proof_metrics_path == "/tmp/proof-metrics.jsonl"
    with pytest.raises(ValueError):
        MinerSettings(proof_metrics_limit=0)


def test_default_sender_keeps_the_original_client_path(submission, monkeypatch):
    opened, job, proof, _ = submission
    client = Client()

    def unexpected(*args):
        pytest.fail("default sender reached compact encoding")

    monkeypatch.setattr(KnownWeightsProof, "encode", unexpected)
    returned = submit_opened_block(opened, job, client, self_check=False)
    assert returned.to_base64() == proof.encode()
    assert client.sent == [("full", proof.encode(), job)]


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("self_check", [False, True])
def test_sender_preserves_proof_and_self_check_policy(submission, tmp_path, monkeypatch, compact, self_check):
    opened, job, proof, weights = submission
    calls = []
    original_verify = block_submission.verify_plain_proof_for_cert_version

    def verify(*args, **kwargs):
        calls.append(args[2].to_base64())
        return original_verify(*args, **kwargs)

    monkeypatch.setattr(block_submission, "verify_plain_proof_for_cert_version", verify)
    path = tmp_path / "metrics.jsonl"
    client = Client()
    returned = submit_opened_block(
        opened, job, client, self_check=self_check, compact_known_weights=compact, proof_metrics_path=str(path)
    )
    assert returned.to_base64() == proof.encode()
    assert calls == ([proof.encode()] if self_check else [])
    kind, wire, sent_job = client.sent[0]
    assert kind == "encoded" and sent_job is job
    if compact:
        assert wire.startswith(PREFIX)
        assert KnownWeightsProof.decode(wire).hydrate(weights).encode() == proof.encode()
    else:
        assert wire == proof.encode()
    metrics = json.loads(path.read_text())
    assert metrics["status"] == "sent"
    assert metrics["compact"] == compact and metrics["self_check"] == self_check
    assert metrics["proof_payload_bytes"] == len(wire.encode("ascii"))
    assert (metrics["m"], metrics["n"], metrics["k"]) == proof.shape
    assert all(metrics[key] >= 0 for key in ("build_s", "self_check_s", "encode_s", "rpc_s", "total_s"))


def test_self_check_filter_still_prevents_compact_submission(submission, tmp_path, monkeypatch):
    opened, job, _, _ = submission
    monkeypatch.setattr(
        block_submission,
        "verify_plain_proof_for_cert_version",
        lambda *a, **k: (False, "The jackpot is not admissible"),
    )
    monkeypatch.setattr(block_submission, "_log_jackpot_rejection", lambda *args: None)
    path = tmp_path / "metrics.jsonl"
    client = Client()
    assert submit_opened_block(opened, job, client, compact_known_weights=True, proof_metrics_path=str(path)) is None
    assert not client.sent
    metrics = json.loads(path.read_text())
    assert metrics["status"] == "filtered"
    assert metrics["encode_s"] is None and metrics["rpc_s"] is None


def test_rpc_failure_is_not_reported_as_a_sent_proof(submission, tmp_path):
    opened, job, _, _ = submission

    class FailedClient(Client):
        def submit_encoded_proof(self, proof, job):
            raise ConnectionError("test connection failure")

    path = tmp_path / "metrics.jsonl"
    with pytest.raises(ConnectionError):
        submit_opened_block(
            opened, job, FailedClient(), self_check=False, compact_known_weights=True, proof_metrics_path=str(path)
        )
    metrics = json.loads(path.read_text())
    assert metrics["status"] == "error" and metrics["error_kind"] == "ConnectionError"
    assert metrics["rpc_s"] >= 0


def test_metrics_are_bounded_and_write_errors_do_not_change_submission(submission, tmp_path):
    opened, job, _, _ = submission
    path = tmp_path / "metrics.jsonl"
    client = Client()
    for _ in range(2):
        submit_opened_block(opened, job, client, self_check=False, proof_metrics_path=str(path), proof_metrics_limit=1)
    assert len(path.read_text().splitlines()) == 1
    submit_opened_block(
        opened, job, client, self_check=False, proof_metrics_path=str(tmp_path / "missing" / "metrics.jsonl")
    )
    assert len(client.sent) == 3


def test_gateway_receives_the_same_job_and_rpc_method(submission):
    _, job, proof, _ = submission
    client = object.__new__(MiningClient)
    calls = []

    class Rpc:
        def call(self, method, params):
            calls.append((method, params))

    client.client = Rpc()
    client.submit_plain_proof(proof.plain, job)
    compact = KnownWeightsProof.encode(proof)
    client.submit_encoded_proof(compact, job)
    assert calls == [
        ("submitPlainProof", {"plain_proof": proof.encode(), "mining_job": job.to_dict()}),
        ("submitPlainProof", {"plain_proof": compact, "mining_job": job.to_dict()}),
    ]
