"""The packed QK prover and the verifier agree on the compact leaf order."""

import json
from contextlib import closing

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from pouw import cli
from pouw.hash_tree import HashTree
from pouw.json_rpc import RpcClient, stop_server
from pouw.prover.cpu_prover import random_activations
from pouw.prover.packed_qk import PackedQKCommitter
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import CommittedProduct, JobMessage, PluginCall, Proof, Target
from pouw.upstream.known_weights import PREFIX as KNOWN_WEIGHTS_PREFIX
from pouw.verifier.commitments import (
    NO_HASH,
    WITHOUT_WEIGHT_ROWS,
    CommitmentCall,
    CommittedTilesVerifier,
)
from pouw.verifier.jobs import JobIssuer
from pouw.verifier.packed_qk import CAUSAL_QK
from pouw.verifier.service import VerifierService
from pouw.verifier.summary import CommittedWork


def verifier(**kwargs):
    issuer = JobIssuer(Target.for_win_probability(0.25, 1024), interval_s=60, max_age_s=60, weights_key_interval_s=300)
    return CommittedTilesVerifier(issuer, DeclaredWeights({}), picks=24, **kwargs)


def product(job, seed=0, rows=512):
    a = random_activations(rows, 1024, seed)
    b = random_activations(128, 1024, seed + 1)
    return CommittedProduct(job.header, job.weights_keys, a, b)


def captured(p):
    """Compute the GPU's rectangular buffer on CPU, independently of the compact index."""
    slots = bytearray(128 * 2 * 32)
    for row, col in p.tile_corners():
        if col <= row // 4:
            digest, error = p.proof(row, col).tile_hash(p.header)
            assert not error
            offset = (row // 4 * 2 + col // 64) * 32
            slots[offset : offset + 32] = digest or NO_HASH
    return bytes(slots)


def test_qk_prover_binds_chosen_operands_before_picks(monkeypatch):
    monkeypatch.setattr("pouw.upstream.job_header.os.urandom", np.random.default_rng(42).bytes)
    monkeypatch.setattr("pouw.verifier.jobs.time.time", lambda: 1_800_000_000.0)
    v = verifier(qk_batches=1, qk_products_per_batch=2)
    service = VerifierService(v)
    job = v.issue()
    products = product(job), product(job, 2)
    slots = [captured(p) for p in products]
    prover = PackedQKCommitter(job.message(), products, slots)
    params = json.loads(json.dumps(prover.commit_params()))
    assert params["layout"] == CAUSAL_QK.layout
    assert service.dispatch(CommitmentCall.COMMIT, params)["accepted"]
    assert not service.dispatch(CommitmentCall.COMMIT, params)["accepted"]
    leaves = [h for buf in slots for h in CAUSAL_QK.compact(buf)]
    assert len(leaves) == prover.commitment.tiles == 384
    assert HashTree(leaves).root.hex() == params["root"]
    with pytest.raises(ValueError, match="positive"):
        list(prover.openings(0))
    opened = []
    for payload in prover.openings(v.picks):
        assert WITHOUT_WEIGHT_ROWS not in payload
        index = payload["index"]
        claim, row, col = prover.commitment.tile(index)
        proof = Proof.decode(payload["plain_proof"])
        assert proof.weight_roots == claim.b_roots and proof.activation_roots == claim.a_roots
        assert proof.corner == (row, col) and col <= row // 4
        if not opened:
            # None of these attempts may consume a pick or complete the commitment.
            masked = products[index // 192].proof(0, 64).encode()
            # Try replacing only one operand after the root and picks have been fixed.
            seed = 2 * (index // CAUSAL_QK.tiles)
            a, b = random_activations(512, 1024, seed), random_activations(128, 1024, seed + 1)
            for left, right in ((a, random_activations(128, 1024, 10)), (random_activations(512, 1024, 10), b)):
                other = CommittedProduct(job.header, job.weights_keys, left, right)
                denied = v.open(dict(payload, plain_proof=other.proof(row, col).encode()))
                assert not denied.accepted and "another tile" in denied.reason
            for changed in (
                dict(plain_proof=masked),
                dict(plain_proof=payload["plain_proof"][:-8]),
                dict(plain_proof=KNOWN_WEIGHTS_PREFIX + payload["plain_proof"]),
                {WITHOUT_WEIGHT_ROWS: proof.encode_without_weight_rows()},
                dict(path=payload["path"][:-1]),
                dict(index=prover.commitment.tiles),
            ):
                rejected = v.open({**payload, **changed})
                assert not rejected.accepted and not rejected.completes and not rejected.work
            with monkeypatch.context() as m:
                m.setattr(Proof, "tile_hash", lambda self, header: (None, ""))
                denied = v.open(payload)
                assert not denied.accepted and "inadmissible" in denied.reason
        assert service.dispatch(CommitmentCall.OPEN, json.loads(json.dumps(payload)))["accepted"]
        assert not v.open(payload).accepted
        opened.append(index)
    assert opened == sorted(set(prover.commitment.picks(v.picks)))


def test_configured_verifier_accepts_compute_only_work_over_socket(tmp_path, monkeypatch):
    weights, settings, log = (tmp_path / name for name in ("w.safetensors", "verify.toml", "log.jsonl"))
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(128, 1024, dtype=torch.bfloat16)}, str(weights))
    settings.write_text(
        "committed_tiles = true\npicks_per_commitment = 64\nqk_batches = 1\nqk_products_per_batch = 1\n"
    )
    monkeypatch.setattr("pouw.upstream.job_header.os.urandom", np.random.default_rng(42).bytes)
    monkeypatch.setattr("pouw.verifier.jobs.time.time", lambda: 1_800_000_000.0)

    def exercise(server, address):
        try:
            with closing(RpcClient(address)) as client:
                job = JobMessage.from_dict(client.call(PluginCall.GET_JOB))
                matrix = CommittedProduct(
                    job.header,
                    job.listed_weights_keys(),
                    random_activations(512, 1024, 0),
                    random_activations(128, 1024, 1),
                )
                sender = PackedQKCommitter(job, [matrix], [captured(matrix)])
                params = sender.commit_params()
                dense = {k: v for k, v in params.items() if k != "layout"}
                assert not client.call(CommitmentCall.COMMIT, dense)["accepted"]
                assert client.call(CommitmentCall.COMMIT, params)["accepted"]
                for payload in sender.openings(64):
                    assert client.call(CommitmentCall.OPEN, payload)["accepted"]
        finally:
            stop_server(server)

    monkeypatch.setattr(cli, "_serve_until_stopped", exercise)
    socket = str(tmp_path / "qk.sock")
    cli.main(["verify", "--weights", str(weights), "--settings", str(settings), "--log", str(log), "--socket", socket])
    work = CommittedWork([json.loads(line) for line in log.read_text().splitlines()])
    assert work.refused == 1 and work.declared_credit() == 0
    assert work.credited() == work.qk_work()["credited_macs"] > 0


def test_qk_prover_rejects_wrong_inputs():
    v = verifier()
    job = v.issue()
    p = product(job)
    slots = b"".join(bytes([1 if col <= t else 0]) * 32 for t in range(128) for col in (0, 64))
    with pytest.raises(ValueError, match="another job"):
        PackedQKCommitter(verifier().issue().message(), [p], [slots])
    with pytest.raises(ValueError, match="geometry"):
        PackedQKCommitter(job.message(), [product(job, rows=64)], [slots])
    with pytest.raises(ValueError, match="duplicate"):
        PackedQKCommitter(job.message(), [p, p], [slots, slots])
    with pytest.raises(ValueError, match="one hash buffer"):
        PackedQKCommitter(job.message(), [p], [])
    with pytest.raises(ValueError):
        PackedQKCommitter(job.message(), [p], [slots[:-1]])
    with pytest.raises(ValueError, match="masked"):
        PackedQKCommitter(job.message(), [p], [slots[:32] + b"x" + slots[33:]])
    with pytest.raises(ValueError, match="missing digest"):
        PackedQKCommitter(job.message(), [p], [NO_HASH + slots[32:]])
