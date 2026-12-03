"""GPU attribution: each GPU ID gets its own jobs, and each proof names the ID it was made for.

The GPU IDs here are made up. The verifier can't tell a real UUID from a fake
one, which is the limit these tests document rather than test around.
"""

import base64
import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from pouw.cli import _tcp, main
from pouw.json_rpc import RpcClient, stop_server
from pouw.prover.cpu_prover import prove, random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import PluginCall, Target
from pouw.verifier.checks import Verifier
from pouw.verifier.jobs import KEEP_MAX_AGES, JobIssuer
from pouw.verifier.service import VerifierService

K = 1024
M = 64
WIN = 1 / 4
GPU_A = "GPU-aaaaaaaa-0000-0000-0000-000000000000"
GPU_B = "GPU-bbbbbbbb-0000-0000-0000-000000000000"
MATRIX = "model.layers.0.self_attn.o_proj.weight"


@pytest.fixture(scope="module")
def checkpoint():
    return {MATRIX: np.random.default_rng(1).standard_normal((256, K), dtype=np.float32) * 0.02}


def _verifier(checkpoint, attribute_gpus):
    issuer = JobIssuer(Target.for_win_probability(WIN, K), interval_s=60, max_age_s=60, weights_key_interval_s=300)
    return Verifier(issuer, DeclaredWeights.encode(checkpoint), attribute_gpus=attribute_gpus)


@pytest.fixture
def verifier(checkpoint):
    return _verifier(checkpoint, attribute_gpus=True)


def _prove(job, checkpoint):
    B = DeclaredWeights.encode(checkpoint).matrices[MATRIX]
    proof, _ = prove(job.header, job.weights_keys, random_activations(M, K, seed=7), B, seed=11)
    assert proof is not None
    return proof.encode()


def test_flag_off_ignores_gpu_id(checkpoint):
    verifier = _verifier(checkpoint, attribute_gpus=False)
    shared = verifier.issue()
    assert verifier.issue({"gpu_id": GPU_A}) == shared
    assert verifier.issue({"gpu_id": 12345}) == shared  # not even validated
    assert shared.gpu_id is None

    verdict = verifier.check(_prove(shared, checkpoint), shared.message().to_dict())
    assert verdict.accepted, verdict.reason
    assert verdict.gpu_id is None


def test_each_gpu_id_gets_a_different_header(verifier):
    a = verifier.issue({"gpu_id": GPU_A})
    b = verifier.issue({"gpu_id": GPU_B})
    shared = verifier.issue({})
    assert len({a.header, b.header, shared.header}) == 3
    assert (a.gpu_id, b.gpu_id, shared.gpu_id) == (GPU_A, GPU_B, None)
    # Asking again within the interval returns the same job for that GPU.
    assert verifier.issue({"gpu_id": GPU_A}) == a


def test_each_gpu_job_refreshes_on_the_interval(verifier):
    a = verifier.issuer.current(now=1000.0, gpu_id=GPU_A)
    assert verifier.issuer.current(now=1000.0 + verifier.issuer.interval_s, gpu_id=GPU_A) != a


def test_proof_is_credited_to_the_gpu_whose_job_it_used(verifier, checkpoint):
    job_a = verifier.issue({"gpu_id": GPU_A})
    verdict = verifier.check(_prove(job_a, checkpoint), job_a.message().to_dict())
    assert verdict.accepted, verdict.reason
    assert verdict.gpu_id == GPU_A
    assert verdict.weight == MATRIX


def test_proof_cannot_be_relabeled_to_another_gpu(verifier, checkpoint):
    job_a = verifier.issue({"gpu_id": GPU_A})
    job_b = verifier.issue({"gpu_id": GPU_B})
    proof = _prove(job_a, checkpoint)

    # Submitting A's proof under B's job fails: A's header seeded the noise.
    verdict = verifier.check(proof, job_b.message().to_dict())
    assert not verdict.accepted
    assert verdict.reason.startswith("proof verification failed")

    # Extra fields naming B are ignored: the credit comes from the header alone.
    verdict = verifier.check(proof, {**job_a.message().to_dict(), "gpu_id": GPU_B})
    assert verdict.accepted, verdict.reason
    assert verdict.gpu_id == GPU_A


def test_missing_gpu_id_gets_the_shared_job(verifier, checkpoint):
    shared = verifier.issue()
    assert verifier.issue({}) == shared
    assert verifier.issue({"gpu_id": None}) == shared
    verdict = verifier.check(_prove(shared, checkpoint), shared.message().to_dict())
    assert verdict.accepted, verdict.reason
    assert verdict.gpu_id is None


@pytest.mark.parametrize("bad", [12345, "", "x" * 129])
def test_malformed_gpu_id_is_refused(verifier, bad):
    with pytest.raises(ValueError):
        verifier.issue({"gpu_id": bad})


def test_gpu_ids_with_live_jobs_are_capped():
    issuer = JobIssuer(
        Target.for_win_probability(WIN, K), interval_s=60, max_age_s=60, weights_key_interval_s=300, max_gpu_ids=2
    )
    issuer.current(now=0, gpu_id=GPU_A)
    issuer.current(now=0, gpu_id=GPU_B)
    with pytest.raises(ValueError, match="too many GPU IDs"):
        issuer.current(now=0, gpu_id="GPU-c")
    assert issuer.current(now=0).gpu_id is None
    assert issuer.current(now=60, gpu_id=GPU_A).gpu_id == GPU_A

    # Once B's job is forgotten, its slot is free.
    later = 60 + KEEP_MAX_AGES * issuer.max_age_s - 1
    assert issuer.current(now=later, gpu_id="GPU-c").gpu_id == "GPU-c"


def test_tcp_defaults_to_localhost():
    assert _tcp("5000") == ("127.0.0.1", 5000)
    assert _tcp("0.0.0.0:5000") == ("0.0.0.0", 5000)


def test_verifier_refuses_remote_tcp_without_the_flag(tmp_path):
    with pytest.raises(SystemExit, match="--allow-remote"):
        main(["verify", "--weights", str(tmp_path / "none.safetensors"), "--tcp", "0.0.0.0:5000"])


def test_cpu_prover_gpu_id_over_the_socket(verifier, checkpoint, tmp_path):
    weights = tmp_path / "w.safetensors"
    save_file({MATRIX: torch.from_numpy(checkpoint[MATRIX]).to(torch.bfloat16)}, str(weights))
    sock, log = str(tmp_path / "gw.sock"), tmp_path / "log.jsonl"
    server = VerifierService(verifier, log).start(sock)
    try:
        prove_args = ["prove", "--weights", str(weights), "--matrix", MATRIX, "--socket", sock, "--proofs", "1"]
        prove_args += ["--m", str(M)]
        main([*prove_args, "--gpu-id", GPU_A])
        main(prove_args)

        # A malformed ID comes back as a JSON-RPC error.
        client = RpcClient(sock)
        with pytest.raises(RuntimeError, match="gpu_id"):
            client.call(PluginCall.GET_JOB, {"gpu_id": ""})
        job = client.call(PluginCall.GET_JOB, {"gpu_id": GPU_B})
        assert base64.b64decode(job["incomplete_header_bytes"]) == verifier.issue({"gpu_id": GPU_B}).header.raw
        client.close()
    finally:
        stop_server(server)

    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(r["accepted"], r["gpu_id"]) for r in rows] == [(True, GPU_A), (True, None)]
