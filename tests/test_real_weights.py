"""The honest and tampered cases on real tensors from a Llama checkpoint.

Needs data/llama-sample.safetensors. To create it, run:

    python -m pouw fetch-tensors data/llama-sample.safetensors \
        model.layers.0.self_attn.o_proj.weight \
        model.layers.20.self_attn.q_proj.weight \
        model.layers.20.self_attn.k_proj.weight \
        model.layers.20.self_attn.v_proj.weight
"""

from pathlib import Path

import pytest

from pouw.prover.cpu_prover import prove, random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import EncodedMatrix, Target
from pouw.verifier.checks import Verifier
from pouw.verifier.jobs import JobIssuer

SAMPLE = Path(__file__).parent.parent / "data" / "llama-sample.safetensors"
pytestmark = pytest.mark.skipif(not SAMPLE.exists(), reason="run python -m pouw fetch-tensors first")


@pytest.fixture(scope="module")
def weights():
    return DeclaredWeights.from_safetensors([SAMPLE])


@pytest.fixture
def verifier(weights):
    return Verifier(
        JobIssuer(Target.for_win_probability(1 / 4, 4096), interval_s=60, max_age_s=60, weights_key_interval_s=300),
        weights,
    )


def test_qkv_is_fused_like_vllm(weights):
    assert weights.matrices["model.layers.20.self_attn.qkv_proj.weight"].shape == (6144, 4096)


@pytest.mark.parametrize(
    "name", ["model.layers.0.self_attn.o_proj.weight", "model.layers.20.self_attn.qkv_proj.weight"]
)
def test_real_matrix_proof_is_accepted(verifier, weights, name):
    job = verifier.issuer.current()
    A = random_activations(64, 4096, seed=1)
    proof, _ = prove(job.header, job.weights_keys, A, weights.matrices[name], seed=2)
    verdict = verifier.check(proof.encode(), job.message().to_dict())
    assert verdict.accepted, verdict.reason
    assert verdict.weight == name


def test_real_matrix_with_one_changed_weight_is_rejected(verifier, weights):
    job = verifier.issuer.current()
    declared = weights.matrices["model.layers.0.self_attn.o_proj.weight"]
    codes = declared.codes.copy()
    codes[4000, 17] ^= 1
    changed = EncodedMatrix(codes, declared.scales)
    proof, _ = prove(job.header, job.weights_keys, random_activations(64, 4096, seed=1), changed, seed=2)
    verdict = verifier.check(proof.encode(), job.message().to_dict())
    assert not verdict.accepted
    assert verdict.reason.startswith("weight matrix is not")
