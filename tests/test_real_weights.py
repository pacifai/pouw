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
from helpers import PICKS, commit, new_issuer, open_all

from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import EncodedMatrix
from pouw.verifier.commitments import CommittedTilesVerifier

SAMPLE = Path(__file__).parent.parent / "data" / "llama-sample.safetensors"
pytestmark = pytest.mark.skipif(not SAMPLE.exists(), reason="run python -m pouw fetch-tensors first")


@pytest.fixture(scope="module")
def weights():
    return DeclaredWeights.from_safetensors([SAMPLE])


@pytest.fixture
def verifier(weights):
    return CommittedTilesVerifier(new_issuer(), weights, picks=PICKS)


def test_qkv_is_fused_like_vllm(weights):
    assert weights.matrices["model.layers.20.self_attn.qkv_proj.weight"].shape == (6144, 4096)


@pytest.mark.parametrize(
    "name", ["model.layers.0.self_attn.o_proj.weight", "model.layers.20.self_attn.qkv_proj.weight"]
)
def test_real_matrix_is_accepted(verifier, weights, name):
    client, verdict, proofs, tree = commit(verifier, weights.matrices[name])
    assert verdict["accepted"] and verdict["weights"] == [name]
    assert all(opening["accepted"] for opening in open_all(client, verdict, proofs, tree))


def test_real_matrix_with_one_changed_weight_is_refused(verifier, weights):
    declared = weights.matrices["model.layers.0.self_attn.o_proj.weight"]
    codes = declared.codes.copy()
    codes[4000, 17] ^= 1
    assert commit(verifier, EncodedMatrix(codes, declared.scales))[1]["check"] == "declared_weights"
