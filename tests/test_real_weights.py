"""The main cases on real tensors from a Llama 3.1 8B checkpoint.

Needs data/llama-sample.safetensors, about 80 MB. To create it, run:

    python -m pouw fetch-tensors data/llama-sample.safetensors \
        model.layers.0.self_attn.o_proj.weight \
        model.layers.20.self_attn.q_proj.weight \
        model.layers.20.self_attn.k_proj.weight \
        model.layers.20.self_attn.v_proj.weight
"""

from pathlib import Path

import pytest
from helpers import MAX_KEY_AGE_S, O_PROJ, PICKS, issue, multiplied, new_issuer, open_all

from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import QuantizedMatrix
from pouw.verifier.check import Check, Verifier
from pouw.verifier.key_source import IssuedKeys

SAMPLE = Path(__file__).parent.parent / "data" / "llama-sample.safetensors"
QKV = "model.layers.20.self_attn.qkv_proj.weight"
pytestmark = pytest.mark.skipif(not SAMPLE.exists(), reason="run python -m pouw fetch-tensors first")


@pytest.fixture(scope="module")
def weights():
    return DeclaredWeights.from_safetensors([SAMPLE])


@pytest.fixture
def verifier(weights):
    return Verifier(IssuedKeys(new_issuer()), weights, PICKS, MAX_KEY_AGE_S)


def test_qkv_is_fused_like_vllm(weights):
    assert weights.matrices[QKV].shape == (6144, 4096)


def test_commitment_to_two_real_matrices_is_credited(verifier, weights):
    prover = multiplied(issue(verifier), weights.matrices[O_PROJ], weights.matrices[QKV], m=4)
    committed = verifier.commit(prover.commit())
    assert committed.accepted and committed.matrices == [O_PROJ, QKV]
    opened = open_all(verifier, prover)
    assert all(o.accepted for o in opened) and opened[-1].credit > 0


def test_real_matrix_with_one_changed_weight_is_refused(verifier, weights):
    declared = weights.matrices[O_PROJ]
    codes = declared.codes.copy()
    codes[4000, 17] ^= 1
    prover = multiplied(issue(verifier), QuantizedMatrix(codes, declared.scales), m=4)
    assert verifier.commit(prover.commit()).check == Check.DECLARED_WEIGHTS
