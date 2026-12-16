"""The verifier's weight roots equal the ones upstream's prover commits."""

import os

import numpy as np
import pytest
import torch
from miner_base.commitment import commit_planes
from miner_base.prequant import PrequantMatrix

from pouw.upstream import EncodedMatrix, WeightsKey
from pouw.upstream.encoding import MERKLE_LEAF

KEY = WeightsKey.new(None, target_bits=0x1D00FFFF, issued_at=0, random_bytes=os.urandom)


def _weights(n, k, seed=0):
    return torch.randn(n, k, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


# Leaf counts that are a power of two, odd, and one, and planes that end inside a leaf.
@pytest.mark.parametrize("n, k", [(64, 1024), (6, 1024), (7, 2048), (5, 1032), (1, 8), (3, 4096)])
def test_roots_equal_upstream_tree_roots(n, k):
    weights = _weights(n, k)
    upstream = commit_planes(PrequantMatrix.encode(weights).planes(), KEY.merkle_key, MERKLE_LEAF)
    assert EncodedMatrix.encode(weights).roots(KEY) == tuple(part.digest for part in upstream.parts)


def test_roots_differ_for_each_weights_key_and_any_changed_code():
    encoded = EncodedMatrix.encode(_weights(16, 1024))
    next_key = WeightsKey.new(KEY, target_bits=0x1D00FFFF, issued_at=0, random_bytes=os.urandom)
    assert encoded.roots(KEY) != encoded.roots(next_key)
    codes = encoded.codes.copy()
    codes[15, 1023] ^= 1
    assert EncodedMatrix(codes, encoded.scales).roots(KEY)[0] != encoded.roots(KEY)[0]


def test_stacked_parts_encode_like_the_fused_matrix():
    parts = [_weights(8, 1024, seed) for seed in range(3)]
    fused = EncodedMatrix.encode(torch.cat(parts))
    stacked = EncodedMatrix.stack([EncodedMatrix.encode(p) for p in parts])
    assert np.array_equal(stacked.codes, fused.codes) and np.array_equal(stacked.scales, fused.scales)
    assert stacked.shape == (24, 1024)


def test_float32_arrays_encode_like_their_bf16_rounding():
    weights = torch.randn(8, 1024, generator=torch.Generator().manual_seed(0))
    assert weights.to(torch.bfloat16).to(torch.float32).ne(weights).any()
    rounded = EncodedMatrix.encode(weights.to(torch.bfloat16))
    assert EncodedMatrix.encode(weights.numpy()).roots(KEY) == rounded.roots(KEY)
