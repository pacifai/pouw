"""Matrices quantized, hashed and opened as upstream's own code does."""

import os

import numpy as np
import pytest
import torch
from helpers import K, M, N, new_issuer, random_weights
from miner_base.commitment import commit_planes
from miner_base.prequant import PrequantMatrix

from pouw.prover import random_activations
from pouw.upstream import NoisyProduct, OpenedTile, QuantizedMatrix, WeightsKey, WeightTree
from pouw.upstream.quantized_matrix import LEAF_BYTES

KEY = WeightsKey.new(None, now=0, random_bytes=os.urandom)


def _weights(n, k, seed=0):
    return torch.randn(n, k, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


# Leaf counts that are a power of two, odd, and one, and planes that end inside a leaf.
@pytest.mark.parametrize("n, k", [(64, 1024), (6, 1024), (7, 2048), (5, 1032), (1, 8), (3, 4096)])
def test_roots_equal_upstream_tree_roots(n, k):
    weights = _weights(n, k)
    upstream = commit_planes(PrequantMatrix.encode(weights).planes(), KEY.merkle_key, LEAF_BYTES)
    assert QuantizedMatrix.quantize(weights).roots(KEY) == tuple(part.digest for part in upstream.parts)


def test_roots_differ_for_each_weights_key_and_any_changed_code():
    quantized = QuantizedMatrix.quantize(_weights(16, 1024))
    next_key = WeightsKey.new(KEY, now=0, random_bytes=os.urandom)
    assert quantized.roots(KEY) != quantized.roots(next_key)
    codes = quantized.codes.copy()
    codes[15, 1023] ^= 1
    assert QuantizedMatrix(codes, quantized.scales).roots(KEY)[0] != quantized.roots(KEY)[0]


def test_stacked_parts_quantize_like_the_fused_matrix():
    parts = [_weights(8, 1024, seed) for seed in range(3)]
    fused = QuantizedMatrix.quantize(torch.cat(parts))
    stacked = QuantizedMatrix.stack([QuantizedMatrix.quantize(p) for p in parts])
    assert np.array_equal(stacked.codes, fused.codes) and np.array_equal(stacked.scales, fused.scales)
    assert stacked.shape == (24, 1024)


def test_float32_arrays_quantize_like_their_bf16_rounding():
    weights = torch.randn(8, 1024, generator=torch.Generator().manual_seed(0))
    assert weights.to(torch.bfloat16).to(torch.float32).ne(weights).any()
    rounded = QuantizedMatrix.quantize(weights.to(torch.bfloat16))
    assert QuantizedMatrix.quantize(weights.numpy()).roots(KEY) == rounded.roots(KEY)


@pytest.mark.parametrize("shape", [(3, 96), (1, 1024), (2, 1024), (5, 1000), (64, 1024), (129, 2048)])
def test_weight_tree_opens_rows_as_upstream_s_tree_does(shape):
    rng = np.random.default_rng(shape[0])
    codes = rng.integers(-128, 128, shape, dtype=np.int8)
    scales = rng.integers(0, 1 << 16, (shape[0], shape[1] // 8), dtype=np.uint16)
    matrix = QuantizedMatrix(codes, scales)
    ours, theirs = WeightTree(matrix, KEY), commit_planes(matrix.planes(), KEY.merkle_key, LEAF_BYTES)
    for rows in (range(1), range(shape[0] - 1, shape[0]), range(shape[0])):
        for mine, upstream in zip(ours.open(rows), theirs.open(list(rows))):
            proof = upstream.proof
            assert mine.root == bytes(proof.root) and mine.total_leaves == proof.total_leaves
            assert mine.leaf_indices == tuple(proof.leaf_indices)
            assert mine.leaves == tuple(bytes(leaf) for leaf in proof.leaf_data)
            assert mine.siblings == tuple(bytes(sibling) for sibling in proof.siblings)


def test_weight_rows_left_out_of_an_opened_tile_come_back_byte_for_byte():
    A, B = random_activations(M, K, seed=7), QuantizedMatrix.quantize(random_weights())
    product = NoisyProduct(new_issuer().issue(), A, B)
    tree = WeightTree(B, product.weights_key)
    for row, col in ((0, 0), (M - 4, N - 64)):
        opened = product.open(row, col)
        encoded, whole = opened.encode(), opened.plain.to_base64()
        assert len(encoded) < len(whole) / 10
        assert OpenedTile.decode(encoded, lambda: tree, range(col, col + 64)).plain.to_base64() == whole
