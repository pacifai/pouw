"""A matrix quantized to 8 bits, Q(A) or Q(B) in the protocol, as upstream's fp8 plugin holds it.

The plugin quantizes each row in blocks of eight values: an 8-bit code per
value, and one bf16 scale per block. The codes and the scales each have a
Merkle root, and the two together are the protocol's root_A or root_B.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from blake3 import blake3
from miner_base.prequant import DEFAULT_BLOCK_SIZE, PrequantMatrix

from .keys import WeightsKey

# The leaf size of the Merkle trees over a declared matrix. A keyed BLAKE3 hash is itself such a tree.
LEAF_BYTES = 1024
# The largest code of a block is this or one less, unless the whole block is zero.
LARGEST_CODE = 127
# The plugin holds an expert's gate and up matrices as this many rows of the one, then of the other, and so on.
EXPERT_INTERLEAVE = 16


@dataclass(frozen=True)
class QuantizedMatrix:
    # (rows, k) int8.
    codes: np.ndarray
    # (rows, k / 8) bf16, held as uint16 because NumPy has no bf16.
    scales: np.ndarray
    # The experts whose matrices are stacked here, with as many rows each. 0 for a dense matrix.
    experts: int = 0

    @classmethod
    def quantize(cls, matrix: np.ndarray | torch.Tensor) -> QuantizedMatrix:
        """Quantizes a float matrix with upstream's own code, from its bf16 values, as the plugin does."""
        encoded = PrequantMatrix.encode(torch.as_tensor(matrix).to(torch.bfloat16))
        return cls(encoded.int_values.numpy(), encoded.scales.view(torch.int16).numpy().view(np.uint16))

    @classmethod
    def stack(cls, parts: list[QuantizedMatrix]) -> QuantizedMatrix:
        """The parts' rows stacked into one matrix. Each row is quantized on its own."""
        return cls(np.concatenate([p.codes for p in parts]), np.concatenate([p.scales for p in parts]))

    @classmethod
    def stack_experts(cls, experts: list[tuple[QuantizedMatrix, QuantizedMatrix]]) -> QuantizedMatrix:
        """The gate and up matrices of a layer's experts, in the order in which the plugin holds and hashes the rows."""
        rows, _ = experts[0][0].shape
        if rows % EXPERT_INTERLEAVE:
            raise ValueError(f"an expert's {rows} gate rows are not a multiple of {EXPERT_INTERLEAVE}")
        blocks = [slice(start, start + EXPERT_INTERLEAVE) for start in range(0, rows, EXPERT_INTERLEAVE)]
        parts = [part for expert in experts for block in blocks for part in ((m, block) for m in expert)]
        return cls(
            np.concatenate([m.codes[block] for m, block in parts]),
            np.concatenate([m.scales[block] for m, block in parts]),
            len(experts),
        )

    def shard(self, index: int, count: int, along_inputs: bool) -> QuantizedMatrix:
        """The part one of `count` tensor-parallel GPUs holds: an equal slice of the inputs, or of the outputs.

        A slice of the inputs starts on a block of codes, so it is quantized as
        the matrix is there.
        """
        rows, k = self.shape
        size = k if along_inputs else rows
        if size % (count * DEFAULT_BLOCK_SIZE if along_inputs else count):
            raise ValueError(
                f"a {rows} x {k} matrix doesn't split {count} ways along its {'in' if along_inputs else 'out'}puts"
            )
        start, stop = index * size // count, (index + 1) * size // count
        if not along_inputs:
            return QuantizedMatrix(self.codes[start:stop], self.scales[start:stop])
        blocks = slice(start // DEFAULT_BLOCK_SIZE, stop // DEFAULT_BLOCK_SIZE)
        return QuantizedMatrix(
            np.ascontiguousarray(self.codes[:, start:stop]), np.ascontiguousarray(self.scales[:, blocks])
        )

    @property
    def shape(self) -> tuple[int, int]:
        return self.codes.shape

    def values(self) -> np.ndarray:
        """The matrix that the codes and scales stand for, as float64."""
        scales = (self.scales.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        return self.codes * np.repeat(scales, DEFAULT_BLOCK_SIZE, axis=1)

    def rounding_errors(self) -> np.ndarray:
        """The standard deviation of each value's rounding error, if the errors are spread evenly over a code's width.

        A code's width follows from the block's largest value and not from its
        scale, so that a prover can't widen it with small codes and a large scale.
        """
        rows, k = self.shape
        largest = np.abs(self.values()).reshape(rows, -1, DEFAULT_BLOCK_SIZE).max(axis=2)
        return np.repeat(largest / (LARGEST_CODE - 1) / math.sqrt(12), DEFAULT_BLOCK_SIZE, axis=1)

    def planes(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The codes and the scales as the tensors upstream's prover takes."""
        return torch.from_numpy(self.codes), torch.from_numpy(self.scales.view(np.int16)).view(torch.bfloat16)

    def roots(self, key: WeightsKey) -> tuple[bytes, bytes]:
        """The Merkle roots of the codes and of the scales under key, which make up root_B."""
        return self._root(self.codes, key), self._root(self.scales, key)

    @staticmethod
    def _root(plane: np.ndarray, key: WeightsKey) -> bytes:
        hasher = blake3(key=key.merkle_key, max_threads=blake3.AUTO)
        hasher.update(np.ascontiguousarray(plane).reshape(-1).view(np.uint8))
        hasher.update(bytes(-plane.nbytes % LEAF_BYTES))
        return hasher.digest()
