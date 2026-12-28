"""Weights in the form upstream's fp8 plugin commits them.

The plugin serves a bf16 checkpoint by encoding each weight matrix along its
rows, in blocks of eight values: an 8-bit code per value, and one bf16 scale
per block. A proof commits to both planes, each through its own Merkle root.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from blake3 import blake3
from miner_base.prequant import DEFAULT_BLOCK_SIZE, PrequantMatrix
from miner_base.protocol import HashId

from .keys import WeightsKey

# The plugin's leaf size. A keyed BLAKE3 hash is itself a Merkle tree over leaves of this size.
MERKLE_LEAF = HashId.BLAKE3_CHUNK_1024


@dataclass(frozen=True)
class QuantizedMatrix:
    # (rows, k) int8.
    codes: np.ndarray
    # (rows, k / 8) bf16, held as uint16 because NumPy has no bf16.
    scales: np.ndarray

    @classmethod
    def encode(cls, matrix: np.ndarray | torch.Tensor) -> QuantizedMatrix:
        """Encodes a float matrix with upstream's own encoder, from its bf16 values, as the plugin holds it."""
        encoded = PrequantMatrix.encode(torch.as_tensor(matrix).to(torch.bfloat16))
        return cls(encoded.int_values.numpy(), encoded.scales.view(torch.int16).numpy().view(np.uint16))

    @classmethod
    def stack(cls, parts: list[QuantizedMatrix]) -> QuantizedMatrix:
        """The encoding of the parts' rows stacked into one matrix. Rows encode independently."""
        return cls(np.concatenate([p.codes for p in parts]), np.concatenate([p.scales for p in parts]))

    def shard(self, index: int, count: int, along_inputs: bool) -> QuantizedMatrix:
        """The part one of `count` tensor-parallel GPUs holds: an equal slice of the inputs, or of the outputs.

        A slice of the inputs starts on a block of codes, so it encodes as the
        matrix does there.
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

    def planes(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The codes and the scales as the tensors upstream's prover takes."""
        return torch.from_numpy(self.codes), torch.from_numpy(self.scales.view(np.int16)).view(torch.bfloat16)

    def roots(self, key: WeightsKey) -> tuple[bytes, bytes]:
        """The Merkle roots a proof carries for this matrix under key: the codes' root, then the scales'."""
        return self._root(self.codes, key), self._root(self.scales, key)

    @staticmethod
    def _root(plane: np.ndarray, key: WeightsKey) -> bytes:
        hasher = blake3(key=key.merkle_key, max_threads=blake3.AUTO)
        hasher.update(np.ascontiguousarray(plane).reshape(-1).view(np.uint8))
        hasher.update(bytes(-plane.nbytes % MERKLE_LEAF.chunk_len))
        return hasher.digest()
