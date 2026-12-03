"""Proofs in upstream's format, and the Merkle trees they open.

A proof opens the rows of A and the columns of B that one winning tile used,
with Merkle paths to each matrix's root. Upstream's verify rebuilds the tile's
noise from the job header, recomputes the tile, and checks its hash against
the target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, TypeVar

import numpy as np
from blake3 import blake3
from pearl_mining import (
    MERKLE_LEAF_SIZE,
    MatrixMerkleProof,
    MerkleTree,
    MiningConfiguration,
    MMAType,
    PeriodicPattern,
    PlainProof,
    verify_plain_proof_for_cert_version,
)

from .job_header import JobHeader

T = TypeVar("T")

# Upstream calls it the certificate version. Version 3 salts the noise seeds with the matrix dimensions.
PROOF_FORMAT_VERSION = 3
TILE_ID_BYTES = 16


@dataclass(frozen=True)
class TileShape:
    """The rows and columns one tile covers, as offsets from its corner, and the rank of its noise."""

    noise_rank: int
    rows: tuple[int, ...]
    cols: tuple[int, ...]

    @property
    def outputs(self) -> int:
        return len(self.rows) * len(self.cols)

    def config(self, k: int) -> MiningConfiguration:
        return MiningConfiguration(
            common_dim=k,
            rank=self.noise_rank,
            mma_type=MMAType.Int7xInt7ToInt32,
            rows_pattern=PeriodicPattern.from_list(list(self.rows)),
            cols_pattern=PeriodicPattern.from_list(list(self.cols)),
            moe=None,
        )

    def merkle_key(self, header: JobHeader, k: int) -> bytes:
        """The key of every Merkle tree in a job, for tiles of this shape."""
        return blake3(header.raw + bytes(self.config(k).to_bytes())).digest()

    def starts(self, offsets: tuple[int, ...], dim: int) -> list[int]:
        """Where along one dimension a tile may start, for this shape's rows or columns."""
        periodic = PeriodicPattern.from_list(list(offsets))
        return [i for i in range(dim) if periodic.offset_is_valid(i) and i + max(offsets) < dim]


# Upstream's MinerSettings defaults, which the plugin uses.
GPU_TILE = TileShape(
    noise_rank=128,
    rows=(0, 8),
    cols=tuple(c + d for c in range(0, 256, 8) for d in (0, 1)),
)


class MatrixTree:
    @staticmethod
    def build(matrix: np.ndarray, key: bytes) -> MerkleTree:
        """The keyed Merkle tree over an int8 matrix, rows laid end to end and zero-padded to whole leaves."""
        data = matrix.tobytes()
        return MerkleTree(data + bytes(-len(data) % MERKLE_LEAF_SIZE), key)


def matrix_root(matrix: np.ndarray, key: bytes) -> bytes:
    """The Merkle root a proof uses for an int8 matrix."""
    return bytes(MatrixTree.build(matrix, key).root)


@dataclass(frozen=True)
class Proof:
    plain: PlainProof

    # Byte offset of A's first opened row in an encoded proof: four 8-byte sizes
    # (m, n, k, noise rank), then A's leaf count and leaf length.
    A_FIRST_ROW_OFFSET = 48

    @classmethod
    def decode(cls, encoded: str) -> Proof:
        return cls(cls._guarded(PlainProof.from_base64, encoded))

    def encode(self) -> str:
        return self.plain.to_base64()

    @property
    def shape(self) -> tuple[int, int, int]:
        """(m, n, k): A is m x k, and the weight matrix is n x k."""
        return self.plain.m, self.plain.n, self.plain.k

    @property
    def rows(self) -> list[int]:
        return list(self.plain.a.row_indices)

    @property
    def cols(self) -> list[int]:
        return list(self.plain.bt.row_indices)

    @property
    def corner(self) -> tuple[int | None, int | None]:
        """The first row of A and column of B that the proof opens. A proof can list any number, even none."""
        return next(iter(self.rows), None), next(iter(self.cols), None)

    @property
    def weight_root(self) -> bytes:
        return bytes(self.plain.bt.root)

    @property
    def is_moe(self) -> bool:
        return self.plain.moe is not None

    def has_tile(self, tile: TileShape) -> bool:
        """Whether the opened rows and columns and the noise rank are exactly tile's."""
        rows, cols = self.rows, self.cols

        def implied_config() -> bytes:
            implied = TileShape(
                self.plain.noise_rank,
                tuple(r - min(rows) for r in rows),
                tuple(c - min(cols) for c in cols),
            )
            return bytes(implied.config(self.plain.k).to_bytes())

        try:
            return self._guarded(implied_config) == bytes(tile.config(self.plain.k).to_bytes())
        except ValueError:
            return False

    def tile_id(self) -> bytes:
        """Identifies the tile: both matrices' roots, and the opened rows and columns."""
        h = blake3(bytes(self.plain.a.root) + self.weight_root)
        for indices in (self.rows, self.cols):
            h.update(len(indices).to_bytes(8, "little"))
            h.update(b"".join(i.to_bytes(8, "little") for i in indices))
        return h.digest(length=TILE_ID_BYTES)

    def wins(self, header: JobHeader, target_bits: int | None = None) -> tuple[bool, str]:
        """Upstream's verdict: whether the tile wins against the header's target, or against target_bits."""
        args = (PROOF_FORMAT_VERSION, header.upstream(), self.plain)
        try:
            return self._guarded(
                verify_plain_proof_for_cert_version, *args, *(() if target_bits is None else (target_bits,))
            )
        except ValueError as e:
            return False, str(e)

    @staticmethod
    def _guarded(fn: Callable[..., T], *args: object) -> T:
        """Calls into upstream, and raises a Rust panic there as a ValueError."""
        try:
            return fn(*args)
        except BaseException as e:
            # pyo3 raises a panic as PanicException, which derives from BaseException and isn't importable.
            if type(e).__name__ != "PanicException":
                raise
            raise ValueError(f"upstream panicked: {e}") from e


class CommittedProduct:
    """A multiplication A·Bᵀ under a job, committed as the plugin commits it: one keyed Merkle tree per matrix."""

    def __init__(self, header: JobHeader, A: np.ndarray, Bt: np.ndarray, tile: TileShape = GPU_TILE):
        self.tile = tile
        self.a_shape, self.bt_shape = A.shape, Bt.shape
        key = tile.merkle_key(header, A.shape[1])
        self._tree_a = MatrixTree.build(A, key)
        self._tree_b = MatrixTree.build(Bt, key)

    def tile_corners(self) -> list[tuple[int, int]]:
        m, n = self.a_shape[0], self.bt_shape[0]
        return [(r, c) for r in self.tile.starts(self.tile.rows, m) for c in self.tile.starts(self.tile.cols, n)]

    def proof(self, row: int, col: int) -> Proof:
        """The proof for the tile whose corner is (row, col)."""
        (m, k), (n, _) = self.a_shape, self.bt_shape
        rows = [row + d for d in self.tile.rows]
        cols = [col + d for d in self.tile.cols]
        a = MatrixMerkleProof(
            self._tree_a.get_multileaf_proof(MerkleTree.compute_leaf_indices_from_rows(rows, (m, k))), rows
        )
        b = MatrixMerkleProof(
            self._tree_b.get_multileaf_proof(MerkleTree.compute_leaf_indices_from_rows(cols, (n, k))), cols
        )
        return Proof(PlainProof(m, n, k, self.tile.noise_rank, a, b, None))
