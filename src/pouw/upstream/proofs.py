"""Proofs in upstream's fp8 format, and the prover's side of building them.

A proof opens the rows of A and of B that one winning tile used, as 8-bit
codes and bf16 scales, with Merkle paths to each plane's root. Upstream's
verify rebuilds both sides' noise, recomputes the tile bit for bit as the
proof's GPU type would, and checks its hash against the target.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import StrEnum
from typing import Callable, TypeVar

from blake3 import blake3
from miner_base.block_submission import OpenedBlockInfo, PrebuiltCommitment, create_proof
from miner_base.commitment import commit_planes
from miner_base.protocol import Device as ProverDevice
from miner_base.protocol import MiningConfiguration, commitment_keys
from pearl_mining import (
    CERT_VERSION_PLAIN_FP8,
    Device,
    HashId,
    PlainProofV4,
    Quant,
    tile_hash_v4,
    verify_plain_proof_for_cert_version,
)

from .encoding import EncodedMatrix
from .job_header import JobHeader, WeightsKey

T = TypeVar("T")

# Upstream calls it the certificate version.
PROOF_FORMAT_VERSION = CERT_VERSION_PLAIN_FP8
TILE_ID_BYTES = 16


class GpuType(StrEnum):
    """The GPU family whose arithmetic recomputes a proof's tile. Upstream calls it the device."""

    H100 = "H100"
    B200 = "B200"


@dataclass(frozen=True)
class TileShape:
    """The consecutive rows of A and of B that one tile covers."""

    rows: int
    cols: int

    @property
    def outputs(self) -> int:
        return self.rows * self.cols

    def corners(self, m: int, n: int) -> list[tuple[int, int]]:
        """The first row of A and of B of every tile of an m x n product."""
        return [(r, c) for r in range(0, m - self.rows + 1, self.rows) for c in range(0, n - self.cols + 1, self.cols)]


@dataclass(frozen=True)
class ProofFormat:
    """How a proof says its tile was computed. The prover writes every field, and upstream's verify follows them."""

    gpu_type: GpuType
    tile: TileShape
    noise_rank: int
    quantization: str
    # Leaf sizes of A's and of B's Merkle trees.
    merkle_leaves: tuple[str, str]

    def differences(self, other: ProofFormat) -> list[str]:
        return [f.name for f in fields(self) if getattr(self, f.name) != getattr(other, f.name)]


# What upstream's plugin produces on an H100.
GPU_FORMAT = ProofFormat(
    gpu_type=GpuType.H100,
    tile=TileShape(rows=4, cols=64),
    noise_rank=32,
    quantization=str(Quant.Fp8E4M3Prequant),
    merkle_leaves=(str(HashId.Blake3Chunk1024), str(HashId.Blake3Chunk1024)),
)
GPU_TILE = GPU_FORMAT.tile


@dataclass(frozen=True)
class Proof:
    plain: PlainProofV4

    # An encoded proof starts with the job's parameters, in 144 bytes, then the byte length of the
    # weights keys newer than the proof's, then those keys.
    NEWER_KEYS_LENGTH = slice(144, 152)
    # A's leaf count and its first leaf's length come between the keys and A's first opened leaf.
    A_LEAF_PREFIX_BYTES = 16

    @classmethod
    def decode(cls, encoded: str) -> Proof:
        return cls(cls._guarded(PlainProofV4.from_base64, encoded))

    def encode(self) -> str:
        return self.plain.to_base64()

    @classmethod
    def a_leaf_offset(cls, raw: bytes) -> int:
        """Byte offset, in a proof's bytes, of the first Merkle leaf it opens in A's codes."""
        newer_keys = int.from_bytes(raw[cls.NEWER_KEYS_LENGTH], "little")
        return cls.NEWER_KEYS_LENGTH.stop + newer_keys + cls.A_LEAF_PREFIX_BYTES

    @property
    def shape(self) -> tuple[int, int, int]:
        """(m, n, k): A is m x k, and the weight matrix is n x k."""
        return self.plain.a.num_rows, self.plain.b.num_rows, self.plain.common.k

    @property
    def rows(self) -> list[int]:
        return list(self.plain.values_a.row_indices)

    @property
    def cols(self) -> list[int]:
        return list(self.plain.values_b.row_indices)

    @property
    def corner(self) -> tuple[int | None, int | None]:
        """The first row of A and of B that the proof opens. A proof can list any number of rows, even none."""
        return next(iter(self.rows), None), next(iter(self.cols), None)

    @property
    def weight_roots(self) -> tuple[bytes, bytes]:
        """The Merkle roots of the weight matrix's codes and of its scales."""
        return bytes(self.plain.values_b.root), bytes(self.plain.scales_b.root)

    @property
    def activation_roots(self) -> tuple[bytes, bytes]:
        return bytes(self.plain.values_a.root), bytes(self.plain.scales_a.root)

    @property
    def weights_key(self) -> WeightsKey:
        return WeightsKey(bytes(self.plain.ancestor_header.to_bytes()))

    @property
    def is_moe(self) -> bool:
        return self.plain.moe is not None

    @property
    def format(self) -> ProofFormat:
        common, a, b = self.plain.common, self.plain.a, self.plain.b
        return ProofFormat(
            gpu_type=next(t for t in GpuType if getattr(Device, t.value) == common.device),
            tile=TileShape(a.tile_size, b.tile_size),
            noise_rank=common.r,
            quantization=str(common.quant),
            merkle_leaves=(str(a.hash_id), str(b.hash_id)),
        )

    def tile_id(self) -> bytes:
        """Identifies the tile under its job: every plane's root, and the opened rows of A and of B."""
        p = self.plain
        h = blake3(b"".join(bytes(plane.root) for plane in (p.values_a, p.scales_a, p.values_b, p.scales_b)))
        for indices in (self.rows, self.cols):
            h.update(len(indices).to_bytes(8, "little"))
            h.update(b"".join(i.to_bytes(8, "little") for i in indices))
        return h.digest(length=TILE_ID_BYTES)

    def wins(self, header: JobHeader, target_bits: int | None = None) -> tuple[bool, str]:
        """Upstream's verdict: whether the tile wins against the header's target, or against target_bits."""
        try:
            return self._guarded(
                verify_plain_proof_for_cert_version, PROOF_FORMAT_VERSION, header.upstream(), self.plain, target_bits
            )
        except ValueError as e:
            return False, str(e)

    def tile_hash(self, header: JobHeader) -> tuple[bytes | None, str]:
        """The tile's hash, whatever the target, and why upstream's verify would reject the proof, if it would.

        A tile that upstream's acceptance rule rejects has no hash and no problem.
        """
        try:
            return self._guarded(tile_hash_v4, header.upstream(), self.plain), ""
        except ValueError as e:
            return None, str(e)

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
    """A multiplication A·Bᵀ under a job, committed as the plugin commits it: one keyed Merkle tree per plane.

    The weights are keyed by weights_keys[key_age], where the keys are the
    job's, newest first.
    """

    def __init__(
        self,
        header: JobHeader,
        weights_keys: tuple[WeightsKey, ...],
        A: EncodedMatrix,
        B: EncodedMatrix,
        format: ProofFormat = GPU_FORMAT,
        key_age: int = 0,
    ):
        self.header = header
        self.weights_key = weights_keys[key_age]
        self.newer_keys = weights_keys[:key_age]
        self.tile = format.tile
        self.shape = (A.shape[0], B.shape[0])
        self._a, self._b = A.planes(), B.planes()
        self._config = MiningConfiguration(
            device={GpuType.H100: ProverDevice.HOPPER, GpuType.B200: ProverDevice.BLACKWELL}[format.gpu_type],
            common_dim=A.shape[1],
            rank=format.noise_rank,
            tile_rows=format.tile.rows,
            tile_cols=format.tile.cols,
        )
        key_a, key_b = commitment_keys(header.raw, self.weights_key.raw)
        self._a_tree = PrebuiltCommitment(commit_planes(self._a, key_a, self._config.a_hash_id), key_a)
        self._b_tree = PrebuiltCommitment(commit_planes(self._b, key_b, self._config.b_hash_id), key_b)

    def tile_corners(self) -> list[tuple[int, int]]:
        return self.tile.corners(*self.shape)

    def proof(self, row: int, col: int) -> Proof:
        """The proof for the tile whose first rows of A and of B are row and col."""
        opened = OpenedBlockInfo(
            a_row_indices=tuple(range(row, row + self.tile.rows)),
            b_column_indices=tuple(range(col, col + self.tile.cols)),
            a_codes=self._a[0],
            a_scales=self._a[1],
            b_codes=self._b[0],
            b_scales=self._b[1],
            mining_config=self._config,
            b_commitment=self._b_tree,
            a_commitment=self._a_tree,
        )
        newer = [key.raw for key in self.newer_keys]
        return Proof(create_proof(opened, self.header.upstream(), self.weights_key.raw, newer))
