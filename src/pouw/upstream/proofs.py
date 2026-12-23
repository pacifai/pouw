"""Proofs in upstream's fp8 format, and the prover's side of building them.

A proof opens the rows of A and of B that one winning tile used, as 8-bit
codes and bf16 scales, with Merkle paths to each plane's root. Upstream's
verify rebuilds both sides' noise, recomputes the tile bit for bit as the
proof's GPU type would, and checks its hash against the target.
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from dataclasses import dataclass, fields, replace
from enum import StrEnum
from typing import Callable, TypeVar

import numpy as np
from blake3 import blake3
from miner_base.block_submission import OpenedBlockInfo, PrebuiltCommitment, create_proof
from miner_base.commitment import commit_planes
from miner_base.protocol import Device as ProverDevice
from miner_base.protocol import MiningConfiguration, commitment_keys
from pearl_blake3 import MerkleTree, chunk_cvs, parent_cvs, root_cv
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
# The leaf size GPU_FORMAT names for both matrices' Merkle trees.
GPU_LEAF_BYTES = 1024


@dataclass(frozen=True)
class OpenedPlane:
    """The rows a proof opens in one plane of a matrix, its codes or its scales, as upstream encodes them."""

    leaves: tuple[bytes, ...]
    leaf_indices: tuple[int, ...]
    total_leaves: int
    root: bytes
    siblings: tuple[bytes, ...]
    rows: tuple[int, ...]

    INT_BYTES = 8
    HASH_BYTES = 32

    @classmethod
    def read(cls, raw: bytes, start: int) -> tuple[OpenedPlane, int]:
        """The plane encoded at start, and where it ends. Raises ValueError for bytes that hold none."""
        at = start

        def take(length: int) -> bytes:
            nonlocal at
            if not 0 <= length <= len(raw) - at:
                raise ValueError("opened plane runs past the proof's end")
            at += length
            return raw[at - length : at]

        def number() -> int:
            return int.from_bytes(take(cls.INT_BYTES), "little")

        def items(size: int) -> list[bytes]:
            packed = take(number() * size)
            return [packed[i : i + size] for i in range(0, len(packed), size)]

        count = number()
        if count * cls.INT_BYTES > len(raw) - at:
            raise ValueError("opened plane lists more leaves than the proof holds")
        leaves = tuple(take(number()) for _ in range(count))
        leaf_indices = tuple(int.from_bytes(i, "little") for i in items(cls.INT_BYTES))
        total_leaves, root = number(), take(cls.HASH_BYTES)
        siblings = tuple(items(cls.HASH_BYTES))
        rows = tuple(int.from_bytes(i, "little") for i in items(cls.INT_BYTES))
        return cls(leaves, leaf_indices, total_leaves, root, siblings, rows), at

    def packed(self) -> bytes:
        def number(n: int) -> bytes:
            return n.to_bytes(self.INT_BYTES, "little")

        def numbers(ns: tuple[int, ...]) -> bytes:
            return number(len(ns)) + b"".join(map(number, ns))

        leaves = number(len(self.leaves)) + b"".join(number(len(leaf)) + leaf for leaf in self.leaves)
        siblings = number(len(self.siblings)) + b"".join(self.siblings)
        return (
            leaves + numbers(self.leaf_indices) + number(self.total_leaves) + self.root + siblings + numbers(self.rows)
        )

    def without_leaves(self) -> OpenedPlane:
        return replace(self, leaves=(), leaf_indices=(), siblings=())


class PlaneTree:
    """One plane's Merkle tree as upstream hashes it, kept as its hashes only. The plane supplies the leaves."""

    HASH = OpenedPlane.HASH_BYTES

    def __init__(self, plane: np.ndarray, key: bytes):
        self._rows, self._row_bytes = plane.shape[0], plane.shape[1] * plane.itemsize
        self._bytes = np.ascontiguousarray(plane).reshape(-1).view(np.uint8)
        padded = self._bytes.tobytes() + bytes(-self._bytes.size % GPU_LEAF_BYTES)
        if len(padded) <= GPU_LEAF_BYTES:
            self._layers = [blake3(padded, key=key).digest()]
            return
        self._layers = [chunk_cvs(padded, key, 0, GPU_LEAF_BYTES)]
        while (count := len(self._layers[-1]) // self.HASH) > 2:
            below, pairs = self._layers[-1], count // 2 * 2 * self.HASH
            nodes = [below[i : i + self.HASH] for i in range(0, pairs, self.HASH)]
            unpaired = below[pairs:]
            self._layers.append(parent_cvs(b"".join(nodes[::2]), b"".join(nodes[1::2]), key) + unpaired)
        self._layers.append(root_cv(self._layers[-1][: self.HASH], self._layers[-1][self.HASH :], key))

    def open(self, rows: range) -> OpenedPlane:
        """The leaves that hold rows, with the sibling hashes that lead from them to the root."""
        leaves = MerkleTree.compute_leaf_indices_from_rows(list(rows), (self._rows, self._row_bytes), GPU_LEAF_BYTES)
        data = tuple(self._leaf(i) for i in leaves)
        total = len(self._layers[0]) // self.HASH
        return OpenedPlane(data, tuple(leaves), total, self._layers[-1], tuple(self._siblings(leaves)), tuple(rows))

    def _leaf(self, index: int) -> bytes:
        start = index * GPU_LEAF_BYTES
        return self._bytes[start : start + GPU_LEAF_BYTES].tobytes().ljust(GPU_LEAF_BYTES, b"\0")

    def _siblings(self, leaves: list[int]) -> list[bytes]:
        """Level by level, the neighbor of each node on the way up that the opened leaves don't give."""
        siblings, nodes, width = [], set(leaves), len(self._layers[0]) // self.HASH
        for layer in self._layers[:-1]:
            for node in sorted(nodes):
                neighbor = node ^ 1
                if neighbor not in nodes and neighbor < width:
                    siblings.append(layer[neighbor * self.HASH : (neighbor + 1) * self.HASH])
            nodes, width = {node // 2 for node in nodes}, (width + 1) // 2
        return siblings


class WeightTree:
    """A weight matrix's Merkle trees under a weights key, from which the verifier opens rows itself."""

    def __init__(self, B: EncodedMatrix, key: WeightsKey):
        self._planes = [PlaneTree(plane, key.merkle_key) for plane in (B.codes, B.scales)]

    def open(self, rows: range) -> list[OpenedPlane]:
        """The rows of the codes and of the scales, each with its path to the plane's root."""
        return [plane.open(rows) for plane in self._planes]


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

    def encode_without_weight_rows(self) -> str:
        """The proof with the weight matrix's rows and paths left out, for a verifier that holds the matrix.

        Upstream's decoder refuses it. Proof.decode_with_weight_rows puts the rows back.
        """
        return self._with_weight_planes(self.encode(), OpenedPlane.without_leaves)

    @classmethod
    def decode_with_weight_rows(cls, encoded: str, tree: Callable[[], WeightTree], rows: range) -> Proof:
        """A proof whose weight rows are the given rows of tree(), whatever the encoded proof says of them.

        The tree is asked for once the proof's activation rows have been read, so that a line that
        is no proof costs no tree.
        """
        planes: Iterator[OpenedPlane] | None = None

        def weight_plane(_: OpenedPlane) -> OpenedPlane:
            nonlocal planes
            planes = planes or iter(tree().open(rows))
            return next(planes)

        return cls.decode(cls._with_weight_planes(encoded, weight_plane))

    @classmethod
    def _with_weight_planes(cls, encoded: str, replacement: Callable[[OpenedPlane], OpenedPlane]) -> str:
        """An encoded proof with both planes of the weight matrix replaced. The planes run A's codes, B's
        codes, A's scales, B's scales, after the job's parameters and the newer keys."""
        try:
            raw = base64.b64decode(encoded, validate=True)
            at = cls.NEWER_KEYS_LENGTH.stop + int.from_bytes(raw[cls.NEWER_KEYS_LENGTH], "little")
            parts = [raw[:at]]
            for of_weights in (False, True, False, True):
                plane, end = OpenedPlane.read(raw, at)
                parts.append(replacement(plane).packed() if of_weights else raw[at:end])
                at = end
        except (ValueError, KeyError) as e:
            raise ValueError(f"not a proof with its weight rows left out: {e}") from e
        return base64.b64encode(b"".join(parts) + raw[at:]).decode("ascii")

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
