"""An opened tile in upstream's fp8 format, and the noisy multiplication it comes from.

An opened tile holds the rows of A and of B that one tile used, without noise,
with Merkle paths to root_A and root_B. Upstream's library rebuilds both
sides' noise and recomputes the tile's hash, bit for bit as the GPU does.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import accumulate, chain
from typing import Callable, TypeVar

import numpy as np
from miner_base.block_submission import MoEBlockInfo, OpenedBlockInfo, PrebuiltCommitment, create_proof
from miner_base.commitment import commit_planes, commit_routing
from miner_base.prequant import DEFAULT_BLOCK_SIZE
from miner_base.protocol import Device as ProverDevice
from miner_base.protocol import MiningConfiguration, commitment_keys
from pearl_mining import Device, HashId, PlainProofV4, Quant, tile_hash_v4

from .keys import ActivationsKey, Keys, WeightsKey
from .quantized_matrix import LEAF_BYTES, QuantizedMatrix
from .weight_tree import OpenedPlane, WeightTree

T = TypeVar("T")
LENGTH_BYTES = 8
# A row number in a routing table.
ROW_BYTES = 4
# A bf16 scale.
SCALE_BYTES = 2
# The leaf sizes of upstream's Merkle trees, in bytes, by the name an opened tile gives them.
LEAF_SIZES = {str(getattr(HashId, f"Blake3Chunk{size}")): size for size in (128, 256, 512, 1024)}


class GpuType(StrEnum):
    """The GPU family whose arithmetic recomputes a tile. Upstream calls it the device."""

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


@dataclass(frozen=True)
class TileFormat:
    """How a tile was computed. The prover writes every field of it in the opening, and upstream's library follows."""

    gpu_type: GpuType
    tile: TileShape
    noise_rank: int
    quantization: str
    # Leaf sizes of B's and of A's Merkle trees, in bytes.
    weights_leaf: int
    activations_leaf: int

    # What the verifier fixes. The plugin picks A's leaf size by the size of the batch, and any is as good: it
    # changes the paths that an opening shows, and not the work of the tile.
    FIXED = ("gpu_type", "tile", "noise_rank", "quantization", "weights_leaf")

    def differences(self, other: TileFormat) -> list[str]:
        return [name for name in self.FIXED if getattr(self, name) != getattr(other, name)]


# What upstream's plugin computes on an H100, for its largest batches.
GPU_FORMAT = TileFormat(
    gpu_type=GpuType.H100,
    tile=TileShape(rows=4, cols=64),
    noise_rank=32,
    quantization=str(Quant.Fp8E4M3Prequant),
    weights_leaf=LEAF_BYTES,
    activations_leaf=1024,
)
GPU_TILE = GPU_FORMAT.tile
# What it computes for the experts of a mixture-of-experts layer, which it adds noise to on a B200 alone.
EXPERT_FORMAT = replace(GPU_FORMAT, gpu_type=GpuType.B200)


@dataclass(frozen=True)
class Routing:
    """Which rows of A went to which expert, as the prover commits to it.

    The table lists the rows of the first expert, then those of the second, and
    so on. An expert's tiles take four rows that follow each other in the table.
    """

    # The table's length through each expert.
    offsets: tuple[int, ...]
    # The table's Merkle root under the activations key.
    root: bytes

    @property
    def experts(self) -> int:
        return len(self.offsets)

    def entries(self, expert: int) -> range:
        """Where in the table an expert's rows are."""
        return range(self.offsets[expert - 1] if expert else 0, self.offsets[expert])


@dataclass(frozen=True)
class OpenedTile:
    plain: PlainProofV4

    def encode(self) -> str:
        """The opened tile without its rows of B, which the verifier takes from the declared weights."""
        head, (a_codes, b_codes, a_scales, b_scales), tail = self._split(self.plain.to_base64())
        planes = (a_codes, b_codes.without_leaves(), a_scales, b_scales.without_leaves())
        return self._joined(head, planes, tail)

    @classmethod
    def decode(cls, encoded: object, weights: Callable[[], WeightTree], weight_rows: range) -> OpenedTile:
        """The opened tile with the given rows of the declared matrix. Raises ValueError for anything malformed.

        The matrix's tree is asked for only once the rest has been read, since building one is costly.
        """
        head, (a_codes, _, a_scales, _), tail = cls._split(encoded)
        b_codes, b_scales = weights().open(weight_rows)
        whole = cls._joined(head, (a_codes, b_codes, a_scales, b_scales), tail)
        return cls(_guarded(PlainProofV4.from_base64, whole))

    @classmethod
    def _split(cls, encoded: object) -> tuple[bytes, list[OpenedPlane], bytes]:
        """The bytes before the opened planes, the planes of A's codes, B's codes, A's scales and B's scales,
        and the bytes after.

        Two parts come before the planes, each after its length: the format, shape and weights key, and the
        weights keys newer than that one.
        """
        if not isinstance(encoded, str):
            raise ValueError("an opened tile is a base64 string")
        raw = base64.b64decode(encoded, validate=True)
        at = 0
        for _ in range(2):
            at += LENGTH_BYTES + int.from_bytes(raw[at : at + LENGTH_BYTES], "little")
        start = at
        planes = []
        for _ in range(4):
            plane, at = OpenedPlane.read(raw, at)
            planes.append(plane)
        return raw[:start], planes, raw[at:]

    @staticmethod
    def _joined(head: bytes, planes: tuple[OpenedPlane, ...], tail: bytes) -> str:
        return base64.b64encode(head + b"".join(plane.packed() for plane in planes) + tail).decode("ascii")

    @property
    def shape(self) -> tuple[int, int, int]:
        """(m, n, k): A is m x k, and B is n x k."""
        return self.plain.a.num_rows, self.plain.b.num_rows, self.plain.common.k

    @property
    def rows(self) -> tuple[list[int], list[int]]:
        """The rows of A and the rows of B that are opened. An opening can list any number of rows, even none."""
        return list(self.plain.values_a.row_indices), list(self.plain.values_b.row_indices)

    @property
    def a_roots(self) -> tuple[bytes, bytes]:
        """The Merkle roots of A's codes and of its scales, which make up root_A."""
        return bytes(self.plain.values_a.root), bytes(self.plain.scales_a.root)

    @property
    def b_roots(self) -> tuple[bytes, bytes]:
        return bytes(self.plain.values_b.root), bytes(self.plain.scales_b.root)

    @property
    def weights_key(self) -> WeightsKey:
        return WeightsKey(bytes(self.plain.ancestor_header.to_bytes()))

    @property
    def routing(self) -> Routing | None:
        """The routing that an expert's tile was opened with, as the prover wrote it, or None for a dense one."""
        witness = self.plain.moe_witness
        return None if witness is None else Routing(tuple(witness.offsets), bytes(witness.routing.root))

    def rows_of_a(self, first: int, count: int) -> list[int]:
        """The rows of A that a tile takes from the row `first`, or for an expert's tile, from that entry of the table.

        Recomputing the hash checks the table's entries against its root.
        Raises ValueError if the opening doesn't show them.
        """
        witness = self.plain.moe_witness
        if witness is None:
            return list(range(first, first + count))
        entries = bytes(witness.routing.extract_bytes(first * ROW_BYTES, count * ROW_BYTES))
        return [int.from_bytes(entries[at : at + ROW_BYTES], "little") for at in range(0, len(entries), ROW_BYTES)]

    @property
    def format(self) -> TileFormat:
        common, a, b = self.plain.common, self.plain.a, self.plain.b
        return TileFormat(
            gpu_type=next(t for t in GpuType if getattr(Device, t.value) == common.device),
            tile=TileShape(a.tile_size, b.tile_size),
            noise_rank=common.r,
            quantization=str(common.quant),
            weights_leaf=LEAF_SIZES[str(b.hash_id)],
            activations_leaf=LEAF_SIZES[str(a.hash_id)],
        )

    @property
    def is_padding(self) -> bool:
        """Whether every opened row of A is all zeros, as the plugin fills a batch up to its fixed number of rows."""
        _, (a_codes, *_), _ = self._split(self.plain.to_base64())
        k, leaf = self.plain.common.k, self.format.activations_leaf
        return not any(any(a_codes.row(row, k, leaf)) for row in a_codes.rows)

    @property
    def activations(self) -> QuantizedMatrix:
        """The opened rows of A, in 8 bits. Recomputing the hash checks them against A's roots."""
        _, (codes, _, scales, _), _ = self._split(self.plain.to_base64())
        k, leaf = self.plain.common.k, self.format.activations_leaf
        blocks = k // DEFAULT_BLOCK_SIZE
        return QuantizedMatrix(
            np.stack([np.frombuffer(codes.row(row, k, leaf), np.int8) for row in codes.rows]),
            np.stack([np.frombuffer(scales.row(row, blocks * SCALE_BYTES, leaf), np.uint16) for row in scales.rows]),
        )

    def recompute_hash(self, key: ActivationsKey) -> bytes | None:
        """The tile's hash, with both sides' noise rebuilt, or None if the filter ignores the tile as easy to compute.

        Raises ValueError if a Merkle path doesn't lead to its root, or upstream's library refuses the opening.
        """
        return _guarded(tile_hash_v4, key.upstream(), self.plain)


def _guarded(fn: Callable[..., T], *args: object) -> T:
    """Calls into upstream, and raises a Rust panic there as a ValueError."""
    try:
        return fn(*args)
    except BaseException as e:
        # pyo3 raises a panic as PanicException, which derives from BaseException and isn't importable.
        if type(e).__name__ != "PanicException":
            raise
        raise ValueError(f"upstream panicked: {e}") from e


class NoisyProduct:
    """NOISY_MULTIPLY on the CPU: a multiplication A·Bᵀ under the beacon's keys, tile by tile.

    The weights are keyed by weights_keys[key_age], newest first. For the
    stacked experts of a layer, routing lists the rows of A that each expert
    takes, in ascending order.
    """

    def __init__(
        self,
        keys: Keys,
        A: QuantizedMatrix,
        B: QuantizedMatrix,
        format: TileFormat | None = None,
        key_age: int = 0,
        routing: list[list[int]] | None = None,
    ):
        format = format or (GPU_FORMAT if routing is None else EXPERT_FORMAT)
        self.activations_key = keys.activations_key
        self.weights_key = keys.weights_keys[key_age]
        self.newer_keys = keys.weights_keys[:key_age]
        self.shape = (A.shape[0], *B.shape)
        self.tile = format.tile
        self._a, self._b = A.planes(), B.planes()
        self._config = MiningConfiguration(
            device={GpuType.H100: ProverDevice.HOPPER, GpuType.B200: ProverDevice.BLACKWELL}[format.gpu_type],
            common_dim=A.shape[1],
            rank=format.noise_rank,
            tile_rows=format.tile.rows,
            tile_cols=format.tile.cols,
            chunk_size=format.weights_leaf,
            a_chunk_size=format.activations_leaf,
            experts=len(routing or ()),
        )
        key_a, key_b = commitment_keys(self.activations_key.raw, self.weights_key.raw)
        self._a_tree = PrebuiltCommitment(commit_planes(self._a, key_a, self._config.a_hash_id), key_a)
        self._b_tree = PrebuiltCommitment(commit_planes(self._b, key_b, self._config.b_hash_id), key_b)
        self.routing, self._table = None, ()
        if routing is not None:
            self._table = tuple(chain.from_iterable(routing))
            root = commit_routing(self._table, key_a, self._config.a_hash_id).root
            self.routing = Routing(tuple(accumulate(map(len, routing))), bytes(root))

    @property
    def a_roots(self) -> tuple[bytes, bytes]:
        return tuple(bytes(plane.digest) for plane in self._a_tree.commitment.parts)

    @property
    def b_roots(self) -> tuple[bytes, bytes]:
        return tuple(bytes(plane.digest) for plane in self._b_tree.commitment.parts)

    def open(self, row: int, col: int) -> OpenedTile:
        """The tile whose first rows of A and of B are row and col. With a routing, row is an entry of its table."""
        rows, expert = range(row, row + self.tile.rows), None
        if self.routing is not None:
            w = col // (self.shape[1] // self.routing.experts)
            start = self.routing.entries(w).start
            expert = MoEBlockInfo(w, tuple(entry - start for entry in rows), self._table, self.routing.offsets)
            rows = self._table[rows.start : rows.stop]
        opened = OpenedBlockInfo(
            a_row_indices=tuple(rows),
            b_column_indices=tuple(range(col, col + self.tile.cols)),
            a_codes=self._a[0],
            a_scales=self._a[1],
            b_codes=self._b[0],
            b_scales=self._b[1],
            mining_config=self._config,
            b_commitment=self._b_tree,
            a_commitment=self._a_tree,
            moe=expert,
        )
        newer = [key.raw for key in self.newer_keys]
        return OpenedTile(create_proof(opened, self.activations_key.upstream(), self.weights_key.raw, newer))
