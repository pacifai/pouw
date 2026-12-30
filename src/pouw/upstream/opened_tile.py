"""An opened tile in upstream's fp8 format, and the noisy multiplication it comes from.

An opened tile holds the rows of A and of B that one tile used, without noise,
with Merkle paths to root_A and root_B. Upstream's library rebuilds both
sides' noise and recomputes the tile's hash, bit for bit as the GPU does.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property
from types import SimpleNamespace
from typing import Callable, TypeVar

from blake3 import blake3
from miner_base.block_submission import OpenedBlockInfo, PrebuiltCommitment, create_proof
from miner_base.commitment import MatrixMerkleProof, PlanarCommitment, commit_planes
from miner_base.protocol import Device as ProverDevice
from miner_base.protocol import HashId as UpstreamHashId
from miner_base.protocol import MiningConfiguration, commitment_keys
from pearl_blake3 import MerkleProof
from pearl_mining import Device, HashId, PlainProofV4, Quant, tile_hashes_v4

from .keys import ActivationsKey, Keys, WeightsKey
from .merkle_tree import LEAF_BYTES
from .quantized_matrix import QuantizedMatrix
from .weight_tree import OpenedPlane, WeightTree

T = TypeVar("T")
LENGTH_BYTES = 8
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


# What upstream's plugin computes on an H100, for its largest batches. gpu_format gives another GPU type's.
GPU_FORMAT = TileFormat(
    gpu_type=GpuType.H100,
    tile=TileShape(rows=4, cols=64),
    noise_rank=32,
    quantization=str(Quant.Fp8E4M3Prequant),
    weights_leaf=LEAF_BYTES,
    activations_leaf=1024,
)
GPU_TILE = GPU_FORMAT.tile


def gpu_format(gpu_type: str, activations_leaf: int = GPU_FORMAT.activations_leaf) -> TileFormat:
    """What the plugin computes on the given type of GPU. A B300 repeats a B200's arithmetic."""
    return replace(GPU_FORMAT, gpu_type=GpuType(gpu_type), activations_leaf=activations_leaf)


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
    def is_moe(self) -> bool:
        return self.plain.moe is not None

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

    def recompute_hashes(self, key: ActivationsKey) -> list[bytes | None]:
        """The tile's hash, with both sides' noise rebuilt, or None if the filter ignores the tile as easy to compute.

        One in twenty tiles or so has a row whose noise a GPU may round differently than upstream's library. Its other
        hash follows the library's own. Raises ValueError if a Merkle path doesn't lead to its root, or upstream's
        library refuses the opening.
        """
        return _guarded(tile_hashes_v4, key.upstream(), self.plain)


def _guarded(fn: Callable[..., T], *args: object) -> T:
    """Calls into upstream, and raises a Rust panic there as a ValueError."""
    try:
        return fn(*args)
    except BaseException as e:
        # pyo3 raises a panic as PanicException, which derives from BaseException and isn't importable.
        if type(e).__name__ != "PanicException":
            raise
        raise ValueError(f"upstream panicked: {e}") from e


class OpenableProduct:
    """A multiplication A·Bᵀ under the beacon's keys that can show any of its tiles.

    The weights are keyed by weights_keys[key_age], newest first.
    """

    a_roots: tuple[bytes, bytes]
    b_roots: tuple[bytes, bytes]

    def __init__(self, keys: Keys, A: QuantizedMatrix, n: int, format: TileFormat, key_age: int):
        self.activations_key = keys.activations_key
        self.weights_key = keys.weights_keys[key_age]
        self.newer_keys = keys.weights_keys[:key_age]
        self.shape = (A.shape[0], n, A.shape[1])
        self.tile = format.tile
        self._a = A.planes()
        self._config = MiningConfiguration(
            device={GpuType.H100: ProverDevice.HOPPER, GpuType.B200: ProverDevice.BLACKWELL}[format.gpu_type],
            common_dim=A.shape[1],
            rank=format.noise_rank,
            tile_rows=format.tile.rows,
            tile_cols=format.tile.cols,
            chunk_size=format.weights_leaf,
            a_chunk_size=format.activations_leaf,
        )
        self._key_a, self._key_b = commitment_keys(self.activations_key.raw, self.weights_key.raw)

    @cached_property
    def _a_tree(self) -> PlanarCommitment:
        return commit_planes(self._a, self._key_a, self._config.a_hash_id)

    @cached_property
    def _b_tree(self) -> PlanarCommitment:
        raise NotImplementedError

    def forget_tree(self) -> None:
        """Frees the tree over A, which is as large as A. The next opening builds it again."""
        self.__dict__.pop("_a_tree", None)

    @staticmethod
    def _roots(tree: PlanarCommitment) -> tuple[bytes, bytes]:
        return tuple(bytes(plane.digest) for plane in tree.parts)

    def open(self, row: int, col: int) -> OpenedTile:
        """The tile whose first rows of A and of B are row and col."""
        opened = OpenedBlockInfo(
            a_row_indices=tuple(range(row, row + self.tile.rows)),
            b_column_indices=tuple(range(col, col + self.tile.cols)),
            a_codes=self._a[0],
            a_scales=self._a[1],
            b_codes=None,
            b_scales=None,
            mining_config=self._config,
            b_commitment=PrebuiltCommitment(self._b_tree, self._key_b),
            a_commitment=PrebuiltCommitment(self._a_tree, self._key_a),
        )
        newer = [key.raw for key in self.newer_keys]
        return OpenedTile(create_proof(opened, self.activations_key.upstream(), self.weights_key.raw, newer))


class NoisyProduct(OpenableProduct):
    """NOISY_MULTIPLY on the CPU, tile by tile. Opening a tile and recomputing its hash is computing it."""

    def __init__(
        self,
        keys: Keys,
        A: QuantizedMatrix,
        B: QuantizedMatrix,
        format: TileFormat = GPU_FORMAT,
        key_age: int = 0,
    ):
        super().__init__(keys, A, B.shape[0], format, key_age)
        self._b = B.planes()
        self.a_roots, self.b_roots = self._roots(self._a_tree), self._roots(self._b_tree)

    @cached_property
    def _b_tree(self) -> PlanarCommitment:
        return commit_planes(self._b, self._key_b, self._config.b_hash_id)


class KeptProduct(OpenableProduct):
    """A multiplication that a GPU computed, from the activations and the Merkle roots that it left.

    B is given by its roots alone, so an opening can be encoded, which leaves B's rows out, and not recomputed. The
    tree over A is built when a tile is first opened.
    """

    def __init__(
        self,
        keys: Keys,
        A: QuantizedMatrix,
        n: int,
        a_roots: tuple[bytes, bytes],
        b_roots: tuple[bytes, bytes],
        format: TileFormat = GPU_FORMAT,
        key_age: int = 0,
    ):
        super().__init__(keys, A, n, format, key_age)
        self.a_roots, self.b_roots = a_roots, b_roots

    @property
    def holds_its_activations(self) -> bool:
        """Whether the activations have the Merkle roots that the GPU gave them."""
        return self._roots(self._a_tree) == self.a_roots

    @cached_property
    def _b_tree(self) -> PlanarCommitment:
        _, n, k = self.shape
        row_bytes = (k, k // 4)
        planes = [_RootOnly(root, n, size, self._config.b_hash_id) for root, size in zip(self.b_roots, row_bytes)]
        return PlanarCommitment(planes, blake3(b"".join(self.b_roots), key=self._key_b).digest())


class _RootOnly:
    """Stands for one plane's tree of which only the root is known. What it opens has no leaves and no path."""

    def __init__(self, root: bytes, rows: int, row_bytes: int, hash_id: UpstreamHashId):
        self.digest = root
        self.rows, self.row_nbytes, self.hash_id = rows, row_bytes, hash_id
        self.tree = SimpleNamespace(root=root)

    def open(self, rows: list[int]) -> MatrixMerkleProof:
        leaves = -(-self.rows * self.row_nbytes // self.hash_id.chunk_len)
        return MatrixMerkleProof(MerkleProof([], [], self.digest, [], leaves), list(rows))
