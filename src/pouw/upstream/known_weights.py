"""Transport V4 proofs without the declared weights' opened leaf bytes.

The layout is pinned to upstream 9785d90bd4d98a52b804d4438328bff6d6ebfc1d:
``zk-pow/src/v4/api/plain_proof.rs`` and ``pearl-blake3/src/merkle.rs``.
Fixint bincode writes two byte vectors (job and ancestor chain), then four
matrix openings (values A/B, scales A/B), then the dense ``None`` tag. An
opening contains leaf byte vectors, u64 leaf indices, u64 total leaves, a
32-byte root, 32-byte siblings, and u64 row indices; vectors have u64 lengths.

Only B's leaf-data vectors change. Their indices, paths, roots, and every
other byte remain intact. A decoded object's ``proof`` has zero placeholders
for B and is only for metadata checks. Hydrate it before verification.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass, field

import numpy as np

from .encoding import EncodedMatrix
from .proofs import GPU_FORMAT, Proof

PREFIX = "known-weights-v1:"
MAX_PROOF_BYTES = 16 << 20
LEAF_BYTES = 1024
_B_PLANES = (1, 3)
_MAX_LEAVES = MAX_PROOF_BYTES // LEAF_BYTES


@dataclass(frozen=True)
class _Plane:
    start: int
    end: int
    indices: tuple[int, ...]
    total_leaves: int


class _Cursor:
    def __init__(self, raw: bytes):
        self.raw = raw
        self.offset = 0

    def take(self, count: int) -> bytes:
        if count > len(self.raw) - self.offset:
            raise ValueError("truncated known-weights proof")
        start = self.offset
        self.offset += count
        return self.raw[start : self.offset]

    def skip(self, count: int) -> None:
        if count > len(self.raw) - self.offset:
            raise ValueError("truncated known-weights proof")
        self.offset += count

    def integer(self) -> int:
        return int.from_bytes(self.take(8), "little")

    def count(self, item_bytes: int) -> int:
        count = self.integer()
        if count > (len(self.raw) - self.offset) // item_bytes:
            raise ValueError("known-weights vector exceeds remaining bytes")
        return count


def _parse(raw: bytes, *, compact: bool) -> tuple[_Plane, ...]:
    if len(raw) > MAX_PROOF_BYTES:
        raise ValueError("known-weights proof exceeds size limit")
    cursor = _Cursor(raw)
    for _ in range(2):
        cursor.skip(cursor.count(1))
    planes = []
    for side in range(4):
        start = cursor.offset
        leaves = cursor.count(8)
        omitted = compact and side in _B_PLANES
        if leaves > _MAX_LEAVES or (leaves != 0 if omitted else leaves == 0):
            raise ValueError("invalid known-weights leaf count")
        for _ in range(leaves):
            if cursor.integer() != LEAF_BYTES:
                raise ValueError("known-weights transport requires 1024-byte leaves")
            cursor.skip(LEAF_BYTES)
        end = cursor.offset
        count = cursor.count(8)
        if not 0 < count <= _MAX_LEAVES or (not omitted and count != leaves):
            raise ValueError("invalid known-weights leaf-index count")
        indices = tuple(cursor.integer() for _ in range(count))
        total_leaves = cursor.integer()
        if indices[-1] >= total_leaves or any(a >= b for a, b in zip(indices, indices[1:])):
            raise ValueError("known-weights leaf indices must be sorted, unique, and in range")
        cursor.skip(32)
        cursor.skip(cursor.count(32) * 32)
        cursor.skip(cursor.count(8) * 8)
        planes.append(_Plane(start, end, indices, total_leaves))
    if cursor.take(1) != b"\0" or cursor.offset != len(raw):
        raise ValueError("known-weights transport requires a dense V4 proof without trailing bytes")
    return tuple(planes)


def _base64_bytes(encoded: str) -> bytes:
    if len(encoded) > 4 * ((MAX_PROOF_BYTES + 2) // 3):
        raise ValueError("known-weights proof exceeds size limit")
    try:
        return base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as e:
        raise ValueError("invalid known-weights base64") from e


def _check_format(proof: Proof) -> None:
    if proof.is_moe or proof.format.merkle_leaves != GPU_FORMAT.merkle_leaves:
        raise ValueError("known-weights transport requires dense proofs with 1024-byte leaves")


def _replace(raw: bytes, planes: tuple[_Plane, ...], payloads: dict[int, bytes]) -> bytes:
    size = len(raw) + sum(len(data) - (planes[i].end - planes[i].start) for i, data in payloads.items())
    if size > MAX_PROOF_BYTES:
        raise ValueError("reconstructed known-weights proof exceeds size limit")
    parts = []
    previous = 0
    for side in _B_PLANES:
        plane = planes[side]
        parts.extend((raw[previous : plane.start], payloads[side]))
        previous = plane.end
    parts.append(raw[previous:])
    return b"".join(parts)


def _expanded_size(raw: bytes, planes: tuple[_Plane, ...]) -> None:
    size = len(raw) + sum(len(planes[i].indices) * (8 + LEAF_BYTES) for i in _B_PLANES)
    if size > MAX_PROOF_BYTES:
        raise ValueError("reconstructed known-weights proof exceeds size limit")


@dataclass(frozen=True)
class KnownWeightsProof:
    proof: Proof
    _wire: bytes = field(repr=False)
    _planes: tuple[_Plane, ...] = field(repr=False)

    @classmethod
    def encode(cls, proof: Proof) -> str:
        _check_format(proof)
        raw = _base64_bytes(proof.encode())
        planes = _parse(raw, compact=False)
        compact = _replace(raw, planes, {side: bytes(8) for side in _B_PLANES})
        return PREFIX + base64.b64encode(compact).decode("ascii")

    @classmethod
    def decode(cls, encoded: str) -> KnownWeightsProof:
        if not isinstance(encoded, str) or not encoded.startswith(PREFIX):
            raise ValueError("unknown known-weights transport version")
        raw = _base64_bytes(encoded[len(PREFIX) :])
        planes = _parse(raw, compact=True)
        _expanded_size(raw, planes)
        zero_leaf = LEAF_BYTES.to_bytes(8, "little") + bytes(LEAF_BYTES)
        payloads = {
            side: len(planes[side].indices).to_bytes(8, "little") + zero_leaf * len(planes[side].indices)
            for side in _B_PLANES
        }
        full = _replace(raw, planes, payloads)
        proof = Proof.decode(base64.b64encode(full).decode("ascii"))
        _check_format(proof)
        return cls(proof, raw, planes)

    def hydrate(self, matrix: EncodedMatrix) -> Proof:
        """Restore B's bytes after the caller authenticates its shape, roots, and weights key."""
        _, n, k = self.proof.shape
        if matrix.shape != (n, k) or matrix.scales.shape != (n, k // 8):
            raise ValueError("declared matrix shape differs from known-weights proof")
        if matrix.codes.dtype != np.int8 or matrix.scales.dtype != np.uint16:
            raise ValueError("declared matrix must contain int8 codes and uint16 scale bits")
        _expanded_size(self._wire, self._planes)
        payloads = {}
        for side, values in zip(_B_PLANES, (matrix.codes, matrix.scales)):
            plane = self._planes[side]
            data = memoryview(np.ascontiguousarray(values)).cast("B")
            total = (data.nbytes + LEAF_BYTES - 1) // LEAF_BYTES
            if plane.total_leaves != total or any(index >= total for index in plane.indices):
                raise ValueError("known-weights leaf indices or tree size differ from declared matrix")
            payload = bytearray(len(plane.indices).to_bytes(8, "little"))
            for index in plane.indices:
                start = index * LEAF_BYTES
                leaf = bytes(data[start : start + LEAF_BYTES]).ljust(LEAF_BYTES, b"\0")
                payload.extend(LEAF_BYTES.to_bytes(8, "little"))
                payload.extend(leaf)
            payloads[side] = bytes(payload)
        full = _replace(self._wire, self._planes, payloads)
        return Proof.decode(base64.b64encode(full).decode("ascii"))
