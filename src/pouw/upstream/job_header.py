"""A job as upstream reads it: a block header, and the complete headers before it.

Upstream seeds the activation side of every multiplication and each tile's
hash from the job's header, and the weight side from one of the last few
complete headers before it, so prepared weights last across jobs. The verifier
makes up both kinds. A job's header carries the verifier's random value in its
Merkle-root field and its newest weights key's hash in its previous-block-hash
field.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from miner_base.protocol import LABEL_KEY_B, hash_labelled
from pearl_mining import BlockHeader, IncompleteBlockHeader

HEADER_VERSION = 1
RANDOM_VALUE_BYTES = 32
# Upstream's verify accepts weights keyed by any of the last four headers before the job's.
WEIGHTS_KEYS_PER_JOB = 4


@dataclass(frozen=True)
class WeightsKey:
    """A complete header that keys the weight side. Upstream calls it an ancestor header.

    Each one names the one before it, as upstream's verify requires of the
    headers between a job and the key a proof used.
    """

    raw: bytes

    @classmethod
    def new(cls, previous: WeightsKey | None, target_bits: int, issued_at: float) -> WeightsKey:
        header = IncompleteBlockHeader(
            version=HEADER_VERSION,
            prev_block=os.urandom(RANDOM_VALUE_BYTES) if previous is None else previous.hash,
            merkle_root=os.urandom(RANDOM_VALUE_BYTES),
            timestamp=int(issued_at),
            nbits=target_bits,
        )
        return cls(bytes(BlockHeader(header, bytes(RANDOM_VALUE_BYTES)).to_bytes()))

    @property
    def hash(self) -> bytes:
        return bytes(BlockHeader.from_bytes(self.raw).block_hash())

    @property
    def issued_at(self) -> int:
        return BlockHeader.from_bytes(self.raw).incomplete.timestamp

    @property
    def merkle_key(self) -> bytes:
        """The key of the weight side's Merkle trees."""
        return hash_labelled(self.raw, LABEL_KEY_B)


@dataclass(frozen=True)
class JobHeader:
    raw: bytes

    @classmethod
    def new(cls, weights_key: WeightsKey, target_bits: int, issued_at: float) -> JobHeader:
        header = IncompleteBlockHeader(
            version=HEADER_VERSION,
            prev_block=weights_key.hash,
            merkle_root=os.urandom(RANDOM_VALUE_BYTES),
            timestamp=int(issued_at),
            nbits=target_bits,
        )
        return cls(bytes(header.to_bytes()))

    @property
    def random_value(self) -> bytes:
        return bytes(self.upstream().merkle_root)

    def upstream(self) -> IncompleteBlockHeader:
        return IncompleteBlockHeader.from_bytes(self.raw)
