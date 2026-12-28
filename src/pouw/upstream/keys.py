"""A job as upstream reads it: a block header, and the complete headers before it.

Upstream seeds the activation side of every multiplication and each tile's
hash from the job's header, and the weight side from one of the last few
complete headers before it, so prepared weights last across jobs. The verifier
makes up both kinds. A job's header carries the verifier's random value in its
Merkle-root field and its newest weights key's hash in its previous-block-hash
field.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from miner_base.protocol import LABEL_KEY_B, hash_labelled
from pearl_mining import BlockHeader, IncompleteBlockHeader

HEADER_VERSION = 1
RANDOM_VALUE_BYTES = 32
# Upstream reads a lottery target from every header. No check uses it, so every header carries this one, in
# Bitcoin's compact encoding: a length in bytes, then a three-byte mantissa.
TARGET_BITS = 0x1A44B82F
TARGET = (TARGET_BITS & 0xFFFFFF) << 8 * ((TARGET_BITS >> 24) - 3)
# Upstream's verify accepts weights keyed by any of the last four headers before the job's.
LISTED_WEIGHTS_KEYS = 4
# Returns the given number of random bytes, as os.urandom does.
RandomBytes = Callable[[int], bytes]


@dataclass(frozen=True)
class WeightsKey:
    """A complete block header that keys the weight side. Upstream calls it an ancestor header.

    Upstream's header fields hold:

    - prev_block: the hash of the weights key before this one, or 32 random
      bytes in the first key. Upstream's verify follows these hashes from a
      job's header back to the key a proof used.
    - merkle_root: 32 random bytes.
    - timestamp: when the verifier issued the key.
    - nbits: TARGET_BITS.
    - the fields that complete the header: zeros.
    """

    raw: bytes

    @classmethod
    def new(cls, previous: WeightsKey | None, issued_at: float, random_bytes: RandomBytes) -> WeightsKey:
        header = IncompleteBlockHeader(
            version=HEADER_VERSION,
            prev_block=random_bytes(RANDOM_VALUE_BYTES) if previous is None else previous.hash,
            merkle_root=random_bytes(RANDOM_VALUE_BYTES),
            timestamp=int(issued_at),
            nbits=TARGET_BITS,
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
class ActivationsKey:
    """An incomplete block header that keys the activation side and every tile's hash.

    Upstream's header fields hold:

    - prev_block: the hash of the newest weights key the job lists.
    - merkle_root: the job's random value, 32 random bytes.
    - timestamp: when the verifier issued the job.
    - nbits: TARGET_BITS.
    """

    raw: bytes

    @classmethod
    def new(cls, weights_key: WeightsKey, issued_at: float, random_bytes: RandomBytes) -> ActivationsKey:
        header = IncompleteBlockHeader(
            version=HEADER_VERSION,
            prev_block=weights_key.hash,
            merkle_root=random_bytes(RANDOM_VALUE_BYTES),
            timestamp=int(issued_at),
            nbits=TARGET_BITS,
        )
        return cls(bytes(header.to_bytes()))

    @property
    def random_value(self) -> bytes:
        return bytes(self.upstream().merkle_root)

    def upstream(self) -> IncompleteBlockHeader:
        return IncompleteBlockHeader.from_bytes(self.raw)
