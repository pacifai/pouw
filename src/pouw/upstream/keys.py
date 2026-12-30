"""The activations key and the weights key, in the block headers that upstream's library reads them from.

Upstream seeds the activations' noise and every tile's hash from an incomplete
block header, and the weights' noise from one of the last few complete headers
before it. The beacon makes up both kinds. An activations key carries its
random value in the header's Merkle-root field, and the newest weights key's
hash in the previous-block field.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass

from miner_base.protocol import LABEL_KEY_B, hash_labelled
from pearl_mining import CERT_VERSION_PLAIN_FP8, BlockHeader, IncompleteBlockHeader

# The call upstream's plugin makes to ask for the current keys.
GET_KEYS = "getMiningInfo"
# The call it makes every second to say how much work it has done. Nobody here takes its word for that.
REPORT_WORK = "incrementInnerHashCounter"
HEADER_VERSION = 1
RANDOM_VALUE_BYTES = 32
# Upstream reads a lottery target from every header. No check uses it, so every header carries this one, in
# Bitcoin's compact encoding: a length in bytes, then a three-byte mantissa.
TARGET_BITS = 0x1A44B82F
TARGET = (TARGET_BITS & 0xFFFFFF) << 8 * ((TARGET_BITS >> 24) - 3)
# Upstream's library accepts weights keyed by any of the last four headers before the activations key's.
LISTED_WEIGHTS_KEYS = 4
# Returns the given number of random bytes, as os.urandom does.
RandomBytes = Callable[[int], bytes]


@dataclass(frozen=True)
class WeightsKey:
    """Seeds the weights' noise and the hashes of B's Merkle trees. Refreshed every W_INTERVAL.

    Its previous-block field holds the hash of the weights key before it, or
    random bytes in the first key: upstream's library follows these hashes
    from an activations key back to the weights key that a tile used.
    """

    raw: bytes
    BYTES = 108

    @classmethod
    def new(cls, previous: WeightsKey | None, now: float, random_bytes: RandomBytes) -> WeightsKey:
        before = random_bytes(RANDOM_VALUE_BYTES) if previous is None else previous.hash
        return cls(bytes(BlockHeader(_header(before, now, random_bytes), bytes(RANDOM_VALUE_BYTES)).to_bytes()))

    @property
    def hash(self) -> bytes:
        return bytes(BlockHeader.from_bytes(self.raw).block_hash())

    @property
    def issued_at(self) -> int:
        return BlockHeader.from_bytes(self.raw).incomplete.timestamp

    @property
    def merkle_key(self) -> bytes:
        """The key that B's Merkle trees are hashed with."""
        return hash_labelled(self.raw, LABEL_KEY_B)


@dataclass(frozen=True)
class ActivationsKey:
    """Seeds the activations' noise and every tile's hash. Refreshed every A_INTERVAL."""

    raw: bytes
    BYTES = 76

    @classmethod
    def new(cls, weights_key: WeightsKey, now: float, random_bytes: RandomBytes) -> ActivationsKey:
        return cls(bytes(_header(weights_key.hash, now, random_bytes).to_bytes()))

    @property
    def issued_at(self) -> int:
        return self.upstream().timestamp

    @property
    def name(self) -> str:
        """The start of its random value, for logs."""
        return bytes(self.upstream().merkle_root).hex()[:12]

    def upstream(self) -> IncompleteBlockHeader:
        return IncompleteBlockHeader.from_bytes(self.raw)


def _header(before: bytes, now: float, random_bytes: RandomBytes) -> IncompleteBlockHeader:
    return IncompleteBlockHeader(
        version=HEADER_VERSION,
        prev_block=before,
        merkle_root=random_bytes(RANDOM_VALUE_BYTES),
        timestamp=int(now),
        nbits=TARGET_BITS,
    )


@dataclass(frozen=True)
class Keys:
    """What the beacon issues: the current activations key, and the weights keys a prover may use with it."""

    activations_key: ActivationsKey
    # Newest first. The activations key names the newest.
    weights_keys: tuple[WeightsKey, ...]

    @property
    def issued_at(self) -> int:
        return self.activations_key.issued_at

    def message(self) -> dict:
        """The keys as upstream's plugin reads them."""
        return {
            "incomplete_header_bytes": base64.b64encode(self.activations_key.raw).decode("ascii"),
            "target": TARGET,
            "cert_version": CERT_VERSION_PLAIN_FP8,
            "ancestor_headers": [base64.b64encode(key.raw).decode("ascii") for key in self.weights_keys],
        }

    @classmethod
    def read(cls, message: object) -> Keys:
        """The keys of a message, whoever wrote it. Raises ValueError if it holds none."""
        try:
            activations_key = base64.b64decode(message["incomplete_header_bytes"], validate=True)
            weights_keys = [base64.b64decode(key, validate=True) for key in message["ancestor_headers"]]
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"malformed keys: {e}") from e
        if len(activations_key) != ActivationsKey.BYTES or {len(key) for key in weights_keys} != {WeightsKey.BYTES}:
            raise ValueError("malformed keys: a key of the wrong length, or no weights key")
        return cls(ActivationsKey(activations_key), tuple(map(WeightsKey, weights_keys)))
