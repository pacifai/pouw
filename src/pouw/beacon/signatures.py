"""The beacon's signatures: on the keys it issues, and on the time it saw a commitment's digest.

A verifier that holds the beacon's public key checks both from a file, with
no connection to the beacon.
"""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from ..upstream import Keys

SEED_BYTES = 32
DIGEST_BYTES = 32
# Neither is the start of the other, so a signature of one kind is never taken for the other.
KEYS, TIMESTAMP = b"pouw beacon keys", b"pouw beacon timestamp"
# The field the beacon adds to the keys' message. Upstream's plugin ignores it.
SIGNATURE = "beacon_signature"
UNSIGNED = (InvalidSignature, ValueError, KeyError, TypeError, OverflowError)


def _keys_bytes(keys: Keys) -> bytes:
    """Each kind of key has one length, and the activations key holds the time it was issued."""
    return KEYS + b"".join(key.raw for key in (keys.activations_key, *keys.weights_keys))


def _timestamp_bytes(digest: bytes, time: object) -> bytes:
    if len(digest) != DIGEST_BYTES:
        raise ValueError(f"a digest is {DIGEST_BYTES} bytes")
    if type(time) not in (int, float) or not math.isfinite(time):
        raise ValueError("a time is a finite number")
    return TIMESTAMP + digest + struct.pack("<d", time)


class BeaconPublicKey:
    def __init__(self, raw: bytes):
        self.raw = raw
        self._key = Ed25519PublicKey.from_public_bytes(raw)

    def keys(self, message: object) -> Keys | None:
        """The keys of a message, or None unless the beacon signed them."""
        try:
            keys = Keys.read(message)
            self._key.verify(bytes.fromhex(message[SIGNATURE]), _keys_bytes(keys))
            return keys
        except UNSIGNED:
            return None

    def stamped_time(self, digest: bytes, stamp: object) -> float | None:
        """When the beacon saw the digest, or None unless the stamp is its signature over the digest and that time."""
        try:
            self._key.verify(bytes.fromhex(stamp["signature"]), _timestamp_bytes(digest, stamp["time"]))
            return stamp["time"]
        except UNSIGNED:
            return None


class BeaconKey:
    """The beacon's private key."""

    def __init__(self, seed: bytes):
        self._key = Ed25519PrivateKey.from_private_bytes(seed)

    @classmethod
    def load(cls, path: Path) -> BeaconKey:
        """The key in the file at path. A missing file is made, with a new key that only its owner can read."""
        try:
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                f.write(os.urandom(SEED_BYTES).hex() + "\n")
        except FileExistsError:
            pass
        return cls(bytes.fromhex(path.read_text().strip()))

    @property
    def public(self) -> BeaconPublicKey:
        return BeaconPublicKey(self._key.public_key().public_bytes_raw())

    def signed(self, keys: Keys) -> dict:
        """The keys' message with the beacon's signature."""
        return {**keys.message(), SIGNATURE: self._key.sign(_keys_bytes(keys)).hex()}

    def timestamp(self, digest: bytes, now: float) -> dict:
        return {"time": now, "signature": self._key.sign(_timestamp_bytes(digest, now)).hex()}
