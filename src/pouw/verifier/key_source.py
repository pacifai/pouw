"""Where the verifier learns which keys the beacon issued, and when a commitment arrived.

IssuedKeys is a verifier that is online while the prover works and issues the
keys itself. SignedKeys is one that reads a transcript later, and trusts the
beacon's signatures.
"""

from __future__ import annotations

from typing import Protocol

from ..beacon.issuer import KeyIssuer
from ..beacon.signatures import BeaconPublicKey
from ..transcript import TIMESTAMP
from ..upstream import ActivationsKey, Keys


class KeySource(Protocol):
    def issued(self, message: object) -> Keys | None:
        """The keys that a commitment names, or None unless the beacon issued them."""

    def arrival(self, digest: bytes, params: dict, now: float) -> float | None:
        """When the commitment with this digest arrived, or None if nothing trusted says."""

    def remembers(self, activations_key: ActivationsKey) -> bool:
        """Whether a commitment under this key could still be accepted or opened."""


class IssuedKeys:
    def __init__(self, issuer: KeyIssuer):
        self.issuer = issuer

    def issued(self, message: object) -> Keys | None:
        try:
            return self.issuer.lookup(Keys.read(message).activations_key)
        except ValueError:
            return None

    def arrival(self, digest: bytes, params: dict, now: float) -> float:
        return now

    def remembers(self, activations_key: ActivationsKey) -> bool:
        return self.issuer.lookup(activations_key) is not None


class SignedKeys:
    def __init__(self, beacon: BeaconPublicKey):
        self.beacon = beacon

    def issued(self, message: object) -> Keys | None:
        return self.beacon.keys(message)

    def arrival(self, digest: bytes, params: dict, now: float) -> float | None:
        return self.beacon.stamped_time(digest, params.get(TIMESTAMP))

    def remembers(self, activations_key: ActivationsKey) -> bool:
        return True
