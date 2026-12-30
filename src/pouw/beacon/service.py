"""The beacon's service: hands out signed keys, and timestamps the digests of commitments."""

from __future__ import annotations

import time

from ..upstream import GET_KEYS, REPORT_WORK
from .issuer import KeyIssuer
from .signatures import BeaconKey

# The prover sends a commitment's digest, and gets the time it arrived and a signature over both.
TIMESTAMP_CALL = "timestamp"


class BeaconService:
    def __init__(self, issuer: KeyIssuer, key: BeaconKey):
        self.issuer = issuer
        self.key = key

    def dispatch(self, method: str, params: object, now: float | None = None) -> dict:
        """Answers one call. A digest is stamped with now, the time the call arrived."""
        now = time.time() if now is None else now
        if method == GET_KEYS:
            return self.key.signed(self.issuer.issue(now))
        if method == TIMESTAMP_CALL:
            return self.key.timestamp(_digest(params), now)
        if method == REPORT_WORK:
            return {}
        raise ValueError(f"Method {method} not found")


def _digest(params: object) -> bytes:
    digest = params.get("commitment") if isinstance(params, dict) else None
    if not isinstance(digest, str):
        raise ValueError("commitment takes a commitment's digest, in hex")
    return bytes.fromhex(digest)
