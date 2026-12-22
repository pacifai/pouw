"""The beacon's service: hands out signed jobs, and timestamps the digests of commitments."""

from __future__ import annotations

import socketserver
import time
from enum import StrEnum
from typing import BinaryIO

from ..json_rpc import answer, start_server
from ..upstream import PluginCall
from ..verifier.jobs import JobIssuer
from .signatures import BeaconKey


class BeaconCall(StrEnum):
    # The prover sends a commitment's digest, and gets the time it arrived and a signature over both.
    TIMESTAMP = "timestampCommitment"


class BeaconService:
    def __init__(self, issuer: JobIssuer, key: BeaconKey):
        self.issuer = issuer
        self.key = key

    def start(self, socket_path: str | None = None, tcp: tuple[str, int] | None = None) -> socketserver.BaseServer:
        return start_server(self.handle, socket_path, tcp)

    def handle(self, rfile: BinaryIO, wfile: BinaryIO) -> None:
        answer(rfile, wfile, self.dispatch)

    def dispatch(self, method: str, params: object, now: float | None = None) -> dict:
        """Answers one call. A digest is stamped with now, the time the call arrived."""
        now = time.time() if now is None else now
        if method == PluginCall.GET_JOB:
            return self.key.signed_job(self.issuer.current(now))
        if method == BeaconCall.TIMESTAMP:
            return self.key.timestamp(_digest(params), now)
        raise ValueError(f"Method {method} not found")


def _digest(params: object) -> bytes:
    digest = params.get("commitment") if isinstance(params, dict) else None
    if not isinstance(digest, str):
        raise ValueError("commitment takes a commitment's digest, in hex")
    return bytes.fromhex(digest)
