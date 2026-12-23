"""The beacon's signatures: on each job it issues, and on the time it saw a commitment's digest.

A verifier that holds the beacon's public key checks both from a file, with
no connection to the beacon. A signed job is the job's message with one more
field, which upstream's client ignores.
"""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from ..upstream import JobMessage, Target
from ..verifier.jobs import Job

SEED_BYTES = 32
DIGEST_BYTES = 32
LENGTH_BYTES = 4
# Neither is the start of the other, so a signature of one kind is never taken for the other.
JOB, TIMESTAMP = b"pouw beacon job", b"pouw beacon timestamp"
# The field a signed job adds to the job's message.
BEACON = "beacon"
UNSIGNED = (InvalidSignature, ValueError, KeyError, TypeError, OverflowError)


def finite_time(time: object) -> float:
    """Raises TypeError, ValueError, or OverflowError unless time is a number a float holds."""
    if type(time) not in (int, float):
        raise TypeError("a time is a number")
    if not math.isfinite(seconds := float(time)):
        raise ValueError("a time is finite")
    return seconds


def _time_bytes(time: object) -> bytes:
    return struct.pack("<d", finite_time(time))


def _job_bytes(issued_at: object, job: JobMessage) -> bytes:
    """What a job's signature covers: its issue time, its header, and the weights keys it lists."""
    parts = (job.header.raw, *(key.raw for key in job.listed_weights_keys()))
    return JOB + _time_bytes(issued_at) + b"".join(len(part).to_bytes(LENGTH_BYTES, "little") + part for part in parts)


def _timestamp_bytes(digest: bytes, time: object) -> bytes:
    if len(digest) != DIGEST_BYTES:
        raise ValueError(f"a digest is {DIGEST_BYTES} bytes")
    return TIMESTAMP + digest + _time_bytes(time)


class BeaconPublicKey:
    def __init__(self, raw: bytes):
        self.raw = raw
        self._key = Ed25519PublicKey.from_public_bytes(raw)

    def job(self, message: object, target: Target) -> Job | None:
        """The job of a signed message, or None unless the beacon signed it with its issue time."""
        job = JobMessage.from_dict(message)
        if job is None:
            return None
        try:
            signed = message[BEACON]
            self._key.verify(bytes.fromhex(signed["signature"]), _job_bytes(signed["issued_at"], job))
            return Job(job.header, target, signed["issued_at"], job.listed_weights_keys())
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

    def signed_job(self, job: Job) -> dict:
        message = job.message()
        signature = self._key.sign(_job_bytes(job.issued_at, message))
        return {**message.to_dict(), BEACON: {"issued_at": job.issued_at, "signature": signature.hex()}}

    def timestamp(self, digest: bytes, now: float) -> dict:
        return {"time": now, "signature": self._key.sign(_timestamp_bytes(digest, now)).hex()}
