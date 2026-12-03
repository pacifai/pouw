"""The calls upstream's plugin makes to its gateway, which the verifier answers in the gateway's place."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from enum import StrEnum

from .job_header import JobHeader, WeightsKey


class PluginCall(StrEnum):
    # The plugin asks for the current job, whose header seeds the noise of every multiplication.
    GET_JOB = "getMiningInfo"
    # The plugin sends the proof of one winning tile, with the job it used.
    SUBMIT_PROOF = "submitPlainProof"


@dataclass(frozen=True)
class JobMessage:
    """A job as it travels over the plugin's socket, in the form upstream's MiningJob reads.

    The prover sends the job back with each proof, so every field but the
    header holds whatever the prover sent, and the verifier compares the
    message with the one it issued.
    """

    header: JobHeader
    target: object
    proof_format_version: object
    # Base64 headers, newest first.
    weights_keys: object

    @classmethod
    def issued(
        cls, header: JobHeader, target: int, proof_format_version: int, weights_keys: tuple[WeightsKey, ...]
    ) -> JobMessage:
        return cls(
            header, target, proof_format_version, [base64.b64encode(key.raw).decode("ascii") for key in weights_keys]
        )

    def listed_weights_keys(self) -> tuple[WeightsKey, ...]:
        """The weights keys of a job read from the verifier."""
        return tuple(WeightsKey(base64.b64decode(key)) for key in self.weights_keys)

    def to_dict(self) -> dict:
        return {
            "incomplete_header_bytes": base64.b64encode(self.header.raw).decode("ascii"),
            "target": self.target,
            "cert_version": self.proof_format_version,
            "ancestor_headers": self.weights_keys,
        }

    @classmethod
    def from_dict(cls, message: object) -> JobMessage | None:
        """The message, or None if it has no base64 header."""
        if not isinstance(message, dict) or not isinstance(message.get("incomplete_header_bytes"), str):
            return None
        try:
            raw = base64.b64decode(message["incomplete_header_bytes"], validate=True)
        except ValueError:
            return None
        return cls(JobHeader(raw), message.get("target"), message.get("cert_version"), message.get("ancestor_headers"))
