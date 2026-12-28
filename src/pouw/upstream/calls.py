"""The call upstream's plugin makes to its gateway for a job, which pouw answers in the gateway's place."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from enum import StrEnum

from .keys import TARGET, ActivationsKey, WeightsKey


class PluginCall(StrEnum):
    # The plugin asks for the current job, whose header seeds the noise of every multiplication.
    GET_KEYS = "getMiningInfo"


@dataclass(frozen=True)
class KeysMessage:
    """A job as it travels over the plugin's socket, in the form upstream's MiningJob reads.

    The prover sends the job back with each commitment, so every field but the
    header holds whatever the prover sent, and the verifier compares the
    message with the one it issued.
    """

    header: ActivationsKey
    target: object
    proof_format_version: object
    # Base64 headers, newest first.
    weights_keys: object

    @classmethod
    def issued(
        cls, header: ActivationsKey, proof_format_version: int, weights_keys: tuple[WeightsKey, ...]
    ) -> KeysMessage:
        keys = [base64.b64encode(key.raw).decode("ascii") for key in weights_keys]
        return cls(header, TARGET, proof_format_version, keys)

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
    def from_dict(cls, message: object) -> KeysMessage | None:
        """The message, or None if it has no base64 header."""
        if not isinstance(message, dict) or not isinstance(message.get("incomplete_header_bytes"), str):
            return None
        try:
            raw = base64.b64decode(message["incomplete_header_bytes"], validate=True)
        except ValueError:
            return None
        return cls(
            ActivationsKey(raw), message.get("target"), message.get("cert_version"), message.get("ancestor_headers")
        )
