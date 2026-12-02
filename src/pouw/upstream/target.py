"""The target a winning tile's hash must meet, and a tile's chance to win against it.

Upstream reads the target from the header's 32-bit nbits field, in Bitcoin's
compact encoding: one byte for the length in bytes, then a three-byte
mantissa. The verifier has to issue the target in that form, since upstream's
verify and the plugin read it from the header. The encoding stays in this
module.
"""

from __future__ import annotations

from dataclasses import dataclass

from pearl_mining import penalized_target_bound

from .proofs import GPU_TILE

HASH_SPACE = 2**256
MANTISSA_BYTES = 3
SIGN_BIT = 0x800000


@dataclass(frozen=True)
class Target:
    value: int

    @classmethod
    def from_bits(cls, bits: int) -> Target:
        exponent, mantissa = bits >> 24, bits & 0xFFFFFF
        shift = 8 * (exponent - MANTISSA_BYTES)
        return cls(mantissa << shift if shift >= 0 else mantissa >> -shift)

    @classmethod
    def for_win_probability(cls, p: float, k: int) -> Target:
        """The target that gives each of the GPU prover's tiles about a p chance to win, at inner dimension k."""
        if not 0 < p < 1:
            raise ValueError(f"win probability must be between 0 and 1, got {p}")
        factor = penalized_target_bound(1, GPU_TILE.config(k))
        if factor is None:
            raise ValueError(f"no usable target for k={k}")
        return cls.from_bits(cls(int(p * HASH_SPACE) // factor).bits)

    @property
    def bits(self) -> int:
        """The compact encoding, rounded down."""
        size = (self.value.bit_length() + 7) // 8
        shift = 8 * (size - MANTISSA_BYTES)
        mantissa = self.value >> shift if shift >= 0 else self.value << -shift
        if mantissa & SIGN_BIT:
            mantissa >>= 8
            size += 1
        return (size << 24) | mantissa

    def easier(self, factor: int) -> Target:
        """A target factor times easier, as it would arrive in a header."""
        return Target.from_bits(Target(self.value * factor).bits)

    def win_probability(self, k: int) -> float:
        """Chance that one of the GPU prover's tiles wins, against the target adjusted for the noise rank."""
        bound = penalized_target_bound(self.value, GPU_TILE.config(k))
        if bound is None:
            raise ValueError("target is unusable for this configuration")
        return bound / HASH_SPACE
