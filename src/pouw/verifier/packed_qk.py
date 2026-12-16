"""Verifier-owned grid for one unpadded 128-token packed causal prefill."""

from dataclasses import dataclass

TOKENS = 128
ROWS = 4
COLS = 64
K = 1024
HASH_BYTES = 32

# Four consecutive packed query rows share one token. A tile contains
# visible work exactly when its first key is no later than that token.
_GRID = tuple((t * ROWS, j) for t in range(TOKENS) for j in range(0, TOKENS, COLS))
_KEEP = tuple((i, j) for i, j in _GRID if j <= i // ROWS)


@dataclass(frozen=True, slots=True)
class _CausalQK:
    layout = "packed-qk-causal-128-v1"
    shape = (TOKENS * ROWS, TOKENS, K)
    corners = _KEEP
    tiles = len(_KEEP)
    omitted_tiles = len(_GRID) - tiles
    tile_macs = ROWS * COLS * K
    work = tiles * tile_macs
    rectangle = len(_GRID) * tile_macs
    useful = TOKENS * (TOKENS + 1) // 2 * ROWS * K

    @staticmethod
    def check_geometry(queries: int, length: int, valid_length: int) -> None:
        if any(type(n) is not int or n != TOKENS for n in (queries, length, valid_length)):
            raise ValueError("causal QK requires a complete unpadded 128-token prefill")

    @staticmethod
    def compact(slots: bytes) -> tuple[bytes, ...]:
        """Remove only predetermined holes from one GPU hash buffer."""
        if not isinstance(slots, bytes) or len(slots) != len(_GRID) * HASH_BYTES:
            raise ValueError("expected one 128 by 2 grid of 32-byte hashes")
        leaves = []
        for pos, (row, col) in enumerate(_GRID):
            digest = slots[pos * HASH_BYTES : (pos + 1) * HASH_BYTES]
            if col <= row // ROWS:
                leaves.append(digest)
            elif any(digest):
                raise ValueError("nonzero hash in a fully masked QK tile")
        return tuple(leaves)


CAUSAL_QK = _CausalQK()
