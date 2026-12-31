"""The prover's side of COMMIT and OPEN, and an honest prover that runs without a GPU: Algorithms 4 to 6.

The CPU prover speaks the same calls as a GPU's, and builds its openings with
upstream's own code, so the verifier can't tell them apart. The tests use it,
and so can a local run of the verifier. committer.py is the GPU's.
"""

from __future__ import annotations

import io
import json
import threading
from collections.abc import Buffer, Iterable, Iterator
from itertools import groupby
from pathlib import Path

import numpy as np

from .beacon.service import TIMESTAMP_CALL
from .commitment import Claim, Commitment
from .json_rpc import RpcClient
from .tile_hashes import TileHashes
from .transcript import COMMIT, OPEN, TIMESTAMP, append
from .upstream import GET_KEYS, GPU_FORMAT, HASH_BYTES, Keys, NoisyProduct, QuantizedMatrix, TileFormat

# Stands for the hash of a tile that the filter ignores, which upstream's library doesn't give. A GPU hashes every
# tile, and the verifier takes any hash for one that it filters.
FILTERED_HASH = bytes(HASH_BYTES)


class Prover:
    """The multiplications computed under one activations key: add or multiply each, commit to all, open the picks."""

    def __init__(self, keys_message: dict, picks: int):
        self.keys_message = keys_message
        self.keys = Keys.read(keys_message)
        self.picks = picks
        # The committer, whose products other processes open, keeps here where it finds each.
        self.products: dict[Claim, object] = {}
        # The hash of every tile, in the order of the claims, in pieces of any number of tiles.
        self.tile_hashes: list[Buffer] = []
        self.commitment: Commitment | None = None
        self._hashed_ahead: TileHashes | None = None
        self._committed: TileHashes | None = None

    def add(self, claim: Claim, product: object, tile_hashes: list[Buffer]) -> None:
        """A multiplication that isn't in the commitment yet, since a commitment claims each once."""
        self.products[claim] = product
        self.tile_hashes += tile_hashes

    def multiply(self, A: QuantizedMatrix, B: QuantizedMatrix, **options: object) -> None:
        """NOISY_MULTIPLY on the CPU: computes A·Bᵀ under the keys, and keeps every tile's hash. Leaves out a repeat."""
        product = NoisyProduct(self.keys, A, B, **options)
        claim = Claim.of(product)
        if claim not in self.products:
            tiles = (product.open(*claim.corner(tile)) for tile in range(claim.tiles))
            hashes = [tile.recompute_hashes(self.keys.activations_key)[0] or FILTERED_HASH for tile in tiles]
            self.add(claim, product, hashes)

    def hash_ahead(self) -> None:
        """Hashes what was added so far into the tree, which leaves less to do in time for the commitment."""
        self._hashed_ahead = self._hashed_ahead or TileHashes()
        self._hashed_ahead.add(self.tile_hashes[len(self._hashed_ahead) :])

    def commit(self) -> dict:
        """COMMIT: one Merkle root over every tile's hash, and a claim for each multiplication."""
        self._committed = self._hashed_ahead or TileHashes()
        self._committed.add(self.tile_hashes[len(self._committed) :])
        self.commitment = Commitment(self.keys.activations_key, self._committed.root, tuple(self.products))
        return {"keys": self.keys_message, **self.commitment.to_dict()}

    def open(self, tile: int) -> dict:
        """OPEN: the tile's rows of A, their paths to root_A, and its hash with the path to the committed root."""
        claim, row, col = self.commitment.tile(tile)
        return {
            "commitment": self.commitment.digest.hex(),
            "tile": tile,
            "opened_tile": self.products[claim].open(row, col).encode(),
            **self.tile_hash(tile),
        }

    def tile_hash(self, tile: int) -> dict:
        """The tile's hash with its path to the committed root."""
        return self._committed.open(tile)

    def each_opening(self) -> Iterator[dict]:
        """The opening of every tile that the commitment picks, holding one multiplication's tree at a time."""
        picked = sorted(self.commitment.picks(self.picks))
        for claim, tiles in groupby(picked, key=lambda tile: self.commitment.tile(tile)[0]):
            yield from map(self.open, tiles)
            self.products[claim].forget_tree()

    def openings(self) -> list[dict]:
        return list(self.each_opening())


# What takes a prover's commitments and openings has commit(prover), and open(openings), which gives their number.
class LiveVerifier:
    """Answers a prover's calls as they come. Commitments and openings can go out at once, on a connection each."""

    def __init__(self, commitments: RpcClient, openings: RpcClient):
        self._commitments, self._openings = commitments, openings

    def commit(self, prover: Prover) -> dict:
        return {"commitment": self._commitments.call(COMMIT, prover.commit())["reason"]}

    def open(self, openings: Iterable[dict]) -> int:
        """How many the verifier accepted."""
        return sum(answer["accepted"] for answer in self._openings.call_each(OPEN, list(openings)))


class Transcript:
    """A file for a verifier to check later. The client's other side is a beacon, which stamps each commitment.

    With keep_one_in, it keeps every commitment and the openings of about one in that many, for a run whose
    openings would fill the disk. It writes the others out too, and drops them, so that a prover's speed stays.
    """

    def __init__(self, client: RpcClient, path: Path, keep_one_in: int = 1):
        self._client = client
        # It stays open: on a cluster's shared disk, opening it for each line takes far longer than the line.
        self._file = path.open("a")
        self._keep_one_in = keep_one_in
        self._writing = threading.Lock()

    def commit(self, prover: Prover) -> dict:
        commitment, digest = prover.commit(), prover.commitment.digest.hex()
        commitment[TIMESTAMP] = self._client.call(TIMESTAMP_CALL, {"commitment": digest})
        with self._writing:
            append(self._file, COMMIT, commitment)
            self._file.flush()
        return {"commitment": "stamped"}

    def open(self, openings: Iterable[dict]) -> int:
        lines, opened = io.StringIO(), 0
        for opening in openings:
            start = lines.tell()
            append(lines, OPEN, opening)
            if int(opening["commitment"][:8], 16) % self._keep_one_in:
                lines.seek(start)
                lines.truncate()
            opened += 1
        with self._writing:
            self._file.write(lines.getvalue())
            self._file.flush()
        return opened


def random_activations(m: int, k: int, seed: int | None = None) -> QuantizedMatrix:
    """Normally distributed activations. Without a seed they differ on every call."""
    return QuantizedMatrix.quantize(np.random.default_rng(seed).standard_normal((m, k), dtype=np.float32))


def run(
    matrices: list[QuantizedMatrix],
    commitments: int,
    m: int,
    picks: int,
    client: RpcClient,
    recipient: LiveVerifier | Transcript,
    format: TileFormat = GPU_FORMAT,
) -> None:
    """Multiplies random activations by each matrix, commits, and opens the picks, as often as asked."""
    for _ in range(commitments):
        prover = Prover(client.call(GET_KEYS), picks)
        for B in matrices:
            prover.multiply(random_activations(m, B.shape[1]), B, format=format)
        committed = recipient.commit(prover)
        openings = prover.openings()
        opened = f"{recipient.open(openings)} of {len(openings)}"
        print(json.dumps({"tiles": prover.commitment.tiles, **committed, "opened": opened}))
