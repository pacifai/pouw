"""An honest prover that runs without a GPU: Algorithms 4 to 6 of the protocol, slowly.

It speaks the same calls as a GPU prover, and builds its openings with
upstream's own code, so the verifier can't tell them apart. The tests use it,
and so can a local run of the verifier.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .beacon.service import TIMESTAMP_CALL
from .commitment import HASH_BYTES, Claim, Commitment
from .json_rpc import RpcClient
from .merkle_tree import MerkleTree
from .transcript import COMMIT, OPEN, TIMESTAMP, append
from .upstream import GET_KEYS, Keys, NoisyProduct, QuantizedMatrix

# Stands for the hash of a tile that the filter ignores, which upstream's library doesn't give. A GPU hashes every
# tile, and the verifier takes any hash for one that it filters.
FILTERED_HASH = bytes(HASH_BYTES)


class Prover:
    """The multiplications computed under one activations key: multiply each, commit to all, then open the picks."""

    def __init__(self, keys_message: dict, picks: int):
        self.keys_message = keys_message
        self.keys = Keys.read(keys_message)
        self.picks = picks
        self.products: dict[Claim, NoisyProduct] = {}
        self.tile_hashes: list[bytes] = []
        self.commitment: Commitment | None = None
        self._tree: MerkleTree | None = None

    def multiply(self, A: QuantizedMatrix, B: QuantizedMatrix, **options: object) -> None:
        """NOISY_MULTIPLY: computes A·Bᵀ under the keys, and keeps every tile's hash.

        A multiplication that repeats an earlier one is left out, since a commitment claims each once.
        """
        product = NoisyProduct(self.keys, A, B, **options)
        claim = Claim(*product.shape, product.a_roots, product.b_roots, product.weights_key, product.routing)
        if claim in self.products:
            return
        self.products[claim] = product
        for tile in range(claim.tiles):
            opened = product.open(*claim.corner(tile))
            self.tile_hashes.append(opened.recompute_hash(self.keys.activations_key) or FILTERED_HASH)

    def commit(self) -> dict:
        """COMMIT: one Merkle root over every tile's hash, and a claim for each multiplication."""
        self._tree = MerkleTree(self.tile_hashes)
        self.commitment = Commitment(self.keys.activations_key, self._tree.root, tuple(self.products))
        return {"keys": self.keys_message, **self.commitment.to_dict()}

    def open(self, tile: int) -> dict:
        """OPEN: the tile's rows of A, their paths to root_A, and its hash with the path to the committed root."""
        claim, row, col = self.commitment.tile(tile)
        return {
            "commitment": self.commitment.digest.hex(),
            "tile": tile,
            "opened_tile": self.products[claim].open(row, col).encode(),
            "tile_hash": self.tile_hashes[tile].hex(),
            "path": [node.hex() for node in self._tree.path(tile)],
        }

    def openings(self) -> list[dict]:
        """The opening of every tile that the commitment picks."""
        return [self.open(tile) for tile in sorted(self.commitment.picks(self.picks))]


def random_activations(m: int, k: int, seed: int | None = None) -> QuantizedMatrix:
    """Normally distributed activations. Without a seed they differ on every call."""
    return QuantizedMatrix.quantize(np.random.default_rng(seed).standard_normal((m, k), dtype=np.float32))


def run(
    matrices: list[QuantizedMatrix],
    commitments: int,
    m: int,
    picks: int,
    client: RpcClient,
    transcript: Path | None = None,
) -> None:
    """Multiplies random activations by each matrix, commits, and opens the picks, as often as asked.

    With a transcript, the client's other side is a beacon, which stamps each
    commitment, and the commitments and openings go to the transcript.
    """
    for _ in range(commitments):
        prover = Prover(client.call(GET_KEYS), picks)
        for B in matrices:
            prover.multiply(random_activations(m, B.shape[1]), B)
        commitment = prover.commit()
        result = {"tiles": prover.commitment.tiles}
        if transcript is None:
            result["commitment"] = client.call(COMMIT, commitment)["reason"]
            answers = client.call_each(OPEN, prover.openings())
            result["opened"] = f"{sum(answer['accepted'] for answer in answers)} of {len(answers)}"
        else:
            digest = prover.commitment.digest.hex()
            commitment[TIMESTAMP] = client.call(TIMESTAMP_CALL, {"commitment": digest})
            with transcript.open("a") as file:
                append(file, COMMIT, commitment)
                for opening in prover.openings():
                    append(file, OPEN, opening)
        print(json.dumps(result))
