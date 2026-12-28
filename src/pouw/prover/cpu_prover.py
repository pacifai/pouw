"""The CPU prover: an honest prover that runs without a GPU.

It speaks the same calls as a GPU prover and builds its openings with
upstream's own proof builder, so the verifier can't tell them apart. It
computes a multiplication one tile at a time, so it's slow. The tests use it,
and so can a local run of the verifier.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..beacon.service import BeaconCall
from ..hash_tree import HashTree
from ..json_rpc import RpcClient
from ..setup.declared_weights import DeclaredWeights
from ..transcript import TIMESTAMP, append
from ..upstream import (
    CommittedProduct,
    EncodedMatrix,
    JobMessage,
    PluginCall,
)
from ..verifier.commitments import (
    HASH_BYTES,
    NO_HASH,
    WITHOUT_WEIGHT_ROWS,
    Commitment,
    CommitmentCall,
    ProductClaim,
)


def random_activations(m: int, k: int, seed: int | None = None) -> EncodedMatrix:
    """Normally distributed activations. Without a seed they differ on every call."""
    return EncodedMatrix.encode(np.random.default_rng(seed).standard_normal((m, k), dtype=np.float32))


class TileCommitter:
    """Commits to every tile's hash of a multiplication, then opens the tiles the commitment picks."""

    def __init__(self, client: RpcClient, job: dict, picks: int):
        self.client = client
        self.job = job
        self.message = JobMessage.from_dict(job)
        self.picks = picks

    def commitment(self, A: EncodedMatrix, B: EncodedMatrix) -> tuple[Commitment, dict, list[dict]]:
        """Every tile of A·Bᵀ committed: the commitment, its commitTiles params, and each pick's openTile params."""
        header = self.message.header
        product = CommittedProduct(header, self.message.listed_weights_keys(), A, B)
        proofs = [product.proof(row, col) for row, col in product.tile_corners()]
        tree = HashTree([proof.tile_hash(header)[0] or NO_HASH for proof in proofs])
        sample = proofs[0]
        claim = ProductClaim(*sample.shape, sample.activation_roots, sample.weight_roots, sample.weights_key)
        assert [claim.corner(i) for i in range(claim.tiles)] == product.tile_corners()
        commitment = Commitment(header, tree.root, (claim,))
        commit = {"mining_job": self.job, "root": tree.root.hex(), "products": [claim.to_dict()]}
        openings = [
            {
                "commitment": commitment.digest().hex(),
                "index": index,
                WITHOUT_WEIGHT_ROWS: proofs[index].encode_without_weight_rows(),
                "path": [sibling.hex() for sibling in tree.path(index)],
            }
            for index in sorted(set(commitment.picks(self.picks)))
        ]
        return commitment, commit, openings

    def prove(self, A: EncodedMatrix, B: EncodedMatrix) -> dict:
        """Commits to every tile of A·Bᵀ and opens each pick. Returns the counts and the bytes held until then."""
        commitment, commit, openings = self.commitment(A, B)
        answer = self.client.call(CommitmentCall.COMMIT, commit)
        results = self.client.call_each(CommitmentCall.OPEN, openings)
        return {
            "committed": answer["accepted"],
            "reason": answer["reason"],
            "tiles": commitment.tiles,
            "picked": len(results),
            "opened": sum(r["accepted"] for r in results),
            "held_bytes": _held_bytes(commitment, A),
        }

    def record(self, A: EncodedMatrix, B: EncodedMatrix, transcript: Path) -> dict:
        """Commits to every tile of A·Bᵀ in the transcript, with the beacon's timestamp, and opens each pick there."""
        commitment, commit, openings = self.commitment(A, B)
        commit[TIMESTAMP] = self.client.call(BeaconCall.TIMESTAMP, {"commitment": commitment.digest().hex()})
        with transcript.open("a") as file:
            append(file, CommitmentCall.COMMIT, commit)
            for opening in openings:
                append(file, CommitmentCall.OPEN, opening)
        return {"tiles": commitment.tiles, "picked": len(openings), "held_bytes": _held_bytes(commitment, A)}


def _held_bytes(commitment: Commitment, A: EncodedMatrix) -> int:
    """What the prover holds until it opens the picks: every tile's hash, and the activations."""
    return commitment.tiles * HASH_BYTES + A.codes.nbytes + A.scales.nbytes


def run(
    weights: list[Path],
    matrix: str,
    multiplications: int,
    m: int,
    picks: int,
    socket_path: str | None = None,
    tcp: tuple[str, int] | None = None,
    transcript: Path | None = None,
) -> None:
    """Commits to one multiplication with random activations under each job, and opens the tiles that picks draws pick.

    With a transcript, it asks a beacon for the jobs and a timestamp of each
    commitment, and writes the commitments and openings to the transcript.
    """
    B = DeclaredWeights.from_safetensors(weights).matrices[matrix]
    client = RpcClient(socket_path, tcp)
    try:
        for i in range(multiplications):
            committer = TileCommitter(client, client.call(PluginCall.GET_JOB), picks)
            A = random_activations(m, B.shape[1])
            result = committer.record(A, B, transcript) if transcript else committer.prove(A, B)
            print(json.dumps({"multiplication": i, **result}))
    finally:
        client.close()
