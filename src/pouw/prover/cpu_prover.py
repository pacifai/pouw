"""The CPU prover: an honest prover that runs without a GPU.

The GPU prover is upstream's vLLM plugin, built with the changes in patches/
and run by scripts/run_e2e.sh. This prover speaks the same calls and builds
proofs with upstream's own proof builder, so the verifier can't tell them
apart. Instead of hashing every tile of a GPU multiplication, it tries tiles
one at a time until upstream's verify says one wins, so it's slow but its
proofs are real. The tests use it, and so can a local run of the verifier.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable

import numpy as np

from ..beacon.service import BeaconCall
from ..hash_tree import HashTree
from ..json_rpc import RpcClient
from ..setup.declared_weights import DeclaredWeights
from ..transcript import TIMESTAMP, append
from ..upstream import (
    GPU_FORMAT,
    CommittedProduct,
    EncodedMatrix,
    JobHeader,
    JobMessage,
    PluginCall,
    Proof,
    ProofFormat,
    WeightsKey,
)
from ..verifier.commitments import (
    HASH_BYTES,
    NO_HASH,
    WITHOUT_WEIGHT_ROWS,
    Commitment,
    CommitmentCall,
    ProductClaim,
)

MAX_TILES = 100_000


def random_activations(m: int, k: int, seed: int | None = None) -> EncodedMatrix:
    """Normally distributed activations. Without a seed they differ on every call."""
    return EncodedMatrix.encode(np.random.default_rng(seed).standard_normal((m, k), dtype=np.float32))


def search(
    header: JobHeader,
    weights_keys: tuple[WeightsKey, ...],
    A: EncodedMatrix,
    B: EncodedMatrix,
    wanted: Callable[[Proof], bool],
    max_tiles: int = MAX_TILES,
    seed: int | None = None,
    deadline: float | None = None,
    format: ProofFormat = GPU_FORMAT,
    key_age: int = 0,
) -> tuple[Proof | None, int]:
    """Tries tiles of A·Bᵀ, in random order, until wanted(proof) holds or time.monotonic() passes deadline.

    Returns the proof, or None, and the number of tiles tried.
    """
    product = CommittedProduct(header, weights_keys, A, B, format, key_age)
    corners = product.tile_corners()
    random.Random(seed).shuffle(corners)
    tried = 0
    for row, col in corners[:max_tiles]:
        if deadline is not None and time.monotonic() > deadline:
            break
        tried += 1
        proof = product.proof(row, col)
        if wanted(proof):
            return proof, tried
    return None, tried


def prove(
    header: JobHeader,
    weights_keys: tuple[WeightsKey, ...],
    A: EncodedMatrix,
    B: EncodedMatrix,
    max_tiles: int = MAX_TILES,
    want_win: bool = True,
    seed: int | None = None,
    format: ProofFormat = GPU_FORMAT,
    key_age: int = 0,
) -> tuple[Proof | None, int]:
    """Tries tiles until one wins, or with want_win=False until one loses.

    A format other than the GPU prover's, or weights keyed by an older key
    than the job's newest, makes a proof upstream's verify accepts.
    """

    def wanted(proof: Proof) -> bool:
        return proof.wins(header)[0] == want_win

    return search(header, weights_keys, A, B, wanted, max_tiles, seed, format=format, key_age=key_age)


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
    proofs: int,
    m: int,
    gpu_id: str | None = None,
    socket_path: str | None = None,
    tcp: tuple[str, int] | None = None,
    commit_picks: int | None = None,
    transcript: Path | None = None,
) -> None:
    """Asks the verifier for jobs, and sends it one proof per job, with random activations.

    With commit_picks, it commits to every tile of one multiplication per job
    and opens the tiles that many draws pick. With a transcript too, it asks a
    beacon for the jobs and a timestamp of each commitment, and writes the
    commitments and openings to the transcript.
    """
    B = DeclaredWeights.from_safetensors(weights).matrices[matrix]
    client = RpcClient(socket_path, tcp)
    try:
        for i in range(proofs):
            job = client.call(PluginCall.GET_JOB, {"gpu_id": gpu_id} if gpu_id else None)
            message = JobMessage.from_dict(job)
            started = time.time()
            A = random_activations(m, B.shape[1])
            if commit_picks:
                committer = TileCommitter(client, job, commit_picks)
                result = committer.record(A, B, transcript) if transcript else committer.prove(A, B)
                print(json.dumps({"multiplication": i, **result}))
                continue
            proof, tried = prove(message.header, message.listed_weights_keys(), A, B)
            if proof is None:
                print(json.dumps({"proof": i, "result": "no winning tile", "tiles_tried": tried}))
                continue
            result = client.call(PluginCall.SUBMIT_PROOF, {"plain_proof": proof.encode(), "mining_job": job})
            print(json.dumps({"proof": i, "tiles_tried": tried, "prove_s": round(time.time() - started, 2), **result}))
    finally:
        client.close()
