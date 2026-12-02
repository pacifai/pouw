"""The CPU prover: an honest prover that runs without a GPU.

The GPU prover is upstream's vLLM plugin, built with the changes in patches/
and run by scripts/run_e2e.sh. This prover speaks the same calls and packages
proofs as the plugin does, so the verifier can't tell them apart. Instead
of hashing every tile of a GPU multiplication, it tries tiles one at a time
until upstream's verify says one wins, so it's slow but its proofs are real.
The tests use it, and so can a local run of the verifier.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable

import numpy as np

from ..json_rpc import RpcClient
from ..setup.declared_weights import DeclaredWeights
from ..upstream import GPU_TILE, CommittedProduct, JobHeader, JobMessage, PluginCall, Proof, TileShape

INT7_MIN, INT7_MAX = -63, 63
MAX_TILES = 100_000


def random_activations(m: int, k: int, seed: int | None = None) -> np.ndarray:
    """Int7 activations. Without a seed they differ on every call; the tests pass one to repeat a run."""
    return np.random.default_rng(seed).integers(INT7_MIN, INT7_MAX + 1, size=(m, k), dtype=np.int8)


def search(
    header: JobHeader,
    A: np.ndarray,
    Bt: np.ndarray,
    wanted: Callable[[Proof], bool],
    max_tiles: int = MAX_TILES,
    seed: int | None = None,
    deadline: float | None = None,
    tile: TileShape = GPU_TILE,
) -> tuple[Proof | None, int]:
    """Tries tiles of A·Bᵀ, in random order, until wanted(proof) holds or time.monotonic() passes deadline.

    Returns the proof, or None, and the number of tiles tried.
    """
    product = CommittedProduct(header, A, Bt, tile)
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
    A: np.ndarray,
    Bt: np.ndarray,
    max_tiles: int = MAX_TILES,
    want_win: bool = True,
    seed: int | None = None,
    tile: TileShape = GPU_TILE,
) -> tuple[Proof | None, int]:
    """Tries tiles until one wins, or with want_win=False until one loses.

    A tile shape other than the GPU's makes a proof the verifier must refuse.
    """
    return search(header, A, Bt, lambda proof: proof.wins(header)[0] == want_win, max_tiles, seed, tile=tile)


def run(
    weights: list[Path],
    matrix: str,
    proofs: int,
    m: int,
    gpu_id: str | None = None,
    socket_path: str | None = None,
    tcp: tuple[str, int] | None = None,
) -> None:
    """Asks the verifier for jobs, and sends it one proof per job, with random activations."""
    Bt = DeclaredWeights.from_safetensors(weights).tensors[matrix]
    client = RpcClient(socket_path, tcp)
    try:
        for i in range(proofs):
            job = client.call(PluginCall.GET_JOB, {"gpu_id": gpu_id} if gpu_id else None)
            started = time.time()
            proof, tried = prove(JobMessage.from_dict(job).header, random_activations(m, Bt.shape[1]), Bt)
            if proof is None:
                print(json.dumps({"proof": i, "result": "no winning tile", "tiles_tried": tried}))
                continue
            result = client.call(PluginCall.SUBMIT_PROOF, {"plain_proof": proof.encode(), "mining_job": job})
            print(json.dumps({"proof": i, "tiles_tried": tried, "prove_s": round(time.time() - started, 2), **result}))
    finally:
        client.close()
