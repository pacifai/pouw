"""OPEN, on processes of their own: a GPU's prover opens thousands of picked tiles for every activations key.

Each process reads the picked multiplications' activations from memory that it
shares with the committer, and builds their Merkle trees on one thread.
"""

from __future__ import annotations

import json
import mmap
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context

import numpy as np

from .commitment import Claim
from .upstream import KeptProduct, Keys, QuantizedMatrix, WeightsKey, gpu_format


@dataclass(frozen=True)
class Picked:
    """A multiplication of a commitment with picked tiles, and where its codes start in the memory, scales next."""

    claim: Claim
    activations_leaf: int
    at: int
    # For each tile its number, its first rows of A and of B, and its hash with the path to the committed root.
    tiles: list[tuple[int, int, int, dict]]


_memory: np.ndarray | None = None


def _start(path: str) -> None:
    global _memory
    # The libraries read these when they first build a tree. The processes are the threads here.
    os.environ |= {"PEARL_MERKLE_BUILD_THREADS": "1", "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    descriptor = os.open(path, os.O_RDWR)
    _memory = np.frombuffer(mmap.mmap(descriptor, 0), np.uint8)
    os.close(descriptor)


@lru_cache(maxsize=8)
def _keys(activations_key: str, weights_keys: tuple[str, ...]) -> Keys:
    return Keys.read({"incomplete_header_bytes": activations_key, "ancestor_headers": weights_keys})


def open_picked(message: dict, gpu_type: str, commitment: str, picked: list[Picked]) -> list[str]:
    """The openings of the picked tiles, as the verifier takes them. Each is JSON already, since at 100 kB apiece,
    writing them would keep the committer's only interpreter from committing."""
    keys = _keys(message["incomplete_header_bytes"], tuple(message["ancestor_headers"]))
    return [json.dumps(opening) for one in picked for opening in _open(keys, gpu_type, commitment, one)]


def _open(keys: Keys, gpu_type: str, commitment: str, one: Picked) -> list[dict]:
    claim, size = one.claim, one.claim.m * one.claim.k
    activations = QuantizedMatrix(
        _memory[one.at : one.at + size].view(np.int8).reshape(claim.m, claim.k),
        _memory[one.at + size : one.at + size + size // 4].view(np.uint16).reshape(claim.m, claim.k // 8),
    )
    product = KeptProduct(
        keys,
        activations,
        claim.n,
        claim.a_roots,
        claim.b_roots,
        gpu_format(gpu_type, one.activations_leaf),
        keys.weights_keys.index(WeightsKey(claim.weights_key.raw)),
    )
    if not product.holds_its_activations:
        raise ValueError(f"the activations of a {claim.m} x {claim.k} batch don't have the Merkle roots that it claims")
    return [
        {"commitment": commitment, "tile": tile, "opened_tile": product.open(row, col).encode(), **hashes}
        for tile, row, col, hashes in one.tiles
    ]


class Openers:
    def __init__(self, processes: int, memory_path: str):
        self._pool = ProcessPoolExecutor(processes, get_context("spawn"), _start, (memory_path,))

    def warm_up(self, processes: int) -> None:
        """Starts the processes, which takes each a few seconds."""
        for started in [self._pool.submit(_wait_a_little) for _ in range(processes)]:
            started.result()

    def open(self, *arguments: object) -> Future[list[str]]:
        return self._pool.submit(open_picked, *arguments)

    def close(self) -> None:
        self._pool.shutdown()


def _wait_a_little() -> None:
    """Long enough that every process of the pool gets one of these."""
    time.sleep(0.2)
