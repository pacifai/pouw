"""The GPU's prover: commits to the multiplications that a server computed, under each activations key in time.

It runs in a process of its own, beside the server, and needs no GPU.
gpu_feed.py copies what the plugin keeps of each multiplication into memory
that the two share, and tells this process on its standard input. A key's
multiplications are committed a little after the next key was issued, and
opened while the next ones are committed.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from itertools import accumulate, islice, pairwise

import numpy as np

from .commitment import MAX_CLAIMS, Claim, picks_for
from .prover import LiveVerifier, Prover, Transcript
from .setup.declared_weights import BuiltOnce, DeclaredWeights
from .setup.settings import Settings
from .upstream import GPU_TILE, HASH_BYTES, ActivationsKey, KeptProduct, Keys, QuantizedMatrix, gpu_format

# How often the committer asks the beacon for its keys, and looks whether a commitment is due.
POLL_S = 0.5
# Keys that the committer remembers, and the claims under each: more than a commitment has time for.
KEPT_KEYS = 32


@dataclass(frozen=True)
class Launch:
    """One multiplication that the GPU computed: m x k activations by the n x k matrix of that name."""

    matrix: str
    m: int
    n: int
    k: int
    # The leaf size of the activations' Merkle trees.
    activations_leaf: int
    weights_key: str

    @property
    def sizes(self) -> tuple[int, ...]:
        """Bytes of what the GPU leaves of it, in the order in which the shared memory holds them.

        They are the activations' 8-bit codes, their bf16 scales, one for eight codes, the hash of every tile, and the
        Merkle roots of the codes and of the scales.
        """
        tiles = (self.m // GPU_TILE.rows) * (self.n // GPU_TILE.cols)
        return self.m * self.k, self.m * self.k // 4, tiles * HASH_BYTES, HASH_BYTES, HASH_BYTES


@dataclass(frozen=True)
class Pass:
    """The launches of one forward pass, one after another in the shared memory from start. Keys are in hex."""

    activations_key: str
    start: int
    launches: list[Launch]
    # Launches since the last pass told of that found no room in the shared memory.
    left_out: int = 0

    def encode(self) -> str:
        return json.dumps(asdict(self)) + "\n"

    @classmethod
    def decode(cls, line: str) -> Pass:
        told = json.loads(line)
        return cls(**{**told, "launches": [Launch(**launch) for launch in told["launches"]]})


@dataclass
class Waiting:
    """What waits for an activations key's commitment, and how many of its passes are in the commitment already."""

    passes: list[Pass] = field(default_factory=list)
    provers: list[Prover] = field(default_factory=list)
    added: int = 0


class KeyWatcher:
    """The beacon's messages of its newest keys, by activations key. The plugin drops the beacon's signature."""

    def __init__(self, get_keys: Callable[[], dict]):
        self._get_keys = get_keys
        self._messages: dict[str, dict] = {}
        self._lock = threading.Lock()

    def ask(self) -> None:
        message = self._get_keys()
        name = Keys.read(message).activations_key.raw.hex()
        with self._lock:
            self._messages[name] = message
            _keep_last(self._messages, KEPT_KEYS)

    def message(self, activations_key: str) -> dict | None:
        with self._lock:
            return self._messages.get(activations_key)

    def watch(self) -> None:
        while True:
            self.ask()
            time.sleep(POLL_S)


class Committer:
    """Commits to the passes it is told of, and opens the picks on a thread of its own.

    release is told the start of each pass whose memory is free again, and report gets a line for the log.
    """

    def __init__(
        self,
        memory: np.ndarray,
        weights: DeclaredWeights,
        keys: KeyWatcher,
        recipient: LiveVerifier | Transcript,
        settings: Settings,
        release: Callable[[int], None],
        report: Callable[[dict], None],
    ):
        self._memory = memory
        self._matrices = weights.matrices
        self._roots = BuiltOnce(lambda key, name: weights.matrices[name].roots(key))
        self._keys = keys
        self._recipient = recipient
        self._picks = picks_for(settings.proven_share)
        self._gpu_type = settings.gpu_type
        # A quarter of the time between the next key and the deadline waits for the last pass under this one, and the
        # rest is left to hash the tree and to send the commitment.
        self._max_key_age_s = settings.max_key_age_s
        self._commit_after_s = settings.a_interval_s + (settings.max_key_age_s - settings.a_interval_s) / 4
        self._release = release
        self._report = report
        self._waiting: dict[str, Waiting] = {}
        # Every claim made under a key, since a multiplication counts once.
        self._claimed: dict[str, set[Claim]] = {}
        self._to_open: queue.SimpleQueue[tuple[list[Prover], list[Pass]] | None] = queue.SimpleQueue()

    def run(self, lines: Iterable[str]) -> None:
        """Commits to every pass in lines, and returns once the last commitment is opened."""
        arrived: queue.SimpleQueue[Pass | None] = queue.SimpleQueue()

        def read() -> None:
            for line in lines:
                arrived.put(Pass.decode(line))
            arrived.put(None)

        threading.Thread(target=read, daemon=True).start()
        opener = threading.Thread(target=self._open_all)
        opener.start()
        try:
            self._commit_all(arrived)
        finally:
            self._to_open.put(None)
            opener.join()

    def _commit_all(self, arrived: queue.SimpleQueue[Pass | None]) -> None:
        while True:
            try:
                one = arrived.get(timeout=POLL_S)
            except queue.Empty:
                pass
            else:
                if one is None:
                    break
                self._waiting.setdefault(one.activations_key, Waiting()).passes.append(one)
            for name in list(self._waiting):
                self._add(name)
                if self._key_age_s(name) >= self._commit_after_s:
                    self._commit(name)
        for name in list(self._waiting):
            self._add(name)
            self._commit(name)

    @staticmethod
    def _key_age_s(name: str) -> float:
        return time.time() - ActivationsKey(bytes.fromhex(name)).issued_at

    def _add(self, name: str) -> None:
        """Adds a key's new passes to its commitments, once the beacon has shown the key, and hashes their hashes.

        Leaves out repeats, and launches of a matrix or a weights key that can't be claimed.
        """
        waiting, message = self._waiting[name], self._keys.message(name)
        if message is None or waiting.added == len(waiting.passes):
            return
        provers, claimed = waiting.provers, self._claimed.setdefault(name, set())
        _keep_last(self._claimed, KEPT_KEYS)
        for product, tile_hashes in self._products(waiting.passes[waiting.added :], Keys.read(message)):
            claim = Claim.of(product)
            if not claim.tiles or claim in claimed:
                continue
            if not provers or len(provers[-1].products) == MAX_CLAIMS:
                provers.append(Prover(message, self._picks))
            provers[-1].add(claim, product, [tile_hashes])
            claimed.add(claim)
        waiting.added = len(waiting.passes)
        for prover in provers:
            prover.hash_ahead()

    def _commit(self, name: str) -> None:
        """Commits to what was added for a key, unless its time has passed, and leaves the picks to the opener."""
        waiting = self._waiting.pop(name)
        in_time = self._key_age_s(name) < self._max_key_age_s
        committed, sent = [], []
        for prover in waiting.provers if in_time else []:
            try:
                answer = self._recipient.commit(prover)
                committed.append(prover)
            except (OSError, RuntimeError) as e:
                answer = {"error": str(e)}
            sent.append({"tiles": prover.commitment.tiles, "key_age_s": round(self._key_age_s(name), 2), **answer})
        self._report(
            {
                "activations_key": name,
                "launches": sum(len(one.launches) for one in waiting.passes),
                "claims": sum(len(prover.products) for prover in committed),
                "left_out": sum(one.left_out for one in waiting.passes),
                "commitments": sent,
            }
        )
        self._to_open.put((committed, waiting.passes))

    def _products(self, passes: list[Pass], keys: Keys) -> Iterator[tuple[KeptProduct, np.ndarray]]:
        """Each launch as the shared memory holds it, with its tiles' hashes."""
        ages = {key.raw.hex(): age for age, key in enumerate(keys.weights_keys)}
        for one in passes:
            ends = accumulate((size for launch in one.launches for size in launch.sizes), initial=one.start)
            parts = (self._memory[start:end] for start, end in pairwise(ends))
            for launch in one.launches:
                codes, scales, tile_hashes, *roots = islice(parts, len(launch.sizes))
                declared, age = self._matrices.get(launch.matrix), ages.get(launch.weights_key)
                if declared is None or declared.shape != (launch.n, launch.k) or age is None:
                    continue
                activations = QuantizedMatrix(
                    codes.view(np.int8).reshape(launch.m, launch.k),
                    scales.view(np.uint16).reshape(launch.m, launch.k // 8),
                )
                a_roots = tuple(root.tobytes() for root in roots)
                b_roots = self._roots.get(keys.weights_keys[age], launch.matrix)
                format = gpu_format(self._gpu_type, launch.activations_leaf)
                yield KeptProduct(keys, activations, launch.n, a_roots, b_roots, format, age), tile_hashes

    def _open_all(self) -> None:
        while (round_ := self._to_open.get()) is not None:
            provers, passes = round_
            for prover in provers:
                started = time.time()
                try:
                    opened = self._recipient.open(prover)
                except (OSError, RuntimeError, ValueError) as e:
                    opened = {"error": str(e)}
                took_s = round(time.time() - started, 2)
                self._report({"commitment": prover.commitment.digest.hex(), **opened, "took_s": took_s})
            for one in passes:
                self._release(one.start)


def _keep_last(values: dict, count: int) -> None:
    while len(values) > count:
        del values[next(iter(values))]
