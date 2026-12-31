"""The GPU's prover: commits to the multiplications that a server computed, under each activations key in time.

It runs in a process of its own, beside the server. gpu_feed.py keeps what the
plugin leaves of each pass in a buffer on the GPU, and tells this process on its
standard input. The tiles' hashes are copied to the host at once, and the
activations, which are six times larger, stay on the GPU until the commitment
has picked its tiles. Only the multiplications with a picked tile are copied. A
GPU with little memory and fast copies can have everything copied at once
instead. A key's multiplications are committed a little after the next key was
issued, and opened on other processes while the next ones are committed.

Openings can take longer than keys do, so they hold nothing that new passes
need: once the picked activations are copied to a room of their own, everything
else of that commitment is given back.
"""

from __future__ import annotations

import json
import mmap
import os
import pickle
import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future
from dataclasses import asdict, dataclass, field
from functools import cached_property
from itertools import accumulate, groupby

import numpy as np
import torch

from .commitment import MAX_CLAIMS, Claim, picks_for
from .opener import Openers, Picked
from .prover import LiveVerifier, Prover, Transcript
from .setup.declared_weights import BuiltOnce, DeclaredWeights
from .setup.settings import Settings
from .upstream import GPU_TILE, HASH_BYTES, ActivationsKey, Keys, WeightsKey

# How often the committer asks the beacon for its keys, and how long it lets passes gather before it takes them in.
POLL_S, GATHER_S = 0.5, 0.1
# Keys that the committer remembers, and the claims under each: more than a commitment has time for.
KEPT_KEYS = 32
KEPT_LAYOUTS = 4096
# The share of the host's memory for the picked activations, which wait there for an opener. The rest is for passes.
PICKS_SHARE = 1 / 3
# What is copied from the GPU at once, and the picked activations that one task of an opener holds.
COPY_BYTES, TASK_BYTES, TASK_PICKS = 256 << 20, 64 << 20, 64
# How often a line of the log says how far behind the committer is.
LOAD_S = 5.0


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
    def hash_bytes(self) -> int:
        return (self.m // GPU_TILE.rows) * (self.n // GPU_TILE.cols) * HASH_BYTES

    @property
    def activation_sizes(self) -> tuple[int, int]:
        """Bytes of the activations' 8-bit codes, and of their bf16 scales, one for eight codes."""
        return self.m * self.k, self.m * self.k // 4


class Layout:
    """How the buffer on the GPU holds a pass: every tile's hash, then each launch's two Merkle roots, of the codes and
    of the scales, and then each launch's codes and scales."""

    def __init__(self, launches: list[Launch]):
        self.launches = launches
        # For the newest weights keys, what each launch's claim holds beside its activations' roots, or None if it
        # can't be claimed.
        self.claimable: dict[tuple[str, ...], list[tuple | None]] = {}

    @cached_property
    def hashes(self) -> list[int]:
        """Where each launch's hashes start, and where the last one's end."""
        return [*accumulate((launch.hash_bytes for launch in self.launches), initial=0)]

    @cached_property
    def activations(self) -> list[int]:
        """Where each launch's codes start, and where the last one's scales end."""
        head = self.head_size
        return [*accumulate((sum(launch.activation_sizes) for launch in self.launches), initial=head)]

    @property
    def head_size(self) -> int:
        """Bytes of the hashes and the roots."""
        return self.hashes[-1] + 2 * HASH_BYTES * len(self.launches)

    @property
    def size(self) -> int:
        return self.activations[-1]

    @cached_property
    def part_sizes(self) -> list[int]:
        roots = [HASH_BYTES] * (2 * len(self.launches))
        activations = [size for launch in self.launches for size in launch.activation_sizes]
        return [*(launch.hash_bytes for launch in self.launches), *roots, *activations]

    def encode(self) -> str:
        return json.dumps({"launches": [asdict(launch) for launch in self.launches]}) + "\n"


@dataclass(frozen=True)
class Pass:
    """One forward pass, in the layout of that number, from start in the buffer on the GPU. The key is in hex."""

    activations_key: str
    layout: int
    start: int
    # Launches since the last pass told of that found no room on the GPU.
    left_out: int = 0
    # Milliseconds that the server waited for the pass before this one to be copied.
    held_ms: float = 0.0

    def encode(self) -> str:
        return json.dumps(asdict(self)) + "\n"


def read_passes(lines: Iterable[str]) -> Iterator[tuple[Pass, Layout]]:
    """The passes in the lines that the feed writes. Layouts count from 0 in the order in which they come."""
    layouts = []
    for line in lines:
        told = json.loads(line)
        if "launches" in told:
            layouts.append(Layout([Launch(**launch) for launch in told["launches"]]))
        else:
            one = Pass(**told)
            yield one, layouts[one.layout]


class Ring:
    """Room in a fixed memory from first on, taken in one order. A piece that is given back is free once the older ones
    are too."""

    def __init__(self, size: int, first: int = 0):
        self.size = size
        self._first = first
        # The end of each piece, by its start, oldest first.
        self._taken: dict[int, int] = {}
        self._given_back: set[int] = set()
        self._lock = threading.Lock()

    def take(self, size: int) -> int | None:
        """Where size bytes in a row are free, or None."""
        with self._lock:
            if not self._taken:
                first = end = 0
            else:
                first, end = next(iter(self._taken)), next(reversed(self._taken.values()))
            wrapped = bool(self._taken) and end <= first
            if end + size <= (first if wrapped else self.size):
                start = end
            elif not wrapped and size <= first:
                start = 0
            else:
                return None
            self._taken[start] = start + size
            return self._first + start

    def give_back(self, start: int) -> None:
        with self._lock:
            self._given_back.add(start - self._first)
            while self._taken and (oldest := next(iter(self._taken))) in self._given_back:
                self._given_back.remove(oldest)
                del self._taken[oldest]

    @property
    def used(self) -> int:
        """Bytes from the oldest piece to the newest, or an upper bound of them."""
        with self._lock:
            if not self._taken:
                return 0
            first, end = next(iter(self._taken)), next(reversed(self._taken.values()))
            return end - first if end > first else self.size - first + end


class GpuMemory:
    """The buffer of gpu_feed.py, which another process fills. In a test it is ordinary memory."""

    def __init__(self, memory: torch.Tensor):
        self._memory = memory
        self._gathered = torch.empty(COPY_BYTES, dtype=torch.uint8, device=memory.device) if memory.is_cuda else None
        # One copy at a time: a second one from the same process would only slow both.
        self._lock = threading.Lock()
        self.copied, self.copying_s = 0, 0.0

    @classmethod
    def shared(cls, descriptor: str, first_line: Callable[[], str]) -> GpuMemory:
        """The memory of that file descriptor, or for "cuda" the GPU's, whose handle the feed writes first."""
        if descriptor == "cuda":
            rebuild, arguments = pickle.loads(bytes.fromhex(first_line()))
            return cls(rebuild(*arguments))
        return cls(torch.frombuffer(mmap.mmap(int(descriptor), 0), dtype=torch.uint8))

    def copy(self, pieces: list[tuple[int, int]], to: torch.Tensor) -> None:
        """Copies pieces, each given by its start and size, to the host, one after another."""
        at = 0
        for some in self._at_once(pieces):
            size = sum(size for _, size in some)
            with self._lock:
                started = time.perf_counter()
                views = [self._memory[start : start + size] for start, size in some]
                if self._gathered is None or len(views) == 1:
                    for view, there in zip(views, to[at : at + size].split([size for _, size in some])):
                        there.copy_(view)
                else:
                    gathered = self._gathered[:size]
                    torch._foreach_copy_(gathered.split([size for _, size in some]), views)
                    to[at : at + size].copy_(gathered)
                self.copied += size
                self.copying_s += time.perf_counter() - started
            at += size

    @staticmethod
    def _at_once(pieces: list[tuple[int, int]]) -> Iterator[list[tuple[int, int]]]:
        some, room = [], COPY_BYTES
        for start, size in pieces:
            while size:
                part = min(size, room)
                some.append((start, part))
                start, size, room = start + part, size - part, room - part
                if not room:
                    yield some
                    some, room = [], COPY_BYTES
        if some:
            yield some


class HostMemory:
    """Memory that the committer shares with its openers, given out in pieces: some for passes, and some for the picked
    activations, so that openings that take long keep no pass out."""

    def __init__(self, size: int):
        # A file in memory of its own, since a container's /dev/shm is often small.
        self._file = os.memfd_create("pouw")
        os.ftruncate(self._file, size)
        self.path = f"/proc/{os.getpid()}/fd/{self._file}"
        self.tensor = torch.frombuffer(mmap.mmap(self._file, size), dtype=torch.uint8)
        # The system gives each page out at its first use, which is too slow to leave for later.
        self.tensor.zero_()
        self.array = self.tensor.numpy()
        # What CUDA answered to pinning it: 0 if it did, 801 in confidential computing mode, None without a GPU.
        self.pin_error = self._pin()
        for_passes = size - int(size * PICKS_SHARE)
        self.passes, self.picks = Ring(for_passes), Ring(size - for_passes, for_passes)

    @property
    def used(self) -> int:
        return self.passes.used + self.picks.used

    def _pin(self) -> int | None:
        """Lets the GPU copy straight into it, which is several times faster, where CUDA allows it."""
        if not torch.cuda.is_available():
            return None
        error = int(torch.cuda.cudart().cudaHostRegister(self.tensor.data_ptr(), self.tensor.numel(), 0))
        if error:
            # CUDA keeps the error, and PyTorch raises it at its next call. This call takes it.
            try:
                torch.zeros(1, device="cuda").add_(1)
            except RuntimeError:
                pass
        return error


@dataclass
class Taken:
    """A pass whose hashes are on the host, and its activations too if at says where the pass starts there."""

    told: Pass
    layout: Layout
    head: np.ndarray
    at: int | None = None


@dataclass
class Share:
    """Passes under one activations key that were taken in together."""

    activations_key: str
    passes: list[Taken] = field(default_factory=list)
    # Pieces of the host's memory with the passes' hashes.
    held: list[int] = field(default_factory=list)
    # Launches that found no room, and the milliseconds that the passes held up the server.
    left_out: int = 0
    held_ms: float = 0.0


@dataclass
class Waiting(Share):
    """What waits for an activations key's commitment, and how many of its passes are in the commitment already."""

    provers: list[Prover] = field(default_factory=list)
    added: int = 0

    def add(self, share: Share) -> None:
        self.passes += share.passes
        self.held += share.held
        self.left_out += share.left_out
        self.held_ms += share.held_ms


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
    """Commits to the passes it is told of. More threads copy the passes, copy the picked activations, and take the
    openings from the openers and send them. Copies let the interpreter go, so all of it goes on at once.

    release is told the start of each pass whose room on the GPU is free again, and report gets a line for the log.
    """

    def __init__(
        self,
        gpu: GpuMemory,
        host: HostMemory,
        openers: Openers,
        weights: DeclaredWeights,
        keys: KeyWatcher,
        recipient: LiveVerifier | Transcript,
        settings: Settings,
        release: Callable[[int], None],
        report: Callable[[dict], None],
        wait_s: float | None = None,
        copy_all: bool = False,
    ):
        self._gpu, self._host, self._openers, self._copy_everything = gpu, host, openers, copy_all
        # Where the picked activations are copied from.
        self._activations = GpuMemory(host.tensor) if copy_all else gpu
        self._matrices = weights.matrices
        self._roots = BuiltOnce(lambda key, name: weights.matrices[name].roots(key))
        self._keys = keys
        self._recipient = recipient
        self._picks = picks_for(settings.proven_share)
        self._gpu_type = settings.gpu_type
        # Unless told otherwise, a quarter of the time between the next key and the deadline waits for the last pass
        # under this one, and the rest is left to hash the tree and to send the commitment.
        self._max_key_age_s = settings.max_key_age_s
        wait_s = (settings.max_key_age_s - settings.a_interval_s) / 4 if wait_s is None else wait_s
        self._commit_after_s = settings.a_interval_s + wait_s
        self._release = release
        self._report = report
        self._waiting: dict[str, Waiting] = {}
        # Every claim made under a key, since a multiplication counts once.
        self._claimed: dict[str, set[Claim]] = {}
        # The keys whose commitments were made, and the launches that came too late for them. A second commitment would
        # have as many picks as the first, and take as long to open, for the few passes that come late.
        self._committed: dict[str, None] = {}
        self._late = 0
        self._to_copy: queue.SimpleQueue[tuple[list[Prover], Waiting] | None] = queue.SimpleQueue()
        self._to_send: queue.SimpleQueue[Callable[[], None] | None] = queue.SimpleQueue()
        self._busy_s, self._hashing_s = 0.0, 0.0
        self._reported = time.time(), 0, 0.0, 0.0, 0.0

    def run(self, lines: Iterable[str]) -> None:
        """Commits to every pass in lines, and returns once the last commitment is opened."""
        arrived: queue.SimpleQueue[tuple[Pass, Layout] | None] = queue.SimpleQueue()
        shares: queue.SimpleQueue[Share | None] = queue.SimpleQueue()
        failed = []

        def read() -> None:
            for one in read_passes(lines):
                arrived.put(one)
            arrived.put(None)

        def take_in() -> None:
            try:
                more = True
                while more:
                    passes, more = self._next_passes(arrived)
                    for share in self._take_in(passes):
                        shares.put(share)
            except Exception as e:
                failed.append(e)
            shares.put(None)

        for each in (read, take_in):
            threading.Thread(target=each, daemon=True).start()
        threads = [threading.Thread(target=each) for each in (self._copy_all, self._send_all)]
        for thread in threads:
            thread.start()
        try:
            self._commit_all(shares, arrived.qsize)
        finally:
            self._to_copy.put(None)
            for thread in threads:
                thread.join()
        if failed:
            raise failed[0]

    def _commit_all(self, shares: queue.SimpleQueue[Share | None], passes_waiting: Callable[[], int]) -> None:
        more = True
        while more:
            some, more = self._next_shares(shares)
            started = time.time()
            for share in some:
                self._wait_for_commitment(share)
            for name in list(self._waiting):
                self._add(name)
                if self._key_age_s(name) >= self._commit_after_s:
                    self._commit(name)
            self._busy_s += time.time() - started
            self._report_load(passes_waiting() + shares.qsize())
        for name in list(self._waiting):
            self._commit(name)
        if self._late:
            self._report_key(Share(""), 0, [])

    @staticmethod
    def _next_shares(shares: queue.SimpleQueue[Share | None]) -> tuple[list[Share], bool]:
        """Every share that is there, or the next one if it comes within a moment, and whether more can follow."""
        some = []
        try:
            for _ in range(1 + shares.qsize()):
                if (one := shares.get(timeout=GATHER_S)) is None:
                    return some, False
                some.append(one)
        except queue.Empty:
            pass
        return some, True

    def _wait_for_commitment(self, share: Share) -> None:
        name = share.activations_key
        if name not in self._committed:
            self._waiting.setdefault(name, Waiting(name)).add(share)
            return
        self._late += share.left_out + _launches(share.passes)
        self._free(share)

    def _next_passes(self, arrived: queue.SimpleQueue) -> tuple[list[tuple[Pass, Layout]], bool]:
        """The passes that arrive within a moment, and whether more can follow."""
        passes, size, until = [], 0, time.time() + GATHER_S
        while size < COPY_BYTES:
            try:
                one = arrived.get(timeout=max(0, until - time.time()))
            except queue.Empty:
                break
            if one is None:
                return passes, False
            passes.append(one)
            size += one[1].size if self._copy_everything else one[1].head_size
        return passes, True

    @staticmethod
    def _key_age_s(name: str) -> float:
        return time.time() - ActivationsKey(bytes.fromhex(name)).issued_at

    def _take_in(self, passes: list[tuple[Pass, Layout]]) -> Iterator[Share]:
        """Copies the passes' hashes and roots to the host, and everything else too if told to."""
        for name, under_it in groupby(passes, key=lambda one: one[0].activations_key):
            under_it, share = list(under_it), Share(name)
            share.left_out = sum(told.left_out for told, _ in under_it)
            share.held_ms = sum(told.held_ms for told, _ in under_it)
            sizes = [layout.size if self._copy_everything else layout.head_size for _, layout in under_it]
            start = self._host.passes.take(sum(sizes))
            if start is None:
                share.left_out += sum(len(layout.launches) for _, layout in under_it)
                for told, _ in under_it:
                    self._release(told.start)
                yield share
                continue
            share.held.append(start)
            self._gpu.copy(
                [(told.start, size) for (told, _), size in zip(under_it, sizes)],
                self._host.tensor[start : start + sum(sizes)],
            )
            for (told, layout), size in zip(under_it, sizes):
                head = self._host.array[start : start + layout.head_size]
                share.passes.append(Taken(told, layout, head, start if self._copy_everything else None))
                start += size
                if self._copy_everything:
                    self._release(told.start)
            yield share

    def _free(self, share: Share) -> None:
        """Gives back what the passes still hold, on the GPU and on the host."""
        for taken in share.passes:
            if taken.at is None:
                self._release(taken.told.start)
        for start in share.held:
            self._host.passes.give_back(start)

    def _add(self, name: str) -> None:
        """Adds a key's new passes to its commitments, once the beacon has shown the key, and hashes their hashes.

        Leaves out repeats, and launches of a matrix or a weights key that can't be claimed.
        """
        waiting, message = self._waiting[name], self._keys.message(name)
        if message is None or waiting.added == len(waiting.passes):
            return
        provers, claimed = waiting.provers, self._claimed.setdefault(name, set())
        _keep_last(self._claimed, KEPT_KEYS)
        weights_keys = {key.raw.hex(): key for key in Keys.read(message).weights_keys}
        for taken in waiting.passes[waiting.added :]:
            for number, claim in enumerate(self._claims(taken, weights_keys)):
                if claim is None or claim in claimed:
                    continue
                if not provers or len(provers[-1].products) == MAX_CLAIMS:
                    provers.append(Prover(message, self._picks))
                start, end = taken.layout.hashes[number : number + 2]
                provers[-1].add(claim, (taken, number), [taken.head[start:end]])
                claimed.add(claim)
        waiting.added = len(waiting.passes)
        started = time.time()
        for prover in provers:
            prover.hash_ahead()
        self._hashing_s += time.time() - started

    def _claims(self, taken: Taken, weights_keys: dict[str, WeightsKey]) -> Iterator[Claim | None]:
        """The claim of each launch, or None if it can't be claimed."""
        claimable, listed = taken.layout.claimable, tuple(weights_keys)
        if listed not in claimable:
            _keep_last(claimable, 1)
            claimable[listed] = [self._weights_of(launch, weights_keys) for launch in taken.layout.launches]
        roots, at = taken.head[taken.layout.hashes[-1] :].tobytes(), 0
        for launch, weights in zip(taken.layout.launches, claimable[listed]):
            codes_root, scales_root = roots[at : at + HASH_BYTES], roots[at + HASH_BYTES : at + 2 * HASH_BYTES]
            at += 2 * HASH_BYTES
            yield weights and Claim(launch.m, launch.n, launch.k, (codes_root, scales_root), *weights)

    def _weights_of(self, launch: Launch, weights_keys: dict[str, WeightsKey]) -> tuple | None:
        """The declared matrix's roots and the weights key, unless the launch has no whole tile or can't be claimed."""
        declared, weights_key = self._matrices.get(launch.matrix), weights_keys.get(launch.weights_key)
        if not launch.hash_bytes or weights_key is None:
            return None
        if declared is None or declared.shape != (launch.n, launch.k):
            return None
        return self._roots.get(weights_key, launch.matrix), weights_key

    def _commit(self, name: str) -> None:
        """Commits to what was added for a key, unless its time has passed, and leaves the picks to be copied."""
        waiting = self._waiting.pop(name)
        self._committed[name] = None
        _keep_last(self._committed, KEPT_KEYS)
        in_time = self._key_age_s(name) < self._max_key_age_s
        committed, sent = [], []
        for prover in waiting.provers if in_time else []:
            try:
                answer = self._recipient.commit(prover)
                # Hashing the rest of the tree can take seconds, and the verifier refuses what comes too late.
                if self._key_age_s(name) < self._max_key_age_s:
                    committed.append(prover)
                else:
                    answer = {"error": "committed too late"}
            except (OSError, RuntimeError) as e:
                answer = {"error": str(e)}
            sent.append(
                {
                    "digest": prover.commitment.digest.hex(),
                    "tiles": prover.commitment.tiles,
                    "work": prover.commitment.work,
                    "key_age_s": round(self._key_age_s(name), 2),
                    **answer,
                }
            )
        self._report_key(waiting, sum(len(prover.products) for prover in committed), sent)
        self._to_copy.put((committed, waiting))

    def _report_key(self, share: Share, claims: int, sent: list[dict]) -> None:
        """What was committed of a key's launches or left out. That counts what came too late for the keys before it."""
        launches, late, self._late = _launches(share.passes), self._late, 0
        self._report(
            {
                "activations_key": share.activations_key,
                "time": time.time(),
                "passes": len(share.passes),
                "launches": launches if claims else 0,
                "claims": claims,
                "left_out": share.left_out + late + (0 if claims else launches),
                "late": late,
                "held_ms": round(share.held_ms, 1),
                "commitments": sent,
            }
        )

    def _copy_all(self) -> None:
        """Copies the picked multiplications' activations of each key, and gives back everything else of it."""
        while (key := self._to_copy.get()) is not None:
            provers, waiting = key
            for prover in provers:
                try:
                    self._open(waiting.activations_key, prover)
                except Exception as e:  # Such as a server that has gone, and its memory with it.
                    self._report(
                        {"commitment": prover.commitment.digest.hex(), "error": f"{type(e).__name__}: {e}"[:300]}
                    )
            self._free(waiting)
        self._to_send.put(None)

    def _open(self, name: str, prover: Prover) -> None:
        """Copies the picked multiplications of a commitment, a few at a time, to where the openers read them."""
        started, digest = time.time(), prover.commitment.digest.hex()
        counts = {"picks": 0, "opened": 0, "picked_claims": 0, "copied": 0}
        for picked in self._tasks(prover):
            counts["picks"] += sum(len(tiles) for *_, tiles in picked)
            counts["picked_claims"] += len(picked)
            pieces = [(at, size) for _, _, at, size, _ in picked]
            size = sum(size for _, size in pieces)
            while (start := self._host.picks.take(size)) is None:
                if size > self._host.picks.size // 2:
                    raise RuntimeError(f"{size} bytes of picked activations don't fit in the host's memory")
                time.sleep(0.01)
            self._activations.copy(pieces, self._host.tensor[start : start + size])
            places = accumulate((size for _, size in pieces), initial=start)
            task = [Picked(claim, leaf, at, tiles) for (claim, leaf, _, _, tiles), at in zip(picked, places)]
            opened = self._openers.open(prover.keys_message, self._gpu_type, digest, task)
            counts["copied"] += size
            self._to_send.put(lambda opened=opened, start=start: self._send(digest, opened, start, counts))
        copied_s = round(time.time() - started, 2)

        def finish() -> None:
            ages = {"copied_s": copied_s, "took_s": round(time.time() - started, 2)}
            self._report({"commitment": digest, **counts, **ages, "key_age_s": round(self._key_age_s(name), 2)})

        self._to_send.put(finish)

    def _tasks(self, prover: Prover) -> Iterator[list[tuple[Claim, int, int, int, list[tuple[int, int, int, dict]]]]]:
        """The picked claims, a few at a time: each with its leaf size, where its activations start, their
        size, and its picked tiles."""
        task, size, picks = [], 0, 0
        placed = ((tile, *prover.commitment.tile(tile)) for tile in sorted(prover.commitment.picks(self._picks)))
        for claim, tiles in groupby(placed, key=lambda one: one[1]):
            taken, number = prover.products[claim]
            start, end = taken.layout.activations[number : number + 2]
            if task and (size + end - start > TASK_BYTES or picks >= TASK_PICKS):
                yield task
                task, size, picks = [], 0, 0
            tiles = [(tile, row, col, prover.tile_hash(tile)) for tile, _, row, col in tiles]
            leaf = taken.layout.launches[number].activations_leaf
            at = (taken.told.start if taken.at is None else taken.at) + start
            task.append((claim, leaf, at, end - start, tiles))
            size, picks = size + end - start, picks + len(tiles)
        if task:
            yield task

    def _send(self, digest: str, opened: Future[list[str]], start: int, counts: dict) -> None:
        try:
            counts["opened"] += self._recipient.open(digest, opened.result())
        except Exception as e:  # A task's own failure, or the verifier's connection. The other openings go on.
            counts["error"] = f"{type(e).__name__}: {e}"[:300]
        finally:
            self._host.picks.give_back(start)

    def _send_all(self) -> None:
        while (step := self._to_send.get()) is not None:
            step()

    def _report_load(self, passes_waiting: int) -> None:
        """Every few seconds, how much the committer did and how far behind it is."""
        now, (then, copied, copying_s, busy_s, hashing_s) = time.time(), self._reported
        if now - then < LOAD_S:
            return
        self._reported = now, self._gpu.copied, self._gpu.copying_s, self._busy_s, self._hashing_s
        self._report(
            {
                "load": round(now - then, 2),
                "time": now,
                "copied_gb": round((self._gpu.copied - copied) / 1e9, 3),
                "copying_s": round(self._gpu.copying_s - copying_s, 3),
                "committing_s": round(self._busy_s - busy_s, 3),
                "hashing_s": round(self._hashing_s - hashing_s, 3),
                "passes_waiting": passes_waiting,
                "keys_to_copy": self._to_copy.qsize(),
                "steps_to_send": self._to_send.qsize(),
                "host_gb": round(self._host.passes.used / 1e9, 2),
                "picks_gb": round(self._host.picks.used / 1e9, 2),
            }
        )


def _launches(passes: list[Taken]) -> int:
    return sum(len(taken.layout.launches) for taken in passes)


def _keep_last(values: dict, count: int) -> None:
    while len(values) > count:
        del values[next(iter(values))]
