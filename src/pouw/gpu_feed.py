"""The server's side of the GPU's prover. It runs inside vLLM's worker, and does no more there than copy.

After each forward pass, the plugin's patch 0013 hands over what every noisy
multiplication left on the GPU. The next pass overwrites it, so it is copied
into memory shared with a committer process, which does the rest.
"""

from __future__ import annotations

import mmap
import os
import queue
import shlex
import subprocess
import sys
import threading

import torch

from .committer import Launch, Pass

# The arguments of the committer's command, and the size of the shared memory. A loaded H100 fills about 14 GB a
# second, by arithmetic, and the memory of a pass is free again once its key's picks are opened.
ARGUMENTS, MEMORY_GB = "POUW_COMMIT", "POUW_COMMIT_MEMORY_GB"
DEFAULT_MEMORY_GB = 100


class Ring:
    """Room in a fixed memory, taken in one order. A piece that is given back is free once the older ones are too."""

    def __init__(self, size: int):
        self._size = size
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
            if end + size <= (first if wrapped else self._size):
                start = end
            elif not wrapped and size <= first:
                start = 0
            else:
                return None
            self._taken[start] = start + size
            return start

    def give_back(self, start: int) -> None:
        with self._lock:
            self._given_back.add(start)
            while self._taken and (oldest := next(iter(self._taken))) in self._given_back:
                self._given_back.remove(oldest)
                del self._taken[oldest]


class GpuFeed:
    def __init__(self, arguments: list[str], memory_bytes: int):
        # A file in memory of its own, since a container's /dev/shm is often small.
        shared = os.memfd_create("pouw")
        os.ftruncate(shared, memory_bytes)
        self._memory = torch.frombuffer(mmap.mmap(shared, memory_bytes), dtype=torch.uint8)
        if torch.cuda.is_available():
            self._pin()
        self._ring = Ring(memory_bytes)
        self._left_out = 0
        # What each layer leaves, as bytes, by its name and its rows. The plugin keeps it in the same place every time.
        self._parts: dict[tuple[str, int], list[torch.Tensor]] = {}
        self._copied: queue.SimpleQueue[tuple[torch.cuda.Event, Pass] | None] = queue.SimpleQueue()
        # In a session of its own, it finishes its commitments after vLLM is stopped.
        self.committer = subprocess.Popen(
            [sys.executable, "-m", "pouw", "commit", "--memory", str(shared), *arguments],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            pass_fds=[shared],
            # Upstream's library hashes the activations again to open them, by default on eight threads.
            env={"PEARL_MERKLE_BUILD_THREADS": str(os.cpu_count()), **os.environ},
            start_new_session=True,
        )
        os.close(shared)
        for target in (self._tell, self._reclaim):
            threading.Thread(target=target, daemon=True).start()

    def _pin(self) -> None:
        """Lets the GPU copy into the memory by itself, while Python goes on."""
        error = int(torch.cuda.cudart().cudaHostRegister(self._memory.data_ptr(), self._memory.numel(), 0))
        if error:
            raise RuntimeError(f"CUDA can't pin {self._memory.numel()} bytes: error {error}")

    def __call__(self, launches: list) -> None:
        """Enqueues the copies of one pass's launches, which the GPU makes before it runs the next pass."""
        # The plugin renews every layer's keys between two passes, so a pass nearly always has one activations key.
        for key in {launch.incomplete_header: None for launch in launches}:
            self._copy(key, [launch for launch in launches if launch.incomplete_header == key])

    def _copy(self, key: bytes, launches: list) -> None:
        told = [
            Launch(f"{one.layer_name}.weight", one.m, one.n, one.k, one.commit_leaf, one.ancestor_header.hex())
            for one in launches
        ]
        sizes = [size for launch in told for size in launch.sizes]
        start = self._ring.take(sum(sizes))
        if start is None:
            self._left_out += len(launches)
            return
        kept = [part for launch in launches for part in self._bytes_of(launch)]
        torch._foreach_copy_(self._memory[start : start + sum(sizes)].split(sizes), kept, non_blocking=True)
        copied = torch.cuda.Event()
        copied.record()
        self._copied.put((copied, Pass(key.hex(), start, told, self._left_out)))
        self._left_out = 0

    def _bytes_of(self, launch) -> list[torch.Tensor]:
        name, kept = (launch.layer_name, launch.m), launch.kept
        if name not in self._parts:
            parts = kept.codes, kept.scales, kept.digests, kept.root_codes, kept.root_scales
            self._parts[name] = [part.reshape(-1).view(torch.uint8) for part in parts]
        return self._parts[name]

    def _tell(self) -> None:
        """Tells the committer of each pass once its copy is there."""
        while (next_ := self._copied.get()) is not None:
            copied, one = next_
            copied.synchronize()
            self.committer.stdin.write(one.encode())
            self.committer.stdin.flush()
        self.committer.stdin.close()

    def close(self) -> None:
        """Tells the committer that no pass follows, as the end of the server's process does."""
        self._copied.put(None)

    def _reclaim(self) -> None:
        for start in self.committer.stdout:
            self._ring.give_back(int(start))


def start() -> GpuFeed:
    """What MINER_FEED_LAUNCHES=pouw.gpu_feed:start calls."""
    memory_bytes = int(float(os.environ.get(MEMORY_GB, DEFAULT_MEMORY_GB)) * 1e9)
    return GpuFeed(shlex.split(os.environ[ARGUMENTS]), memory_bytes // mmap.PAGESIZE * mmap.PAGESIZE)
