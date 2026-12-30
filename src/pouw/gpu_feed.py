"""The server's side of the GPU's prover. It runs inside vLLM's worker, and does as little there as it can.

After each forward pass, the plugin's patch 0013 hands over what every noisy
multiplication left on the GPU. The next pass overwrites it, so it is copied
into a buffer on the GPU, which takes a few microseconds a layer. The
committer, a process of its own, reads that buffer and does the rest. A copy to
the host from here would hold up the server: in confidential computing mode,
CUDA encrypts each one on the thread that asks for it.
"""

from __future__ import annotations

import mmap
import os
import pickle
import queue
import shlex
import subprocess
import sys
import threading
import time

import torch

from .committer import KEPT_LAYOUTS, Launch, Layout, Pass, Ring

# The arguments of the committer's command, and the size of the buffer on the GPU in GB. Llama 3.1 8B leaves about
# 1.2 MB for each row of a batch, and a pass stays there until its key's commitment is made and its picks are copied.
ARGUMENTS, MEMORY_GB = "POUW_COMMIT", "POUW_COMMIT_GPU_GB"
DEFAULT_MEMORY_GB = 20
# The server goes on without its committer, and says so in its log.
STOPPED = "The committer stopped"


class GpuFeed:
    def __init__(self, arguments: list[str], memory_bytes: int):
        if torch.cuda.is_available():
            self._memory = torch.empty(memory_bytes, dtype=torch.uint8, device="cuda")
            shared, descriptor = "cuda", None
            handle = pickle.dumps(torch.multiprocessing.reductions.reduce_tensor(self._memory)).hex()
        else:  # In the tests, ordinary memory that the two processes share stands for the GPU's.
            memory_bytes = memory_bytes // mmap.PAGESIZE * mmap.PAGESIZE
            descriptor = os.memfd_create("pouw")
            os.ftruncate(descriptor, memory_bytes)
            self._memory = torch.frombuffer(mmap.mmap(descriptor, memory_bytes), dtype=torch.uint8)
            shared, handle = str(descriptor), None
        self._ring = Ring(memory_bytes)
        self._closed = False
        self._left_out = 0
        # What each layer leaves, as bytes, by its name and its rows. The plugin keeps it in the same place every time.
        self._parts: dict[tuple[str, int], list[torch.Tensor]] = {}
        # The number of each layout that the committer was told of, and a batch's parts in the layout's order.
        self._layouts: dict[tuple, tuple[int, Layout, list[torch.Tensor]]] = {}
        self._told = 0
        # Seconds that the last pass was held up here.
        self._held_s = 0.0
        self._copied: queue.SimpleQueue[tuple[torch.cuda.Event, Layout | None, Pass] | None] = queue.SimpleQueue()
        # In a session of its own, it finishes its commitments after vLLM is stopped.
        self.committer = subprocess.Popen(
            [sys.executable, "-m", "pouw", "commit", "--memory", shared, *arguments],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            pass_fds=[] if descriptor is None else [descriptor],
            start_new_session=True,
        )
        if descriptor is not None:
            os.close(descriptor)
        if handle is not None:
            self.committer.stdin.write(handle + "\n")
            self.committer.stdin.flush()
        threading.Thread(target=self._tell, daemon=True).start()
        self.reclaiming = threading.Thread(target=self._reclaim, daemon=True)
        self.reclaiming.start()

    def __call__(self, launches: list) -> None:
        """Enqueues the copies of one pass's launches, which the GPU makes before it runs the next pass."""
        started = time.perf_counter()
        # The plugin renews every layer's keys between two passes, so a pass nearly always has one activations key.
        first = launches[0].incomplete_header if launches else None
        if all(launch.incomplete_header is first or launch.incomplete_header == first for launch in launches):
            by_key = {first: launches} if launches else {}
        else:
            by_key = {launch.incomplete_header: [] for launch in launches}
            for launch in launches:
                by_key[launch.incomplete_header].append(launch)
        for key, under_it in by_key.items():
            self._copy(key, under_it)
        self._held_s = time.perf_counter() - started

    def _copy(self, key: bytes, launches: list) -> None:
        number, layout, parts, new = self._layout_of(launches)
        start = self._ring.take(layout.size)
        if start is None:
            self._left_out += len(launches)
            if new:  # The committer counts the layouts it is told of.
                self._copied.put((None, layout, None))
            return
        torch._foreach_copy_(
            self._memory[start : start + layout.size].split(layout.part_sizes), parts, non_blocking=True
        )
        copied = torch.cuda.Event(blocking=True)
        copied.record()
        told = Pass(key.hex(), number, start, self._left_out, round(1000 * self._held_s, 3))
        self._copied.put((copied, layout if new else None, told))
        self._left_out = 0

    def _layout_of(self, launches: list) -> tuple[int, Layout, list[torch.Tensor], bool]:
        batch = tuple((one.layer_name, one.m, one.ancestor_header) for one in launches)
        if known := self._layouts.get(batch):
            return *known, False
        layout = Layout(
            [
                Launch(f"{one.layer_name}.weight", one.m, one.n, one.k, one.commit_leaf, one.ancestor_header.hex())
                for one in launches
            ]
        )
        hashes, roots, activations = [], [], []
        for one, launch in zip(launches, layout.launches):
            codes, scales, tile_hashes, *both_roots = self._bytes_of(one)
            hashes.append(tile_hashes[: launch.hash_bytes])
            roots += both_roots
            activations += [codes, scales]
        if len(self._layouts) >= KEPT_LAYOUTS:
            self._layouts.clear()
        self._layouts[batch] = self._told, layout, hashes + roots + activations
        self._told += 1
        return *self._layouts[batch], True

    def _bytes_of(self, launch) -> list[torch.Tensor]:
        name, kept = (launch.layer_name, launch.m), launch.kept
        if name not in self._parts:
            parts = kept.codes, kept.scales, kept.digests, kept.root_codes, kept.root_scales
            self._parts[name] = [part.reshape(-1).view(torch.uint8) for part in parts]
        return self._parts[name]

    def _tell(self) -> None:
        """Tells the committer of each pass once its copy is there."""
        while (next_ := self._copied.get()) is not None:
            copied, layout, one = next_
            if layout is not None:
                self.committer.stdin.write(layout.encode())
            if one is not None:
                copied.synchronize()
                self.committer.stdin.write(one.encode())
            self.committer.stdin.flush()
        self.committer.stdin.close()

    def close(self) -> None:
        """Tells the committer that no pass follows, as the end of the server's process does."""
        self._closed = True
        self._copied.put(None)

    def _reclaim(self) -> None:
        for start in self.committer.stdout:
            self._ring.give_back(int(start))
        if not self._closed:
            print(f"{STOPPED} (exit code {self.committer.wait()}). Nothing is committed.", file=sys.stderr, flush=True)


def start() -> GpuFeed:
    """What MINER_FEED_LAUNCHES=pouw.gpu_feed:start calls."""
    return GpuFeed(shlex.split(os.environ[ARGUMENTS]), int(float(os.environ.get(MEMORY_GB, DEFAULT_MEMORY_GB)) * 1e9))
