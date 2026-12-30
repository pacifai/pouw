"""How fast a GPU's results reach the host, and how fast the host opens them: what limits a committer beside a server.

  python scripts/copy_probe.py --out probe.json

A few minutes on one GPU, with pouw and upstream's packages on the path. Each
part stands alone, so one that a node refuses doesn't stop the others. In
confidential computing mode, copies are encrypted and CUDA can't pin memory
that it didn't allocate. This measures what is left: from the server's own
process, as gpu_feed.py copies, and from others that share its GPU memory.
"""

import argparse
import json
import os
import subprocess
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch

GB = 1e9
FOUND = {}
# Of one step that stands in for a server's: a few hundred short kernels, as a replayed graph runs.
STEP_KERNELS, STEP_SIZE = 200, 2048


def part(function):
    """Runs one part, prints what it found, and goes on if it fails."""

    def run(*args):
        started = time.time()
        try:
            found = function(*args)
        except Exception as e:
            traceback.print_exc()
            found = {"error": f"{type(e).__name__}: {e}"[:300]}
        FOUND[function.__name__] = found
        print(f"== {function.__name__} ({time.time() - started:.0f} s)\n{json.dumps(found, indent=1)}", flush=True)

    return run


def shell(command):
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout.strip()


@part
def node():
    flags = shell("grep -m1 ^flags /proc/cpuinfo").split()
    return {
        "gpu": torch.cuda.get_device_name(),
        "confidential": shell("nvidia-smi conf-compute -f"),
        "gpu_memory_gb": [round(each / GB, 1) for each in torch.cuda.mem_get_info()],
        "cpu": shell("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"),
        "cores_here": len(os.sched_getaffinity(0)),
        "cores_of_node": os.cpu_count(),
        "cpu_flags": [flag for flag in ("aes", "vaes", "avx2", "avx512f", "avx512vl") if flag in flags],
        "memory": shell("free -g | sed -n 2p"),
        "slurm_node": shell("scontrol show node $(hostname -s) | grep -E 'CPUAlloc|CfgTRES|AllocTRES|FreeMem'"),
        "driver": shell(
            "nvidia-smi --query-gpu=driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader"
        ),
    }


def host(size, pinned):
    return torch.zeros(size, dtype=torch.uint8, pin_memory=pinned)


@part
def pinning():
    """Whether CUDA pins memory that the process brings, and memory that it allocates itself."""
    memory = host(1 << 26, False)
    error = int(torch.cuda.cudart().cudaHostRegister(memory.data_ptr(), memory.numel(), 0))
    if not error:
        torch.cuda.cudart().cudaHostUnregister(memory.data_ptr())
    return {"cudaHostRegister_error": error, "pin_memory_is_pinned": host(1 << 20, True).is_pinned()}


def rate(copy, size, seconds=0.5):
    """GB a second of copy(), which copies size bytes."""
    copy()
    torch.cuda.synchronize()
    count, started = 0, time.time()
    while time.time() - started < seconds or count < 2:
        copy()
        torch.cuda.synchronize()
        count += 1
    return round(count * size / (time.time() - started) / GB, 2)


@part
def one_thread():
    """GB a second by direction, size and kind of host memory."""
    found = {}
    for pinned in (False, True):
        for size in (1 << 16, 1 << 20, 1 << 22, 1 << 24, 1 << 26, 1 << 28, 1 << 30):
            here, there = host(size, pinned), torch.zeros(size, dtype=torch.uint8, device="cuda")
            name = f"{'pinned' if pinned else 'ordinary'} {size >> 10} KB"
            found[name] = {
                "out": rate(lambda h=here, t=there: h.copy_(t, non_blocking=True), size),
                "in": rate(lambda h=here, t=there: t.copy_(h, non_blocking=True), size),
            }
    return found


@part
def threads():
    """GB a second out of the GPU with several threads of one process, a stream each."""
    size, found = 1 << 26, {}
    for count in (1, 2, 4, 8):
        done = [0] * count
        until = time.time() + 2

        def work(i):
            here, there, stream = (
                host(size, False),
                torch.zeros(size, dtype=torch.uint8, device="cuda"),
                torch.cuda.Stream(),
            )
            with torch.cuda.stream(stream):
                while time.time() < until:
                    here.copy_(there)
                    stream.synchronize()
                    done[i] += size

        started = time.time()
        workers = [threading.Thread(target=work, args=(i,)) for i in range(count)]
        [worker.start() for worker in workers]
        [worker.join() for worker in workers]
        found[f"{count} threads"] = round(sum(done) / (time.time() - started) / GB, 2)
    return found


def copy_out(shared, seconds, ready, go, results):
    """A process of its own, with its own CUDA context, that copies the server's GPU memory out."""
    try:
        here = host(shared.numel(), False)
        here.copy_(shared)
        ready.release()
        go.wait()
        copied, started = 0, time.time()
        while time.time() - started < seconds:
            here.copy_(shared)
            copied += shared.numel()
        results.put(copied / (time.time() - started) / GB)
    except Exception as e:
        ready.release()
        results.put(f"{type(e).__name__}: {e}"[:300])


def step(a, b):
    """The time of one stand-in step, from the first launch to the answer."""
    started = time.time()
    for _ in range(STEP_KERNELS):
        b = torch.nn.functional.relu_(a @ b).clamp_(max=1)
    b[0, 0].item()
    return time.time() - started


def steps(seconds):
    a = torch.rand(STEP_SIZE, STEP_SIZE, device="cuda", dtype=torch.bfloat16)
    b, took = torch.rand(STEP_SIZE, 64, device="cuda", dtype=torch.bfloat16), []
    started = time.time()
    while time.time() - started < seconds:
        took.append(step(a, b))
    return round(1000 * sorted(took)[len(took) // 2], 3)


@part
def other_processes():
    """The same from other processes that share the memory, alone and beside a working GPU, and what it does to that."""
    context, found = get_context("spawn"), {"step_ms_alone": steps(2)}
    for count in (1, 2, 4, 8):
        shared = [torch.zeros(1 << 26, dtype=torch.uint8, device="cuda") for _ in range(count)]
        for busy in (False, True):
            ready, go, results = context.Semaphore(0), context.Event(), context.Queue()
            workers = [context.Process(target=copy_out, args=(one, 3, ready, go, results)) for one in shared]
            [worker.start() for worker in workers]
            started = time.time()
            if not all(ready.acquire(timeout=90) for _ in workers):
                [worker.kill() for worker in workers]
                raise RuntimeError(f"{count} processes weren't ready in time")
            go.set()
            step_ms = steps(2.5) if busy else None
            rates = [results.get(timeout=60) for _ in workers]
            [worker.join() for worker in workers]
            if bad := [each for each in rates if isinstance(each, str)]:
                raise RuntimeError(bad[0])
            name = f"{count} processes{', GPU busy' * busy}"
            found[name] = {
                "out": round(sum(rates), 2),
                "start_s": round(time.time() - started - 3, 1),
                "step_ms": step_ms,
            }
    return found


@part
def beside_own_thread():
    """What copies on another thread and stream of the server's own process do to its steps."""
    found, size = {"step_ms_alone": steps(2)}, 1 << 26
    for piece in (1 << 20, 1 << 23, 1 << 26):
        stop, copied = threading.Event(), [0]
        there, here, stream = (
            torch.zeros(size, dtype=torch.uint8, device="cuda"),
            host(size, False),
            torch.cuda.Stream(),
        )

        def work():
            with torch.cuda.stream(stream):
                while not stop.is_set():
                    for at in range(0, size, piece):
                        here[at : at + piece].copy_(there[at : at + piece])
                    copied[0] += size

        worker, started = threading.Thread(target=work), time.time()
        worker.start()
        step_ms = steps(2.5)
        stop.set()
        worker.join()
        found[f"pieces of {piece >> 20} MB"] = {
            "out": round(copied[0] / (time.time() - started) / GB, 2),
            "step_ms": step_ms,
        }
    return found


@part
def keeping_on_the_gpu():
    """Copying what one pass leaves into a buffer on the GPU: the time that it holds up the next pass."""
    found = {}
    for rows in (32, 512, 4096):
        sizes = [size for _ in range(32) for k, n in SHAPES for size in kept_sizes(rows, n, k)]
        parts = [torch.zeros(size, dtype=torch.uint8, device="cuda") for size in sizes]
        buffer = torch.zeros(sum(sizes), dtype=torch.uint8, device="cuda")
        pieces = buffer.split(sizes)
        torch._foreach_copy_(pieces, parts, non_blocking=True)
        torch.cuda.synchronize()
        launch, whole = [], []
        for _ in range(20):
            started = time.time()
            torch._foreach_copy_(pieces, parts, non_blocking=True)
            launch.append(time.time() - started)
            torch.cuda.synchronize()
            whole.append(time.time() - started)
        middle = {"calls_ms": sorted(launch)[10] * 1000, "whole_ms": sorted(whole)[10] * 1000}
        found[f"{rows} rows, {sum(sizes) / GB:.2f} GB"] = {name: round(ms, 2) for name, ms in middle.items()}
    return found


# k and n of a layer's four matrices in Llama 3.1 8B.
SHAPES = ((4096, 6144), (4096, 4096), (4096, 28672), (14336, 4096))


def kept_sizes(rows, n, k):
    return rows * k, rows * k // 4, rows // 4 * (n // 64) * 32, 32, 32


def open_tiles(rows, k, products, seconds):
    """Openings a second in one process: each product's tree is built once, and one tile of it opened."""
    from pouw.beacon.issuer import KeyIssuer
    from pouw.prover import random_activations
    from pouw.upstream import KeptProduct, gpu_format

    torch.set_num_threads(1)
    keys, zero = KeyIssuer(5, 300).issue(), bytes(32)
    made = [
        KeptProduct(keys, random_activations(rows, k, seed), 4096, (zero, zero), (zero, zero), gpu_format("B200", 1024))
        for seed in range(products)
    ]
    count, started = 0, time.time()
    while time.time() - started < seconds:
        one = made[count % products]
        one.open(rows - 4, 64).encode()
        one.forget_tree()
        count += 1
    return count / (time.time() - started)


@part
def openings():
    """Openings a second by processes, for a small batch and a large one."""
    os.environ["PEARL_MERKLE_BUILD_THREADS"] = "1"
    found = {}
    for rows, k in ((32, 4096), (32, 14336), (2048, 4096), (2048, 14336)):
        for count in (1, 8, 32):
            if count > len(os.sched_getaffinity(0)):
                continue
            with ProcessPoolExecutor(count, get_context("spawn")) as pool:
                rates = [pool.submit(open_tiles, rows, k, 2, 3) for _ in range(count)]
                found[f"{rows} rows, k {k}, {count} processes"] = round(sum(each.result() for each in rates), 1)
    return found


@part
def hashing_tiles():
    """GB a second of tile hashes into the commitment's tree, in pieces as passes of 32 rows leave them."""
    import numpy as np

    from pouw.tile_hashes import TileHashes

    sizes = [32 // 4 * (n // 64) * 32 for _ in range(32) for _, n in SHAPES]
    one_pass = [np.random.default_rng(0).integers(0, 256, size, dtype=np.uint8) for size in sizes]
    tree, passes, started = TileHashes(), 0, time.time()
    while time.time() - started < 3:
        tree.add(one_pass)
        passes += 1
    added_s, started = time.time() - started, time.time()
    _ = tree.root
    done = passes * sum(sizes) / GB
    return {
        "add": round(done / added_s, 2),
        "passes_a_second": round(passes / added_s),
        "root_s_per_gb": round((time.time() - started) / done, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for each in (
        node,
        pinning,
        one_thread,
        threads,
        keeping_on_the_gpu,
        beside_own_thread,
        other_processes,
        openings,
        hashing_tiles,
    ):
        each()
        args.out.write_text(json.dumps(FOUND, indent=1))
    print("probe finished")
