"""CPU replay of public packed QK operands from the separate scaling pass."""

import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .noise_regression import A_HEADER, B_HEADER
from .parallel_audit import _initialize_worker, _replay

N = 827424


def check(item):
    i, data, expected = item
    if len(data) != N or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("changed proof record")
    pos = 0

    def consume(n, dtype, cols):
        nonlocal pos
        value = np.frombuffer(data, dtype=dtype, count=n * cols, offset=pos).reshape(n, cols).copy()
        pos += value.nbytes
        return value

    ac = consume(512, "i1", 1024)
    asc = consume(512, "<u2", 128)
    bc = consume(128, "i1", 1024)
    bs = consume(128, "<u2", 128)
    key = consume(1, "u1", 32).tobytes()
    hashes = consume(128, "u1", 64).reshape(128, 2, 32)
    if pos != N:
        raise ValueError("record length")
    result = _replay(
        (
            i,
            bytes.fromhex(A_HEADER),
            bytes.fromhex(B_HEADER),
            ac,
            asc,
            bc,
            bs,
            key,
            hashes,
            128,
            128,
            0,
            256,
            128,
        ),
        True,
    )
    checked, accepted, useful, matched, reasons, _, _, _, errors = result
    if checked != 256 or accepted + sum(reasons.values()) + len(errors) != checked or useful != 8256 * 4096:
        raise RuntimeError("missing opening")
    return {
        "sha256": expected,
        "index": i,
        "checked": checked,
        "accepted": accepted,
        "useful": useful,
        "matched": matched,
        "rejected": sum(reasons.values()),
        "mismatches": len(errors),
    }


def run(folder):
    start = time.monotonic()
    folder = Path(folder)
    workers = min(10, os.cpu_count() or 4)
    print(json.dumps({"event": "start", "workers": workers}), flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_worker) as executor:
        # Run last layers first. These remain necessary if remote replay times out.
        for layer in range(31, -1, -1):
            path = folder / f"{layer:02}.bin"
            deadline = time.monotonic() + 350
            while not path.exists() and time.monotonic() < deadline:
                time.sleep(2)
            data = path.read_bytes()
            rows = list(map(json.loads, (folder / "capture.jsonl").read_text().splitlines()))
            if len(data) != N * 32 or rows[0]["a_header"] != A_HEADER or rows[0]["b_header"] != B_HEADER:
                raise RuntimeError("incomplete or wrong job")
            (rec,) = [r for r in rows if r.get("layer") == layer and r["batch"] == 32 and r["event"] == "pending"]
            inputs = [(i, data[i * N : (i + 1) * N], k) for i, k in enumerate(rec["sha256"])]
            if len(inputs) != 32:
                raise ValueError("missing sequence")
            values = list(executor.map(check, inputs))
            print(
                json.dumps({"event": "replay", "layer": layer, "elapsed": time.monotonic() - start, "values": values}),
                flush=True,
            )
    print(json.dumps({"event": "complete", "seconds": time.monotonic() - start}), flush=True)
