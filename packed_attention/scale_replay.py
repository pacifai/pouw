"""Replay dense captures or verify their pinned causal subsets on the CPU."""

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from pouw.verifier.packed_qk import CAUSAL_QK

from .analyze_prep_sweep import REVISION, load_index
from .audit import _omitted_mask
from .noise_regression import A_HEADER, B_HEADER
from .parallel_audit import _initialize_worker, _replay

N = 827424


def decode_record(data, expected):
    """Authenticate the entire archived dense record before selecting any tiles."""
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
    return ac, asc, bc, bs, key, hashes


def check(item, *, causal_only=False):
    i, data, expected = item
    ac, asc, bc, bs, key, hashes = decode_record(data, expected)
    tiles = 256
    if causal_only:
        # Only this archived dense format needs projection. The submitted
        # causal format must already have empty slots at the omitted positions.
        hashes[_omitted_mask()] = 0
        tiles = CAUSAL_QK.tiles
    task = (i, bytes.fromhex(A_HEADER), bytes.fromhex(B_HEADER), ac, asc, bc, bs, key, hashes, 128, 128, 0, tiles, 128)
    result = _replay(task, True, causal_only=causal_only)
    checked, accepted, useful, matched, reasons, _, _, _, errors = result
    if checked != tiles or accepted + sum(reasons.values()) + len(errors) != checked or useful != CAUSAL_QK.useful:
        raise RuntimeError("missing opening")
    if causal_only and (accepted != tiles or matched != useful):
        raise RuntimeError(f"incomplete causal replay for sequence {i}")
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


def run(folder, *, causal_only=False, sequences=32, workers=None):
    if type(sequences) is not int or not 1 <= sequences <= 32:
        raise ValueError("expected 1 to 32 sequences")
    if workers is None:
        workers = min(10, os.cpu_count() or 4)
    if type(workers) is not int or workers < 1:
        raise ValueError("expected a positive worker count")
    start = time.monotonic()
    folder = Path(folder)
    if causal_only:
        prompts, pinned = load_index()
    totals = Counter()
    replay = partial(check, causal_only=causal_only)
    print(json.dumps(dict(event="start", workers=workers, causal_only=causal_only, sequences=sequences)), flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_worker) as executor:
        # Legacy dense replay may run while the scale experiment is still exporting layers.
        for layer in range(32) if causal_only else range(31, -1, -1):
            path = folder / f"{layer:02}.bin"
            deadline = time.monotonic() + 350
            while not causal_only and not path.exists() and time.monotonic() < deadline:
                time.sleep(2)
            data = path.read_bytes()
            rows = list(map(json.loads, (folder / "capture.jsonl").read_text().splitlines()))
            if len(data) != N * 32 or rows[0]["a_header"] != A_HEADER or rows[0]["b_header"] != B_HEADER:
                raise RuntimeError("incomplete or wrong job")
            (rec,) = [r for r in rows if r.get("layer") == layer and r["batch"] == 32 and r["event"] == "pending"]
            digests = rec["sha256"]
            if len(digests) != 32:
                raise ValueError("missing sequence")
            if causal_only:
                (timing,) = [r for r in rows if r["event"] == "timing" and r["batch"] == 32]
                if rows[0]["model"]["download_commit"] != REVISION or timing["prompts"] != prompts:
                    raise ValueError("wrong checkpoint or prompts")
                expected = [pinned[layer, i]["sha256"] for i in range(sequences)]
                if digests[:sequences] != expected:
                    raise ValueError("archive disagrees with the pinned replay vectors")
                digests = expected
            inputs = [(i, data[i * N : (i + 1) * N], digests[i]) for i in range(sequences)]
            values = list(executor.map(replay, inputs))
            for value in values:
                totals.update(
                    {k: value[k] for k in ("checked", "accepted", "useful", "matched", "rejected", "mismatches")}
                )
            print(
                json.dumps({"event": "replay", "layer": layer, "elapsed": time.monotonic() - start, "values": values}),
                flush=True,
            )
    records = sequences * 32
    if causal_only:
        totals.update(
            work=records * CAUSAL_QK.work,
            rectangle=records * CAUSAL_QK.rectangle,
            omitted_tiles=records * CAUSAL_QK.omitted_tiles,
        )
    print(
        json.dumps({"event": "complete", "seconds": time.monotonic() - start, "records": records, **totals}), flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--causal-only", action="store_true", help="verify only the fixed causal grid of a pinned archive"
    )
    parser.add_argument("--sequences", type=int, default=32, help="first N sequences per layer (1 to 32)")
    parser.add_argument("--workers", type=int)
    run(**vars(parser.parse_args()))
