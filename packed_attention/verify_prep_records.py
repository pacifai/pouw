"""Exercise the batched commitment primitive on every saved scale-study record."""

import ctypes
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from miner_base.protocol import Device, commitment_keys
from vllm_miner.mining_config import mining_configuration

from .noise_regression import A_HEADER, B_HEADER
from .scale_replay import N
from .test_batch_commit import PA, PB, PLANE_BYTES, host_commit, reference


def run(folder):
    folder = Path(folder)
    rows = list(map(json.loads, (folder / "capture.jsonl").read_text().splitlines()))
    cfg = mining_configuration(1024, 128, device=Device.HOPPER)
    if PA != cfg.p_a(512) or PB != cfg.p_b(128) or (rows[0]["a_header"], rows[0]["b_header"]) != (A_HEADER, B_HEADER):
        raise RuntimeError("job or parameter mismatch")
    ka, kb = commitment_keys(bytes.fromhex(A_HEADER), bytes.fromhex(B_HEADER))
    offset = sum(PLANE_BYTES)
    aggregate = hashlib.sha256()
    with tempfile.TemporaryDirectory() as temp:
        fn = host_commit(shutil.which("g++") or shutil.which("clang++"), temp)
        for layer in range(32):
            buf = (folder / f"{layer:02}.bin").read_bytes()
            (meta,) = [r for r in rows if r.get("event") == "pending" and r["layer"] == layer and r["batch"] == 32]
            if len(buf) != 32 * N or len(meta["sha256"]) != 32:
                raise ValueError("unexpected record count")
            for index, digest in enumerate(meta["sha256"]):
                data = buf[index * N : (index + 1) * N]
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError("wrong exported record")
                out = ctypes.create_string_buffer(288)
                fn(data, ka, kb, PA, PB, out)
                if out.raw != reference(data[:offset], ka, kb) or out.raw[-32:] != data[offset : offset + 32]:
                    raise RuntimeError(f"transcript differs at layer {layer} index {index}")
                aggregate.update(out.raw)
    print(
        json.dumps(
            {
                "records": 1024,
                "roots": 4096,
                "jackpot_keys": 1024,
                "transcripts_sha256": aggregate.hexdigest(),
                "device_execution": False,
            }
        )
    )


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
