"""H100 projection benchmark. No CPU fallback and no work credit."""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

PERIODS = (16, 32, 64, 128, 256, 512)


def layout(x, w, period):
    if x.ndim != 2 or w.ndim != 2 or x.dtype != torch.bfloat16 or w.dtype != x.dtype:
        raise ValueError("need BF16 matrices")
    m, k = x.shape
    n = w.shape[0]
    if min(m, n, k) < 1 or n % 64 or k % 64 or w.shape[1] != k or period not in (0, *PERIODS):
        raise ValueError(f"unsupported shape or interval {m} {n} {k} {period}")
    if m > 65535 * 64 or ((m + 3) // 4) * (n // 64) >= 2**31 or max(n, k) >= 2**31 - 64:
        raise ValueError("shape exceeds launch limits")
    if x.device != w.device or not all(a.is_contiguous() and a.data_ptr() % 16 == 0 for a in (x, w)):
        raise ValueError("need colocated, contiguous, 16-byte aligned inputs")
    return m, n, k


class Hopper:
    def __init__(self, key: bytes):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError("requires Hopper")
        if "H100" not in torch.cuda.get_device_name() or len(key) != 32:
            raise RuntimeError("expected H100 and a 32-byte benchmark key")
        self.key = torch.tensor(list(key), dtype=torch.uint8, device="cuda")
        with tempfile.TemporaryDirectory() as temp:
            lib = Path(temp) / "hopper.so"
            subprocess.run(
                [
                    "/usr/local/cuda/bin/nvcc",
                    "-std=c++17",
                    "-O3",
                    "-gencode=arch=compute_90a,code=sm_90a",
                    "--shared",
                    "-Xcompiler=-fPIC",
                    "-Xptxas=-v",
                    str(Path(__file__).with_suffix(".cu")),
                    "-o",
                    str(lib),
                ],
                check=True,
            )
            self.launch = ct.CDLL(str(lib)).launch
        self.launch.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 4 + [ct.c_void_p]
        self.launch.restype = ct.c_int

    def __call__(self, x, w, period):
        m, n, k = layout(x, w, period)
        if x.device != self.key.device or x.device.index != torch.cuda.current_device():
            raise ValueError("unexpected CUDA device")
        y = x.new_empty((m, n))
        buf = digest = None
        if period:
            tiles = ((m + 3) // 4, n // 64)
            buf = x.new_empty((*tiles, 16), dtype=torch.int32)
            digest = x.new_empty((*tiles, 8), dtype=torch.int32)
        stream = torch.cuda.current_stream()
        err = self.launch(
            x.data_ptr(),
            w.data_ptr(),
            y.data_ptr(),
            buf.data_ptr() if period else None,
            self.key.data_ptr(),
            digest.data_ptr() if period else None,
            m,
            n,
            k,
            period,
            stream.cuda_stream,
        )
        if err:
            raise RuntimeError(f"Hopper launch failed with CUDA error {err}")
        return y, digest


def _fold(state, bits):
    v = state * np.uint32(0x9E3779B1) + bits
    return (v << 13) | (v >> 19)


def messages(x, w, period):
    """Independent CPU oracle for fixtures whose partial sums are exactly representable."""
    m, n, k = layout(x, w, period)
    if not period or x.device.type != "cpu":
        raise ValueError("expected a checkpoint interval and CPU fixtures")
    if not all(torch.equal(a, a.trunc()) and a.isfinite().all() for a in (x, w)):
        raise ValueError("only integer fixtures have a reference here")
    if k * x.abs().max().item() * w.abs().max().item() >= 2**24:
        raise ValueError("fixture could round an intermediate sum")
    left, right = x.int().numpy(), w.int().numpy()
    total = np.zeros((m, n), dtype=np.int32)
    history = np.zeros((m, n), dtype=np.uint32)
    for start in range(0, k, period):
        total += left[:, start : start + period] @ right[:, start : start + period].T
        history = _fold(history, total.astype(np.float32).view(np.uint32))
    padded = np.pad(history, ((0, -m % 4), (0, 0)))
    tiles = padded.reshape(-1, 4, n // 64, 64).transpose(0, 2, 1, 3).reshape(-1, 16, 16)
    output = np.zeros(tiles.shape[:2], dtype=np.uint32)
    for i in range(16):
        output = _fold(output, tiles[:, :, i])
    return torch.from_numpy(total).bfloat16(), output.astype("<u4")


def self_test(kernel):
    import blake3

    key = bytes(kernel.key.tolist())
    rng = torch.Generator().manual_seed(423)
    checked = 0
    for m in (1, 2, 4, 8, 16, 24, 65):
        x = torch.randint(1, 4, (m, 576), generator=rng).bfloat16()
        w = torch.randint(1, 4, (128, 576), generator=rng).bfloat16()
        baseline, empty = kernel(x.cuda(), w.cuda(), 0)
        if empty is not None:
            raise RuntimeError("control emitted a digest")
        for period in PERIODS:
            expected, words = messages(x, w, period)
            expected_bytes = b"".join(blake3.blake3(row.tobytes(), key=key).digest() for row in words)
            y, digest = kernel(x.cuda(), w.cuda(), period)
            if digest.cpu().numpy().tobytes() != expected_bytes:
                raise RuntimeError(f"checkpoint digest mismatch at {m=} {period=}")
            for output in (baseline, y):
                if not torch.equal(expected.view(torch.int16), output.cpu().view(torch.int16)):
                    raise RuntimeError(f"wrong BF16 result at {m=} {period=}")
            checked += len(words)
    return checked
