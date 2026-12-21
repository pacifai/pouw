"""Compare native BF16 projections, their recorded bytes and independent tile replays."""

import argparse
import hashlib
import json
import platform
import secrets
import struct
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn.functional import linear, pad


def fingerprint(matrix: torch.Tensor) -> str:
    if matrix.ndim != 2 or min(matrix.shape) < 1 or matrix.dtype != torch.bfloat16:
        raise ValueError("expected a nonempty BF16 matrix")
    if sys.byteorder != "little":
        raise RuntimeError("requires little-endian BF16 storage")
    h = hashlib.sha256(b"pouw.study.bf16.le.v1" + struct.pack("<QQ", *matrix.shape))
    h.update(matrix.detach().contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


@dataclass(frozen=True)
class Slot:
    session: str
    index: int
    operation: str
    profile: str


@dataclass(frozen=True)
class Record:
    slot: Slot
    x: str
    w: str
    y: str

    def tag(self, nonce: bytes) -> bytes:
        if len(nonce) != 32:
            raise ValueError("expected a 32-byte nonce")
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(b"pouw.study.record.v1" + nonce + payload).digest()


class ReferenceCheck:
    """Single-use comparison with an independent local reference, without work credit."""

    def __init__(self, reference: Record):
        self.nonce = secrets.token_bytes(32)
        self.expected = reference.tag(self.nonce)
        self.used = False

    def matches(self, submitted: bytes) -> bool:
        if self.used:
            raise RuntimeError("reference already checked")
        self.used = True
        return self.expected == submitted


def differences(a: torch.Tensor, b: torch.Tensor) -> int:
    if a.dtype != torch.bfloat16 or b.dtype != a.dtype or a.shape != b.shape:
        raise ValueError("expected BF16 results of equal shape")
    return int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)))


def replay(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Run a separate linear call for each 4 by 64 output tile, including tails."""
    return torch.cat([torch.cat([linear(a, b) for b in w.split(64)], dim=1) for a in x.split(4)])


def tile_counts(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int]:
    changed = a.view(torch.int16) != b.view(torch.int16)
    m, n = changed.shape
    blocks = pad(changed, (0, -n % 64, 0, -m % 4)).view((m + 3) // 4, 4, (n + 63) // 64, 64)
    bad = blocks.any(dim=(1, 3))
    return bad.numel(), int(bad.sum())


def roundoff_control(x: torch.Tensor, w: torch.Tensor, baseline: torch.Tensor) -> dict:
    """Measure a single additive offset with FP32 correction. No proof protocol."""
    offset = torch.full_like(x[:1], 2.0**-8, dtype=torch.float32)
    offset[:, 1::2].neg_()
    shifted = (x.float() + offset).bfloat16()
    weights = w.float()
    plain = linear(x.float(), weights).bfloat16()
    correction = linear(offset, weights)
    after_bf16 = (linear(shifted, w).float() - correction).bfloat16()
    after_fp32 = (linear(shifted.float(), weights) - correction).bfloat16()
    return {
        "bf16_corrected_vs_native": differences(after_bf16, baseline),
        "fp32_vs_native": differences(plain, baseline),
        "fp32_corrected_vs_native": differences(after_fp32, baseline),
        "fp32_corrected_vs_fp32": differences(after_fp32, plain),
    }


def compare(slot: Slot, x: torch.Tensor, w: torch.Tensor, *, control: bool = False) -> dict:
    # The oracle repeats the entire operation offline. Never use it as a serving path.
    baseline = linear(x, w)
    check = ReferenceCheck(Record(slot, fingerprint(x), fingerprint(w), fingerprint(baseline)))

    output = linear(x, w)
    observed = Record(slot, fingerprint(x), fingerprint(w), fingerprint(output))
    matches = check.matches(observed.tag(check.nonce))
    changed = differences(output, baseline)
    if not matches or changed:
        raise RuntimeError(f"native record diverged at {slot}")

    by_tile = replay(x, w)
    by_row = torch.cat([linear(row, w) for row in x.split(1)])
    tiles, changed_tiles = tile_counts(baseline, by_tile)
    result = {
        "operation": slot.operation,
        "slot": slot.index,
        "fingerprints": {"x": observed.x, "w": observed.w, "y": observed.y},
        "m_n_k": [x.size(0), w.size(0), x.size(1)],
        "output_elements": output.numel(),
        "reference_match": matches,
        "native_mismatches": changed,
        "tile_mismatches": differences(baseline, by_tile),
        "tiles": tiles,
        "changed_tiles": changed_tiles,
        "single_row_mismatches": differences(baseline, by_row),
        "dense_macs": output.numel() * x.size(1),
        "fresh_work_credit_macs": 0,
    }
    if control:
        result["roundoff_control"] = roundoff_control(x, w, baseline)
    return result


def projections(path: Path):
    with safe_open(path, framework="pt") as f:
        for layer, parts in [(0, "o"), (20, "qkv")]:
            matrices = []
            for part in parts:
                name = f"model.layers.{layer}.self_attn.{part}_proj.weight"
                w = f.get_tensor(name)
                expected = (1024 if part in "kv" else 4096, 4096)
                if w.dtype != torch.bfloat16 or w.shape != expected:
                    raise ValueError(f"expected {name} to be BF16 {expected}")
                matrices.append(w)
            yield f"layer{layer}.{parts}", torch.cat(matrices)


def cases(path: Path, device: str):
    rng = torch.Generator().manual_seed(42)

    def inputs(rows, cols):
        return torch.randn(rows, cols, generator=rng).to(device=device, dtype=torch.bfloat16)

    for name, weights in projections(path):
        w = weights.to(device)
        for rows in (1, 16, 24, 128):
            yield name, inputs(rows, w.size(1)), w

    # Isolated single-head products. A fused attention kernel may never store either intermediate.
    key = inputs(8192, 128)
    value_t = inputs(8192, 128).T.contiguous()
    for rows in (1, 128):
        query = inputs(rows, 128)
        yield "synthetic.qk", query, key
        scores = linear(query, key).float() / (128**0.5)
        future = torch.ones_like(scores, dtype=torch.bool).triu(8192 - rows + 1)
        prob = scores.masked_fill(future, -torch.inf).softmax(-1).bfloat16()
        yield "synthetic.pv", prob, value_t


@torch.inference_mode()
def run(path: Path, device: str) -> dict:
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError("requested native CUDA BF16 unavailable")
    hardware = torch.cuda.get_device_name() if device == "cuda" else platform.machine()
    profile = f"linear/{torch.__version__}/{device}/{hardware}/threads={torch.get_num_threads()}"
    session = secrets.token_hex(16)
    with path.open("rb") as handle:
        weights = hashlib.file_digest(handle, "sha256").hexdigest()
    results = []
    for i, (name, x, w) in enumerate(cases(path, device)):
        row = compare(Slot(session, i, name, profile), x, w, control=name.startswith("layer"))
        results.append(row)
    return {"profile": profile, "weights_sha256": weights, "rows": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    print(json.dumps(run(args.weights, args.device), indent=2))
