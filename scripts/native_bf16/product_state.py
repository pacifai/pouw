"""Exact scalar BF16 products with one altered fraction bit and a signed shift."""

import argparse
import hashlib
import json
from pathlib import Path

import scaled_state as scale
import torch
from study import cases


def _check(x, w, bits):
    scale._check_matrices(x, w)
    if (
        bits.device.type != "cpu"
        or bits.dtype not in (torch.int32, torch.int64)
        or bits.shape != x.shape
        or int(bits.min()) < 0
        or int(bits.max()) > 6
    ):
        raise ValueError("expected one bit number in 0..6 per activation")


def _encoded(x, bits):
    # Prepare one encoded BF16 and one signed exponent adjustment per activation.
    bits = bits.to(torch.int32)
    raw = x.float().view(torch.int32)
    active = (raw & 0x7FFFFFFF) != 0
    mask = torch.where(active, 1 << (bits + 16), 0)
    altered = (raw ^ mask).view(torch.float32).bfloat16()
    exponent = ((raw >> 23) & 255) - 127 - 7 + bits
    delta = torch.where(active, exponent << 23, 0)
    negative = (raw < 0) ^ ((raw & mask) != 0)
    return altered, delta, negative.to(torch.int32) << 31, active


def _blocks(x, w, bits):
    altered, delta, sign, active = _encoded(x, bits)
    z = altered.T.float().contiguous()
    wt = w.T.float().contiguous()
    for t in range(0, x.size(1), scale.GROUP):
        b = slice(t, t + scale.GROUP)
        rhs = wt[b, None, :]
        encoded = z[b, :, None] * rhs
        # Exponent adjustment of a normal weight, with no second variable product.
        nonzero = rhs != 0
        normal = torch.where(nonzero, rhs.view(torch.int32), 127 << 23)
        shifted = normal + delta[:, b].T[:, :, None]
        correction = (shifted ^ sign[:, b].T[:, :, None]).view(torch.float32)
        valid = active[:, b].T[:, :, None] & nonzero
        correction = torch.where(valid, correction, 0.0)
        restored = torch.where(valid, encoded - correction, encoded)
        yield encoded, correction, restored


def _advance(acc, block):
    for term in block:
        acc.add_(term)


def _uniform_counts(matrix):
    """Count nonzero row blocks with a common sign and exponent at each group index."""
    words = matrix.contiguous().view(torch.int16).reshape(matrix.size(0), -1, scale.GROUP)
    headers = words >> 7
    exponent = headers[:, :, 0] & 255
    same = (headers == headers[:, :, :1]).all(dim=2)
    return (same & (exponent > 0) & (exponent < 255)).sum(0)


@torch.inference_mode()
def product_matmul(x, w, bits):
    """One BF16 significand product per pair, corrected before sequential FP32 accumulation."""
    _check(x, w, bits)
    state = torch.zeros((x.size(0), w.size(0)), dtype=torch.float32)
    for _, _, restored in _blocks(x, w, bits):
        _advance(state, restored)
    return state.bfloat16()


@torch.inference_mode()
def compare(x, w, bits):
    """Offline comparison only. Also try deferring the correction by one group."""
    _check(x, w, bits)
    ref = torch.zeros((x.size(0), w.size(0)), dtype=torch.float32)
    early = torch.zeros_like(ref)
    late = torch.zeros_like(ref)
    wt = w.T.float().contiguous()
    xt = x.T.float().contiguous()
    changed = errors = early_errors = late_errors = 0
    for t, (coded, correction, restored) in enumerate(_blocks(x, w, bits)):
        b = slice(t * scale.GROUP, (t + 1) * scale.GROUP)
        plain = xt[b, :, None] * wt[b, None, :]
        changed += scale._different(coded, plain)
        errors += scale._different(restored, plain)
        _advance(ref, plain)
        _advance(early, restored)
        _advance(late, coded)
        adjustment = torch.zeros_like(ref)
        _advance(adjustment, correction)
        late.sub_(adjustment)
        early_errors += scale._different(ref, early)
        late_errors += scale._different(ref, late)
    library = torch.nn.functional.linear(x, w)
    return dict(
        m=x.size(0),
        n=w.size(0),
        k=x.size(1),
        products=x.size(1) * ref.numel(),
        changed=changed,
        product_errors=errors,
        checkpoints=(t + 1) * ref.numel(),
        uniform_pairs=int((_uniform_counts(x) * _uniform_counts(w)).sum()),
        early_fp32=early_errors,
        late_fp32=late_errors,
        outputs=ref.numel(),
        early_bf16=scale._different(ref.bfloat16(), early.bfloat16()),
        late_bf16=scale._different(ref.bfloat16(), late.bfloat16()),
        clean_vs_linear=scale._different(library, ref.bfloat16()),
        early_vs_linear=scale._different(library, early.bfloat16()),
        late_vs_linear=scale._different(library, late.bfloat16()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    rng = torch.Generator().manual_seed(817)
    with args.weights.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    for name, x, w in cases(args.weights, "cpu"):
        bits = torch.randint(0, 7, x.shape, generator=rng, dtype=torch.int32)
        report = compare(x, w, bits)
        print(json.dumps(dict(name=name, sha256=sha, **report)), flush=True)
        if any(report[key] for key in ("product_errors", "early_fp32", "early_bf16")):
            raise SystemExit("scalar correction check failed")


if __name__ == "__main__":
    main()
