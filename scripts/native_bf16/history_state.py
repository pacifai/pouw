"""One-pass BF16 reference with exact FP32 recovery and history-dependent row scales."""

import argparse
import hashlib
import json
from pathlib import Path

import scaled_state as scale
import torch
from study import cases

P = 2**31 - 1
LOW = 47 << 23
SLOTS = 2 * scale.MAX_SHIFT


def _check(x, w, base, coefficients):
    scale._validate(x, w, base)
    if bool((base == 0).any()):
        raise ValueError("base shifts must be nonzero")
    if (
        coefficients.device.type != "cpu"
        or coefficients.dtype != torch.int64
        or coefficients.shape != (base.size(1),)
        or int(coefficients.min()) < 1
        or int(coefficients.max()) >= P
    ):
        raise ValueError("expected one nonzero int64 field coefficient per group")


def _symbols(live, shift):
    """Compact normal FP32 magnitudes in the proved range, retaining both signs of zero."""
    bits = live.view(torch.int32)
    mag = bits & 0x7FFFFFFF
    index = mag - (LOW - 1 + (shift.to(torch.int32) << 23))
    return 2 * torch.where(mag == 0, 0, index) + (bits < 0).int()


def _next_shift(base, tags):
    slots = base + scale.MAX_SHIFT - (base > 0).int()
    slots = (slots + (tags & (SLOTS - 1)).sum(1, keepdim=True)) % SLOTS
    return slots - scale.MAX_SHIFT + (slots >= scale.MAX_SHIFT).long()


def _states(x, wt, base, coefficients):
    live = torch.zeros((x.size(0), wt.size(1)), dtype=torch.float32)
    tags = torch.zeros_like(live, dtype=torch.int32)
    prior = 0
    for t, coefficient in enumerate(coefficients):
        q = _next_shift(base[:, t : t + 1], tags)
        live = scale._group(live, x, wt, t, prior, q)
        symbols = _symbols(live, q)
        tags = ((tags + symbols.long() * coefficient) % P).int()
        yield live, q, tags
        prior = q


@torch.inference_mode()
def history_matmul(x, w, base, coefficients):
    """Return BF16 outputs and one final 32-bit history word per entry in one pass."""
    _check(x, w, base, coefficients)
    wt = w.T.float().contiguous()
    for live, q, tags in _states(x, wt, base, coefficients):
        pass
    return scale._restore(live, q).bfloat16(), tags


@torch.inference_mode()
def compare(x, w, base, coefficients):
    """Offline control. Check the live computation against unscaled FP32 checkpoints."""
    _check(x, w, base, coefficients)
    wt = w.T.float().contiguous()
    reference = scale._states(x, wt, None)
    adaptive = _states(x, wt, base, coefficients)
    changed = mismatches = tag_errors = changed_scales = 0
    expected = torch.zeros((x.size(0), w.size(0)), dtype=torch.int64)
    for t, (plain, (live, q, tags)) in enumerate(zip(reference, adaptive, strict=True)):
        changed_scales += int(torch.count_nonzero(q != base[:, t : t + 1]))
        restored = scale._restore(live, q)
        mismatches += scale._different(plain, restored)
        changed += scale._different(plain, live)
        # Independent direct encoding of the clean FP32 sign, exponent and fraction.
        bits = plain.view(torch.int32)
        exponent = (bits >> 23) & 255
        fraction = bits & ((1 << 23) - 1)
        rank = torch.where(exponent == 0, 0, 1 + (exponent - 47) * (1 << 23) + fraction)
        symbol = 2 * rank.long() + torch.signbit(plain).long()
        expected = (expected + coefficients[t] * symbol) % P
        tag_errors += int(torch.count_nonzero(tags != expected))
    return dict(
        m=x.size(0),
        n=w.size(0),
        k=x.size(1),
        checkpoints=(t + 1) * plain.numel(),
        changed_live_words=changed,
        later_row_groups=t * x.size(0),
        feedback_scale_changes=changed_scales,
        fp32_mismatches=mismatches,
        tag_mismatches=tag_errors,
        outputs=plain.numel(),
        bf16_mismatches=scale._different(plain.bfloat16(), restored.bfloat16()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    offsets = torch.Generator().manual_seed(815)
    coefficients = torch.Generator().manual_seed(816)
    with args.weights.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    for name, x, w in cases(args.weights, "cpu"):
        base = scale.schedule(*x.shape, offsets)
        r = torch.randint(1, P, (base.size(1),), generator=coefficients)
        report = compare(x, w, base, r)
        print(json.dumps(dict(name=name, sha256=sha, **report)), flush=True)
        if any(report[key] for key in ("fp32_mismatches", "tag_mismatches", "bf16_mismatches")):
            raise SystemExit("history check failed")


if __name__ == "__main__":
    main()
