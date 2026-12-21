"""Single-pass BF16 scales in a sequential FP32 reference and PyTorch CPU linear."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from study import cases

GROUP = 16
MAX_SHIFT = 32


def _check_matrices(x, w):
    for v in (x, w):
        if v.ndim != 2 or v.device.type != "cpu" or v.dtype != torch.bfloat16 or v.numel() == 0:
            raise ValueError("expected nonempty CPU BF16 matrices")
        a = v.abs()
        if not bool(((a == 0) | ((a >= 2.0**-33) & (a <= 2.0**10))).all()):
            raise ValueError("nonzero operand magnitude outside [2^-33, 2^10]")
    k = x.size(1)
    if k > 16384 or k % GROUP or w.size(1) != k:
        raise ValueError("expected a common reduction width in whole groups of 16 up to 16384")


def _validate(x, w, shifts, *, per_row=False):
    _check_matrices(x, w)
    m, k = x.shape
    expected = (m, 1 if per_row else k // GROUP)
    if shifts.device.type != "cpu" or shifts.dtype not in (torch.int32, torch.int64) or shifts.shape != expected:
        raise ValueError(f"expected CPU integer shifts of shape {expected}")
    if int(shifts.min()) < -MAX_SHIFT or int(shifts.max()) > MAX_SHIFT:
        raise ValueError("shift outside [-32,32]")


def _group(state, x, wt, t, prior, q):
    """Accumulate one group, optionally changing the scale of both inputs to the addition."""
    block = x[:, t * GROUP : (t + 1) * GROUP].float()
    if q is not None:
        state = torch.ldexp(state, q - prior)
        block = torch.ldexp(block, q).bfloat16().float()
    for j in range(GROUP):
        state.addcmul_(block[:, j : j + 1], wt[t * GROUP + j])
    return state


def _states(x, wt, shifts):
    """Yield the live state at each boundary. Only the clean reference uses None."""
    m, k = x.shape
    state = torch.zeros((m, wt.size(1)), dtype=torch.float32)
    prior = 0
    for t in range(k // GROUP):
        q = None if shifts is None else shifts[:, t : t + 1]
        state = _group(state, x, wt, t, prior, q)
        prior = q
        yield state


def _restore(state, shift):
    return torch.ldexp(state, -shift)


@torch.inference_mode()
def scaled_matmul(x, w, shifts):
    """One product pass with no clean product, no recomputation and no transcript buffer."""
    _validate(x, w, shifts)
    wt = w.T.float().contiguous()
    for state in _states(x, wt, shifts):
        pass
    return _restore(state, shifts[:, -1:]).bfloat16()


@torch.inference_mode()
def scaled_linear(x, w, row_shifts):
    """One regular BF16 linear call. Its FP32 state is opaque, so keep the scale fixed per row."""
    _validate(x, w, row_shifts, per_row=True)
    encoded_x = torch.ldexp(x.float(), row_shifts).bfloat16()
    encoded_y = torch.nn.functional.linear(encoded_x, w)
    return _restore(encoded_y.float(), row_shifts).bfloat16()


def _different(u, v):
    dtype = torch.int32 if u.dtype == torch.float32 else torch.int16
    return int(torch.count_nonzero(u.view(dtype) != v.view(dtype)))


@torch.inference_mode()
def compare(x, w, shifts):
    """Run each of two different arithmetic paths both clean and scaled for validation."""
    _validate(x, w, shifts)
    wt = w.T.float().contiguous()
    raw_changes = errors = 0
    plain = _states(x, wt, None)
    encoded = _states(x, wt, shifts)
    for t, (ref, live) in enumerate(zip(plain, encoded, strict=True)):
        raw_changes += _different(ref, live)
        restored = _restore(live, shifts[:, t : t + 1])
        errors += _different(ref, restored)
    baseline = torch.nn.functional.linear(x, w)
    decoded = scaled_linear(x, w, shifts[:, :1])
    return dict(
        m=x.size(0),
        n=w.size(0),
        k=x.size(1),
        groups=t + 1,
        checkpoints=(t + 1) * ref.numel(),
        changed_live_words=raw_changes,
        restored_fp32_mismatches=errors,
        outputs=ref.numel(),
        bf16_mismatches=_different(ref.bfloat16(), restored.bfloat16()),
        linear_bf16_mismatches=_different(baseline, decoded),
        clean_reference_vs_linear=_different(ref.bfloat16(), baseline),
    )


def schedule(rows, k, generator):
    """Reproducible nonzero shifts for the numerical study."""
    values = torch.randint(0, 2 * MAX_SHIFT, (rows, k // GROUP), generator=generator)
    return (values - MAX_SHIFT) + (values >= MAX_SHIFT).long()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    rng = torch.Generator().manual_seed(815)
    with args.weights.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    for name, x, w in cases(args.weights, "cpu"):
        report = compare(x, w, schedule(*x.shape, rng))
        print(json.dumps(dict(name=name, sha256=sha, **report)), flush=True)
        if report["restored_fp32_mismatches"] or report["bf16_mismatches"] or report["linear_bf16_mismatches"]:
            raise SystemExit("exactness check failed")


if __name__ == "__main__":
    main()
