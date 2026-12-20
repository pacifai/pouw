"""Preserve stock dense proof operands for replay independently of hit selection."""

from functools import lru_cache

import torch

from pouw.upstream import EncodedMatrix


def capture_launch(result, args, kw):
    """Hold the per-launch tensors returned by the pinned upstream pipeline."""
    x = args[2] if len(args) > 2 else kw["a_launch"]
    codes, scales, keys, out = result
    m, k = x.shape
    if kw.get("routing") is not None or not kw["record_hits"]:
        raise ValueError("expected a hit-enabled dense launch")
    if (
        codes.shape != (m, k)
        or codes.dtype != torch.int8
        or scales.shape != (m, k // 8)
        or scales.dtype != torch.bfloat16
        or keys.shape != (96,)
        or keys.dtype != torch.uint8
        or any(t.device != x.device or not t.is_contiguous() for t in (codes, scales, keys))
        or out.ndim != 2
        or out.shape[0] != m
    ):
        raise ValueError("unexpected stock proof buffer layout")
    # Upstream allocates fresh tensors for each launch. Only hits have a recorded digest.
    return kw["layer_id"], out.shape[1], codes, scales, keys[64:96]


@lru_cache(maxsize=128)
def _weight(codes, scales):
    """Share the same constant CPU planes used to open stock winners."""
    if (
        codes.dtype != torch.int8
        or scales.dtype != torch.bfloat16
        or any(t.device.type != "cpu" or not t.is_contiguous() for t in (codes, scales))
    ):
        raise ValueError("unexpected stock weight encoding")
    return EncodedMatrix(codes.detach().numpy(), scales.detach().view(torch.uint16).numpy())


def stock_operands(state, captured_launch):
    """Return A codes, A scales, the 32-byte GPU jackpot key and the encoded B matrix."""
    layer, n, ac, asc, owner = captured_launch
    if (
        layer != state.layer_id
        or n != state.n
        or ac.shape[1] != state.k
        or state.weight_cpu.shape != (n, state.k)
        or state.weight_scale_cpu.shape != (n, state.k // 8)
    ):
        raise ValueError("stock activation and weight records are from different projections")
    return ac, asc, owner, _weight(state.weight_cpu, state.weight_scale_cpu)
