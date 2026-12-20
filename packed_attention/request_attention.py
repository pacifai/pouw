"""Fused recovery of independent QK and PV windows, in the original head order."""

import torch

from .fused_projections import fused_projections, tl, triton

if triton is not None:

    @triton.jit
    def _correct(WINDOWS, LEFT, RIGHT, IA, IB, SA, SB, OUT, M: tl.constexpr, BM: tl.constexpr):
        gh = tl.program_id(1)
        b, h = gh // 8, gh % 8
        r = tl.program_id(0) * BM + tl.arange(0, BM)
        row = r % M
        col = tl.arange(0, 128)
        k = tl.arange(0, 64)
        a = tl.load(LEFT + (gh * M + row[:, None]) * 64 + k[None, :])
        bt = tl.load(RIGHT + (gh * 128 + col[None, :]) * 64 + k[:, None])
        correction = tl.dot(a, bt, out_dtype=tl.float32)
        # Keep the raw FP8 output out of the BF16 dot accumulator.
        # It must be added in FP32 only after the correction is complete.
        correction = tl.inline_asm_elementwise(
            "mov.b32 $0, $1;", constraints="=f,f", args=[correction], dtype=tl.float32, is_pure=True, pack=1
        )
        raw = tl.load(WINDOWS + (gh * M + row[:, None]) * 128 + col[None, :])
        sa = tl.load(SA + (b * M + row) * 8 + h)
        sb = tl.load(SB + (b * 128 + col) * 8 + h)
        ia = tl.load(IA + b * M + row) * sa
        ib = tl.load(IB + b * 128 + col) * sb
        y = ((raw + correction) * ia[:, None]) * ib[None, :]
        idx = ((gh * 4 + row % 4) * (M // 4) + row // 4) * 128
        tl.store(OUT + idx[:, None] + col[None, :], y.to(tl.bfloat16), r[:, None] < M)


def fused_recover(p, windows, sa, sb):
    batch, m, _ = p.x.shape
    if (
        windows.shape != (batch, 8, m, 128)
        or windows.dtype != torch.float32
        or not windows.is_contiguous()
        or p.alpha.shape != (batch, m)
        or p.gamma.shape != (batch, 128)
    ):
        raise ValueError("unexpected window geometry")
    for x, n in ((sa, m), (sb, 128)):
        if x.shape != (batch, 8, n) or x.dtype != torch.float32 or not x.transpose(1, 2).is_contiguous():
            raise ValueError("expected fused packing scales")
    left, right = fused_projections(p, request=True)
    ia = p.alpha.float().reciprocal()
    ib = p.gamma.float().reciprocal()
    out = torch.empty((batch, 32, m // 4, 128), device=windows.device, dtype=torch.bfloat16)
    bm = 16 if m == 4 else 64
    _correct[((m + bm - 1) // bm, batch * 8)](
        windows, left, right, ia, ib, sa, sb, out, m, bm, num_warps=4, num_stages=1, enable_fp_fusion=False
    )
    return out
