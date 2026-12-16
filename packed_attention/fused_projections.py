"""Rank-32 correction factors for the Hopper 128-token prefill graph."""

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _project(X, Y, U, V, F, G, LEFT, RIGHT):
        group = tl.program_id(1)
        batch = group // 8
        head = group % 8
        tile = tl.program_id(0)
        k = head * 128 + tl.arange(0, 128)
        rank = tl.arange(0, 32)
        basis = (batch * 32 + rank[:, None]) * 1024 + k[None, :]
        g = tl.load(G + basis).to(tl.bfloat16)

        if tile < 8:
            i = tile * 64 + tl.arange(0, 64)
            q = batch * 512 + i
            x = tl.load(X + q[:, None] * 1024 + k[None, :]).to(tl.bfloat16)
            u = tl.load(U + q[:, None] * 32 + rank[None, :])
            xg = tl.dot(x, tl.trans(g), out_dtype=tl.float32).to(tl.bfloat16)
            ldst = LEFT + (group * 512 + i[:, None]) * 64 + rank[None, :]
            tl.store(ldst, u)
            tl.store(ldst + 32, xg)
        else:
            j = (tile - 8) * 64 + tl.arange(0, 64)
            key = batch * 128 + j
            f = tl.load(F + basis).to(tl.bfloat16)
            y = tl.load(Y + key[:, None] * 1024 + k[None, :]).to(tl.bfloat16)
            v = tl.load(V + key[:, None] * 32 + rank[None, :])
            # Each of the two key tiles builds the small Gram matrix locally.
            # Match the original BF16 rounding after every matmul.
            gram = tl.dot(g, tl.trans(f), out_dtype=tl.float32).to(tl.bfloat16)
            yf = tl.dot(y, tl.trans(f), out_dtype=tl.float32).to(tl.bfloat16)
            vg = tl.dot(v, gram, out_dtype=tl.float32).to(tl.bfloat16)
            mid = (vg.to(tl.float32) - yf.to(tl.float32)).to(tl.bfloat16)
            rdst = RIGHT + (group * 128 + j[:, None]) * 64 + rank[None, :]
            tl.store(rdst, mid)
            # Arithmetic negation may lower to 0 - v and lose the sign of zero.
            negated = (v.to(tl.uint16, bitcast=True) ^ 0x8000).to(tl.uint16)
            tl.store(rdst + 32, negated.to(tl.bfloat16, bitcast=True))


def _validate(p):
    if p.x.ndim != 3 or not 1 <= p.x.shape[0] <= 64:
        raise ValueError("expected 1..64 packed sequences")
    batch = p.x.shape[0]
    fp8 = torch.float8_e4m3fn
    specs = (
        (p.x, fp8, 512, 1024),
        (p.y, fp8, 128, 1024),
        (p.u, torch.bfloat16, 512, 32),
        (p.v, torch.bfloat16, 128, 32),
        (p.f1, fp8, 32, 1024),
        (p.f2, fp8, 32, 1024),
    )
    for t, dtype, rows, width in specs:
        if t.shape != (batch, rows, width) or t.dtype != dtype or t.requires_grad:
            raise ValueError("invalid noised operand or correction factor")
        if t.device != p.x.device or not t.is_contiguous():
            raise ValueError("contiguous projection inputs on one device required")
    return batch


def fused_projections(p):
    """Return left and right in the contiguous BF16 layout expected by fused_readout."""
    batch = _validate(p)
    if not p.x.is_cuda or torch.cuda.get_device_capability(p.x.device) != (9, 0):
        raise ValueError("Hopper SM90 required")
    if triton is None:
        raise RuntimeError("Triton is required for fused projections")
    with torch.cuda.device(p.x.device):
        left = torch.empty((batch, 8, 512, 64), dtype=torch.bfloat16, device=p.x.device)
        right = torch.empty((batch, 8, 128, 64), dtype=torch.bfloat16, device=p.x.device)
        _project[(10, batch * 8)](
            p.x, p.y, p.u, p.v, p.f1, p.f2, left, right, num_warps=4, num_stages=1, enable_fp_fusion=False
        )
    return left, right
