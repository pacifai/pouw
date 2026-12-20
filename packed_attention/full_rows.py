"""Fused dense input rotation and output restoration for long serving."""

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _rotate(X, Signs, Rows, H, G, Y, K: tl.constexpr, R: tl.constexpr):
        i = tl.program_id(0)
        r = tl.load(Rows + i).to(tl.int32)
        k = tl.program_id(1) * R * 64
        cols = tl.arange(0, 64)
        rows = tl.arange(0, R)
        col = k + rows[:, None] * 64 + cols[None, :]
        a = (tl.load(X + r * K + col) * tl.load(Signs + col)).to(tl.bfloat16)
        h = tl.load(H + cols[:, None] * 64 + cols[None, :])
        g = tl.load(G + rows[:, None] * R + rows[None, :])
        z = tl.dot(a, h).to(tl.bfloat16)
        w = tl.dot(tl.trans(z), g)
        tl.store(Y + i * K + k + cols[:, None] * R + rows[None, :], w.to(tl.bfloat16))


def rotate_rows(x, indices):
    """Gather the scheduled prompt rows and keep both BF16 rounding steps."""
    import torch

    from .dense_basis import basis

    if (
        x.ndim != 2
        or x.size(1) not in (4096, 14336)
        or not x.size(0)
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or indices.ndim != 1
        or len(indices) not in (2048, 8192, 8320)
        or indices.dtype != torch.long
        or not indices.is_contiguous()
        or indices.device != x.device
    ):
        raise ValueError("invalid prompt rotation layout")
    if triton is None or not x.is_cuda:
        raise RuntimeError("fused prompt rotation requires Triton and CUDA")
    n, k = len(indices), x.size(1)
    signs, h, g, _ = basis(k, x.device, x.dtype)
    y = x.new_empty((n, k))
    r = g.size(0)
    _rotate[(n, k // (r * 64))](x, signs, indices, h, g, y, k, r, num_warps=4)
    return y


def join_rows(p, top, decode, restore, qkv):
    """Restore live rows and undo the QKV channel permutation on prompt rows only."""
    return p.ext.join_rows(top, top if decode is None else decode, restore, qkv)
