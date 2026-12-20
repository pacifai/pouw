"""Fixed right-side Walsh transforms for both operands of a model linear."""

from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def basis(k, device, dtype):
    if k not in (4096, 14336):
        raise ValueError("unsupported dense input width")
    cpu = torch.Generator().manual_seed(119042 + k)
    signs = 2 * torch.randint(0, 2, (k,), generator=cpu) - 1
    h = torch.ones(1, 1)
    for _ in range(6):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    rows = 64 if k == 4096 else 32
    return tuple(
        t.to(device=device, dtype=dtype) for t in (signs, h / 8, h[:rows, :rows] / 8, h[:rows, :rows] / (rows // 8))
    )


def rotate(x, *, weight):
    # At K=14336, use seven 2048-coordinate blocks. Split normalization
    # between the two operands to keep every coefficient a power of two.
    if x.ndim != 2 or x.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("expected a floating point matrix")
    signs, inner, lhs, rhs = basis(x.size(1), x.device, x.dtype)
    z = (x * signs).reshape(-1, lhs.size(0), 64) @ inner
    return (z.transpose(1, 2) @ (rhs if weight else lhs)).reshape_as(x).contiguous()
