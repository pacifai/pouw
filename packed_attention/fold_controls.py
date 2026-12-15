"""Independent CPU geometry and policy controls for the fold experiment.

Use a synthetic split-half RoPE schedule. This is a matrix-level test, not
a claim about which states a particular prompt can reach on a fixed model.
"""

import json

import torch
import torch.nn.functional as F

from pouw.upstream import CommittedProduct, EncodedMatrix
from pouw.upstream.job_header import JobHeader, WeightsKey

from .fold_ab import apply_maps, folded_weight, position_maps
from .hopper import hadamard_pair, pack
from .noise_regression import A_HEADER, B_HEADER


def positions():
    freq = 500000.0 ** (-torch.arange(64, dtype=torch.float64) / 64)
    angle = torch.arange(128)[:, None] * freq.repeat(2)
    return angle.cos()[None], angle.sin()[None]


def native(x, c, s):
    a, b = x.chunk(2, -1)
    return x * c[:, None] + torch.cat((-b, a), -1) * s[:, None]


def geometry():
    r = hadamard_pair().double()
    c, s = positions()
    t = position_maps(c, s, r)
    g = torch.Generator().manual_seed(111)
    x = torch.randn(2, 128, 64, dtype=r.dtype, generator=g)

    def compare(h):
        w = torch.randn(h * 128, 64, generator=g, dtype=x.dtype)
        z = F.linear(x, w).view(2, 128, h, 128).transpose(1, 2)
        folded = F.linear(x, folded_weight(w, r)).view(2, 128, h, 128).transpose(1, 2)
        return native(z, c, s) @ r, native(folded, c, s), apply_maps(folded, t)

    orig, naive, conjugate = [q @ k.transpose(-1, -2) for q, k in zip(compare(4), compare(1), strict=True)]

    def relative(d):
        return float(torch.linalg.norm(torch.tril(orig - d)) / torch.linalg.norm(torch.tril(orig)))

    return {
        "naive_causal_relative_l2": relative(naive),
        "conjugated_causal_relative_l2": relative(conjugate),
        "naive_diagonal_max_abs": float((orig - naive).diagonal(dim1=-1, dim2=-2).abs().max()),
    }


def census(q, k, rotate=None):
    key = WeightsKey(bytes.fromhex(B_HEADER))
    header = JobHeader(bytes.fromhex(A_HEADER))
    k = (k.float() - k.float().mean(dim=2, keepdim=True)).bfloat16()
    if rotate is not None:
        q, k = q @ rotate, k @ rotate
    a, b, _, _ = pack(q.transpose(1, 2), k.transpose(1, 2))
    product = CommittedProduct(header, (key,), EncodedMatrix.encode(a[0]), EncodedMatrix.encode(b[0]))
    count = passed = causal = useful = 0
    for i, j in product.tile_corners():
        digest, error = product.proof(i, j).tile_hash(header)
        if error:
            raise RuntimeError(error)
        real = max(0, min(64, i // 4 + 1 - j)) * 4 * 1024
        count += 1
        useful += real
        if digest is not None:
            passed += 1
            causal += real
    if count != 256 or useful != 8256 * 4096:
        raise RuntimeError("incomplete diagnostic")
    return {"tiles": count, "eligible": passed, "eligible_macs": causal, "useful_macs": useful}


def aligned():
    # Pick fixed weight columns for 128 one-hot input rows. Apply inverse RoPE
    # to target a common dense direction in Q and oppositely signed rows in K.
    # This construction precedes all FP8 processing and uses no challenge data.
    c, s = positions()
    r = hadamard_pair()
    inv = native(torch.ones(1, 1, 128, 128, dtype=c.dtype), c, -s)[0, 0]
    signs = torch.ones(128, 1)
    signs[1::2] *= -1
    x = torch.eye(128, dtype=torch.bfloat16)
    c, s = c.bfloat16(), s.bfloat16()
    table = position_maps(c, s, r)

    def project(w, h):
        w = w.T.bfloat16().repeat(h, 1)
        plain = F.linear(x, w).reshape(1, 128, h, 128).transpose(1, 2)
        folded = F.linear(x, folded_weight(w, r)).reshape(1, 128, h, 128).transpose(1, 2)
        return native(plain, c, s), apply_maps(folded, table)

    q, qb = project(inv, 32)
    k, kb = project(inv * signs, 8)
    return {"center": census(q, k), "fold": census(qb, kb), "fused": census(q, k, r.bfloat16())}


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(json.dumps({"geometry": geometry(), "aligned": aligned()}, indent=2))
