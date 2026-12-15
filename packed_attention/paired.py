"""Run both QK and PV through the packed CPU simulation for 128 KV tokens."""

import json
import math

import torch

from packed_attention.packed_qk import GpuType, bf, packed, ratio


def transform(x, denominator, sign_seed=111):
    """Signed Sylvester transform across positions. Public fixed signs for both operands."""
    signs = torch.randint(0, 2, (128,), generator=torch.Generator().manual_seed(sign_seed)) * 2 - 1
    vals = x.float() * signs
    for j in range(7):
        a, b = vals.reshape(*x.shape[:-1], -1, 2, 1 << j).unbind(-2)
        vals = torch.stack((a + b, a - b), dim=-2).reshape_as(x)
    return vals / denominator


def simulate(queries, seed, device):
    length = 128
    torch.manual_seed(seed)
    q = bf(torch.randn(queries, 8, 4, 128))
    k = bf(torch.randn(length, 8, 128))
    v = bf(torch.randn(length, 8, 128))
    mask = torch.arange(length) > torch.arange(length - queries, length)[:, None, None, None]

    def to_a(x):
        return x.permute(0, 2, 1, 3).contiguous().view(queries * 4, 1024)

    def restore(x):
        return x.reshape(8, queries, 4, 128).transpose(0, 1)

    def softmax(x):
        return (x / math.sqrt(128)).masked_fill(mask, -math.inf).softmax(-1)

    def control(z):
        scale = z.abs().amax(dim=-1, keepdim=True) / 448
        return (z / scale).to(torch.float8_e4m3fn).float() * scale

    logits = torch.einsum("thgd,shd->thgs", q, k)
    ref = torch.einsum("thgs,shd->thgd", softmax(logits), v)
    ordinary = torch.einsum("thgd,shd->thgs", control(q), control(k))
    ordinary_out = torch.einsum("thgs,hds->thgd", control(bf(softmax(ordinary))), control(v.permute(1, 2, 0)))
    z, checked, rejected, neg = packed(to_a(q), k.flatten(1), [seed, queries, 128, 1], device)
    p = bf(softmax(restore(z)))
    # Use the previous product's actual normalized scores for the PV opening.
    pv_a = to_a(p).view(-1, 8, 128)
    pv_b = v.permute(2, 1, 0).contiguous()

    def arm(passes):
        a, b = pv_a, pv_b
        if passes:
            a, b = transform(a, 8), transform(b, 16)
            if passes == 2:
                a, b = transform(a, 16, 112), transform(b, 8, 112)
            torch.testing.assert_close(
                torch.einsum("mhs,nhs->mhn", a, b), torch.einsum("mhs,nhs->mhn", pv_a, pv_b), rtol=1e-5, atol=2e-6
            )
            a, b = bf(a), bf(b)
        why = []
        y, checks_v, rejects_v, neg_v = packed(a.flatten(1), b.flatten(1), [seed, queries, 128, 2], device, why)
        assert checked + rejected == checks_v + rejects_v == 2 * queries
        return dict(
            profile=device.value,
            seed=seed,
            query_tokens=queries,
            kv_tokens=length,
            pv_signed_hadamard_passes=passes,
            pv_rejection_details=why,
            qk_matching=checked,
            pv_matching=checks_v,
            qk_rejections=rejected,
            pv_rejections=rejects_v,
            missing_window_mismatches=neg + neg_v,
            output_relative_l2=ratio(restore(y), ref),
            plain_fp8_output_relative_l2=ratio(ordinary_out, ref),
            max_absolute_output_error=float((restore(y) - ref).abs().max()),
        )

    return [arm(i) for i in (0, 1, 2)]


if __name__ == "__main__":
    torch.set_num_threads(2)
    results = [
        row
        for dev in (GpuType.B200, GpuType.H100)
        for q in (1, 128)
        for seed in (34, 35, 36)
        for row in simulate(q, seed, dev)
    ]
    print(json.dumps(results, indent=2, allow_nan=False))
