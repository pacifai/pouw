"""CPU experiment for the pinned Pearl H100/B200 v4 profiles. No remote work accounting."""

import json
import math
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch
from blake3 import blake3
from miner_base.protocol import a_keys, commitment_keys, noise_line_key, noise_seed_b
from pearl_mining import diagnose_jackpot_policy_v4
from vllm_miner import b_prepare_cpu as bp

from pouw.upstream import CommittedProduct, EncodedMatrix
from pouw.upstream.job_header import JobHeader, WeightsKey
from pouw.upstream.proofs import GPU_FORMAT, GpuType


def bf(x):
    return x.bfloat16().float()


def fp8window(a, b, carry=None):
    """Replay four 32-term groups. H100 starts at zero, B200 carries in FP32.

    Truncate to 13 or 25 fractional bits at the largest stored exponent
    and renormalize to 14 or 24 bits. Use FP64 to keep aligned sums exact.
    """
    assert a.shape[1] == b.shape[1] == 128
    a, b = a.numpy(), b.numpy()
    local = np.zeros((len(a), len(b)), dtype=np.float64) if carry is None else carry.double().numpy()
    fractional, retained = (13, 14) if carry is None else (25, 24)
    for j in range(0, 128, 32):
        x, y = a[:, None, j : j + 32], b[None, :, j : j + 32]
        p = x * y
        exponent = np.maximum(-6, np.frexp(x)[1] - 1) + np.maximum(-6, np.frexp(y)[1] - 1)
        high = np.where(p != 0, exponent, -32).max(axis=2)
        high = np.maximum(high, np.where(local != 0, np.frexp(local)[1] - 1, -32))
        unit = np.ldexp(np.ones_like(local), high - fractional)
        total = np.trunc(local / unit) + np.trunc(p / unit[:, :, None]).sum(axis=2)
        extra = np.maximum(0, np.frexp(total)[1] - retained)
        local = np.ldexp(np.trunc(np.ldexp(total, -extra)), extra) * unit
        local[local == 0] = 0
    return torch.from_numpy(local).float()


def ticket(tile, key):
    words = tile.contiguous().numpy().view(np.uint32).reshape(16, 16)
    lanes = np.zeros(16, dtype=np.uint32)
    for column in words.T:
        lanes = lanes * np.uint32(0x9E3779B1) + column
        lanes = (lanes << 13) | (lanes >> 19)
    return blake3(lanes.astype("<u4").tobytes(), key=key).digest()


def prepared(encoded, e, other_basis, basis, arithmetic):
    # Both sides use the same preprocessing arithmetic. The noise addresses
    # and bases have already been selected for the correct operand.
    codes, scales = encoded.planes()
    row = bp._layer_row_scales(codes, scales, arithmetic.delta, None)
    x, _ = bp._native_rows(codes, scales, row, e, other_basis, basis, arithmetic)
    return x.float(), bf(row.beta_b[:, None].float() * e.float()), row.alpha_b[:, None].float()


def packed(a, b, seed, device, diagnostics=None):
    m, k = a.shape
    n = b.shape[0]
    assert m % 4 == n % 64 == 0 and k == b.shape[1] == 1024
    # A permissive diagnostic target. The test compares all 256 hash bits.
    with patch("pouw.upstream.job_header.os.urandom", np.random.default_rng(seed).bytes):
        key = WeightsKey.new(None, 0x207FFFFF, 1_800_000_000)
        header = JobHeader.new(key, 0x207FFFFF, 1_800_000_001)
    ca, cb = EncodedMatrix.encode(a), EncodedMatrix.encode(b)
    product = CommittedProduct(header, (key,), ca, cb, replace(GPU_FORMAT, gpu_type=device))
    ka, kb = commitment_keys(header.raw, key.raw)
    seed_b = noise_seed_b(product._b_tree.commitment.digest, kb, product._config.p_b(n))
    keys = a_keys(product._a_tree.commitment.digest, seed_b, ka, product._config.p_a(m))
    nb = noise_line_key(seed_b)
    f1, f2 = (bp._lines(nb, label, k).T.contiguous() for label in (bp.LABEL_F1, bp.LABEL_F2))
    e1, e2 = bp._lines(keys.noise_line_key, bytes((0, 0)), m), bp._lines(nb, bp.LABEL_E2, n)
    arithmetic = bp.ARITHMETIC[product._config.device]
    x, u, alpha = prepared(ca, e1, f2, f1, arithmetic)
    y, v, gamma = prepared(cb, e2, f1, f2, arithmetic)
    total = torch.zeros(m, n)
    heads = []
    windows = []
    for h in range(8):
        sl = slice(128 * h, 128 * (h + 1))
        xs, ys = x[:, sl], y[:, sl]
        f, g = f1[:, sl].float(), f2[:, sl].float()
        if device == GpuType.H100:
            local = fp8window(xs, ys)
            windows.append(local)
            total += local
        else:
            previous = total
            total = fp8window(xs, ys, previous)
            # Approximate per-head score only. Never re-add these differences
            # to compute a ticket. Hash the original final accumulator.
            local = total - previous
        # CPU model of the segment correction. BF16 projections, FP32 products.
        p = bf(xs @ g.T)
        d = bf(ys @ f.T)
        mid = bf(v @ (g @ f.T) - d)
        correction = u @ mid.T - p @ v.T
        heads.append(bf((local + correction) / (alpha * gamma.T)))
    checked, inadmissible, negatives = 0, 0, 0
    for i, j in product.tile_corners():
        proof = product.proof(i, j)
        digest, reason = proof.tile_hash(header)
        if reason:
            raise RuntimeError(reason)
        if digest is None:
            inadmissible += 1
            if diagnostics is not None:
                report = diagnose_jackpot_policy_v4(header.upstream(), proof.plain)
                diagnostics.append(
                    dict(row=i, col=j, failures=[line.strip() for line in report.splitlines() if ": fail " in line])
                )
            continue
        got = ticket(total[i : i + 4, j : j + 64], keys.jackpot_key)
        if got != digest:
            raise ValueError(f"Different lottery hash at {(i, j)}: {got.hex()} vs {digest.hex()}")
        # Keep the commitments fixed and try omitting individual windows on
        # Hopper, or dropping the final window on Blackwell.
        # This is a regression check on the replay, not a hardness test.
        for missing in range(len(windows)):
            short = torch.zeros(4, 64)
            for h, local in enumerate(windows):
                if h != missing:
                    short += local[i : i + 4, j : j + 64]
            if ticket(short, keys.jackpot_key) == digest:
                raise ValueError(f"Unchanged hash after omitting window {missing}")
            negatives += 1
        if device == GpuType.B200:
            if ticket(previous[i : i + 4, j : j + 64], keys.jackpot_key) == digest:
                raise ValueError("Unchanged hash after dropping final window")
            negatives += 1
        ok, reason = proof.wins(header)
        if not ok:
            raise RuntimeError(reason)
        checked += 1
    if checked == 0:
        raise RuntimeError("No admissible tile")
    return torch.stack(heads, dim=0), checked, inadmissible, negatives


def ratio(x, y):
    return float((x - y).norm() / y.norm())


def evaluate(q_len, length, spread, seed, balance, device):
    torch.manual_seed(seed)
    q = bf(torch.randn(q_len, 8, 4, 128))
    k = bf(torch.randn(length, 8, 128))
    v = bf(torch.randn(length, 8, 128))
    # Inverse head scales keep the clean dot products comparable across cases.
    amp = torch.tensor([1 / spread, 1, 1, 1, 1, 1, 1, spread])
    q *= amp[None, :, None, None]
    k /= amp[None, :, None]
    ref = torch.einsum("thgd,shd->thgs", q, k)
    aq = q.permute(0, 2, 1, 3).contiguous().view(q_len * 4, 8, 128)
    a, b = aq, k

    def scale(x):
        if not balance:
            return torch.ones_like(x[:, :, :1])
        return x.square().mean(-1, keepdim=True).sqrt().log2().round().exp2()

    sa, sb = scale(a), scale(b)
    job_seed = [seed, q_len, length, spread, int(balance)]
    result, checked, inadmissible, negatives = packed((a / sa).flatten(1), (b / sb).flatten(1), job_seed, device)
    result *= sa.transpose(0, 1) * sb.permute(1, 2, 0)
    got = result.reshape(8, q_len, 4, length).transpose(0, 1)
    mask = torch.arange(length) > torch.arange(length - q_len, length)[:, None, None, None]

    def softmax(t):
        return (t / math.sqrt(128)).masked_fill(mask, -math.inf).softmax(-1)

    def readout(t):
        return torch.einsum("thgs,shd->thgd", softmax(t), v)

    def ordinary(z):
        s = z.abs().amax(dim=-1, keepdim=True) / 448
        return (z / s).to(torch.float8_e4m3fn).float() * s

    control = torch.einsum("thgd,shd->thgs", ordinary(q), ordinary(k))
    return dict(
        profile=device.value,
        seed=seed,
        query_tokens=q_len,
        kv_tokens=length,
        spread=spread,
        balance=balance,
        admitted_matching_hashes=checked,
        policy_rejections=inadmissible,
        missing_window_mismatches=negatives,
        score_relative_l2=ratio(got, ref),
        output_relative_l2=ratio(readout(got), readout(ref)),
        plain_fp8_output_relative_l2=ratio(readout(control), readout(ref)),
        worst_kv_group_score_relative_l2=max(ratio(got[:, h], ref[:, h]) for h in range(8)),
        mean_softmax_total_variation=float((softmax(got) - softmax(ref)).abs().sum(-1).mean() / 2),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    results = [
        evaluate(q, n, s, seed, b, dev)
        for dev in (GpuType.B200, GpuType.H100)
        for q, n in [(1, 64), (16, 64), (64, 64), (1, 2048)]
        for seed in (34, 35, 36)
        for s, b in [(1, False), (4, False), (4, True)]
    ]
    print(json.dumps(results, indent=2, allow_nan=False))
