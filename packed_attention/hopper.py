"""Packed QK experiment. All eight scores come from the kernel being audited."""

import time
from dataclasses import dataclass
from types import SimpleNamespace

import torch


def hadamard_pair(first=111, second=112):
    """Compose two signed 128-point transforms exactly on CPU."""
    h = torch.ones(1, 1)
    for _ in range(7):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))

    def signed(seed):
        s = torch.randint(0, 2, (128, 1), generator=torch.Generator().manual_seed(seed)) * 2 - 1
        return h * s

    rotation = (signed(first) @ signed(second)) / 128
    torch.testing.assert_close(rotation @ rotation.T, torch.eye(128), atol=0, rtol=0)
    torch.testing.assert_close(rotation.bfloat16().float(), rotation, atol=0, rtol=0)
    return rotation


def pack(q, k, balance=True):
    batch, queries, heads, d = q.shape
    length = k.shape[1]
    if (heads, d) != (32, 128) or k.shape != (batch, length, 8, 128):
        raise ValueError("expected Llama GQA with 32 query, 8 KV heads and d=128")
    if length % 64 or not 0 < queries <= length or not batch:
        raise ValueError("use a positive batch and a context divisible by 64")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or k.device != q.device:
        raise ValueError("BF16 inputs on the same device required")
    a = q.reshape(batch, queries, 8, 4, 128).transpose(2, 3).reshape(batch, 4 * queries, 8, 128)

    a, sa = scaled(a, balance)
    b, sb = scaled(k, balance)
    return a, b, sa, sb


def scaled(x, balance=True):
    if not balance:
        return x.flatten(2).contiguous(), None
    exponent = x.float().square().mean(-1).clamp_min(2**-60).log2().mul_(0.5).round_()
    scale = exponent.clamp_(-30, 30).exp2_()
    return (x / scale.unsqueeze(-1)).bfloat16().flatten(2).contiguous(), scale.transpose(1, 2)


def unpack(x):
    batch, h, m, n = x.shape
    return x.view(batch, h, m // 4, 4, n).transpose(2, 3).reshape(batch, 32, m // 4, n)


@dataclass
class Ready:
    x: torch.Tensor
    y: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor
    alpha: torch.Tensor
    gamma: torch.Tensor
    f1: torch.Tensor
    f2: torch.Tensor
    keys: torch.Tensor


def segments(t):
    return t.bfloat16().unflatten(-1, (8, 128)).transpose(1, 2)


def left_projection(x, u, g):
    left = segments(x) @ g.transpose(-1, -2)
    return torch.cat((u[:, None].expand_as(left), left), -1)


def right_projection(y, v, f1, g):
    f = segments(f1).transpose(-1, -2)
    v = v[:, None]
    d = segments(y) @ f
    gram = g @ f
    mid = v @ gram - d
    return torch.cat((mid, -v.expand_as(mid)), -1)


def projections(p):
    g = segments(p.f2)
    return left_projection(p.x, p.u, g), right_projection(p.y, p.v, p.f1, g)


def recover(p, local, sa, sb):
    left, right = projections(p)
    inv_a = p.alpha.float().reciprocal()[:, None, :]
    inv_b = p.gamma.float().reciprocal()[:, None, :]
    if sa is not None:
        inv_a, inv_b = inv_a * sa, inv_b * sb
    return apply_correction(local, left, right, inv_a, inv_b)


def apply_correction(local, left, right, inv_a, inv_b):
    batch, h, rows, cols = local.shape
    correction = (
        torch.bmm(left.flatten(0, 1), right.flatten(0, 1).transpose(1, 2), out_dtype=torch.float32)
        if local.is_cuda
        else torch.bmm(left.flatten(0, 1).float(), right.flatten(0, 1).transpose(1, 2).float())
    )
    raw = local + correction.view(batch, h, rows, cols)
    return unpack((raw * inv_a.unsqueeze(-1) * inv_b.unsqueeze(-2)).bfloat16())


def quantize(x):
    from pearl_gemm import pre_quant

    codes = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty((x.shape[0], 128), dtype=torch.bfloat16, device=x.device)
    pre_quant(x, codes, scales)
    return codes, scales


@dataclass
class Prepared:
    ready: Ready
    sa: torch.Tensor | None
    sb: torch.Tensor | None
    a: torch.Tensor | None
    b: torch.Tensor | None
    proofs: list


class Pipeline:
    """Independent commitments for each sequence. B prep is fresh on every invocation."""

    # Historical host preparation remains the control. DevicePrep opts into
    # the verifier's integer-frame statistics for both operands.
    exact = False

    def __init__(self, n, device, balance=True, rotate=False, *, job=None, center=False):
        from vllm_miner.runtime import apply_cutlass_46_compat

        apply_cutlass_46_compat()
        from miner_base.protocol import Device, commitment_keys
        from pearl_gemm import NoisyQuantConfig, TensorHashConfig
        from vllm_miner.mining_config import mining_configuration
        from vllm_miner.state import _allocate_buffers

        from pouw.upstream.job_header import JobHeader, WeightsKey

        if torch.cuda.get_device_capability(device) != (9, 0):
            raise RuntimeError("SM90 is required")
        self.cfg = mining_configuration(1024, n, device=Device.HOPPER)
        if (self.cfg.tile_rows, self.cfg.tile_cols, self.cfg.rank) != (4, 64, 32):
            raise RuntimeError("unexpected commitment geometry")
        self.n = n
        self.balance = balance
        self.center = center
        self.physical_row_quantum = 64
        self.rotation = None
        if rotate:
            self.rotation = hadamard_pair().to(device=device, dtype=torch.bfloat16)
        self.buffers = _allocate_buffers(n, 1024, device)
        self.nc = NoisyQuantConfig(noise_rows=16)
        self.tc = TensorHashConfig(chunk_size=1024)
        # A diagnostic job is reused only to time the identical inputs in each repeat.
        if job is None:
            self.key = WeightsKey.new(None, 0x207FFFFF, time.time())
            self.header = JobHeader.new(self.key, 0x207FFFFF, time.time())
        else:
            self.key, self.header = job
        self.keys = commitment_keys(self.header.raw, self.key.raw)

    def one(self, a, b):
        from vllm_miner.job_prep import _prepare_b_on_gpu

        buf = self.buffers
        m, _ = a.shape
        if b.shape != (self.n, 1024) or (m != 4 and m % 16):
            raise ValueError("expected one decode token or a multiple of four prefill tokens")
        bc, bs = quantize(b)
        _prepare_b_on_gpu(SimpleNamespace(weight=bc, weight_scale=bs), *self.keys, self.cfg.p_b(self.n), buf)
        ac, asc = quantize(a)
        return self.finish(buf, ac, asc, bc, bs)

    def fresh_a(self, buf, ac, asc, *, mark=None):
        from pearl_gemm import tensor_hash_plus_stats, tensor_hash_workspace_bytes

        m = ac.shape[0]

        def zeros(size, dtype=torch.uint8):
            return torch.zeros(size, device=ac.device, dtype=dtype)

        stats, keys = zeros(m * 4, torch.float32), zeros(96)
        tensor_hash_plus_stats(
            ac,
            asc,
            buf.key_a_dev,
            buf.seed_b_dev,
            zeros(32),
            zeros(32),
            zeros(tensor_hash_workspace_bytes(m, 1024, self.tc)),
            keys,
            stats,
            p_a=self.cfg.p_a(m),
            config=self.tc,
        )
        if mark:
            mark("lane0_a_commit")
        if self.exact:
            from .exact_stats import exact_stats

            exact_stats(ac, asc, stats)
        if mark:
            mark("lane0_a_stats")
        return self.noise_a(buf, ac, asc, keys, stats)

    def noise_a(self, buf, ac, asc, keys, stats):
        from pearl_gemm import noisy_quant

        m = ac.shape[0]

        def zeros(size, dtype=torch.uint8):
            return torch.zeros(size, device=ac.device, dtype=dtype)

        # Commit only the four real rows for decode. Scratch rows serve the
        # 16-row noising instruction and never enter any opening or score.
        rows = max(16, m)
        if m == 4:
            codes, scales, stats = ac.repeat(4, 1), asc.repeat(4, 1), stats.repeat(4)
        else:
            codes, scales = ac, asc
        alpha = zeros(rows, torch.bfloat16)
        x = zeros((rows, 1024), torch.float8_e4m3fn)
        peel = zeros((rows, 64), torch.bfloat16)
        noisy_quant(
            codes,
            scales,
            keys[32:64],
            stats,
            buf.f1_hl,
            buf.f2,
            alpha,
            torch.empty_like(alpha),
            zeros((rows, 32), x.dtype),
            x,
            peel,
            config=self.nc,
        )
        return x[:m], peel[:m, :32], alpha[:m], keys[64:96]

    def finish(self, buf, ac, asc, bc, bs, *, mark=None):
        x, u, alpha, key = self.fresh_a(buf, ac, asc, mark=mark)
        if mark:
            mark("lane0_a_noise")
        operands = (
            x,
            buf.b_prime.clone(),
            u,
            -buf.b_peel[:, 32:],
            alpha,
            buf.alpha_b.clone(),
            buf.f1.clone(),
            buf.f2.clone(),
            key,
        )
        return operands, (ac, asc, bc, bs)

    def transform(self, q, k, *, mark=None):
        self.physical_row_quantum = 8 if q.shape[1] == 1 else 64
        if self.center:
            # Same key shift for every column leaves exact row softmax unchanged.
            k = (k.float() - k.float().mean(dim=1, keepdim=True)).bfloat16()
        if mark:
            mark("center")
        if self.rotation is not None:
            q, k = q @ self.rotation, k @ self.rotation
        if mark:
            mark("rotate")
        return pack(q, k, self.balance)

    def prepare(self, q, k):
        a, b, sa, sb = self.transform(q, k)
        pairs = [self.one(ai, bi) for ai, bi in zip(a.unbind(), b.unbind(), strict=True)]
        ready = Ready(*(torch.stack(t) for t in zip(*(s for s, _ in pairs), strict=True)))
        return Prepared(ready, sa, sb, a, b, [planes for _, planes in pairs])

    @staticmethod
    def core(p):
        from packed_attention.wgmma import launch

        return launch(p.ready.x, p.ready.y, p.ready.keys)

    def compute(self, p):
        windows, total, hashes = self.core(p)
        return recover(p.ready, windows, p.sa, p.sb), total, hashes

    def __call__(self, q, k):
        return self.compute(self.prepare(q, k))
