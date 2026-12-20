"""Per-request Pearl products for a synchronous, fixed-shape vLLM batch."""

from dataclasses import dataclass
from functools import lru_cache

import torch
from miner_base.protocol import commitment_keys

from .benchmark import softmax
from .dense_basis import rotate
from .gpu_seed import derive_b
from .hopper import Ready, hadamard_pair, pack, recover
from .integrated import BATCH, CHUNK, DENSE, EXPECTED, LAYERS, TOKENS, VOCAB, Dense, diagnostic_job
from .isolated import TAGS, child, device_bytes, encode, noisy_a, public_padding
from .packed_pv import balance_time
from .request_cuda import extension
from .wgmma import launch

DECODE = 8
B = BATCH
STEPS = DECODE + 1
NAMES = {"qk", "pv"}
ROTATIONS = {
    "all": frozenset({"qkv", "o", "gate_up", "down", "head"} | NAMES),
    "down": frozenset({"down"}),
    "down_attention": frozenset({"down"} | NAMES),
}


def coords(step, lane, request):
    if not (0 <= step < STEPS and lane in range(1 + int(step > 0)) and 0 <= request < B):
        raise ValueError("invalid request coordinates")
    return (step * 2 + lane) * B + request


@lru_cache
def plan(step, dense_only=False):
    if step not in range(STEPS):
        raise ValueError("step outside request")
    return tuple(
        (tag, lane)
        for tag, p in enumerate(EXPECTED)
        if not dense_only or p.name not in NAMES
        for lane in range(2 if step and p.name in NAMES else 1)
    )


def counts(step):
    tokens = 1 if step else TOKENS
    n = (TOKENS + step) if step else TOKENS * (TOKENS + 1) // 2
    dense = sum(p.k * p.n for p in DENSE if p.name != "head") * B * tokens
    head = B * VOCAB * 4096
    att = B * LAYERS * 4096 * n
    return dict(projections=dense, head=head, qk=att, pv=att)


@dataclass
class Record:
    codes: torch.Tensor
    scales: torch.Tensor
    owners: torch.Tensor
    hashes: torch.Tensor
    other: tuple | None = None


def guard(step, records, dense_only=False):
    if tuple(records) != plan(step, dense_only):
        raise RuntimeError("missing, reordered or extra multiplication")
    for (tag, lane), r in records.items():
        p = EXPECTED[tag]
        att = p.name in NAMES
        m = 4 if step or p.name == "head" else (512 if att else 128)
        if (
            r.owners.shape != (B, 32)
            or r.hashes.shape != (B, m // 4, p.n // 64, 32)
            or r.codes.shape != (B, m, p.k)
            or r.scales.shape != (B, m, p.k // 8)
            or att != (r.other is not None)
        ):
            raise RuntimeError(f"incomplete {p} record, step {step}, lane {lane}")
        if att and tuple(t.shape for t in r.other) != ((B, 128, 1024), (B, 128, 128), (B, m, 128)):
            raise RuntimeError("bad dynamic operand or tile layout")
    return {k: v for k, v in counts(step).items() if not dense_only or k not in NAMES}


def spread_channels(n, device):
    # Interleave output channels across heads. A stride coprime to 6144
    # visits every QKV channel once and spreads 64 neighbours across heads.
    if n != 6144:
        raise ValueError("expected fused Llama QKV")
    order = (torch.arange(n, device=device) * 97) % n
    return order, torch.argsort(order)


def banks(step, k, v, padding):
    # Prefill uses one 128-token block. Decode uses even and odd positions
    # for similarly sized blocks. The center and softmax span both blocks.
    length = TOKENS + step
    if k.shape != v.shape or k.shape != (B, length, 8, 128):
        raise ValueError("wrong live context")
    c = (k.float() - k.float().mean(1, keepdim=True)).bfloat16()
    parts = 2 if step else 1
    for lane in range(parts):
        keys = c[:, lane::parts]
        values = v[:, lane::parts]
        n = keys.size(1)
        if n < TOKENS:
            keys = torch.cat((keys, padding[None, n:].expand(B, -1, -1, -1)), dim=1)
            # Every unused probability is exactly zero before the basis change.
            # Give the unoccupied slots a fixed unit-RMS value independent of
            # any input, using the opposite key columns in reverse order.
            values = torch.cat((values, padding[: TOKENS - n].flip(0)[None].expand(B, -1, -1, -1)), 1)
        yield keys, values, n


def balanced_inputs(probs, values):
    if probs.size(-1) > 128 or probs.size(-2) not in (1, 128):
        raise ValueError("wrong probability geometry")
    p = torch.nn.functional.pad(probs, (0, TOKENS - probs.size(-1)))
    p, v = balance_time(p, values)
    return p.transpose(1, 2), v.permute(0, 3, 2, 1)


def value_inputs(pieces, parts, basis):
    pairs = [balanced_inputs(p, v) for p, (_, v, _) in zip(pieces, parts, strict=True)]
    if len(pairs) not in (1, 2):
        raise ValueError("expected one prefill bank or two decode banks")
    if basis is None:
        return [(a.bfloat16().contiguous(), b.bfloat16().contiguous()) for a, b in pairs]
    if len(pairs) == 2:
        # Mix even and reversed odd positions before the 128-point rotation.
        # (P0+P1)(V0+V1)^T + (P0-P1)(V0-V1)^T = 2(P0 V0^T + P1 V1^T).
        (a, b), (c, d) = pairs
        c, d = c.flip(-1), d.float().flip(-1)
        b = b.float()
        pairs = [(a + c, b + d), (a - c, b - d)]
    return [(a.bfloat16().contiguous() @ basis, b.bfloat16().contiguous() @ basis) for a, b in pairs]


def merge_banks(out, basis):
    if len(out) == 1:
        return out[0]
    if len(out) != 2:
        raise ValueError("expected two decode banks")
    total = out[0].float() + out[1].float()
    return (total if basis is None else total * 0.5).bfloat16()


def canonical_weights(ext, prep):
    """Compare all static B rows to the integer-grid noising path and repair the peel in lockstep."""
    buf = prep.buffers
    f2 = buf.f2.T.contiguous().view(torch.uint8).unsqueeze(0)
    codes, v, alpha = ext.noise(prep.codes[None], prep.scales[None], buf.noise_key_b_dev[None], f2, 1)
    prime = codes[0].view(torch.float8_e4m3fn)
    v = v[0]
    mismatch = (codes[0].view(torch.uint8) != buf.b_prime.view(torch.uint8)).any(-1)
    mismatch |= (alpha[0] != buf.alpha_b) | (v != -buf.b_peel[:, 32:]).any(-1)
    rows = mismatch.nonzero().flatten()
    if rows.numel():
        a = buf.f1.float().T
        gram = buf.f2.float() @ a
        y = prime.view(torch.uint8)[rows].view(torch.float8_e4m3fn)
        mid = v[rows].float() @ gram - y.float() @ a
        buf.b_prime.view(torch.uint8)[rows] = y.view(torch.uint8)
        buf.b_peel[rows] = torch.cat((mid.bfloat16(), -v[rows]), 1)
        buf.inv_alpha_b[rows] = alpha[0, rows].float().reciprocal()
    return rows.tolist()


class Products:
    mark = None
    dense_only = False
    dense_gemm = None
    fused_attention = False
    check_kernels = False

    def __init__(self, model, log, *, rotation="all", include_head=True):
        rotated = ROTATIONS[rotation]
        if {p.name for p in EXPECTED} != ROTATIONS["all"]:
            raise RuntimeError("unknown multiplication type")
        self.ext = extension()
        self.multiply = self.ext.dense
        self.device = model.lm_head.weight.device
        job, (self.key, self.master) = diagnostic_job()
        # One fixed verifier job for comparison, independent request and operation keys.
        data = bytearray()
        self.keys = {}
        for t in range(STEPS):
            for tag, lane in plan(t):
                self.keys[t, tag, lane] = len(data) // (32 * B)
                for j in range(B):
                    h = child(self.master, tag, coords(t, lane, j))
                    data.extend(commitment_keys(h.raw, self.key.raw)[0])
        self.ka = torch.frombuffer(data, dtype=torch.uint8).view(-1, B, 32).to(self.device)
        self.kb = device_bytes(self.key.merkle_key, self.device)
        self.rotate = hadamard_pair().to(self.device, dtype=torch.bfloat16) if "qk" in rotated else None
        self.time = hadamard_pair(211, 212).to(self.device, dtype=torch.bfloat16) if "pv" in rotated else None
        self.pad = public_padding(self.device)
        order, self.restore_qkv = spread_channels(6144, self.device)
        from miner_base.protocol import Device
        from vllm_miner.mining_config import mining_configuration

        self.cfg = mining_configuration(1024, 128, device=Device.HOPPER)
        self.pb = device_bytes(self.cfg.p_b(128), self.device)
        self.blocks = {}
        self.differences = {}
        self.modules = {}
        if len(model.model.layers) != LAYERS or model.lm_head.weight.shape != (VOCAB, 4096):
            raise RuntimeError("expected Llama 3.1 8B, single device, full vocabulary")
        for p in DENSE:
            if p.name == "head":
                if not include_head:
                    continue
                w = model.lm_head.weight[p.layer : p.layer + CHUNK]
            else:
                layer = model.model.layers[p.layer]
                mod = dict(
                    qkv=layer.self_attn.qkv_proj,
                    o=layer.self_attn.o_proj,
                    gate_up=layer.mlp.gate_up_proj,
                    down=layer.mlp.down_proj,
                )[p.name]
                if getattr(mod, "bias", None) is not None:
                    raise ValueError("expected bias-free dense projections")
                self.modules[p.layer, p.name] = mod
                w = mod.weight
                if p.name == "qkv":
                    w = w.index_select(0, order)
            tag = TAGS[p.layer, p.name]
            self.blocks[tag] = Dense(p, w.detach(), job, tag, rotate_dense=p.name in rotated)
            different = canonical_weights(self.ext, self.blocks[tag].prepared)
            if different:
                self.differences[tag] = sorted({row // 64 for row in different})
                log(dict(event="integer_weights", tag=tag, name=p.name, count=len(different), first=different[:4]))
            if (len(self.blocks) % 32) == 0:
                log(dict(event="prepared", blocks=len(self.blocks)))
        self.records = None
        torch.cuda.synchronize()
        log(
            dict(event="ready", blocks=len(self.blocks), job_count=len(data) // 32, bytes=torch.cuda.memory_allocated())
        )

    def start(self, step):
        if self.records is not None:
            raise RuntimeError("pending request group")
        self.step = step
        self.records = {}

    def finish(self):
        record = self.records
        guard(self.step, record, self.dense_only)
        self.records = None
        return record

    def own(self, tag, lane=0):
        at = len(self.records)
        expected = plan(self.step, self.dense_only)
        if at >= len(expected) or expected[at] != (tag, lane):
            raise RuntimeError(f"unexpected product {self.step=} {tag=} {lane=} {at=}")
        return self.ka[self.keys[self.step, tag, lane]]

    def project(self, i, name, x, *, batch=B, owner_keys=None):
        mark = self.mark
        if mark:
            mark(name, "start")
        tag = TAGS[i, name]
        ka = self.own(tag) if owner_keys is None else owner_keys
        block = self.blocks[tag]
        p, prep = block.p, block.prepared
        buf = prep.buffers
        t = 1 if self.step or name == "head" else TOKENS
        fast_input = getattr(self, "fast_input", None) if t == 128 else None
        if (fast_input is None and x.shape != (batch * t, p.k)) or x.dtype != torch.bfloat16:
            raise RuntimeError(f"wrong activation {p} {x.shape} {x.dtype}")
        m = max(4, t)
        operand = x.contiguous()
        if fast_input is not None:
            if not block.rotate_dense or x.size(1) != p.k:
                raise RuntimeError("invalid rotation")
            operand = fast_input(operand)
            if operand.shape != (batch * t, p.k):
                raise RuntimeError("rotation changed shape")
        elif block.rotate_dense:
            operand = rotate(operand, weight=False)
        if mark:
            mark(name, "rotate")
        c, s = encode(operand.view(batch, t, p.k))
        if t == 1:
            c, s = c.expand(-1, m, -1).contiguous(), s.expand(-1, m, -1).contiguous()
        f = buf.f1.T.contiguous().view(torch.uint8).unsqueeze(0)
        if mark:
            mark(name, "rotate_encode")
        a_roots = []
        ax, u, alpha, keys = noisy_a(
            self.ext, c, s, ka, device_bytes(prep.config.p_a(m), self.device), buf.seed_b_dev, f, save_roots=a_roots
        )
        ax = ax.flatten(0, 1)
        if mark:
            mark(name, "commit_noise")
        if self.dense_gemm is None or self.check_kernels:
            raw, ref_hashes = self.multiply(ax, buf.b_prime, keys)
            if mark:
                mark(name, "multiply_hash")
        left = torch.cat((u.flatten(0, 1), ax.bfloat16() @ buf.f2.bfloat16().T), 1)
        if self.dense_gemm is None or self.check_kernels:
            raw.add_(torch.mm(left, buf.b_peel.T, out_dtype=torch.float32))
            if mark:
                mark(name, "correction")
            raw.mul_(alpha.float().reciprocal().reshape(-1, 1)).mul_(buf.inv_alpha_b.reshape(1, -1))
        if mark:
            mark(name, "left")
        if self.dense_gemm is not None:
            total, hashes = self.dense_gemm(ax, buf.b_prime, left, buf.b_peel, alpha.reshape(-1), buf.inv_alpha_b, keys)
            if self.check_kernels:
                check_same(hashes, ref_hashes, (i, name, self.step, "hash"))
                check_same(total, raw.to(total.dtype), (i, name, self.step, "dense"))
        else:
            total, hashes = raw, ref_hashes
        if mark:
            mark(name, "fused_gemm")
        self.records[tag, 0] = Record(c, s, keys, hashes.view(batch, m // 4, p.n // 64, 32))
        self.records[tag, 0].a_roots = a_roots[0]
        if t == 1:
            total = total.view(batch, 4, p.n).mean(1)
        out = total.bfloat16()
        if name == "qkv" and fast_input is None:
            out = out.index_select(1, self.restore_qkv)
        if mark:
            mark(name, "rescale")
        return out

    def packed(self, i, name, lane, a, b):
        mark = self.mark
        if mark:
            mark(name, "start")
        tag = TAGS[i, name]
        ka = self.own(tag, lane)
        ext = self.ext
        if self.fused_attention:
            from .fused_pack import prepare

            _, _, sa, sb, ac, asc, bc, bs = prepare(a, b, retain_packed=False, allow_decode=True)
            if self.check_kernels:
                x0, y0, sa0, sb0 = pack(a, b)
                for z, ref, label in zip(
                    (sa, sb, ac, asc, bc, bs),
                    (sa0, sb0, *encode(x0), *encode(y0)),
                    ("sa", "sb", "ac", "asc", "bc", "bs"),
                    strict=True,
                ):
                    check_same(z, ref, (i, name, self.step, lane, label))
        else:
            a, b, sa, sb = pack(a, b)
            ac, asc = encode(a)
            bc, bs = encode(b)
        if mark:
            mark(name, "pack_encode")
        br, bsr = ext.roots(bc, self.kb), ext.roots(bs, self.kb)
        seed, nb = torch.empty_like(br), torch.empty_like(br)
        derive_b(self.kb, br, bsr, self.pb, seed, nb)
        f1, f2 = ext.factors(nb, 0), ext.factors(nb, 1)
        pa = device_bytes(self.cfg.p_a(ac.size(1)), self.device)
        if mark:
            mark(name, "right_commit_factors")
        x, u, alpha, keys = noisy_a(ext, ac, asc, ka, pa, seed, f1)
        y, v, gamma = ext.noise(bc, bs, nb, f2, 1)
        fp = torch.float8_e4m3fn
        ready = Ready(x, y.view(fp), u, v, alpha, gamma, f1.view(fp).transpose(1, 2), f2.view(fp).transpose(1, 2), keys)
        if mark:
            mark(name, "left_commit_noise")
        windows, total, hashes = launch(x, ready.y, keys, causal_only=(name == "qk" and self.step == 0))
        if mark:
            mark(name, "multiply_hash")
        self.records[tag, lane] = Record(ac, asc, keys, hashes, (bc, bs, total))
        if self.fused_attention:
            from .request_attention import fused_recover

            out = fused_recover(ready, windows, sa, sb)
            if self.check_kernels:
                check_same(out, recover(ready, windows, sa, sb), (i, name, self.step, lane, "recover"))
        else:
            out = recover(ready, windows, sa, sb)
        if mark:
            mark(name, "correction")
        return out

    def attention(self, i, module, q, k, v, tables, slots):
        mark = self.mark
        if mark:
            mark("attention", "start")
        cache = module.kv_cache
        t = 1 if self.step else TOKENS
        length = TOKENS + self.step
        if cache.ndim != 4 or cache.size(1) != 8 or cache.size(3) != 256 or cache.dtype != torch.bfloat16:
            raise RuntimeError(f"unexpected vLLM KV cache {cache.shape}, {cache.dtype}")
        q = q.view(B, t, 32, 128)
        k = k.view(B * t, 8, 128)
        if self.rotate is not None:
            q, k = q @ self.rotate, k @ self.rotate
        else:
            k = k.contiguous()
        # Update the engine-owned paged KV cache at its scheduled locations.
        module.impl.do_kv_cache_update(module, k, v.view(B * t, 8, 128).contiguous(), cache, slots)
        block = cache.size(2)
        ids = tables[:B, : (length + block - 1) // block].long()
        kv = cache[ids].transpose(2, 3).flatten(1, 2)[:, :length]
        k, v = kv.split(128, -1)
        parts = list(banks(self.step, k, v, self.pad))
        if mark:
            mark("attention", "rotate_cache_center")
        logits = [self.packed(i, "qk", j, q, keys)[..., :n] for j, (keys, _, n) in enumerate(parts)]
        if mark:
            mark("attention", "start")
        probs = softmax(torch.cat(logits, -1))
        pieces = probs.split([n for _, _, n in parts], -1)
        pairs = value_inputs(pieces, parts, self.time)
        if mark:
            mark("attention", "softmax_balance_rotate")
        out = [self.packed(i, "pv", j, a, b) for j, (a, b) in enumerate(pairs)]
        if mark:
            mark("attention", "start")
        result = merge_banks(out, self.time)
        merged = result.transpose(1, 2).contiguous().reshape(B * t, 4096)
        if mark:
            mark("attention", "merge")
        return merged


def check_same(value, ref, where):
    if value.dtype != ref.dtype or value.shape != ref.shape:
        raise RuntimeError(f"layout mismatch at {where}")
    a = value.contiguous().view(torch.uint8)
    b = ref.contiguous().view(torch.uint8)
    if not torch.equal(a, b):
        raise RuntimeError(f"kernel mismatch at {where}, differing bytes {int((a != b).sum())}")
