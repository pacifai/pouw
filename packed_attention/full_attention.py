"""Long-context packed QK and PV on the vLLM paged cache.

Each product covers 128 contiguous keys and either one decode query or
up to 128 aligned prefill queries. A group contains every bank for its
query block. Only real causal positions enter the common softmax.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate

import torch

BLOCK = 128
DECODE_LIMIT = 512


def batches(entries, length):
    """Return (coords, input row starts, table rows, prefill, launch size)."""
    groups, starts, table_rows, seen = [], [], [], set()
    live = offset = 0
    prefill = True
    for index, (request, position, count, serial) in enumerate(entries):
        if request in seen or min(request, position, serial) < 0 or count < 1:
            raise ValueError("bad scheduled request")
        seen.add(request)
        prompt = position < length
        if (prompt and position + count > length) or (not prompt and count != 1):
            raise ValueError("unexpected crossover or speculative tokens")
        while count:
            size = min(count, BLOCK - position % BLOCK)
            banks = (position + size + BLOCK - 1) // BLOCK
            limit = 64 if prompt else DECODE_LIMIT
            if banks > limit:
                raise ValueError("KV length exceeds launch domain")
            if live and (prompt != prefill or live + banks > limit):
                yield tuple(groups), tuple(starts), tuple(table_rows), prefill, _pad(live, prefill)
                groups, starts, table_rows, live = [], [], [], 0
            prefill = prompt
            groups.append((request, position, size, 0, banks))
            starts.append(offset)
            table_rows.append(index)
            live += banks
            offset += size
            count -= size
            position += size
    if not live:
        raise ValueError("empty attention step")
    yield tuple(groups), tuple(starts), tuple(table_rows), prefill, _pad(live, prefill)


def _pad(live, prefill):
    # The 512-row A root kernel accepts groups of 16 or 64 matrices.
    # The four-row launch processes 32 matrices per group.
    if prefill:
        return 16 if live <= 16 else 64
    return (live + 31) // 32 * 32


def _padded(x, rows):
    if x.size(0) == rows:
        return x
    return torch.cat((x, x[-1:].expand(rows - x.size(0), *x.shape[1:])))


class Layout:
    """Small once-per-step gather maps reused by all layers."""

    def __init__(self, batch, page_size, device):
        self.coords, starts, table_rows, self.prefill, self.padded = batch
        self.tokens = 128 if self.prefill else 1
        if page_size < 1 or 128 % page_size:
            raise ValueError("expected whole KV cache pages per 128-token bank")
        if self.prefill and self.padded not in (16, 64):
            raise ValueError("bad prefill group size")

        def idx(data):
            return torch.as_tensor(data, device=device, dtype=torch.long)

        self.counts = tuple(item[4] for item in self.coords)
        self.live = sum(self.counts)
        self.width = max(self.counts)
        self.starts = idx(list(accumulate((0, *self.counts[:-1]))))
        self.owner = idx([j for j, n in enumerate(self.counts) for _ in range(n)])
        self.bank = torch.arange(self.live, device=device) - self.starts[self.owner]
        self.real_rows = sum(item[2] for item in self.coords)
        lengths = idx([c[2] for c in self.coords])
        position = idx([c[1] for c in self.coords])
        q = torch.arange(self.tokens, device=device)[None, :]
        within = torch.minimum(q, lengths[:, None] - 1)
        self.query = (idx(starts)[:, None] + within).reshape(-1)
        self.keep = idx([i * self.tokens + j for i, n in enumerate(c[2] for c in self.coords) for j in range(n)])
        self.last = position[:, None] + within
        self.columns = torch.arange(self.width * BLOCK, device=device)
        bank_no = torch.arange(self.width, device=device)[None, :]
        self.rect = (self.starts[:, None] + bank_no).clamp_max(self.live - 1)
        self.present = bank_no < idx(self.counts)[:, None]
        end = position + lengths
        self.valid = (end[self.owner] - self.bank * BLOCK).clamp_max(BLOCK)
        self.table = idx(table_rows)[self.owner, None]
        pages = torch.arange(BLOCK // page_size, device=device)[None, :]
        # No reference to an unallocated page, even in a partial last bank.
        last_page = (self.valid[:, None] - 1) // page_size
        self.pages = self.bank[:, None] * (BLOCK // page_size) + torch.minimum(pages, last_page)
        self.gathered = torch.arange(BLOCK, device=device)[None, :] < self.valid[:, None]

    def read(self, cache, tables):
        # Advanced indexing snapshots physical page ids while vLLM owns the table.
        ids = tables[self.table, self.pages].long().contiguous()
        return ids, _gather(cache, ids)

    def center(self, k):
        # The entire live prefix shares one mean per KV head, never one per bank.
        sums = k.float().masked_fill_(~self.gathered[:, :, None, None], 0.0).sum(1)
        totals = sums[self.rect].masked_fill_(~self.present[:, :, None, None], 0.0).sum(1)
        return totals / (self.last[:, -1] + 1)[:, None, None]

    def probabilities(self, scores):
        expected = (self.live, 32, self.tokens, BLOCK)
        if scores.shape != expected:
            raise ValueError("incomplete QK score grid")
        # Group by request and query block. Mask filler banks and absolute
        # future positions *before* computing a single denominator per query.
        x = scores[self.rect].permute(0, 2, 3, 1, 4).reshape(len(self.coords), 32, self.tokens, -1).float()
        bad = self.columns[None, None, :] > self.last[:, :, None]
        x.mul_(BLOCK**-0.5).masked_fill_(bad[:, None], -torch.inf)
        probs = torch.softmax(x, dim=-1).unflatten(-1, (self.width, BLOCK))
        return probs.permute(0, 3, 1, 2, 4)[self.owner, self.bank]

    def merge(self, values):
        if values.shape != (self.live, 32, self.tokens, BLOCK):
            raise ValueError("incomplete PV grid")
        grouped = values[self.rect].masked_fill_(~self.present[:, :, None, None, None], 0.0)
        merged = grouped.sum(1, dtype=torch.float32).bfloat16()
        rows = merged.transpose(1, 2).contiguous().reshape(-1, 4096)
        return rows.index_select(0, self.keep) if self.real_rows != rows.size(0) else rows


@lru_cache(maxsize=2)
def _plans(entries, length, page_size, device):
    return tuple(Layout(batch, page_size, device) for batch in batches(entries, length))


def _gather(cache, ids):
    # Cache shape [page, KV head, offset, K||V]. vLLM appends only.
    x = cache.index_select(0, ids.reshape(-1))
    return x.transpose(1, 2).reshape(ids.size(0), BLOCK, 8, 256)


def _keys(k, live, mean, pad):
    centered = k.float().sub_(mean[:, None]).bfloat16()
    return torch.where(live[:, :, None, None], centered, pad[None])


def _values(v, live, pad):
    v = torch.where(live[:, :, None, None], v, pad.flip(0)[None])
    rms = v.float().square_().mean(-1)
    scale = rms.clamp_min_(2**-60).log2_().mul_(0.5).round_().clamp_(-30, 30).exp2_()
    return (v / scale.unsqueeze(-1)).bfloat16(), scale


def _pv_inputs(probs, values, scale, basis):
    weighted = probs.unflatten(1, (8, 4)) * scale.transpose(1, 2)[:, :, None, None, :]
    a = weighted.flatten(1, 2).transpose(1, 2).bfloat16().contiguous() @ basis
    b = _value_basis(values, basis)
    return a, b


def _value_basis(values, basis):
    return values.permute(0, 3, 2, 1).contiguous() @ basis


@dataclass
class PVSnapshot:
    """Host copy of per-head bank mass and pre-pack RMS, independent of proof data."""

    coords: tuple
    values: torch.Tensor
    ready: object = None

    @classmethod
    def capture(cls, layout, probs, a):
        # Sum over each bank after global causal softmax. Use the actual
        # value-rescaled, rotated BF16 operand to measure the packing input.
        mass = probs.sum(-1, dtype=torch.float32).transpose(1, 2)
        rms = torch.linalg.vector_norm(a, dim=-1, dtype=torch.float32) * (BLOCK**-0.5)
        values = torch.stack((mass, rms), -1)
        if values.shape != (layout.live, layout.tokens, 32, 2):
            raise ValueError("PV evidence and diagnostics have different geometry")
        if not values.is_cuda:
            return cls(layout.coords, values)
        dest = torch.empty_like(values, device="cpu", pin_memory=True)
        dest.copy_(values, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record()
        return cls(layout.coords, dest, ready)

    def metrics(self, idx, row):
        if not 0 <= idx < self.values.size(0) or row < 0 or row % 4:
            raise ValueError("invalid PV product or packed row")
        # One opening covers all 32 heads of one query, regardless of
        # which half of the output features its 64 columns select.
        token = row // 4
        offset = idx
        for _, pos, count, first, banks in self.coords:
            if offset < banks:
                break
            offset -= banks
        else:
            raise ValueError("PV product missing from launch coordinates")
        if token >= count:
            raise ValueError("PV diagnostic requested a padded query")
        context = pos + token + 1
        bank = first + offset
        live = min(BLOCK, context - bank * BLOCK)
        if live <= 0:
            raise ValueError("PV diagnostic requested a masked bank")
        if self.ready is not None and not self.ready.query():
            raise RuntimeError("read PV diagnostics only after synchronizing the commitment")
        masses, rms = self.values[idx, token].T.tolist()
        if not all(0 <= x <= 1.0001 for x in masses) or not all(0 <= x < math.inf for x in rms):
            raise ValueError("invalid PV diagnostic values")
        mass = sum(masses) / len(masses)
        cv = math.sqrt(sum((x - mass) ** 2 for x in masses) / len(masses)) / mass if mass else 0.0
        return dict(
            bank=bank,
            context=context,
            live_keys=live,
            mass=mass,
            relative_mass=mass * context / live,
            min_mass=min(masses),
            max_mass=max(masses),
            zero_heads=masses.count(0.0),
            mass_cv=cv,
            min_rms=min(rms),
            max_rms=max(rms),
            floor_heads=sum(x < 2**-30 for x in rms),
        )


@lru_cache(maxsize=1)
def _packer():
    from torch.utils.cpp_extension import load_inline

    from .fused_pack import _CPP, _CUDA

    # Each CUDA block operates inside exactly one sequence. Expand only
    # the launch guard, without changing the pre-quantization calculation.
    marker = "q.size(0) <= 64"
    if _CUDA.count(marker) != 1:
        raise RuntimeError("incompatible fused pack source")
    cuda = _CUDA.replace(marker, f"q.size(0) <= {DECODE_LIMIT}")
    digest = sha256((_CPP + cuda).encode()).hexdigest()[:12]
    return load_inline(
        name=f"long_packed_attention_{digest}",
        cpp_sources=_CPP,
        cuda_sources=cuda,
        functions=["fused_pack_cuda"],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90,code=sm_90", "--ftz=false"],
        with_cuda=True,
        verbose=False,
    )


def _pack(a, b):
    return _packer().fused_pack_cuda(a, b, False, False)


def _recover(ready, windows, sa, sb):
    from .fused_projections import _project
    from .hopper import left_projection, segments
    from .request_attention import _correct, fused_recover

    batch, m, _ = ready.x.shape
    if batch <= 64:
        return fused_recover(ready, windows, sa, sb)
    if m != 4 or batch > DECODE_LIMIT or windows.shape != (batch, 8, m, BLOCK):
        raise ValueError("invalid packed decode geometry")
    # Same kernels and BF16 reduction as request_attention.fused_recover.
    # Its public validation caps batch at 64 prefill sequences.
    left = left_projection(ready.x, ready.u, segments(ready.f2))
    right = torch.empty((batch, 8, BLOCK, 64), dtype=torch.bfloat16, device=ready.x.device)
    _project[(2, batch * 8)](
        ready.x,
        ready.y,
        ready.u,
        ready.v,
        ready.f1,
        ready.f2,
        left,
        right,
        m,
        64,
        *ready.f1.stride()[1:],
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    out = torch.empty((batch, 32, 1, BLOCK), device=windows.device, dtype=torch.bfloat16)
    _correct[(1, batch * 8)](
        windows,
        left,
        right,
        ready.alpha.float().reciprocal(),
        ready.gamma.float().reciprocal(),
        sa,
        sb,
        out,
        m,
        16,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out


def _packed(p, a, b, ka):
    """The request_ops.Products.packed path with explicit keys and retained roots."""
    from .gpu_seed import derive_b
    from .hopper import Ready
    from .isolated import device_bytes
    from .request_ops import Record
    from .wgmma import launch

    if ka.shape != (a.size(0), 32) or ka.dtype != torch.uint8:
        raise ValueError("wrong attention key inventory")
    ext = p.ext
    sa, sb, ac, asc, bc, bs = _pack(a, b)
    br, bsr = ext.roots(bc, p.kb), ext.roots(bs, p.kb)
    seed, nb = torch.empty_like(br), torch.empty_like(br)
    derive_b(p.kb, br, bsr, p.pb, seed, nb)
    f1, f2 = ext.factors(nb, 0), ext.factors(nb, 1)
    pa = device_bytes(p.cfg.p_a(ac.size(1)), p.device)
    ar = torch.cat((ext.roots(ac, ka), ext.roots(asc, ka)), 1)
    keys = ext.keys(ka, pa, ar, seed)
    x, u, alpha = ext.noise(ac, asc, keys[:, 32:64].contiguous(), f1, 0)
    y, v, gamma = ext.noise(bc, bs, nb, f2, 1)
    owner = keys[:, 64:].contiguous()
    fp = torch.float8_e4m3fn
    ready = Ready(
        x.view(fp), y.view(fp), u, v, alpha, gamma, f1.view(fp).transpose(1, 2), f2.view(fp).transpose(1, 2), owner
    )
    # Off-diagonal QK banks are fully live. Apply causality using absolute
    # coordinates, never the old local diagonal shortcut.
    windows, total, hashes = launch(ready.x, ready.y, owner, causal_only=False)
    r = Record(ac, asc, owner, hashes, (bc, bs, total))
    r.plane_roots = torch.cat((ar, br, bsr), 1)
    return _recover(ready, windows, sa, sb), r


@dataclass
class Source:
    """Keep the actual A planes. Repack B from immutable already-written slots.

    Page ids and valid lengths refer to the captured step. Later positions on
    a partially filled page are replaced by public padding before processing.
    The runner disallows slot reuse, and every opened plane must match its root.
    """

    cache: torch.Tensor
    pages: torch.Tensor
    valid: torch.Tensor
    pad: torch.Tensor
    basis: torch.Tensor
    owner: torch.Tensor
    mean: torch.Tensor | None
    codes: torch.Tensor
    scales: torch.Tensor
    copied: object
    pv: PVSnapshot | None = None
    rotate: torch.Tensor | None = None

    def pv_metrics(self, idx, row):
        if self.pv is None or self.mean is not None:
            raise ValueError("no PV diagnostics captured for this product")
        return self.pv.metrics(idx, row)

    def __call__(self, indices):
        if not indices or min(indices) < 0 or max(indices) >= self.pages.size(0):
            raise ValueError("bad dynamic product index")
        device = self.pages.device
        index = torch.tensor(indices, device=device, dtype=torch.long)
        live = torch.arange(BLOCK, device=device)[None, :] < self.valid[index, None]
        kv = _gather(self.cache, self.pages[index])
        if self.mean is None:
            v, _ = _values(kv[..., 128:], live, self.pad)
            b = _value_basis(v, self.basis)
            a_index = index
        else:
            a_index = self.owner[index]
            k = kv[..., :128]
            if self.rotate is not None:
                k = k @ self.rotate
            b = _keys(k, live, self.mean[a_index], self.pad)
        # Independent warps encode B. The scratch A never enters the proof.
        scratch = torch.ones((len(indices), 1, 32, BLOCK), dtype=b.dtype, device=device)
        _, _, _, _, bc, bs = _pack(scratch, b)
        if self.copied is not None:
            self.copied.synchronize()
            a_index = a_index.cpu()
        ac = self.codes.index_select(0, a_index).to(device)
        asc = self.scales.index_select(0, a_index).to(device)
        return ac, asc, bc, bs


def _retain(sink, p, i, name, layout, cache, pages, r, mean, pv=None, *, rotate=None):
    if name == "qk":
        # The query is identical across a group's KV banks. Noising keys
        # remain independent, and the root check uses the chosen product.
        ac = r.codes.index_select(0, layout.starts)
        asc = r.scales.index_select(0, layout.starts)
    else:
        ac = r.codes[: layout.live]
        asc = r.scales[: layout.live]
    copied = None
    if layout.prefill and getattr(sink, "offload", False):

        def copy(x):
            host = torch.empty_like(x, device="cpu", pin_memory=True)
            return host.copy_(x, non_blocking=True)

        ac, asc = copy(ac), copy(asc)
        copied = torch.cuda.Event()
        copied.record()
    elif name == "pv":
        # Unlike QK's index_select, these are views into reusable graph storage.
        # Keep the planes alive independently until the window has been opened.
        ac, asc = ac.clone(), asc.clone()
    source = Source(cache, pages, layout.valid, p.pad, p.time, layout.owner, mean, ac, asc, copied, pv, rotate)
    gpu = pages.nbytes + layout.valid.nbytes + layout.owner.nbytes + (mean.nbytes if mean is not None else 0)
    stored = sum(t.untyped_storage().nbytes() for t in (ac, asc))
    sizes = (gpu, stored) if copied is not None else (gpu + stored, 0)
    if pv is not None:
        sizes = (sizes[0], sizes[1] + pv.values.nbytes)
    sink.record(i, name, layout.coords, r, source, retained_bytes=sizes)


def _plain_qk(queries, keys):
    # Group the four queries sharing a KV head into one matrix.
    x = queries.unflatten(2, (8, 4)).permute(0, 2, 3, 1, 4).flatten(2, 3)
    scores = x @ keys.permute(0, 2, 3, 1)
    return scores.unflatten(2, (4, queries.size(1))).flatten(1, 2)


def _plain_pv(probs, values, live):
    # A zero probability cannot mask NaNs in unwritten cache slots.
    v = values.masked_fill(~live[:, :, None, None], 0)
    x = probs.unflatten(1, (8, 4)).flatten(2, 3).bfloat16()
    result = x @ v.transpose(1, 2)
    return result.unflatten(2, (4, probs.size(2))).flatten(1, 2)


def _group(p, i, q, cache, tables, layout, sink, native):
    policy = sink.policy
    qk = policy.enabled("qk", layout.prefill)
    pv = policy.enabled("pv", layout.prefill)
    if not qk and not pv:
        return native
    timing = getattr(sink, "timing", None)
    if timing is not None:
        start = timing.start()
    pages, kv = layout.read(cache, tables)
    live = layout.gathered
    if timing is not None:
        timing.end(sink.kind, "attention_shared", start)
        start = timing.start()
    queries = q.index_select(0, layout.query).reshape(-1, layout.tokens, 32, 128)[layout.owner]
    if qk:
        rotation = p.rotate if policy.raw_cache else None
        k = kv[..., :128]
        if rotation is not None:
            k = k @ rotation
        mean = layout.center(k)
        keys = _keys(k, live, mean[layout.owner], p.pad)
        ka = sink.keys(i, "qk", layout.coords, layout.padded)
        scores, r = p.graphs.attention(_padded(queries, layout.padded), _padded(keys, layout.padded), ka)
        _retain(sink, p, i, "qk", layout, cache, pages, r, mean, rotate=rotation)
        del r, k, keys, ka, mean
    else:
        scores = _plain_qk(queries, kv[..., :128])
    del queries
    if policy.shadow and not pv:
        if timing is not None:
            timing.end(sink.kind, "qk", start)
        return native
    probs = layout.probabilities(scores[: layout.live])
    del scores
    if timing is not None:
        timing.end(sink.kind, "qk", start)
        start = timing.start()
    if pv:
        values, scales = _values(kv[..., 128:], live, p.pad)
        del kv
        a, b = _pv_inputs(probs, values, scales, p.time)
        snapshot = PVSnapshot.capture(layout, probs, a) if getattr(sink, "capture_pv", False) else None
        del probs, values, scales
        ka = sink.keys(i, "pv", layout.coords, layout.padded)
        contributions, r = p.graphs.attention(_padded(a, layout.padded), _padded(b, layout.padded), ka)
        _retain(sink, p, i, "pv", layout, cache, pages, r, None, snapshot)
    else:
        contributions = _plain_pv(probs, kv[..., 128:], live)
    merged = native if policy.shadow else layout.merge(contributions[: layout.live])
    if timing is not None:
        timing.end(sink.kind, "pv", start)
    return merged


def attend(p, i, module, q, k, v, tables, slots, entries, sink, *, native=None):
    """Supply the attention output consumed by vLLM's output projection.

    Passing the native result means vLLM already stored unrotated keys.
    Keep that cache intact and rotate only the keys read for QK proofs.
    """
    timing = getattr(sink, "timing", None)
    if timing is not None:
        start = timing.start()
    cache = module.kv_cache
    if (
        not p.fused_attention
        or p.rotate is None
        or p.time is None
        or cache.ndim != 4
        or cache.size(1) != 8
        or cache.size(3) != 256
        or tables.ndim != 2
        or tables.size(0) < len(entries)
        or any(x.dtype != torch.bfloat16 or x.device != cache.device for x in (q, k, v, cache))
    ):
        raise ValueError("unexpected packed attention configuration")
    rows = sum(n for _, _, n, _ in entries)
    if q.numel() != rows * 4096 or k.numel() != rows * 1024 or v.shape != k.shape or slots.numel() != rows:
        raise ValueError("paged attention inputs do not match schedule")
    policy = sink.policy
    plans = _plans(tuple(map(tuple, entries)), sink.length, cache.size(2), q.device)
    needs_native = policy.shadow or any(
        not (policy.enabled("qk", plan.prefill) or policy.enabled("pv", plan.prefill)) for plan in plans
    )
    if (native is not None) != needs_native:
        raise ValueError("KV cache format inconsistent with attention policy")
    q = q.reshape(rows, 32, 128)
    if native is not None:
        if native.shape != (rows, 4096) or native.dtype != q.dtype or native.device != q.device:
            raise ValueError("unexpected native attention output")
    else:
        k = k.reshape(rows, 8, 128)
        k = k.contiguous() if policy.raw_cache else k @ p.rotate
        v = v.reshape(rows, 8, 128).contiguous()
        module.impl.do_kv_cache_update(module, k, v, cache, slots)
    rotated = (
        q @ p.rotate if not policy.raw_cache or any(policy.enabled("qk", plan.prefill) for plan in plans) else None
    )
    if timing is not None:
        timing.end(sink.kind, "attention_shared", start)
    parts = []
    offset = 0
    for plan in plans:
        queries = rotated if not policy.raw_cache or policy.enabled("qk", plan.prefill) else q
        end = offset + plan.real_rows
        part = native[offset:end] if native is not None else None
        parts.append(_group(p, i, queries, cache, tables, plan, sink, part))
        offset = end
    if timing is not None:
        start = timing.start()
    result = native if policy.shadow else torch.cat(parts, 0)
    if timing is not None:
        timing.end(sink.kind, "attention_shared", start)
    if result.shape != (rows, 4096):
        raise RuntimeError("missing attention rows")
    return result


def warm_attention(p, *, raw_keys=False):
    """Compile both query sizes and the larger decode batch before live jobs."""
    from .gpu_seed import warmup

    warmup()
    for batch, rows in ((16, 128), (32, 1), (96, 1)):
        a = torch.randn((batch, rows, 32, BLOCK), dtype=torch.bfloat16, device=p.device)
        v = torch.randn((batch, BLOCK, 8, BLOCK), dtype=torch.bfloat16, device=p.device)
        index = torch.arange(batch, device=p.device)
        valid = BLOCK - index % 9
        live = torch.arange(BLOCK, device=p.device)[None, :] < valid[:, None]
        b = _value_basis(_values(v, live, p.pad)[0], p.time)
        ka = torch.randint(0, 256, (batch, 32), dtype=torch.uint8, device=p.device)
        output, record = _packed(p, a, b, ka)
        if output.shape != (batch, 32, rows, 128) or record.hashes.shape != (batch, rows, 2, 32):
            raise RuntimeError("wrong attention warmup geometry")
        # A small proof must reproduce the bytes packed at the full launch size.
        cache = torch.cat((v, v), -1).transpose(1, 2).contiguous()
        source = Source(cache, index[:, None], valid, p.pad, p.time, index, None, record.codes, record.scales, None)
        sample = [batch - 1, 0, batch // 2]
        expected = (record.codes, record.scales, *record.other[:2])
        if any(not torch.equal(out, plane[sample]) for out, plane in zip(source(sample), expected, strict=True)):
            raise RuntimeError("PV proof regeneration differs from packed warmup")
        if not raw_keys:
            continue
        # Check that a smaller opening batch reproduces the same rotated K bytes.
        k = _gather(cache, index[:, None])[..., :128] @ p.rotate
        mean = k.float().masked_fill_(~live[:, :, None, None], 0).sum(1) / valid[:, None, None]
        _, _, ac, asc, bc, bs = _pack(a, _keys(k, live, mean, p.pad))
        source = Source(cache, index[:, None], valid, p.pad, p.time, index, mean, ac, asc, None, rotate=p.rotate)
        if any(
            not torch.equal(out, plane[sample]) for out, plane in zip(source(sample), (ac, asc, bc, bs), strict=True)
        ):
            raise RuntimeError("raw-cache QK proof regeneration differs from packed warmup")
