"""A batch of 2,048 independent four-row Pearl statements per model operation."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from blake3 import blake3
from miner_base.protocol import a_keys, commitment_keys, noise_seed_b

from pouw.upstream import CommittedProduct, EncodedMatrix
from pouw.upstream.job_header import JobHeader

from .dense_basis import rotate
from .fold_ab import apply_maps
from .gpu_seed import derive_b
from .hopper import Ready, pack, recover
from .integrated import BATCH, CHUNK, DENSE, EXPECTED, LAYERS, ROWS, TOKENS, VOCAB, diagnostic_job
from .isolated_cuda import extension
from .wgmma import launch

PART = 256
TAGS = {(p.layer, p.name): i for i, p in enumerate(EXPECTED)}


def child(master, tag, slot):
    """A verifier-chosen job per operation, stable request slot and token position."""
    if not (0 <= tag < len(EXPECTED) and 0 <= slot < ROWS):
        raise ValueError("invalid transcript coordinates")
    nonce = blake3(b"pouw/isolated/v1" + master.raw + tag.to_bytes(4, "little") + slot.to_bytes(4, "little")).digest()
    return JobHeader(master.raw[:36] + nonce + master.raw[68:])


def schedule(device, master, key):
    def per_op(tag):
        return b"".join(commitment_keys(child(master, tag, t).raw, key.raw)[0] for t in range(ROWS))

    raw = bytearray(b"".join(per_op(i) for i in range(len(EXPECTED))))
    return torch.frombuffer(raw, dtype=torch.uint8).view(len(EXPECTED), ROWS, 32).to(device)


def encode(x):
    from pearl_gemm import pre_quant

    b, m, k = x.shape
    data = x.reshape(b * m, k).contiguous()
    c = torch.empty_like(data, dtype=torch.int8)
    s = torch.empty((m * b, k // 8), device=x.device, dtype=torch.bfloat16)
    pre_quant(data, c, s)
    return c.view(b, m, k), s.view(b, m, -1)


@lru_cache(maxsize=8)
def device_bytes(data, device):
    return torch.tensor(list(data), dtype=torch.uint8, device=device)


def noisy_a(ext, ac, asc, ka, pa, seed, f, *, save_roots=None):
    roots = torch.cat((ext.roots(ac, ka), ext.roots(asc, ka)), 1)
    if save_roots is not None:
        save_roots.append(roots)
    keys = ext.keys(ka, pa, roots, seed)
    x, u, alpha = ext.noise(ac, asc, keys[:, 32:64].contiguous(), f, 0)
    return x.view(torch.float8_e4m3fn), u, alpha, keys[:, 64:].contiguous()


def dense(block, x, ka):
    p, prep = block.p, block.prepared
    if x.shape != (BATCH, TOKENS, p.k) or x.dtype != torch.bfloat16 or ka.shape != (ROWS, 32):
        raise ValueError("invalid isolated projection")
    buf = prep.buffers
    ext = extension()
    z = rotate(x.reshape(ROWS, p.k), weight=False)
    c, s = encode(z[:, None])
    # Four independent E rows represent a single token. Each row
    # estimates the same output and all four participate in its mean.
    ac, asc = c.expand(-1, 4, -1).contiguous(), s.expand(-1, 4, -1).contiguous()
    f = buf.f1.T.contiguous().view(torch.uint8).unsqueeze(0)
    ax, u, alpha, keys = noisy_a(ext, ac, asc, ka, device_bytes(prep.config.p_a(4), x.device), buf.seed_b_dev, f)
    ax = ax.flatten(0, 1)
    total, hashes = ext.dense(ax, buf.b_prime, keys)
    left = torch.cat((u.flatten(0, 1), ax.bfloat16() @ buf.f2.bfloat16().T), 1)
    total.add_(torch.mm(left, buf.b_peel.T, out_dtype=torch.float32))
    total.mul_(alpha.float().reciprocal().reshape(-1, 1)).mul_(buf.inv_alpha_b.reshape(1, -1))
    out = total.view(ROWS, 4, p.n).mean(1).bfloat16().view(BATCH, TOKENS, p.n)
    if hashes.shape != (ROWS, p.n // 64, 32) or keys.shape != (ROWS, 32):
        raise RuntimeError("incomplete dense transcript")
    return out, (c, s, keys, hashes)


def prefix_indices(device):
    slot = torch.arange(ROWS, device=device)
    t = slot % TOKENS
    cols = torch.arange(TOKENS, device=device)
    return slot // TOKENS, t, cols[None, :] % (t[:, None] + 1), cols[None, :] > t[:, None]


def source(q, k, v):
    # The first step uses raw K. Centering a single row would give a zero row.
    count = torch.arange(1, TOKENS + 1, device=q.device)[None, :, None, None]
    center = k.float().cumsum(1) / count
    center[:, 0] = 0
    scales = v.float().square().mean(-1).clamp_min(2**-60).log2().mul_(0.5).round_().clamp_(-30, 30).exp2_()
    return q, k, center, (v / scales[..., None]).bfloat16(), scales


def public_padding(device):
    # These signs are fixed before any job, request or model is chosen.
    raw = blake3(b"pouw/prefix/masked-columns/v1").digest(128 * 8 * 128)
    bits = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(128, 8, 128)
    return ((bits & 1).float() * 2 - 1).to(device=device, dtype=torch.bfloat16)


def operands(data, idx, part, padding=None):
    q, k, center, v, scales = data
    b, t, col, mask = (z[part] for z in idx)
    # Deterministic cyclic extension from visible keys and values only.
    # Physical columns past t never count towards the workload.
    bank = k[b[:, None], col].float()
    bank.sub_(center[b, t, None])
    bank = bank.bfloat16()
    if padding is not None:
        bank = torch.where(mask[:, :, None, None], padding[None], bank)
    return q[b, t, None], bank, v[b[:, None], col], scales[b[:, None], col], mask


def value_args(scores, values, scales, mask, basis):
    logits = scores.float().mul_(128**-0.5).masked_fill_(mask[:, None, None, :], -torch.inf)
    p = logits.softmax(-1).view(-1, 8, 4, 128)
    a = (p * scales.transpose(1, 2)[:, :, None, :]).flatten(1, 2).unsqueeze(1).bfloat16() @ basis
    b = values.permute(0, 3, 2, 1).contiguous() @ basis
    return a, b


class Isolated:
    def __init__(self, bench, *, fixed_padding=False):
        self.bench = bench
        self.device = bench.model.lm_head.weight.device
        self.key, self.master = diagnostic_job()[1]
        self.idx = prefix_indices(self.device)
        self.padding = public_padding(self.device) if fixed_padding else None
        self.ka = schedule(self.device, self.master, self.key)
        self.kb = device_bytes(self.key.merkle_key, self.device)
        cfg = bench.attention.qk.cfg
        self.pa = device_bytes(cfg.p_a(4), self.device)
        self.pb = device_bytes(cfg.p_b(128), self.device)
        self.basis = bench.attention.basis
        self.ext = extension()

    def packed(self, q, k, ka):
        ext = self.ext
        a, b, sa, sb = pack(q, k)
        ac, asc = encode(a)
        bc, bs = encode(b)
        br, bsr = ext.roots(bc, self.kb), ext.roots(bs, self.kb)
        seed, nb = torch.empty_like(br), torch.empty_like(br)
        derive_b(self.kb, br, bsr, self.pb, seed, nb)
        f1 = ext.factors(nb, 0)
        f2 = ext.factors(nb, 1)
        x, u, alpha, keys = noisy_a(ext, ac, asc, ka, self.pa, seed, f1)
        y, v, gamma = ext.noise(bc, bs, nb, f2, 1)
        fp8 = torch.float8_e4m3fn
        ready = Ready(
            x, y.view(fp8), u, v, alpha, gamma, f1.view(fp8).transpose(1, 2), f2.view(fp8).transpose(1, 2), keys
        )
        windows, total, hashes = launch(x, ready.y, keys)
        output = recover(ready, windows, sa, sb)
        return output, (keys, hashes), (ac, asc, bc, bs, total)

    def attention_part(self, i, data, part):
        q, k, values, scales, mask = operands(data, self.idx, part, self.padding)
        scores, qk, qkp = self.packed(q, k, self.ka[TAGS[i, "qk"], part])
        a, b = value_args(scores, values, scales, mask, self.basis)
        out, pv, pvp = self.packed(a, b, self.ka[TAGS[i, "pv"], part])
        return out.squeeze(2), (qk, pv), (qkp, pvp)

    def attention(self, i, q, k, v):
        data = source(q, k, v)
        out = []
        evidence = [[], []]
        for start in range(0, ROWS, PART):
            y, pair, _ = self.attention_part(i, data, slice(start, start + PART))
            out.append(y)
            for group, prod in zip(evidence, pair, strict=True):
                group.append(prod)
        records = tuple(tuple(torch.cat(t) for t in zip(*group, strict=True)) for group in evidence)
        for keys, hashes in records:
            if keys.shape != (ROWS, 32) or hashes.shape != (ROWS, 1, 2, 32):
                raise RuntimeError("incomplete isolated attention")
        return torch.cat(out).view(BATCH, TOKENS, 4096), records

    def forward(self, ids):
        if ids.shape != (BATCH, TOKENS):
            raise ValueError("expected full prefill")
        proofs = {}
        captures = []

        def project(i, name, x):
            tag = TAGS[i, name]
            out, proof = dense(self.bench.blocks[i, name], x, self.ka[tag])
            if tag != len(proofs):
                raise RuntimeError("missing dense operation")
            proofs[tag] = proof
            return out

        model = self.bench.model.model
        x = model.embed_tokens(ids)
        for i, layer in enumerate(model.layers):
            h = project(i, "qkv", layer.input_layernorm(x))
            q, k, v = (t.unflatten(-1, (-1, 128)) for t in h.split((4096, 1024, 1024), -1))
            q, k = (apply_maps(t.transpose(1, 2), self.bench.fold.table).transpose(1, 2) for t in (q, k))
            captures.append((q, k, v))
            y, pair = self.attention(i, q, k, v)
            for name, proof in zip(("qk", "pv"), pair, strict=True):
                tag = TAGS[i, name]
                if tag != len(proofs):
                    raise RuntimeError("missing attention")
                proofs[tag] = proof
            x = x + project(i, "o", y)
            gate, up = project(i, "gate_up", layer.post_attention_layernorm(x)).chunk(2, -1)
            x = x + project(i, "down", F.silu(gate) * up)
        x = model.norm(x)
        logits = torch.cat([project(j, "head", x) for j in range(0, VOCAB, CHUNK)], -1)
        if (
            len(captures) != LAYERS
            or tuple(proofs) != tuple(range(len(EXPECTED)))
            or logits.shape != (BATCH, TOKENS, VOCAB)
        ):
            raise RuntimeError("incomplete forward")
        return logits, proofs, captures


def cpu_array(x):
    if x.dtype == torch.bfloat16:
        x = x.view(torch.uint16)
    return x.contiguous().cpu().numpy()


def verify_one(master, key, tag, slot, ac, asc, bc, bs, owner, hashes, columns, *, require_win=False):
    header = child(master, tag, slot)
    prod = CommittedProduct(header, (key,), EncodedMatrix(ac, asc), EncodedMatrix(bc, bs))
    cfg = prod._config
    ka, kb = commitment_keys(header.raw, key.raw)
    seed = noise_seed_b(prod._b_tree.commitment.digest, kb, cfg.p_b(len(bc)))
    jackpot = a_keys(prod._a_tree.commitment.digest, seed, ka, cfg.p_a(4)).jackpot_key
    if jackpot != owner.tobytes():
        raise RuntimeError(f"commitment mismatch at {tag}/{slot}")
    bad = []
    for col in columns:
        proof = prod.proof(0, col * 64)
        digest, error = proof.tile_hash(header)
        if error:
            raise RuntimeError(f"replay error at {tag}/{slot}/{col}: {error}")
        if digest is None:
            from pearl_mining import diagnose_jackpot_policy_v4

            reason = diagnose_jackpot_policy_v4(header.upstream(), proof.plain)
            bad.append((tag, slot, col, reason[:170]))
        elif digest != hashes[col].tobytes():
            raise RuntimeError(f"GPU digest mismatch at {tag}/{slot}/{col}")
        elif require_win and not proof.wins(header)[0]:
            raise RuntimeError(f"ticket target mismatch at {tag}/{slot}/{col}")
    return bad


def winner(digests, threshold):
    import secrets

    import numpy as np

    if digests.ndim != 3 or digests.shape[-1] != 32:
        raise ValueError("expected a full grid of hashes")
    words = digests.reshape(-1, 32)
    candidates = np.flatnonzero(words[:, -1] <= threshold[31])
    if candidates.size:
        start = secrets.randbelow(len(candidates))
        bound = int.from_bytes(threshold, "little")
        for i in range(len(candidates)):
            pos = int(candidates[(i + start) % len(candidates)])
            if int.from_bytes(words[pos].tobytes(), "little") <= bound:
                return divmod(pos, digests.shape[1])
    raise RuntimeError("no winning dense tile")


def check_dense(engine, proofs, log):
    from time import perf_counter

    import numpy as np

    start = perf_counter()
    failures = []
    for p in DENSE:
        block = engine.bench.blocks[p.layer, p.name]
        tag = TAGS[p.layer, p.name]
        c, s, key, h = proofs[tag]
        hashes = cpu_array(h)
        slot, col = winner(hashes, block.threshold)
        a, asc = (np.repeat(cpu_array(plane[slot]), 4, axis=0) for plane in (c, s))
        b, bs = (cpu_array(x) for x in (block.prepared.codes, block.prepared.scales))
        bad = verify_one(
            engine.master,
            engine.key,
            tag,
            slot,
            a,
            asc,
            b,
            bs,
            cpu_array(key[slot]),
            hashes[slot],
            [col],
            require_win=True,
        )
        failures.extend(bad)
    result = dict(
        event="isolated_dense",
        opened=len(DENSE),
        rejected=len(failures),
        examples=failures[:4],
        seconds=perf_counter() - start,
    )
    log(result)
    if failures:
        raise RuntimeError("required dense proof rejected")
    return result


def _check_chunk(master, key, tag, start, planes):
    failures = []
    for j, (ac, asc, bc, bs, owner, digests) in enumerate(zip(*planes, strict=True)):
        failures.extend(verify_one(master, key, tag, start + j, ac, asc, bc, bs, owner, digests[0], range(2)))
    return len(planes[0]) * 2, failures


def verify_parts(engine, layer, part, data, proofs, pool):
    from .audit import check_launch

    _, pair, planes = engine.attention_part(layer, data, part)
    pending = []
    for name, (keys, hashes), (ac, asc, bc, bs, total) in zip(("qk", "pv"), pair, planes, strict=True):
        tag = TAGS[layer, name]
        expected = proofs[tag]
        if not torch.equal(keys, expected[0][part]) or not torch.equal(hashes, expected[1][part]):
            raise RuntimeError("reconstructed transcript differs from captured forward")
        check_launch(total, hashes, keys)
        arrays = [cpu_array(x) for x in (ac, asc, bc, bs, keys, hashes)]
        for start in range(0, len(keys), 16):
            block = tuple(a[start : start + 16] for a in arrays)
            pending.append((name, pool.submit(_check_chunk, engine.master, engine.key, tag, part.start + start, block)))
    return pending


def audit_workers():
    import os
    from pathlib import Path

    capacity = len(os.sched_getaffinity(0))
    try:
        quota, period = map(int, Path("/sys/fs/cgroup/cpu.max").read_text().split())
        capacity = min(capacity, quota // period)
    except (ValueError, OSError):
        pass
    return max(1, min(capacity - 1, 28))


def check_all(engine, captures, proofs, log):
    import multiprocessing
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor
    from time import perf_counter

    from .parallel_audit import _initialize_worker

    workers = audit_workers() if engine.padding is not None else 12
    log(dict(event="prefix_workers", workers=workers))
    pool = ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=_initialize_worker
    )
    checked, bad = Counter(), Counter()
    start = perf_counter()
    pending = []
    try:
        for i, inputs in enumerate(captures):
            data = source(*inputs)
            examples = []
            for j in range(0, ROWS, PART):
                part = slice(j, j + PART)
                pending.extend(verify_parts(engine, i, part, data, proofs, pool))
                keep = 0 if j + PART == ROWS else min(2 * workers, len(pending))
                for name, task in pending[: len(pending) - keep]:
                    count, failed = task.result()
                    checked[name] += count
                    bad[name] += len(failed)
                    if len(examples) < 4:
                        examples.extend(failed[: 4 - len(examples)])
                pending = pending[len(pending) - keep :]
            log(
                dict(
                    event="prefix_replay",
                    layer=i,
                    checked=dict(checked),
                    rejected=dict(bad),
                    examples=examples,
                    seconds=perf_counter() - start,
                )
            )
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if pending or checked != {"qk": 131072, "pv": 131072} or sum(bad.values()):
        raise RuntimeError(f"incomplete prefix replay: {checked} rejected {bad}")
    return dict(checked=checked, seconds=perf_counter() - start)
