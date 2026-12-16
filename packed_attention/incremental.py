"""Two independent Pearl products, with a sealed prefix and a mutable last page."""

import time
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from .benchmark import readout, softmax
from .device_prep import DevicePrep, Replay, commit, noise
from .gpu_seed import derive_b
from .hopper import (
    Prepared,
    Ready,
    apply_correction,
    left_projection,
    projections,
    quantize,
    right_projection,
    scaled,
    segments,
)

PAGE = 64


@dataclass(frozen=True)
class Prefix:
    center: torch.Tensor
    b: torch.Tensor
    sb: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor
    seed: torch.Tensor
    y: torch.Tensor
    v: torch.Tensor
    gamma: torch.Tensor
    f1: torch.Tensor
    packed_f1: torch.Tensor
    f2: torch.Tensor
    right: torch.Tensor
    inv_b: torch.Tensor

    def snapshot(self):
        return Prefix(*(x.clone() for x in vars(self).values()))

    def copy_from(self, source):
        for dest, src in zip(vars(self).values(), vars(source).values(), strict=True):
            dest.copy_(src)


def seal(pipe, k):
    """Prepare a prefix product under this exact job and prefix geometry."""
    size = len(pipe.lanes)
    if k.shape != (size, pipe.n, 8, 128):
        raise ValueError("wrong prefix shape")
    center = k.float().mean(dim=1, keepdim=True)
    b, sb = scaled((k.float() - center).bfloat16() @ pipe.rotation)
    bc, bs = (x.unflatten(0, (size, pipe.n)) for x in quantize(b.flatten(0, 1)))
    with pipe.fork() as streams:
        for i, buf in enumerate(pipe.lanes):
            with torch.cuda.stream(streams[i % len(streams)]):
                commit(buf, bc[i], bs[i], exact=pipe.exact)
    planes = pipe.planes
    derive_b(
        pipe.buffers.key_b_dev,
        planes["root_codes"],
        planes["root_scales"],
        pipe.pb,
        planes["seed_b_dev"],
        planes["noise_key_b_dev"],
    )
    with pipe.fork() as streams:
        for i, buf in enumerate(pipe.lanes):
            with torch.cuda.stream(streams[i % len(streams)]):
                noise(buf, bc[i], bs[i])

    def stack(name):
        return torch.stack([getattr(buf, name) for buf in pipe.lanes])

    y, v, gamma = stack("b_prime"), -stack("b_peel")[:, :, 32:], stack("alpha_b")
    f1, f2 = stack("f1"), stack("f2")
    right = right_projection(y, v, f1, segments(f2))
    inv_b = gamma.float().reciprocal()[:, None, :] * sb
    return Prefix(
        center, b, sb, bc, bs, planes["seed_b_dev"].clone(), y, v, gamma, f1, stack("f1_hl"), f2, right, inv_b
    )


def prefix_product(pipe, state, q):
    """The query, its noise, the WGMMA product and all digests are always fresh."""
    size = len(pipe.lanes)
    if q.shape != (size, 1, 32, 128):
        raise ValueError("only one decode position supported")
    a, sa = scaled((q @ pipe.rotation).reshape(size, 8, 4, 128).transpose(1, 2))
    ac, asc = (x.unflatten(0, (size, 4)) for x in quantize(a.flatten(0, 1)))
    pairs = []
    with pipe.fork() as streams:
        for i, buf in enumerate(pipe.lanes):
            with torch.cuda.stream(streams[i % len(streams)]):
                saved = SimpleNamespace(
                    key_a_dev=buf.key_a_dev,
                    seed_b_dev=state.seed[i],
                    f1_hl=state.packed_f1[i],
                    f2=state.f2[i],
                )
                pairs.append(pipe.fresh_a(saved, ac[i], asc[i]))
    x, u, alpha, keys = (torch.stack(t) for t in zip(*pairs, strict=True))
    ready = Ready(x, state.y, u, state.v, alpha, state.gamma, state.f1, state.f2, keys)
    planes = [(ac[i], asc[i], state.codes[i], state.scales[i]) for i in range(size)]
    p = Prepared(ready, sa, state.sb, a, state.b, planes)
    local, total, hashes = pipe.core(p)
    left = left_projection(x, u, segments(state.f2))
    inv_a = alpha.float().reciprocal()[:, None, :] * sa
    scores = apply_correction(local, left, state.right, inv_a, state.inv_b)
    return p, scores, total, hashes


def split_product(prefix, tail, state, q, k_tail, v, valid):
    # Join all request streams before beginning the next product.
    old = prefix_product(prefix, state, q)
    # One fixed coordinate shift for the whole row. Softmax is joint, never per page.
    p = tail.batched(q, (k_tail.float() - state.center).bfloat16())
    new = p, *tail.compute(p)
    scores = torch.cat((old[1], new[1]), dim=-1)
    invisible = torch.arange(scores.shape[-1], device=q.device) >= valid
    probs = softmax(scores.masked_fill(invisible, -torch.inf))
    return (old, new), readout(probs, v)


def pad_tail(k, v, n):
    if not n - PAGE < k.shape[1] <= n or k.shape != v.shape or n % PAGE:
        raise ValueError("tail must contain 1 to 64 real positions")
    if k.shape[1] == n:
        return k, v
    # Deterministic raw zeros are committed, but masked and worth zero useful MACs.
    pad = (0, 0, 0, 0, 0, n - k.shape[1])
    return torch.nn.functional.pad(k, pad), torch.nn.functional.pad(v, pad)


class Split:
    """One fixed request batch, layer order, job, and 64-token decode interval."""

    def __init__(self, q, k, v, prefixes, job, *, exact=True):
        size, n = k.shape[:2]
        cut = n - PAGE
        if cut <= 0 or cut % PAGE or not prefixes:
            raise ValueError("nonempty page-aligned prefix required")
        self.prefix = prefix = DevicePrep(cut, q.device, job, size, exact=exact)
        self.tail = tail = DevicePrep(PAGE, q.device, job, size, exact=exact)
        prefix.physical_row_quantum = 8
        tail.center = False
        prefix.diagnose_mismatch = tail.diagnose_mismatch = True
        self.n = n
        self.valid = torch.full((1,), n, dtype=torch.long, device=q.device)
        self.sources = tuple((x, x._version) for x in prefixes)
        prepare = Replay(prefix, (prefixes[0],), True, execute_fn=lambda x: seal(prefix, x))
        torch.cuda.synchronize()
        start = time.monotonic()
        self.states = [prepare(x).snapshot() for x in prefixes]
        torch.cuda.synchronize()
        self.first_build_ms = (time.monotonic() - start) * 1000
        self.cache_bytes = sum(x.nbytes for state in self.states for x in vars(state).values())
        self.rebuild_ms = []
        for _ in range(5):
            start = time.monotonic()
            for state, x in zip(self.states, prefixes, strict=True):
                state.copy_from(prepare(x))
            torch.cuda.synchronize()
            self.rebuild_ms.append((time.monotonic() - start) * 1000)

        def rebuild(q, k, v, valid):
            state = seal(prefix, k[:, :cut])
            return split_product(prefix, tail, state, q, k[:, cut:], v, valid)

        self.cold = Replay(prefix, (q, k, v, self.valid), True, execute_fn=rebuild)
        self.warm = []
        for state in self.states:

            def use(q, k_tail, v, valid, state=state):
                return split_product(prefix, tail, state, q, k_tail, v, valid)

            self.warm.append(Replay(prefix, (q, k[:, cut:], v, self.valid), True, execute_fn=use))

    def run(self, index, q, k, v, *, cached, check=True):
        """Only the benchmark's fixed-input timing loop may omit the prefix equality check."""
        valid = k.shape[1]
        k, v = pad_tail(k, v, self.n)
        self.valid.fill_(valid)
        if not cached:
            return self.cold(q, k, v, self.valid)
        src, version = self.sources[index]
        if src._version != version:
            raise RuntimeError("sealed source mutated")
        if check and not torch.equal(k[:, : self.prefix.n], src):
            raise RuntimeError("cached prefix belongs to a different request")
        return self.warm[index](q, k[:, self.prefix.n :], v, self.valid)


def fused_product(pipe, q, k, v, *, mark=None, **options):
    if mark:
        mark("start")
    p = pipe.batched(q, k, mark=mark)
    return read_prepared(pipe, p, v, mark=mark, **options)


def read_prepared(
    pipe, p, v, *, mark=None, token_major=False, fuse_projections=False, retain_factors=False, correction_stream=None
):
    from .fused_readout import fused_readout

    if correction_stream is not None:
        owner = torch.cuda.current_stream()
        if owner == correction_stream or mark is not None:
            raise ValueError("overlap needs an independent stream and no serial trace")
        # Both consumers depend on completed noising. Fork before enqueuing the core.
        correction_stream.wait_stream(owner)
    local, total, hashes = pipe.core(p)
    if mark:
        mark("wgmma_hash")
    with torch.cuda.stream(correction_stream) if correction_stream is not None else nullcontext():
        if fuse_projections:
            from .fused_projections import fused_projections

            left, right = fused_projections(p.ready)
        else:
            left, right = projections(p.ready)
        if mark:
            mark("projections")
        inv_a = p.ready.alpha.float().reciprocal()[:, None, :] * p.sa
        inv_b = p.ready.gamma.float().reciprocal()[:, None, :] * p.sb
    if correction_stream is not None:
        owner.wait_stream(correction_stream)
    if mark:
        mark("rescaling")
    output = fused_readout(local, left, right, inv_a, inv_b, v, token_major=token_major)
    if mark:
        mark("correction_softmax_pv")
    result = ((p, None, total, hashes),), output
    return (*result, (left, right)) if retain_factors else result
