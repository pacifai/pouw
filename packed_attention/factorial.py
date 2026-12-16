"""Batch-16 comparison of four independent prefill changes."""

import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

from .graph_io import GraphVariant
from .optimized import OptimizedPrep
from .prep_ab import compare_prepared, same


def build_extensions():
    """Build independent extensions before the mandatory GPU checks."""
    from torch.utils import cpp_extension  # noqa: F401

    from . import batch_commit, batch_noise, exact_stats, fused_pack, gpu_seed, wgmma

    modules = (wgmma, fused_pack, batch_commit, batch_noise, exact_stats, gpu_seed)
    # Each module builds two large translation units. Scale up only when
    # the pod has explicit CPU and memory allocations for concurrent builds.
    workers = 2
    try:
        root = Path("/sys/fs/cgroup")
        capacity = int((root / "memory.max").read_text())
        quota, period = map(int, (root / "cpu.max").read_text().split())
        if capacity >= 96 * 2**30 and quota >= 16 * period:
            workers = 6
    except (ValueError, OSError):
        pass
    workers = int(os.environ.get("PACKED_BUILD_WORKERS", workers))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        builds = [pool.submit(m._extension) for m in modules]
        for build in builds:
            build.result()


@dataclass(frozen=True)
class FactorialVariant(GraphVariant):
    direct_inputs: bool = True
    direct_output: bool = True
    fuse_projections: bool = True
    overlap: bool = False
    center: bool = False
    lean: bool = False
    causal: bool = False


def variants():
    for mask in range(16):
        enabled = {name: True for i, name in enumerate(("overlap", "center", "lean", "causal")) if mask & (1 << i)}
        yield FactorialVariant("_".join(enabled) or "previous", **enabled)


def balanced_orders(names):
    """Even Williams design. Balance both position and immediate predecessor."""
    n = len(names)
    if n % 2 or n != len(set(names)):
        raise ValueError("expected an even number of distinct methods")
    rng = random.Random(20261216)
    first = [(-i // 2 if i % 2 == 0 else (i + 1) // 2) for i in range(n)]
    orders = []
    for _ in range(3):
        labels = rng.sample(names, n)
        for delta in rng.sample(range(n), n):
            orders.append([labels[(k + delta) % n] for k in first])
    return orders


def graph_times(arms):
    """Replay real layer inputs without model dispatch. Report per-call GPU time."""
    orders = balanced_orders(list(arms))
    samples = {name: [] for name in arms}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    repeats = 8
    for arm in arms.values():
        arm.graph.replay()
    for order in orders:
        for name in order:
            replay = arms[name].graph.replay
            start.record()
            for _ in range(repeats):
                replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / repeats)
    return dict(orders=orders, repeats=repeats, gpu_us=samples)


class FactorialPrep(OptimizedPrep):
    def __init__(self, device, job, batch, variant):
        if batch != 16 or not isinstance(variant, FactorialVariant):
            raise ValueError("expected the 16-sequence ablation")
        super().__init__(device, job, batch, variant)
        self.correction_stream = torch.cuda.Stream(device=device) if variant.overlap else None

    def encode_batch(self, q, k, *, mark=None):
        from .fused_pack import prepare

        if q.shape != (16, 128, 32, 128) or k.shape != (16, 128, 8, 128):
            raise ValueError("only 16 unpadded 128-token prefills are supported")
        if not self.variant.center:
            k = (k.float() - k.float().mean(dim=1, keepdim=True)).bfloat16()
        return prepare(q, k, center=self.variant.center, retain_packed=not self.variant.lean)

    def core(self, p):
        from .wgmma import launch

        return launch(p.ready.x, p.ready.y, p.ready.keys, causal_only=self.variant.causal)


def check_products(ref, actual, variant):
    from .wgmma import check_causal

    ((expected, _, totals, hashes),) = ref
    ((got, _, observed, digest),) = actual
    compare_prepared(expected, got, variant.name, lean=variant.lean)
    if variant.causal:
        check_causal(totals, hashes, observed, digest)
        return len(digest) * 192
    same(totals, observed, "total")
    same(hashes, digest, "hash")
    return len(digest) * 256
