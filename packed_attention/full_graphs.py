"""Fixed-shape GPU replay inside the live, variable-length serving schedule."""

from collections import Counter

import torch

from .full_attention import _packed, batches
from .full_layout import DENSE, HEADS, require
from .full_policy import DYNAMIC, Policy


def demand(plan, length, policy=Policy()):
    """Count every planned graph replay independently of the GPU dispatch."""
    from .full_engine import layout

    counts = Counter()
    for entries in plan:
        step = layout(entries, length)
        if step.decode and (dense := len(policy.decode.intersection(DENSE))):
            counts["decode", len(step.gather_decode)] += 32 * dense
        heads = sum(policy.enabled("head", c[1] < length) for c in step.head)
        if heads:
            counts["head", 16 if heads <= 16 else 32] += len(HEADS)
        for *_, prompt, padded in batches(entries, length):
            if products := sum(policy.enabled(name, prompt) for name in DYNAMIC):
                counts["prefill_attention" if prompt else "decode_attention", padded] += products * 32
    return counts


def compare(reference, candidate, *, attention=False):
    """Check the correction, proof operands, roots and every digest before serving."""
    expected, a = reference
    actual, b = candidate

    def same(x, y, name):
        if (
            x.dtype != y.dtype
            or x.shape != y.shape
            or not torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
        ):
            raise RuntimeError(f"optimized launch changed {name}")

    same(expected, actual, "output")
    for name in ("codes", "scales", "owners", "hashes", "plane_roots" if attention else "a_roots"):
        same(getattr(a, name), getattr(b, name), name)
    if attention:
        for x, y, name in zip(a.other, b.other, ("B codes", "B scales", "raw totals"), strict=True):
            same(x, y, name)


class Capture:
    """Input and result storage belongs to this graph until its next use."""

    def __init__(self, fn, inputs, config, pool=None):
        # Hold a strong reference to the device constant even if the LRU evicts it.
        self.config = config
        self.inputs = tuple(torch.empty_like(t) for t in inputs)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.result = fn(*self.inputs)

    def __call__(self, *inputs):
        for dst, src in zip(self.inputs, inputs, strict=True):
            if dst.shape != src.shape or dst.device != src.device or dst.dtype != src.dtype:
                raise ValueError("graph replay input layout changed")
            dst.copy_(src)
        self.graph.replay()
        return self.result


class Graphs:
    def __init__(self, p, plan, length, policy=Policy()):
        self.policy = policy
        self.expected = demand(plan, length, policy)
        self.counts = Counter()
        self.projections = {}
        self.packed = {}
        for kind, size in sorted(self.expected):
            if kind in ("head", "decode"):
                self._dense(p, kind, size)
            else:
                self._attention(p, 128 if kind == "prefill_attention" else 1, size)
        torch.cuda.synchronize()

    def _dense(self, p, kind, size):
        from .full_engine import _project
        from .isolated import device_bytes
        from .request_ops import TAGS

        order = (
            [(j, "head") for j in HEADS]
            if kind == "head"
            else [(j, op) for j in range(32) for op in DENSE if op in self.policy.decode]
        )
        # Generation enforces this order. Each bucket has its own scratch pool,
        # so independent shapes and the vocabulary head never share storage.
        pool = torch.cuda.graph_pool_handle()
        for pass_index in range(2):
            for i, name in order:
                block = p.blocks[TAGS[i, name]]
                x = torch.randn((size, block.p.k), device=p.device, dtype=torch.bfloat16)
                keys = torch.randint(256, (size, 32), device=p.device, dtype=torch.uint8)
                tag = i, name, size

                def run(a, k, i=i, name=name):
                    return _project(p, i, name, a, False, k)

                ref = run(x, keys)
                if not pass_index:
                    config = device_bytes(block.prepared.config.p_a(4), p.device)
                    self.projections[tag] = Capture(run, (x, keys), config, pool)
                compare(ref, self.projections[tag](x, keys))

    def _attention(self, p, tokens, size):
        from .isolated import device_bytes

        def run(a, b, keys):
            return _packed(p, a, b, keys)

        for pass_index in range(2):
            a = torch.randn((size, tokens, 32, 128), device=p.device, dtype=torch.bfloat16)
            b = torch.randn((size, 128, 8, 128), device=p.device, dtype=torch.bfloat16)
            keys = torch.randint(256, (size, 32), device=p.device, dtype=torch.uint8)
            ref = run(a, b, keys)
            if not pass_index:
                config = device_bytes(p.cfg.p_a(tokens * 4), p.device)
                self.packed[tokens, size] = Capture(run, (a, b, keys), config)
            compare(ref, self.packed[tokens, size](a, b, keys), attention=True)

    def dense(self, i, name, x, keys):
        self.counts["head" if name == "head" else "decode", len(keys)] += 1
        return self.projections[i, name, len(keys)](x, keys)

    def attention(self, a, b, keys):
        self.counts["prefill_attention" if a.size(1) == 128 else "decode_attention", len(keys)] += 1
        return self.packed[a.size(1), len(keys)](a, b, keys)

    def report(self):
        require(self.counts == self.expected, "unexpected CUDA graph replay counts")
        return {f"{kind}_{size}": n for (kind, size), n in sorted(self.counts.items())}
