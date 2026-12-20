"""Separate sparse workload diagnostic. Each selected prefill MLP is fully recorded."""

from contextlib import ExitStack
from copy import copy
from time import monotonic
from unittest.mock import patch

import torch

from .isolated import TAGS
from .request_five import predictions, score
from .request_ops import EXPECTED, STEPS, TOKENS, B, check_same, counts


def fraction(n, name="gate_up"):
    if not 1 <= n <= 32 or name not in ("qkv", "o", "down", "gate_up"):
        raise ValueError("unexpected partial selection")
    spec = EXPECTED[TAGS[0, name]]
    macs = n * B * TOKENS * spec.k * spec.n
    total = [sum(counts(i).values()) for i in range(STEPS)]
    return dict(prefill=macs / total[0], decode=0, total=macs / sum(total), macs=macs)


def sweep(base, gemm, tokens, log, target):
    start = monotonic()
    log(dict(event="partial_start", scope="selected_prefill_only"))
    for name, seq in (
        ("gate_up", (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32)),
        ("down", (1, 2, 4, 6, 8)),
        ("qkv", (1, 2, 4)),
        ("o", (1, 2)),
    ):
        group(base, gemm, tokens, log, target, name, seq, start)
    log(dict(event="partial_complete", seconds=monotonic() - start))


def group(base, gemm, tokens, log, target, name, seq, start):
    p = copy(base.prover)
    p.dense_gemm = gemm
    p.step = 0
    p.records = {}
    graphs = {}
    active = 0
    seen = []

    def wrap(i, original):
        def call(x):
            if i >= active or x.size(0) != B * TOKENS:
                return original(x)
            tag = TAGS[i, name]
            if i != len(seen):
                raise RuntimeError("wrong partial schedule")
            if i not in graphs:
                p.records = {}
                p.own = lambda actual: p.ka[p.keys[0, tag, 0]] if actual == tag else None
                inp = x.clone()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    result = p.project(i, name, inp)
                if list(p.records) != [(tag, 0)]:
                    raise RuntimeError("missing selected projection")
                graphs[i] = (g, inp, result, p.records[tag, 0])
            g, inp, result, record = graphs[i]
            inp.copy_(x)
            g.replay()
            seen.append(i)
            return result, None

        return call

    def run(n, teacher=False):
        nonlocal active
        seen.clear()
        active = n
        sample = base.generate(tokens, False, teacher=teacher)
        if seen != list(range(n)):
            raise RuntimeError("missing partial product")
        return sample

    with ExitStack() as stack:
        for i in range(32):
            mod = p.modules[i, name]
            stack.enter_context(patch.object(mod, "forward", wrap(i, mod.forward)))
        run(0)
        for n in seq:
            if monotonic() - start > 220:
                break
            ref = run(n)
            logits = predictions(ref)
            proof = [tuple(x.clone() for x in (r.owners, r.hashes)) for _, _, _, r in graphs.values()]
            score("partial_" + name + "_" + str(n), target, predictions(run(n, True)), tokens, log)
            for rep in range(12):
                pair = {}
                for count in (n, 0) if rep % 2 else (0, n):
                    sample = run(count)
                    pair["partial" if count else "native"] = sample.timings()
                    if count and not torch.equal(predictions(sample), logits):
                        raise RuntimeError("partial logits changed")
                for i, (owners, hashes) in enumerate(proof):
                    r = graphs[i][3]
                    check_same(r.owners, owners, (n, i, "owners"))
                    check_same(r.hashes, hashes, (n, i, "hashes"))
                log(dict(event="partial_pair", part=name, layers=n, rep=rep, times=pair, coverage=fraction(n, name)))
    log(dict(event="partial_group", part=name, layers=len(graphs), seconds=monotonic() - start))
