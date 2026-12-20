"""Compare the original vLLM path with exact CUDA graph and load scheduling changes."""

import gc
import statistics
from collections import Counter
from contextlib import ExitStack
from itertools import pairwise
from time import perf_counter
from unittest.mock import patch

import torch

from .request_ops import STEPS, B, counts, guard, plan
from .request_vllm import Serving, compare

MEASURE = (0, 1, 4, 8)
ARMS = ("native", "eager", "graph", "pipeline")
SCHEDULE = (
    ("native", "eager", "graph", "pipeline"),
    ("eager", "pipeline", "native", "graph"),
    ("pipeline", "graph", "eager", "native"),
    ("graph", "native", "pipeline", "eager"),
)
FIELDS = ("prefill_ms", "decode_ms", "engine_ms", "generate_ms")


def byte_check(ref, got, peers=B, *, dense_only=False):
    compare(ref, got, peers)
    for t, (a, b) in enumerate(zip(ref.frames, got.frames, strict=True)):
        guard(t, b, dense_only)
        flags = []
        for key, r in a.items():
            s = b[key]
            left = (r.codes, r.scales, *(r.other or ()))
            right = (s.codes, s.scales, *(s.other or ()))
            for x, y in zip(left, right, strict=True):
                if (x.shape, x.dtype) != (y.shape, y.dtype):
                    raise RuntimeError("proof input shape or dtype changed")
                flags.append(
                    (x[:peers].contiguous().view(torch.uint8) == y[:peers].contiguous().view(torch.uint8)).all()
                )
        if not torch.stack(flags).all():
            raise RuntimeError(f"retained inputs or packed totals changed at step {t}")


def aggregate(marks):
    counts = Counter()
    by_stage = Counter()
    for (_, _, first), (name, stage, last) in pairwise(marks):
        if stage != "start":
            ms = first.elapsed_time(last)
            if not (0 <= ms < 10000):
                raise ValueError("invalid CUDA event interval")
            counts[name + "." + stage] += 1
            by_stage[name + "." + stage] += ms
    return dict(counts), dict(by_stage)


class Trace:
    def __init__(self, external):
        self.records = {i: [] for i in MEASURE}
        self.events = [torch.cuda.Event(enable_timing=True, external=external) for _ in range(2100 * len(MEASURE))]
        for e in self.events:
            e.record()
        torch.cuda.synchronize()
        self.index = 0

    def mark(self, t, name, stage):
        if t in self.records:
            e = self.events[self.index]
            self.index += 1
            self.records[t].append((name, stage, e))
            e.record()

    def emit(self, sample, arm, log, rep):
        for t, m in self.records.items():
            tally, stages = aggregate(m)
            expected = Counter(qkv=32, o=32, gate_up=32, down=32, head=8)
            if arm == "native":
                expected["head"] = 1
                expected["attention"] = 32
                if tally != {k + ".native": v for k, v in expected.items()}:
                    raise RuntimeError(f"incomplete native trace {tally}")
            else:
                expected.update(qk=64 if t else 32, pv=64 if t else 32)
                if any(tally.get(k + ".multiply_hash") != v for k, v in expected.items()):
                    raise RuntimeError(f"incomplete trace {tally}")
                if len(m) != 6 * sum(expected.values()) + 32 * 6:
                    raise RuntimeError("wrong stage count")
            log(
                dict(
                    event="profile",
                    arm=arm,
                    step=t,
                    rep=rep,
                    elapsed_ms=sample.elapsed[t],
                    intervals=tally,
                    stages_ms=stages,
                    remaining_ms=sample.elapsed[t] - sum(stages.values()),
                )
            )


def inputs(original, live):
    if original.keys() != live.keys():
        raise RuntimeError("different CUDA graph argument names")
    for k, x in original.items():
        y = live[k]
        if x is y and (x is None or isinstance(x, torch.nn.Module)):
            continue
        if not (
            torch.is_tensor(x)
            and torch.is_tensor(y)
            and x.is_cuda
            and (x.device, x.shape, x.dtype) == (y.device, y.shape, y.dtype)
        ):
            raise RuntimeError(f"dynamic CUDA graph input {k}")
        x.copy_(y)


class StepGraph:
    """One fixed-shape model or vocabulary call. The replay refreshes all live inputs."""

    def __init__(self, serving, head, call, args, kwargs, pool):
        prod = serving.prover
        self.head = head
        self.step = prod.step
        self.inputs = {}
        for k, v in self.arguments(serving, args, kwargs).items():
            if v is None or (head and v is serving.model.lm_head):
                self.inputs[k] = v
            elif torch.is_tensor(v) and v.is_cuda:
                self.inputs[k] = v.clone()
            else:
                raise ValueError(f"unsupported input {k} {type(v).__name__}")
        self.graph = torch.cuda.CUDAGraph()
        before = tuple(prod.records)
        old = serving.blocks, serving.slots
        if not head:
            serving.blocks, serving.slots = self.inputs["blocks"], self.inputs["slots"]
        try:
            with torch.cuda.graph(self.graph, pool=pool):
                self.result = call(*(self.inputs[i] for i in range(len(args))), **{k: self.inputs[k] for k in kwargs})
        finally:
            serving.blocks, serving.slots = old
        self.proofs = {k: v for k, v in prod.records.items() if k not in before}
        required = plan(self.step)[-8:] if head else plan(self.step)[:-8]
        if tuple(self.proofs) != required or not torch.is_tensor(self.result):
            raise RuntimeError("incomplete graph capture")
        for k in self.proofs:
            del prod.records[k]

    def arguments(self, serving, args, kwargs):
        d = {**dict(enumerate(args)), **kwargs}
        if not self.head:
            if "blocks" in d or "slots" in d:
                raise RuntimeError("reserved arguments")
            d.update(blocks=serving.blocks, slots=serving.slots)
        return d

    def replay(self, serving, args, kwargs):
        prod = serving.prover
        if prod.step != self.step or tuple(prod.records) != (plan(self.step)[:-8] if self.head else ()):
            raise RuntimeError("wrong graph order")
        inputs(self.inputs, self.arguments(serving, args, kwargs))
        self.graph.replay()
        prod.records.update(self.proofs)
        return self.result


class Experiments(Serving):
    def __init__(self, base):
        self.__dict__.update(vars(base))
        self.trace = None
        self.graphs = {}
        self.pools = {}
        self.arm = "eager"

    def hooks(self, stack):
        super().hooks(stack)
        if self.arm == "eager":
            return

        def wrap(head, call):
            def f(*args, **kwargs):
                step = self.prover.step
                # The separate profile pass marks only selected steps.
                if self.trace is not None and step not in MEASURE:
                    return call(*args, **kwargs)
                key = (self.arm, step, head)
                if key not in self.graphs:
                    if self.arm not in self.pools:
                        self.pools[self.arm] = torch.cuda.graph_pool_handle()
                    self.graphs[key] = StepGraph(self, head, call, args, kwargs, self.pools[self.arm])
                return self.graphs[key].replay(self, args, kwargs)

            return f

        for obj, prop, head in ((self.model, "forward", False), (self.model.logits_processor, "_apply_head", True)):
            stack.enter_context(patch.object(obj, prop, wrap(head, getattr(obj, prop))))

    def native_trace(self, stack):
        step = -1

        def wrap(name, call):
            def f(*a, **kw):
                nonlocal step
                if name == "first":
                    step += 1
                    return call(*a, **kw)
                self.trace.mark(step, name, "start")
                v = call(*a, **kw)
                self.trace.mark(step, name, "native")
                return v

            return f

        def watch(obj, prop, name):
            stack.enter_context(patch.object(obj, prop, wrap(name, getattr(obj, prop))))

        watch(self.model, "forward", "first")
        for (_, name), mod in self.prover.modules.items():
            watch(mod, "forward", name)
        for layer in self.model.model.layers:
            watch(layer.self_attn.attn, "forward", "attention")
        watch(self.model.logits_processor, "_apply_head", "head")

    def measure(self, tokens, arm, trace=None, teacher=False):
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm}")
        self.arm = arm
        prod = self.prover
        prod.multiply = prod.ext.pipeline if arm == "pipeline" else prod.ext.dense
        self.trace = trace
        prod.mark = (lambda op, stage: trace.mark(prod.step, op, stage)) if trace is not None else None
        try:
            with ExitStack() as stack:
                if trace is not None and arm == "native":
                    self.native_trace(stack)
                result = self.generate(tokens, arm != "native", teacher)
            if arm in ("pipeline", "graph"):
                expected = MEASURE if trace is not None else range(STEPS)
                if any((arm, t, h) not in self.graphs for t in expected for h in (False, True)):
                    raise RuntimeError(f"incomplete {arm} replay")
            return result
        finally:
            prod.mark = None
            self.trace = None

    def release(self):
        torch.cuda.synchronize()
        self.graphs.clear()
        self.pools.clear()
        gc.collect()
        torch.cuda.empty_cache()


def summarize(samples):
    med = statistics.median
    return {
        field: {
            "median_ms": {a: med(s[a][field] for s in samples) for a in ARMS},
            "relative_to_native": {a: med(s[a][field] / s["native"][field] for s in samples) for a in ARMS},
            "speedup": {
                a + "_" + b: med(s[a][field] / s[b][field] for s in samples)
                for a, b in (("eager", "graph"), ("graph", "pipeline"), ("eager", "pipeline"))
            },
        }
        for field in FIELDS
    }


def match_native(native, sample):
    if not torch.equal(torch.stack(native.logits), torch.stack(sample.logits)):
        raise RuntimeError("native logits changed")


def check_generalization(engine, tokens, ref, log):
    from .fidelity import compare_logits

    native = engine.measure(tokens, "native", teacher=True)
    proof = engine.measure(tokens, "eager", teacher=True)
    for name in ("graph", "pipeline"):
        alt = engine.measure(tokens, name, teacher=True)
        byte_check(proof, alt)
        del alt
    labels = tokens[:, 127:]
    a, b = [torch.stack(z.logits, 1) for z in (native, proof)]
    for phase, part, target in (
        ("prefill", slice(0, 1), labels[:, :2]),
        ("decode", slice(1, None), labels[:, 1:]),
        ("all", slice(None), labels),
    ):
        log(dict(event="accuracy", phase=phase, **compare_logits(a[:, part], b[:, part], target)))
    del proof
    other = tokens.clone()
    other[-1, 32:] = tokens[0, 32:]
    changed = engine.measure(other, "eager")
    byte_check(ref, changed, B - 1)
    if torch.equal(ref.logits[0][-1], changed.logits[0][-1]):
        raise RuntimeError("changed prompt did not affect own logits")
    for name in ("graph", "pipeline"):
        alt = engine.measure(other, name)
        byte_check(changed, alt)
        del alt
    log(dict(event="peer_test", unchanged_requests=B - 1, identical=True, steps=STEPS, changed_request_responded=True))


def trace_arm(engine, tokens, ref, native, arm, log):
    graph = arm in ("graph", "pipeline")
    trace = Trace(graph)
    for rep in range(-1 if graph else 0, 3):
        if not graph:
            trace.index = 0
            trace.records = {t: [] for t in MEASURE}
        sample = engine.measure(tokens, arm, trace)
        if arm == "native":
            match_native(native, sample)
        else:
            byte_check(ref, sample)
        if rep >= 0:
            trace.emit(sample, arm, log, rep)
        del sample
    engine.release()


def profile_study(serving, tokens, log):
    from .request_audit import replay

    engine = Experiments(serving)
    native = engine.measure(tokens, "native")
    ref = engine.measure(tokens, "eager")
    ledger = [counts(t) for t in range(STEPS)]
    log(dict(event="reference", native=native.timings(), eager=ref.timings(), macs=ledger))
    for arm in ("native", "eager"):
        trace_arm(engine, tokens, ref, native, arm, log)
    for arm in ("graph", "pipeline"):
        start = perf_counter()
        log(dict(event="capturing", arm=arm))
        sample = engine.measure(tokens, arm)
        byte_check(ref, sample)
        del sample
        log(
            dict(
                event="capture",
                arm=arm,
                seconds=perf_counter() - start,
                allocated=torch.cuda.memory_allocated(),
                free=torch.cuda.mem_get_info()[0],
            )
        )
        sample = engine.measure(tokens, arm)
        byte_check(ref, sample)
        del sample
    samples = []
    for i, order in enumerate(SCHEDULE * 2):
        row = {}
        for arm in order:
            sample = engine.measure(tokens, arm)
            if arm == "native":
                match_native(native, sample)
            else:
                byte_check(ref, sample)
            row[arm] = sample.timings()
            del sample
        samples.append(row)
        log(dict(event="paired", index=i, order=order, timings=row))
    summary = summarize(samples)
    log(dict(event="provisional", **summary))
    check_generalization(engine, tokens, ref, log)
    engine.release()
    for arm in ("graph", "pipeline"):
        trace_arm(engine, tokens, ref, native, arm, log)
    log(dict(event="profiles_complete", all_proof_bytes_equal=True, greedy_runs=len(samples), steps=STEPS))
    report = replay(engine.prover, ref.frames, log)
    log(
        dict(
            event="complete",
            audit=report,
            **summary,
            batch=B,
            prompt=128,
            decode_steps=STEPS - 1,
            routed_fraction=1.0,
            useful_macs=sum(sum(x.values()) for x in ledger),
            remote_accepted_macs=0,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
    )
