"""Profile the H100 long comparison under the original request and proof schedule."""

import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from .dense_basis import basis
from .request_long import GEN, ORDER, Optimized, Run


@triton.jit
def _signed(X, Signs, Rows, Y, K: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1) * 1024 + tl.arange(0, 1024)
    r = tl.load(Rows + i).to(tl.int32)
    tl.store(Y + i * K + j, tl.load(X + r * K + j) * tl.load(Signs + j))


@triton.jit
def _rotate(X, Signs, Rows, H, G, Y, K: tl.constexpr, R: tl.constexpr):
    i = tl.program_id(0)
    r = tl.load(Rows + i).to(tl.int32)
    k = tl.program_id(1) * R * 64
    cols = tl.arange(0, 64)
    rows = tl.arange(0, R)
    col = k + rows[:, None] * 64 + cols[None, :]
    a = (tl.load(X + r * K + col) * tl.load(Signs + col)).to(tl.bfloat16)
    h = tl.load(H + cols[:, None] * 64 + cols[None, :])
    g = tl.load(G + rows[:, None] * R + rows[None, :])
    z = tl.dot(a, h).to(tl.bfloat16)
    w = tl.dot(tl.trans(z), g)
    tl.store(Y + i * K + k + cols[:, None] * R + rows[None, :], w.to(tl.bfloat16))


class Timer:
    def __init__(self):
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(2200)]
        for e in self.events:
            e.record()
        torch.cuda.synchronize()
        self.names = []
        self.by = Counter()
        self.count = Counter()
        self.op = None

    def mark(self, key):
        self.events[len(self.names)].record()
        self.names.append(key)

    def stage(self, name, key):
        if key != "start":
            self.mark(
                dict(
                    rotate="rotate",
                    rotate_encode="encode",
                    commit_noise="commit_noise",
                    left="left",
                    fused_gemm="gemm",
                    rescale="qkv_or_cast",
                )[key]
            )

    def flush(self, kind):
        if not self.names:
            return
        self.events[len(self.names) - 1].synchronize()
        for i, name in enumerate(self.names):
            if name != "start":
                label = kind + "." + name
                self.by[label] += self.events[i - 1].elapsed_time(self.events[i])
                self.count[label] += 1
        self.names.clear()

    @contextmanager
    def stock(self):
        import pearl_gemm
        from vllm_miner import pipeline

        begin = pipeline._launch_stages

        def stages(*a, **kw):
            self.mark("start")
            value = begin(*a, **kw)
            self.mark("other")
            return value

        def after(fn, name):
            def wrapper(*a, **kw):
                v = fn(*a, **kw)
                self.mark(name)
                return v

            return wrapper

        with ExitStack() as stack:
            stack.enter_context(patch.object(pipeline, "_launch_stages", stages))
            for attr, label in (
                ("pre_quant", "encode"),
                ("tensor_hash_plus_stats", "commit"),
                ("noisy_quant", "noise_left"),
                ("mixed_gemm", "gemm"),
            ):
                stack.enter_context(patch.object(pearl_gemm, attr, after(getattr(pearl_gemm, attr), label)))
            yield


class TimedRun(Run):
    timer = None

    def step(self, *a, **kw):
        y = super().step(*a, **kw)
        if self.timer:
            self.timer.flush(self.kind)
        return y


class Experiment(Optimized):
    timer = None
    variant = "reference"
    audit = False
    overlap = False

    def prepare_audit(self):
        self.flags = []
        self.sizes = Counter()
        self.side = torch.cuda.Stream()
        self.extra = []

    def check(self, key, a, b):
        if a.dtype != b.dtype or a.shape != b.shape:
            raise RuntimeError("layout changed " + key)
        self.sizes[key] += a.nbytes
        self.flags.append((a.contiguous().view(torch.uint8) == b.contiguous().view(torch.uint8)).all())

    def report(self):
        if len(self.flags) != 3072 * 5:
            raise RuntimeError("missing comparisons")
        checks = torch.stack(self.flags).reshape(-1, 5).sum(0).tolist()
        self.flags.clear()
        counts = torch.stack(self.extra).reshape(-1, 4).sum(0).tolist()
        self.extra.clear()
        return dict(
            equal=dict(zip(self.sizes, checks, strict=True)),
            compared_bytes=dict(self.sizes),
            decode_equal=counts,
            passed=min(checks) == 3072 and min(counts) == 2944,
        )

    def transform(self, x):
        n = len(self.pre)
        k = x.size(1)
        signs, h, g, _ = basis(k, x.device, x.dtype)
        y = x.new_empty((n, k))
        r = g.size(0)
        if self.variant == "rotate":
            _rotate[(n, k // (r * 64))](x, signs, self.pre, h, g, y, k, r, num_warps=4)
            return y
        if self.variant != "join":
            raise RuntimeError("invalid input variant")
        _signed[(n, k // 1024)](x, signs, self.pre, y, k)
        mid = y.view(-1, r, 64) @ h
        return (mid.transpose(1, 2) @ g).reshape(n, k).contiguous()

    def reference(self, j, x):
        t = self.timer
        if t:
            t.mark("start")
        pre = x if self.simple else x.index_select(0, self.pre)
        if t:
            t.mark("gather")
        out, record = self.project(j, pre, self.pk[j], False)
        if self.dk is not None:
            d = self.decode(j, x.index_select(0, self.dec))
            if t:
                t.mark("separate_decode")
            out = torch.cat((out, d))
            if t:
                t.mark("concat")
        if not self.simple:
            out = out.index_select(0, self.restore)
        if t:
            t.mark("restore")
        return out, record

    def fast(self, j, x):
        t = self.timer
        if t:
            t.mark("start")
        if self.overlap and self.dk is not None:
            main = torch.cuda.current_stream()
            self.side.wait_stream(main)
            with torch.cuda.stream(self.side):
                d = self.decode(j, x.index_select(0, self.dec))
        self.p.fast_input = self.transform
        try:
            top, record = self.project(j, x, self.pk[j], False)
        finally:
            self.p.fast_input = None
        qkv = ORDER[j][1] == "qkv"
        if self.dk is not None:
            if self.overlap:
                main.wait_stream(self.side)
            else:
                d = self.decode(j, x.index_select(0, self.dec))
            if t:
                t.mark("separate_decode")
        else:
            d = top
        if self.simple and not qkv:
            out = top
        else:
            out = self.p.ext.join_rows(top, d, self.restore, qkv)
        if t:
            t.mark("join")
        return out, record

    def forward(self, j, x):
        if len(x) != 8192 or self.pk is None:
            raise RuntimeError(f"unexpected full row layout {x.shape} {x.stride()}")
        if self.variant == "reference":
            if self.timer:
                return self.reference(j, x)[0]
            return super().forward(j, x)
        if self.audit:
            target, r = self.reference(j, x)
            fields = ("codes", "scales", "owners", "hashes")
            if self.dk is not None:
                before = [getattr(self.graphs[j][-1], k).clone() for k in fields]
            real, s = self.fast(j, x)
            if self.dk is not None:
                for a, key in zip(before, fields, strict=True):
                    b = getattr(self.graphs[j][-1], key)
                    self.extra.append((a.view(torch.uint8) == b.view(torch.uint8)).all())
            for field in ("codes", "scales", "owners", "hashes"):
                self.check(field, getattr(r, field), getattr(s, field))
            self.check("output", target, real)
            return target
        output, recorded = self.fast(j, x)
        if hasattr(self, "capture"):
            self.capture.custom_call(j, self, recorded)
        return output


def experiment(base, stock, tokens, log, end):
    opt = None if stock else Experiment(base.model, log)
    if opt:
        opt.prepare_audit()
    timer = Timer()

    def trial(variant, n=28, kind="timing", rep=0, overlap=False):
        profile = kind == "trace"
        warm = kind == "warm"
        audit = kind == "audit"
        tag = dict(mode=variant, overlap=overlap, rep=rep, outputs=n)
        log(dict(event="trial", kind=kind, left=end - time.monotonic(), **tag))
        if opt:
            opt.variant = variant
            opt.timer = timer if profile else None
            opt.p.mark = timer.stage if profile else None
            opt.overlap = overlap
            opt.audit = audit
            opt.sizes.clear()
        v = TimedRun(base, "wait" if stock else "matched", opt, False)
        v.timer = timer if profile else None
        timer.by.clear()
        timer.count.clear()
        with ExitStack() as stack:
            if profile and stock:
                stack.enter_context(timer.stock())
            r = v.generate(tokens[:3] if warm else tokens, n)
        if not warm:
            if r["projection_calls"] != 3072 or r["declined"] or r["steps"].get("mixed") != 24:
                raise RuntimeError("changed mining schedule")
            if r["coverage"]["decode"]["covered"] != 254 * 6979321856:
                raise RuntimeError("decode rows changed")
        more = {}
        if audit:
            more.update(opt.report())
        if profile:
            more.update(stages_ms=dict(timer.by), counts=dict(timer.count))
        log(dict(event=kind, **r, **tag, **more))
        return more.get("passed", True), r["step_seconds"]["mixed"]

    if stock:
        trial("pearl", 5, "warm")
        trial("pearl", kind="trace")
        trial("pearl", GEN)
        if end - time.monotonic() > 580:
            trial("pearl", GEN, rep=1)
        log(dict(event="role_complete"))
        return

    trial("reference", 5, "warm")
    trial("reference", kind="trace")
    trial("reference", GEN)
    best = None
    for method in ("join", "rotate"):
        if end - time.monotonic() < 125:
            break
        try:
            ok, _ = trial(method, kind="audit")
            if not ok:
                continue
            _, score = trial(method, kind="trace")
            _, score = trial(method)
            if best is None or score < best[0]:
                best = (score, method)
        except Exception as exc:
            if method != "rotate":
                raise
            torch.cuda.synchronize()
            log(dict(event="excluded", mode=method, reason=str(exc)[:200]))
            opt.extra.clear()
            opt.flags.clear()
    if best is None:
        raise RuntimeError("no verified candidates")
    score, method = best
    overlap = False
    if end - time.monotonic() > 140:
        ok, _ = trial(method, kind="audit", overlap=True)
        if ok:
            _, candidate = trial(method, overlap=True)
            overlap = candidate < score
    log(dict(event="selection", mode=method, overlap=overlap))
    trial(method, GEN, overlap=overlap)
    for rep in (1, 2):
        if end - time.monotonic() < 93:
            break
        for variant in (method, "reference") if rep == 1 else ("reference", method):
            trial(variant, GEN, rep=rep, overlap=overlap if variant == method else False)
    log(dict(event="role_complete"))
