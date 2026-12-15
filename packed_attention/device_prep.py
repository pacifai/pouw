"""GPU preparation with independent commitments per sequence."""

from contextlib import contextmanager

import torch

from .gpu_seed import derive_b
from .hopper import Pipeline, Prepared, Ready, quantize


def commit(buf, bc, bs, *, exact, mark=None):
    from pearl_gemm import tensor_hash_plus_stats_b

    tensor_hash_plus_stats_b(
        bc,
        bs,
        buf.key_b_dev,
        buf.root_codes,
        buf.root_scales,
        buf.tensor_hash_workspace,
        buf.commit_stats,
        config=buf.commit_config,
    )
    if mark:
        mark("lane0_b_commit")
    if exact:
        from .exact_stats import exact_stats

        exact_stats(bc, bs, buf.commit_stats)


def noise(buf, bc, bs, *, stats=None, noise_key=None):
    from pearl_gemm import LABEL_F1, LABEL_F2, noise_lines, noisy_quant_b

    noise_key = buf.noise_key_b_dev if noise_key is None else noise_key
    # Internally generated rank-32 lines are already laid out as packed factors.
    for label, raw, packed in ((LABEL_F1, buf.f1, buf.f1_hl), (LABEL_F2, buf.f2, buf.f2_hl)):
        lines = packed.view(torch.float8_e4m3fn)
        noise_lines(noise_key, label, lines)
        raw.copy_(lines.t())
    noisy_quant_b(
        bc,
        bs,
        noise_key,
        buf.commit_stats if stats is None else stats,
        buf.f2_hl,
        buf.f1,
        buf.alpha_b,
        buf.beta_b,
        buf.e2,
        buf.b_prime,
        buf.b_peel,
        buf.gram,
        config=buf.prepare_config,
    )
    buf.inv_alpha_b.copy_(torch.reciprocal(buf.alpha_b.float()))


def stream_count(batch, limit):
    if type(batch) is not int or not 1 <= batch <= 64 or type(limit) is not int or limit not in (8, 16, 32):
        raise ValueError("invalid batch or stream limit")
    return min(batch, limit) if batch > 1 else 0


class DevicePrep(Pipeline):
    def __init__(self, n, device, job, batch, *, exact=True, rotate=True, stream_limit=8):
        count = stream_count(batch, stream_limit)
        super().__init__(n, device, rotate=rotate, center=True, job=job)
        self.exact = exact
        from vllm_miner.state import _allocate_buffers

        self.lanes = [self.buffers] + [_allocate_buffers(n, 1024, device) for _ in range(batch - 1)]
        self.pb = torch.tensor(list(self.cfg.p_b(n)), dtype=torch.uint8, device=device)
        self.planes = {}
        for name in ("root_codes", "root_scales", "seed_b_dev", "noise_key_b_dev"):
            plane = torch.empty((batch, 32), device=device, dtype=torch.uint8)
            self.planes[name] = plane
            for buf, entry in zip(self.lanes, plane.unbind(), strict=True):
                setattr(buf, name, entry)
        for buf in self.lanes:
            if buf.f1_hl.shape != (1024, 32) or buf.f2_hl.shape != (1024, 32):
                raise ValueError("unsupported factor layout")
            for target, public in zip((buf.key_a_dev, buf.key_b_dev), self.keys, strict=True):
                target.copy_(torch.tensor(list(public), device=device, dtype=torch.uint8))
        self.streams = [torch.cuda.Stream(device=device) for _ in range(count)]

    def one(self, a, b):
        buf = self.buffers
        bc, bs = quantize(b)
        commit(buf, bc, bs, exact=self.exact)
        derive_b(buf.key_b_dev, buf.root_codes, buf.root_scales, self.pb, buf.seed_b_dev, buf.noise_key_b_dev)
        noise(buf, bc, bs)
        return self.finish(buf, *quantize(a), bc, bs)

    @contextmanager
    def fork(self):
        parent = torch.cuda.current_stream()
        for stream in self.streams:
            stream.wait_stream(parent)
        try:
            yield self.streams or [parent]
        finally:
            for stream in self.streams:
                parent.wait_stream(stream)

    def encode_batch(self, q, k, *, mark=None):
        a, b, sa, sb = self.transform(q, k, mark=mark)
        if mark:
            mark("balance_pack")
        size, m, _ = a.shape
        if size != len(self.lanes) or k.shape[1] != self.n or (m != 4 and m % 16):
            raise ValueError("incorrect batch or sequence geometry")
        # Row-wise prequantization can span all requests. Keep the two Merkle
        # trees, row indices, seeds and opening planes local to each request.
        ac, asc = (x.unflatten(0, (size, m)) for x in quantize(a.flatten(0, 1)))
        bc, bs = (x.unflatten(0, (size, self.n)) for x in quantize(b.flatten(0, 1)))
        if mark:
            mark("prequant")
        return a, b, sa, sb, ac, asc, bc, bs

    def batched(self, q, k, *, mark=None):
        a, b, sa, sb, ac, asc, bc, bs = self.encode_batch(q, k, mark=mark)
        with self.fork() as streams:
            for i, buf in enumerate(self.lanes):
                with torch.cuda.stream(streams[i % len(streams)]):
                    trace = mark if i == 0 else None
                    if trace:
                        trace("lane0_b_start")
                    commit(buf, bc[i], bs[i], exact=self.exact, mark=trace)
                    if trace:
                        trace("lane0_b_stats")
        if mark:
            mark("b_commit_stats")
        planes = self.planes
        derive_b(
            self.buffers.key_b_dev,
            planes["root_codes"],
            planes["root_scales"],
            self.pb,
            planes["seed_b_dev"],
            planes["noise_key_b_dev"],
        )
        pairs = []
        if mark:
            mark("b_seed")
        with self.fork() as streams:
            for i, buf in enumerate(self.lanes):
                with torch.cuda.stream(streams[i % len(streams)]):
                    trace = mark if i == 0 else None
                    if trace:
                        trace("lane0_noise_start")
                    noise(buf, bc[i], bs[i])
                    if trace:
                        trace("lane0_b_noise")
                    pairs.append(self.finish(buf, ac[i], asc[i], bc[i], bs[i], mark=trace))
                    if trace:
                        trace("lane0_copy")
        if mark:
            mark("b_noise_a_prep")
        ready = Ready(*(torch.stack(t) for t in zip(*(s for s, _ in pairs), strict=True)))
        if mark:
            mark("stack")
        return Prepared(ready, sa, sb, a, b, [proof for _, proof in pairs])


class Replay:
    """Shape- and job-specific CUDA graph. Outputs are borrowed until next replay."""

    def __init__(self, pipe, inputs, batched, attention=False, *, execute_fn=None):
        from .benchmark import readout, softmax

        self.inputs = tuple(torch.empty_like(x) for x in inputs)
        self.owner = torch.cuda.current_stream()
        self.stream = torch.cuda.Stream()
        self.graph = torch.cuda.CUDAGraph()
        prepare = pipe.batched if batched else pipe.prepare

        def execute():
            if execute_fn is not None:
                return execute_fn(*self.inputs)
            p = prepare(*self.inputs[:2])
            if not attention:
                return p
            scores, total, hashes = pipe.compute(p)
            return p, scores, total, hashes, readout(softmax(scores), self.inputs[2])

        self.load(inputs)
        self.stream.wait_stream(self.owner)
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                execute()
        self.stream.synchronize()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.outputs = execute()
        self.graph.replay()

    def load(self, inputs):
        if self.owner != torch.cuda.current_stream():
            raise RuntimeError("concurrent graph replay is unsupported")
        for dst, src in zip(self.inputs, inputs, strict=True):
            if src.shape != dst.shape or src.dtype != dst.dtype or src.device != dst.device:
                raise ValueError("graph inputs changed shape, dtype or device")
            dst.copy_(src)

    def __call__(self, *inputs):
        self.load(inputs)
        self.graph.replay()
        return self.outputs
