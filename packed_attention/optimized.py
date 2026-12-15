"""Folded 128-token Hopper prefill variants with explicit kernel choices."""

from dataclasses import dataclass

import torch

from .device_prep import DevicePrep, stream_count
from .device_prep import noise as original_noise
from .hopper import Prepared, Ready


@dataclass(frozen=True)
class Variant:
    name: str
    stream_limit: int = 8
    fuse: bool = False
    batch_commit: bool = False
    batch_noise: bool = False

    def __post_init__(self):
        stream_count(1, self.stream_limit)
        if self.batch_noise and not self.batch_commit:
            raise ValueError("batched noising needs batched input keys and statistics")


BASE = Variant("streams8")
PACK = Variant("pack", fuse=True)
COMMIT = Variant("commit", batch_commit=True)
NOISE = Variant("noise", batch_commit=True, batch_noise=True)
ALL = Variant("combined", fuse=True, batch_commit=True, batch_noise=True)


def variants(batch):
    stream_count(batch, 8)
    return [BASE, *(Variant(f"streams{n}", n) for n in (16, 32) if n <= batch), PACK, COMMIT, NOISE, ALL]


class OptimizedPrep(DevicePrep):
    def __init__(self, device, job, batch, variant):
        super().__init__(128, device, job, batch, exact=True, rotate=False, stream_limit=variant.stream_limit)
        self.variant = variant
        if self.cfg.chunk_size != 1024 or self.cfg.a_chunk_size != 1024:
            raise ValueError("packed FP8 experiment requires 1024-byte leaves")
        self.pa = torch.tensor(list(self.cfg.p_a(512)), dtype=torch.uint8, device=device)
        if variant.batch_noise:
            self.streams = []

    def encode_batch(self, q, k, *, mark=None):
        if q.shape != (len(self.lanes), 128, 32, 128) or k.shape != (len(self.lanes), 128, 8, 128):
            raise ValueError("only fixed 128-token Llama prefill is supported")
        if not self.variant.fuse:
            return super().encode_batch(q, k, mark=mark)
        from .fused_pack import prepare

        k = (k.float() - k.float().mean(dim=1, keepdim=True)).bfloat16()
        return prepare(q, k)

    def batched(self, q, k, *, mark=None):
        if mark is not None:
            raise ValueError("The historical phase markers are not valid for different kernel boundaries")
        if not self.variant.batch_commit:
            return super().batched(q, k)
        from .batch_commit import commit

        a, b, sa, sb, ac, asc, bc, bs = self.encode_batch(q, k)
        c = commit(ac, asc, bc, bs, self.buffers.key_a_dev, self.buffers.key_b_dev, self.pa, self.pb)
        if self.variant.batch_noise:
            from .batch_noise import noise

            ready = noise(ac, asc, bc, bs, c.a_stats, c.b_stats, c.a_keys, c.noise_b)
        else:
            ready = self.per_request_noise(ac, asc, bc, bs, c)
        proofs = list(zip(ac.unbind(), asc.unbind(), bc.unbind(), bs.unbind(), strict=True))
        return Prepared(ready, sa, sb, a, b, proofs)

    def per_request_noise(self, ac, asc, bc, bs, c):
        """Isolate commitment batching. Keep upstream per-request noise kernels."""
        values = []
        with self.fork() as streams:
            for i, buf in enumerate(self.lanes):
                with torch.cuda.stream(streams[i % len(streams)]):
                    original_noise(buf, bc[i], bs[i], stats=c.b_stats[i], noise_key=c.noise_b[i])
                    x, u, alpha, key = self.noise_a(buf, ac[i], asc[i], c.a_keys[i], c.a_stats[i])
                    values.append(
                        (
                            x,
                            buf.b_prime.clone(),
                            u,
                            -buf.b_peel[:, 32:],
                            alpha,
                            buf.alpha_b.clone(),
                            buf.f1.clone(),
                            buf.f2.clone(),
                            key,
                        )
                    )
        return Ready(*(torch.stack(t) for t in zip(*values, strict=True)))
