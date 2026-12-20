"""Packed P @ V for 128-token, unpadded Llama prefill."""

from types import SimpleNamespace

import torch

from .benchmark import softmax
from .device_prep import Replay
from .factorial import FactorialPrep, FactorialVariant
from .hopper import apply_correction, hadamard_pair
from .parallel_audit import audit

BALANCE_TIME = True


def balance_time(prob, v):
    """Apply P D and D^-1 V for a power-of-two diagonal D per KV group."""
    rms2 = v.float().square().mean(-1)
    scale = rms2.clamp_min(2**-60).log2().mul_(0.5).round_().clamp_(-30, 30).exp2_()
    p = prob.unflatten(1, (8, 4)) * scale.transpose(1, 2)[:, :, None, None, :]
    return p.flatten(1, 2), (v / scale.unsqueeze(-1)).bfloat16()


def pv_operands(prob, v, basis):
    """Rotate along time. A row is a query, a B row is a value channel."""
    b = v.shape[0]
    if prob.shape != (b, 32, 128, 128) or v.shape != (b, 128, 8, 128) or basis.shape != (128, 128):
        raise ValueError("expected full 128-token GQA prefill")
    if prob.dtype != torch.float32 or v.dtype != torch.bfloat16 or basis.dtype != v.dtype:
        raise ValueError("expected FP32 probabilities and BF16 value and basis")
    if BALANCE_TIME:
        prob, v = balance_time(prob, v)
    # A common orthogonal change of basis spreads even the one-hot first row.
    a = prob.transpose(1, 2).to(v.dtype).contiguous() @ basis
    b_t = v.permute(0, 3, 2, 1).contiguous() @ basis
    return a, b_t


class ValuePrep(FactorialPrep):
    def encode_batch(self, q, k, *, mark=None):
        from .fused_pack import prepare

        if self.variant.causal or self.variant.center or self.variant.lean or len(q) != 16:
            raise ValueError("PV needs all channels, uncentered operands and proof planes")
        return prepare(q, k, center=False, retain_packed=True)


def _product(pipe, a, b):
    from .fused_projections import fused_projections

    p = pipe.batched(a, b)
    local, total, hashes = pipe.core(p)
    left, right = fused_projections(p.ready)
    inv_a = p.ready.alpha.float().reciprocal()[:, None, :] * p.sa
    inv_b = p.ready.gamma.float().reciprocal()[:, None, :] * p.sb
    output = apply_correction(local, left, right, inv_a, inv_b)
    # The graph reuses its buffers. Expose a compact set to copy before the next replay.
    planes = tuple(torch.stack(group) for group in zip(*p.proofs, strict=True))
    return output, (p.a, p.b, p.ready.keys, total, hashes, *planes)


def check_tiles(kind, result, batch):
    if kind not in ("qk", "pv"):
        raise ValueError("unknown product")
    expected = batch * (192 if kind == "qk" else 256)
    if (
        result["tiles_checked"] != expected
        or result["matched_admissible"] != expected
        or (result["rejected"] or result["mismatched_tiles"] or result["reused_tiles"])
    ):
        raise RuntimeError(f"{kind} failed full replay: {result}")
    return expected


def replay_product(pipe, kind, record):
    a, b, keys, total, hashes, *planes = record
    if len(planes) != 4 or len(a) != 16 or pipe.variant.causal != (kind == "qk"):
        raise RuntimeError("unexpected opening batch or tile domain")
    p = SimpleNamespace(a=a, b=b, ready=SimpleNamespace(keys=keys), proofs=list(zip(*planes, strict=True)))
    # The same packed rectangle and hash layout work for both. Only QK has
    # masked output coordinates. Do not use QK's per-tile causal weights for PV.
    result = audit(pipe, p, total, hashes, 128, 128, causal_only=kind == "qk", census=True)
    return check_tiles(kind, result, len(a))


class Attention:
    def __init__(self, device, job):
        self.qk = FactorialPrep(device, job, 16, FactorialVariant("qk", center=True, causal=True))
        self.pv = ValuePrep(device, job, 16, FactorialVariant("pv"))
        self.basis = hadamard_pair(211, 212).to(device=device, dtype=torch.bfloat16)
        self.graph = None

    def execute(self, q, k, v):
        scores, qk = _product(self.qk, q, k)
        a, b = pv_operands(softmax(scores), v, self.basis)
        out, pv = _product(self.pv, a, b)
        return out.transpose(1, 2).contiguous(), qk, pv

    def __call__(self, q, k, v):
        if self.graph is None:
            self.graph = Replay(self.qk, (q, k, v), True, execute_fn=self.execute)
        out, qk, pv = self.graph(q, k, v)
        return out, tuple(t.clone() for t in qk), tuple(t.clone() for t in pv)
