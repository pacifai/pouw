"""A: center and balance alone. B: fold the dense basis into Wq/Wk and conjugate RoPE.

Fixed-length, no-padding prefill. Each diagnostic arm runs on its own model
activations. Only the projection weights and position maps are precomputed.
"""

from contextlib import ExitStack, contextmanager
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn.functional as F

from .cache_ab import Experiment
from .hopper import hadamard_pair
from .profile_prefill import Profile


def folded_weight(weight, rotation):
    """Linear(x, W') = Linear(x, W) R, with independent blocks for all heads."""
    d = rotation.shape[0]
    if weight.ndim != 2 or weight.shape[0] % d or rotation.shape != (d, d):
        raise ValueError("invalid projection blocks")
    blocks = weight.unflatten(0, (-1, d)).to(rotation.dtype)
    return (rotation.T @ blocks).reshape_as(weight).to(weight.dtype)


def position_maps(cos, sin, rotation):
    """Llama uses split halves, with rows acting on the right by P_t."""
    d = rotation.shape[0]
    if d % 2 or cos.shape != sin.shape or cos.ndim != 3 or cos.shape[::2] != (1, d):
        raise ValueError("expected a single shared position table")
    identity = torch.eye(d, dtype=rotation.dtype, device=rotation.device)
    u, v = identity.chunk(2, -1)
    j = torch.cat((-v, u), -1)
    p = identity * cos[0, :, None, :] + j * sin[0, :, None, :]
    return (rotation.T @ (p @ rotation)).to(cos.dtype)


def apply_maps(x, table, *, slot=None):
    # Stack heads of all sequences at each position. Each table is read-only
    # and shared across the entire batch, Q and K, and all layers.
    b, h, t, d = x.shape
    if table.shape != (t, d, d) or table.dtype != x.dtype:
        raise ValueError("wrong position map for this forward")
    inputs = x.permute(2, 0, 1, 3).reshape(t, b * h, d)
    if slot is None:
        y = torch.bmm(inputs, table)
    else:
        dest = slot.transpose(0, 1)
        if dest.shape != (t, b, h, d) or dest.dtype != x.dtype or not dest.is_contiguous():
            raise ValueError("unexpected position-map target")
        y = torch.bmm(inputs, table, out=dest.view(t, b * h, d))
    return y.view(t, b, h, d).permute(1, 2, 0, 3)


class Fold:
    """Switch fixed weights without copying or rebinding parameters inside timers."""

    def __init__(self, model, log):
        torch.cuda.synchronize()
        start = perf_counter()
        self.enabled = self.check = False
        self.projections = {}
        self.calls = []
        w = model.model.layers[0].self_attn.q_proj.weight
        r = hadamard_pair().to(w.device)
        position = torch.arange(128, device=w.device)[None, :]
        self.cos, self.sin = model.model.rotary_emb(w.new_empty(1, 128, 4096), position)
        self.table = position_maps(self.cos, self.sin, r)
        for layer in model.model.layers:
            for name, width in (("q_proj", 4096), ("k_proj", 1024)):
                linear = getattr(layer.self_attn, name)
                if (
                    type(linear) is not torch.nn.Linear
                    or linear.bias is not None
                    or linear.weight.shape != (width, 4096)
                ):
                    raise ValueError("expected bias-free Llama 8B projection")
                self.projections[linear] = folded_weight(linear.weight, r)
        if len(self.projections) != 64:
            raise RuntimeError("missing Q/K weights")
        torch.cuda.synchronize()
        log(
            {
                "event": "fold_setup",
                "seconds": perf_counter() - start,
                "table_bytes": self.table.nbytes,
                "weights_bytes": sum(x.nbytes for x in self.projections.values()),
                "dtype": str(w.dtype),
            }
        )

    def start(self, name, verify):
        self.enabled = name in ("fold", "fold_sdpa")
        self.check = verify
        self.calls.clear()
        self.positions = 0

    def finish(self):
        if self.positions != 32 or len(self.calls) != 64 or (self.check and self.calls != list(self.projections)):
            raise RuntimeError("missed projection or position transform")

    def project(self, layer, weight, original):
        def invoke(x):
            self.calls.append(layer)
            return F.linear(x, weight) if self.enabled else original(x)

        return invoke

    def map_pair(self, q, k):
        return apply_maps(q, self.table), apply_maps(k, self.table)

    @contextmanager
    def install(self, llama):
        native = llama.apply_rotary_pos_emb

        def rotary(q, k, cos, sin, unsqueeze_dim=1):
            self.positions += 1
            if not self.enabled:
                return native(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
            if unsqueeze_dim != 1 or q.shape[1:] != (32, 128, 128) or k.shape[1:] != (8, 128, 128):
                raise ValueError("expected fixed unpadded prefill only")
            if self.check and (not torch.equal(cos, self.cos) or not torch.equal(sin, self.sin)):
                raise RuntimeError("unexpected position IDs or RoPE tables")
            return self.map_pair(q, k)

        with ExitStack() as ctx:
            ctx.enter_context(patch.object(llama, "apply_rotary_pos_emb", rotary))
            for layer, weight in self.projections.items():
                ctx.enter_context(patch.object(layer, "forward", self.project(layer, weight, layer.forward)))
            yield


class FoldStudy(Profile):
    @staticmethod
    def arms(decode, steps):
        Profile.arms(decode, steps)
        return ("sdpa", "center", "fold", "fused", "fold_sdpa")

    def __init__(self, q, k, v, job, prefixes, *, cache):
        super().__init__(q, k, v, job, prefixes)
        self.plain = Experiment(q, k, v, job, prefixes, exact=True, rotate=False)
        for pipe in (self.whole, self.plain.whole):
            if not pipe.center or not pipe.balance or not pipe.exact:
                raise RuntimeError("uncontrolled preparation")
            pipe.sequence_cache = cache
        if self.whole.rotation is None or self.plain.whole.rotation is not None:
            raise RuntimeError("unexpected rotation")

    def launch(self, name, layer, q, k, v, check=False):
        if name in ("center", "fold"):
            return self.plain.launch("fused", layer, q, k, v, check)
        return super().launch(name, layer, q, k, v, check)

    def checked(self, name, layer, q, k, v):
        if name in ("center", "fold"):
            return self.plain.checked("fused", layer, q, k, v)
        return super().checked(name, layer, q, k, v)


class ScaleStudy(Profile):
    """Folded path only, with ordinary and folded BF16 controls."""

    profile_arm = "fold"
    # Run new shapes first, then repeat the previous largest batch on this GPU.
    batches = (16, 32, 8)

    @staticmethod
    def arms(decode, steps):
        Profile.arms(decode, steps)
        return ("sdpa", "fold", "fold_sdpa")

    def __init__(self, q, k, v, job, prefixes, *, cache):
        super().__init__(q, k, v, job, prefixes, rotate=False)
        p = self.whole
        if q.shape[0] not in self.batches or p.rotation is not None or not (p.exact and p.center and p.balance):
            raise RuntimeError("incorrect folded scaling experiment")
        if len(p.lanes) != q.shape[0] or len(p.streams) != 8:
            raise RuntimeError("incorrect request or preparation stream count")
        p.sequence_cache = cache

    def launch(self, name, layer, q, k, v, check=False):
        return super().launch("fused" if name == "fold" else name, layer, q, k, v, check)

    def checked(self, name, layer, q, k, v):
        if name != self.profile_arm:
            raise ValueError(name)
        return super().checked("fused", layer, q, k, v)
