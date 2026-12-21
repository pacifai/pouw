"""Two-sided rank-32 arithmetic control. The random factors are benchmark fixtures only."""

import math
from dataclasses import dataclass

import torch

RANK = 32


def _unit(rows, rng):
    draws = torch.randint(-128, 128, (rows, RANK), generator=rng, device=rng.device)
    samples = (draws + (draws >= 0)).float()
    return samples / torch.linalg.vector_norm(samples, dim=1, keepdim=True)


def row_factor(a, scale, rng):
    # Independent unit rows have dot-product RMS 1/sqrt(rank).
    lengths = torch.linalg.vector_norm(a, dim=1, keepdim=True, dtype=torch.float32)
    return (_unit(a.size(0), rng) * (lengths * (scale * math.sqrt(RANK / a.size(1))))).bfloat16()


def _project(a, b):
    if a.is_cuda:
        return torch.mm(a, b.T, out_dtype=torch.float32)
    return a.float() @ b.float().T


def perturb(a, u, f):
    # Round the shifted operand once. The correction uses the intended low-rank term.
    return _project(u, f).add_(a).bfloat16()


@dataclass
class Plan:
    source: torch.Tensor
    weight: torch.Tensor
    f: torch.Tensor
    g: torch.Tensor
    v: torch.Tensor
    wf: torch.Tensor
    ftg: torch.Tensor


def prepare(w, scale, rng):
    k = w.shape[1]
    f = _unit(k, rng).bfloat16()
    g = _unit(k, rng).bfloat16()
    v = row_factor(w, scale, rng)
    return Plan(w, perturb(w, v, g), f, g, v.float(), _project(w, f.T), _project(f.T, g.T))


def correct_(product, x, u, plan):
    """Subtract U(WF)^T + (XG + U(F^T G))V^T in FP32, including the cross term once."""
    u32 = u.float()
    xg = _project(x, plan.g.T).addmm_(u32, plan.ftg)
    product.addmm_(u32, plan.wf.T, alpha=-1)
    product.addmm_(xg, plan.v.T, alpha=-1)
    return product


class BenchmarkKernel:
    """Use one main multiplication implementation in both arms, with no checkpointing."""

    def __init__(self, product, device, noise_scale=1.0, weight_seed=32017):
        self.product = product
        self.noise_scale = noise_scale
        self.weights = torch.Generator(device=device).manual_seed(weight_seed)
        self.activations = torch.Generator(device=device)
        self.plans = {}

    def prepare(self, w, name):
        if name in self.plans or w.dtype != torch.bfloat16 or w.ndim != 2:
            raise ValueError(f"unexpected repeated or invalid weight {name}")
        self.plans[name] = prepare(w, self.noise_scale, self.weights)

    def begin(self, seed):
        self.activations.manual_seed(seed)

    def linear(self, x, w, name, noisy):
        plan = self.plans[name]
        if plan.source.data_ptr() != w.data_ptr() or x.dtype != torch.bfloat16 or w.shape != plan.weight.shape:
            raise ValueError(f"matrix changed for {name}")
        if not noisy:
            return self.product(x, w).bfloat16()
        u = row_factor(x, self.noise_scale, self.activations)
        shifted = perturb(x, u, plan.f)
        product = self.product(shifted, plan.weight)
        return correct_(product, x, u, plan).bfloat16()
