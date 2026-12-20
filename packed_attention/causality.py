"""Suffix interventions on actual logits. These controls earn no work credit."""

from unittest.mock import patch

import torch

from .benchmark import native_qk, readout, softmax
from .capture import _CAPTURE_LOCK
from .packed_pv import _product, pv_operands


def drift(a, b):
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError("matching sequence logits required")
    rows = []
    for first, second in zip(a.split(2), b.split(2), strict=True):
        x, y = first.float(), second.float()
        p, q = x.log_softmax(-1), y.log_softmax(-1)
        change = (x.argmax(-1) != y.argmax(-1)).float()
        kl = (p.exp() * (p - q)).sum(-1)
        tv = (p.exp() - q.exp()).abs().sum(-1) / 2
        delta = x - y
        rows.append(torch.stack((change, kl, tv, delta.square().mean(-1), delta.abs().amax(-1)), -1))
    data = torch.cat(rows).cpu()
    if not torch.isfinite(data).all():
        raise RuntimeError("nonfinite distribution change")
    flips, kl, tv, mse, peak = data.unbind(-1)
    return {
        "positions": flips.numel(),
        "top1_changes": int(flips.sum()),
        "sequences_changed": int(flips.any(1).sum()),
        "rms": float(mse.mean().sqrt()),
        "mean_kl_nats": float(kl.mean()),
        "mean_tv": float(tv.mean()),
        "p95_tv": float(tv.quantile(0.95)),
        "max_abs": float(peak.max()),
        "boundary_top1_changes": int(flips[:, -1].sum()),
        "boundary_mean_tv": float(tv[:, -1].mean()),
    }


def interventions(ids):
    shifted = ids.roll(1, dims=0)
    half = ids.clone()
    half[:, 64:] = shifted[:, 64:]
    last = ids.clone()
    last[:, -1] = (last[:, -1] + 1) % 128000
    other = ids.clone()
    other[-1] = ids[0]
    for name, inputs, b, t in (("half", half, 16, 64), ("last", last, 16, 127), ("peer", other, 15, 128)):
        if not torch.equal(ids[:b, :t], inputs[:b, :t]) or torch.equal(ids, inputs):
            raise RuntimeError("invalid prefix intervention")
        yield name, inputs, b, t


def pv_control(model, ids, attention, *, rotate_only=False):
    """All 32 layers with native linears and explicit BF16 QK. Replace only the PV stage."""
    from transformers.models.llama import modeling_llama as ll

    calls = []
    layers = {id(layer.self_attn): i for i, layer in enumerate(model.model.layers)}

    def hook(module, q, k, v, *args, **kwargs):
        i = layers[id(module)]
        if i != len(calls) or kwargs.get("dropout", 0) or abs(kwargs.get("scaling", 128**-0.5) - 128**-0.5) > 1e-8:
            raise RuntimeError("invalid attention control")
        calls.append(i)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        a, b = pv_operands(softmax(native_qk(q, k)), v, attention.basis)
        if rotate_only:
            out = readout(a.transpose(1, 2).contiguous(), b.permute(0, 3, 2, 1))
        else:
            out, _ = _product(attention.pv, a, b)
        return out.transpose(1, 2).contiguous(), None

    dispatch = type(ll.ALL_ATTENTION_FUNCTIONS)()
    dispatch["sdpa"] = hook
    with _CAPTURE_LOCK, patch.object(ll, "ALL_ATTENTION_FUNCTIONS", dispatch):
        out = model(input_ids=ids, use_cache=False).logits
    if calls != list(range(32)):
        raise RuntimeError("incomplete PV intervention")
    return out


def study(model, ids, ref, first, native, full, attention, log, dense_only, tokens):
    from .fidelity import compare_logits

    rows = {}
    for name, forward, base in (
        ("native", native, ref),
        ("integrated", full, first),
        ("dense_only", dense_only, None),
        ("pv_only", lambda x: pv_control(model, x, attention), None),
        ("rotation_only", lambda x: pv_control(model, x, attention, rotate_only=True), None),
    ):
        if base is None:
            base = forward(ids)
            log({"event": "control_accuracy", "arm": name, **compare_logits(ref, base, tokens)})
        for intervention, inputs, b, t in interventions(ids):
            other = forward(inputs)
            result = drift(base[:b, :t], other[:b, :t])
            del other
            rows.setdefault(intervention, {})[name] = result
            log({"event": "causality", "arm": name, "intervention": intervention, **result})
    return rows
