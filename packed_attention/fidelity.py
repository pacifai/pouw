"""Teacher-forced prefill with every Llama attention layer consuming recovered scores."""

import math
from pathlib import Path

import torch

from .capture import _CAPTURE_LOCK, _token_ids
from .hopper import Pipeline
from .parallel_audit import audit


def compare_logits(reference, actual, ids):
    """Compare predictions for all positions where a next token is provided."""
    target = ids[:, 1:].reshape(-1)
    if reference.shape != actual.shape or ids.shape[1] not in (reference.shape[1], reference.shape[1] + 1):
        raise ValueError("misaligned model targets")
    ref, got = (x[:, : ids.shape[1] - 1].reshape(len(target), -1).float() for x in (reference, actual))
    if not torch.isfinite(ref).all() or not torch.isfinite(got).all():
        raise RuntimeError("nonfinite logits")
    p, q = ref.log_softmax(-1), got.log_softmax(-1)
    ref_nll, actual_nll = (-x.gather(1, target[:, None]).mean() for x in (p, q))
    return {
        "predictions": len(target),
        "agreement_top1": float((ref.argmax(-1) == got.argmax(-1)).float().mean()),
        "original_top1_accuracy": float((ref.argmax(-1) == target).float().mean()),
        "actual_top1_accuracy": float((got.argmax(-1) == target).float().mean()),
        "mean_kl_nats": float((p.exp() * (p - q)).sum(-1).mean()),
        "original_nll_nats": float(ref_nll),
        "actual_nll_nats": float(actual_nll),
        "delta_nll_nats": float(actual_nll - ref_nll),
    }


@torch.no_grad()
def evaluate(path, log, timing, native_qk, readout, softmax, *, pipeline=None, metrics=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.llama import modeling_llama

    b, n = 2, 128
    if not Path(path).is_dir():
        raise ValueError("all-layer comparison requires the captured local checkpoint")
    options = {"local_files_only": True, "trust_remote_code": False, "token": False}
    tok = AutoTokenizer.from_pretrained(path, **options)
    ids, prompts = _token_ids(tok, b, n)
    ids = ids.cuda()
    model, info = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        use_safetensors=True,
        output_loading_info=True,
        **options,
    )
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError("incomplete model for prediction test")
    model.eval()
    layers = {id(layer.self_attn): i for i, layer in enumerate(model.model.layers)}
    if len(layers) != 32 or model.config._attn_implementation != "sdpa":
        raise RuntimeError("unexpected Llama layer count/backend")
    pipe = pipeline if pipeline is not None else Pipeline(n, ids.device)
    original = modeling_llama.ALL_ATTENTION_FUNCTIONS
    native = original["sdpa"]
    active = ""
    called = []
    opening_results = []

    def attention(module, query, key, value, *args, **kwargs):
        index = layers[id(module)]
        if index != len(called):
            raise RuntimeError("repeated or skipped layer")
        called.append(index)
        if active == "sdpa":
            return native(module, query, key, value, *args, **kwargs)
        if not math.isclose(kwargs.get("scaling", 128**-0.5), 128**-0.5) or kwargs.get("dropout", 0) != 0:
            raise ValueError("unexpected scale or dropout")
        # All input rows have equal length, no padding, no sliding window and no cache.
        q, k, v = (x.transpose(1, 2) for x in (query, key, value))
        if q.shape != (b, n, 32, 128) or k.shape != (b, n, 8, 128) or k.shape != v.shape:
            raise RuntimeError("unexpected attention inputs")
        if active == "explicit":
            scores = native_qk(q, k)
        elif active in ("packed", "verified"):
            p = pipe.prepare(q, k)
            scores, total, hashes = pipe.compute(p)
            if active == "verified":
                result = audit(pipe, p, total, hashes, n, n)
                if metrics is not None:
                    result["accuracy"] = metrics(q, k, v, scores)
                opening_results.append(result)
                log({"event": "layer_audit", "layer": index, **result})
        else:
            raise RuntimeError("unknown attention arm")
        return readout(softmax(scores), v).transpose(1, 2).contiguous(), None

    def forward(arm):
        nonlocal active
        called.clear()
        active = arm
        logits = model(input_ids=ids, use_cache=False).logits
        if len(called) != 32:
            raise RuntimeError("missing QK execution in model forward")
        return logits

    with _CAPTURE_LOCK:
        try:
            dispatch = type(original)()
            dispatch["sdpa"] = attention
            modeling_llama.ALL_ATTENTION_FUNCTIONS = dispatch
            ref = forward("sdpa")
            explicit = forward("explicit")
            actual = forward("verified")
            if len(opening_results) != 32:
                raise RuntimeError("incomplete all-layer audit")
            if metrics is not None and not torch.equal(forward("packed"), actual):
                raise RuntimeError("timed model path does not reproduce audited logits")
            times = timing(
                {
                    "sdpa": lambda: forward("sdpa"),
                    "explicit": lambda: forward("explicit"),
                    "packed": lambda: forward("packed"),
                },
                7,
            )
            total = sum(row["useful_causal_qk_macs"] for row in opening_results)
            eligible = sum(row["eligible_causal_qk_macs"] for row in opening_results)
            matched = sum(row["matched_causal_qk_macs"] for row in opening_results)
            return {
                "event": "model",
                "batch": b,
                "length": n,
                "prompt_sha256": prompts,
                "timings": times,
                "packed_vs_sdpa": compare_logits(ref, actual, ids),
                "explicit_vs_sdpa": compare_logits(ref, explicit, ids),
                "packed_vs_explicit": compare_logits(explicit, actual, ids),
                "qk_policy_eligible_fraction": eligible / total,
                "qk_matched_fraction": matched / total,
                "qk_layers": len(called),
                "other_products_protected": False,
                "remote_accepted_macs": 0,
            }
        finally:
            modeling_llama.ALL_ATTENTION_FUNCTIONS = original
