"""Separate timing pass with lossless export for offline CPU verification.

Only public prompts. Each emitted proof record is pending until local replay.
"""

import gc
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from .audit import check_launch
from .cache_ab import Experiment, check_outputs, compare_products
from .capture import _local_provenance, _token_ids
from .fidelity import compare_logits
from .fold_ab import Fold
from .noise_regression import A_HEADER, B_HEADER
from .prep_ab import same, time_calls
from .rotation import REVISION

BASE = Path("/root/scale-export")


def emit(**fields):
    line = json.dumps(fields, allow_nan=False)
    with (BASE / "capture.jsonl").open("a") as f:
        f.write(line + "\n")


def opening_records(p, total, hashes, batch):
    from pouw.upstream import EncodedMatrix

    check_launch(total, hashes, p.ready.keys)
    keys = p.ready.keys.cpu().numpy()
    openings = hashes.cpu().numpy()
    a, b = p.a.cpu(), p.b.cpu()
    planes = [torch.stack(group).cpu() for group in zip(*p.proofs, strict=True)]
    rows = []
    for idx in range(batch):
        ma, mb = (EncodedMatrix.encode(x[idx].contiguous()) for x in (a, b))
        for plane, actual in zip((*ma.planes(), *mb.planes()), planes, strict=True):
            same(plane, actual[idx], "export.encoded")
        data = b"".join(x.tobytes() for x in (ma.codes, ma.scales, mb.codes, mb.scales, keys[idx], openings[idx]))
        if len(data) != 827424:
            raise ValueError(f"bad opening {len(data)}")
        rows.append(data)
    return rows


def save(p, total, hashes, layer, batch, expected):
    rows = opening_records(p, total, hashes, batch)
    digest = [hashlib.sha256(r).hexdigest() for r in rows]
    if expected is not None:
        if digest != expected[batch, layer]:
            raise RuntimeError("changed opening bytes in timing pass")
    elif batch == 32:
        # Publish each complete layer atomically. Bytes are fixed-format and contain no pickle.
        tmp = BASE / "layer.tmp"
        tmp.write_bytes(b"".join(rows))
        tmp.replace(BASE / f"{layer:02}.bin")
    emit(event="pending", batch=batch, layer=layer, sha256=digest)


def run(model, tok, job, fold, batch, timing_scope, expected, repeats):
    from transformers.models.llama import modeling_llama as ll

    inp, prompts = _token_ids(tok, batch, 129)
    inp = inp.cuda()
    layers = {id(x.self_attn): i for i, x in enumerate(model.model.layers)}
    native = ll.ALL_ATTENTION_FUNCTIONS["sdpa"]
    experiment = None
    seen = []

    def hook(module, q, k, v, *args, **kwargs):
        nonlocal experiment
        i = layers[id(module)]
        if i != len(seen):
            raise RuntimeError("skipped layer")
        seen.append(i)
        if active in ("sdpa", "fold_sdpa"):
            return native(module, q, k, v, *args, **kwargs)
        if active != "fold" or kwargs.get("dropout", 0) or abs(kwargs.get("scaling", 128**-0.5) - 128**-0.5) > 1e-8:
            raise RuntimeError("invalid path")
        x, y, z = (t.transpose(1, 2) for t in (q, k, v))
        if x.shape != (batch, 128, 32, 128) or y.shape != (batch, 128, 8, 128) or z.shape != y.shape:
            raise ValueError("invalid attention geometry")
        if experiment is None:
            experiment = Experiment(x, y, z, job, [], exact=True, rotate=False)
        products, out = experiment.launch("fused", i, x, y, z)
        if export:
            ref, _ = experiment.launch("whole", i, x, y, z)
            compare_products(ref, products)
            check_outputs(x, y, z, out, ref[0][1])
            ((p, _, total, hashes),) = products
            save(p, total, hashes, i, batch, expected)
        return out.transpose(1, 2).contiguous(), None

    active, export = None, False

    def forward(name, check=False):
        nonlocal active, export
        active, export = name, check
        seen.clear()
        fold.start(name, check)
        result = model(input_ids=inp[:, :128], use_cache=False).logits
        fold.finish()
        if seen != list(range(32)) or result.shape[:2] != (batch, 128):
            raise RuntimeError("incomplete forward")
        return result

    dispatch = type(ll.ALL_ATTENTION_FUNCTIONS)()
    dispatch["sdpa"] = hook
    with fold.install(ll), patch.object(ll, "ALL_ATTENTION_FUNCTIONS", dispatch):
        with timing_scope():
            timings = time_calls({n: (lambda n=n: forward(n)) for n in ("sdpa", "fold", "fold_sdpa")}, repeats)
        emit(event="timing", batch=batch, prompts=prompts, times=timings)
        ref = forward("sdpa")
        clean = compare_logits(ref, forward("fold_sdpa"), inp)
        logits = forward("fold", True)
        same(logits, forward("fold"), "checked logits")
        emit(event="accuracy", batch=batch, clean=clean, fold=compare_logits(ref, logits, inp))


@torch.no_grad()
def main(*, timing_scope=nullcontext, expected=None, replicate=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pouw.upstream.job_header import JobHeader, WeightsKey

    BASE.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    path = "/root/model"
    info = _local_provenance(Path(path))
    if info.get("download_commit") != REVISION:
        raise RuntimeError("checkpoint changed")
    job = WeightsKey(bytes.fromhex(B_HEADER)), JobHeader(bytes.fromhex(A_HEADER))
    emit(event="design", a_header=A_HEADER, b_header=B_HEADER, model=info, torch=str(torch.__version__))
    opts = {"local_files_only": True, "trust_remote_code": False, "token": False}
    tok = AutoTokenizer.from_pretrained(path, **opts)
    model, detail = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        use_safetensors=True,
        output_loading_info=True,
        **opts,
    )
    if any(detail.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("incomplete model")
    model.eval()
    fold = Fold(model, lambda x: emit(**x))
    for b in (8, 16, 32) if replicate else (32, 16, 8):
        run(model, tok, job, fold, b, timing_scope, expected, 33 if replicate else 13)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
    emit(event="complete")


if __name__ == "__main__":
    main()
