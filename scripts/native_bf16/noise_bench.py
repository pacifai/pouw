"""Matched unmasked and two-sided rank-32 BF16 projections, without hashing."""

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from bench import BATCHES, KEY, _inputs
from hopper import Hopper, fp32_self_test
from rank32 import RANK, BenchmarkKernel, correct_, perturb, row_factor
from serving import _snapshot
from study import differences, projections
from torch.nn.functional import linear


def _norm(x):
    return torch.linalg.vector_norm(x, dtype=torch.float32).item()


def _measure(fn, count, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(count):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1e6 / count


def _error(clean, actual):
    delta = actual.float() - clean.float()
    return dict(
        bit_mismatches=differences(clean, actual),
        squared_error=_norm(delta) ** 2,
        max_abs=delta.abs().max().item(),
        top1_changes=int((clean.argmax(1) != actual.argmax(1)).sum()),
    )


def _accuracy(kernel, x, w, name, seed, clean):
    plan = kernel.plans[name]
    kernel.begin(seed)
    u = row_factor(x, kernel.noise_scale, kernel.activations)
    a = perturb(x, u, plan.f)
    raw = kernel.product(a, plan.weight)
    before = raw.bfloat16()
    corrected = correct_(raw, x, u, plan).bfloat16()
    kernel.begin(seed)
    if differences(corrected, kernel.linear(x, w, name, True)):
        raise RuntimeError("timed path differs from the accuracy check")
    return dict(
        seed=seed,
        relative_input_noise=_norm(a.float() - x.float()) / _norm(x),
        uncorrected=_error(clean, before),
        corrected=_error(clean, corrected),
    )


def _local_cases(model):
    rng = torch.Generator().manual_seed(42)
    for name, w in projections(model):
        for m in (*BATCHES, 128):
            yield name, torch.randn(m, w.shape[1], generator=rng).bfloat16(), w


@torch.inference_mode()
def isolated(cases, product, log, mode):
    previous = None
    for name, x, w in cases:
        if previous != name:
            kernel = BenchmarkKernel(product, x.device)
            prep = _measure(lambda: kernel.prepare(w, name), 1, x.device)
            shifted = kernel.plans[name].weight
            log(
                dict(
                    event="prepare",
                    mode=mode,
                    operation=name,
                    us=prep,
                    relative_weight_noise=_norm(shifted.float() - w.float()) / _norm(w),
                )
            )
            del shifted
            previous = name

        clean = kernel.linear(x, w, name, False)
        tests = [_accuracy(kernel, x, w, name, s, clean) for s in (2201, 2202, 2203)]
        kernel.begin(43)

        def trial(noisy):
            return _measure(lambda: kernel.linear(x, w, name, noisy), 10 if x.is_cuda else 1, x.device)

        trial(False)
        trial(True)
        pairs = []
        for i in range(8):
            order = (False, True) if i % 2 == 0 else (True, False)
            pair = {flag: trial(flag) for flag in order}
            pairs.append([pair[False], pair[True]])
        log(
            dict(
                event="projection",
                mode=mode,
                operation=name,
                rows=len(x),
                width=len(w),
                k=x.shape[1],
                reference_energy=_norm(clean) ** 2,
                values=clean.numel(),
                tests=tests,
                clean_us=statistics.median(a for a, b in pairs),
                noisy_us=statistics.median(b for a, b in pairs),
                ratio=statistics.median(b / a for a, b in pairs),
                pairs_us=pairs,
            )
        )


def main(args):
    os.environ["PATH"] = os.pathsep.join((os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ["PATH"]))
    torch.set_float32_matmul_precision("highest")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "rank32.jsonl").open("w") as f:

        def log(record):
            line = json.dumps(record, allow_nan=False)
            print(line, file=f, flush=True)
            if record["event"] not in {"projection", "noise_serving_trial"}:
                print(line, flush=True)

        log(dict(event="start", torch=torch.__version__, rank=RANK, noise_scale=1.0, device=args.device))
        if args.device == "cpu":
            # CPU linear rounds to BF16 before returning the result.
            isolated(_local_cases(args.model), lambda x, w: linear(x, w).float(), log, "cpu_bf16_output")
            isolated(_local_cases(args.model), lambda x, w: linear(x.float(), w.float()), log, "cpu_fp32_reference")
        else:
            from noise_serving import run_noise_serving

            _snapshot(args.model)
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            hopper = Hopper(KEY)
            log(dict(event="checked", gpu=torch.cuda.get_device_name(), values=fp32_self_test(hopper)))
            isolated(_inputs(args.model), hopper.fp32, log, "hopper_fp32_output")
            gc.collect()
            torch.cuda.empty_cache()
            kernel = BenchmarkKernel(hopper.fp32, "cuda")
            run_noise_serving(args.model, kernel, log, batches=BATCHES, repeats=3)
        log(dict(event="complete"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    main(parser.parse_args())
