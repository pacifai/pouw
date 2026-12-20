"""End-to-end packed QK microbenchmark from real post-RoPE activations."""

import argparse
import json
import math
import os
import statistics
import time
from collections import namedtuple
from pathlib import Path

import torch

from .hopper import Pipeline
from .parallel_audit import audit

Case = namedtuple("Case", "batch queries length")


def cases(suite):
    if suite == "smoke":
        return [Case(1, 1, 128), Case(1, 128, 128)]
    if suite != "full":
        raise ValueError(suite)
    return (
        [Case(1, 1, 128), Case(1, 128, 128)]
        + [Case(b, 1, n) for n in (2048, 128) for b in (1, 2, 4, 8, 16, 32, 64) if (b, n) != (1, 128)]
        + [Case(4, 128, 128), Case(1, 512, 512), Case(1, 2048, 2048)]
    )


def native_qk(q, k):
    batch, t, _, d = q.shape
    a = q.transpose(1, 2).reshape(batch, 8, 4 * t, d)
    return (a @ k.transpose(1, 2).transpose(2, 3)).view(batch, 32, t, k.shape[1])


def softmax(logits):
    t, n = logits.shape[-2:]
    x = logits.float().mul(128**-0.5)
    if t != 1:
        mask = torch.ones(t, n, device=x.device, dtype=torch.bool).triu_(1 + n - t)
        x.masked_fill_(mask, -math.inf)
    return torch.softmax(x, -1)


def readout(probs, v):
    b, _, t, n = probs.shape
    return (probs.to(v.dtype).view(b, 8, 4 * t, n) @ v.transpose(1, 2)).view(b, 32, t, 128)


def flash(q, k, v):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if q.shape[1] not in {1, k.shape[1]}:
        raise ValueError("prefix alignment must be explicit")
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=q.shape[1] > 1, enable_gqa=True
        )


def ordinary(x):
    scale = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448
    return (x.float() / scale).clamp_(-448, 448).to(torch.float8_e4m3fn).float() * scale


def relative(x, ref):
    return float((x.float() - ref).norm() / ref.norm().clamp_min(1e-20))


def accuracy(q, k, v, scores):
    ref = native_qk(q.float(), k.float())
    ref_prob = softmax(ref)
    ref_out = readout(ref_prob, v.float())
    actual_p = softmax(scores)
    out = readout(actual_p, v)
    if not all(bool(t.isfinite().all()) for t in (scores, out, ref_out)):
        raise FloatingPointError("nonfinite scores, probabilities or attention output")
    diff = out.float() - ref_out
    # Ignore future keys in score error. They never contribute to causal attention.
    t, n = scores.shape[-2:]

    def visible(x):
        return x if t == 1 else x.tril(n - t)

    per_head = diff.transpose(0, 1).flatten(1).norm(dim=-1) / ref_out.transpose(0, 1).flatten(1).norm(dim=-1).clamp_min(
        1e-20
    )
    fp8 = native_qk(ordinary(q), ordinary(k))
    return {
        "score_relative_l2": relative(visible(scores), visible(ref)),
        "fp8_score_relative_l2": relative(visible(fp8), visible(ref)),
        "mean_probability_tv": float((actual_p - ref_prob).abs().sum(-1).mean() / 2),
        "mean_top_key_match": float((actual_p.argmax(-1) == ref_prob.argmax(-1)).float().mean()),
        "output_relative_l2": relative(out, ref_out),
        "max_head_output_relative_l2": float(per_head.max()),
        "per_head_output_relative_l2": per_head.tolist(),
        "output_max_absolute_error": float(diff.abs().max()),
        "fp8_qk_output_relative_l2": relative(readout(softmax(fp8), v), ref_out),
        "bf16_qk_output_relative_l2": relative(readout(softmax(native_qk(q, k)), v), ref_out),
    }


def timing(functions, repeats):
    for f in functions.values():
        for _ in range(3):
            f()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    names = list(functions)
    for i in range(repeats):
        for name in names[i % len(names) :] + names[: i % len(names)]:
            f = functions[name]
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            f()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop) * 1000)
    return {
        name: {
            "median_us": statistics.median(x),
            "min_us": min(x),
            "p90_us": sorted(x)[math.ceil(0.9 * len(x)) - 1],
            "samples_us": x,
        }
        for name, x in samples.items()
    }


def graph_timing(functions, repeats):
    # A graph of 16 calls amortizes host launch overhead on sub-10 us kernels.
    # The fresh path includes host-side seed derivation and cannot be graphed.
    stream = torch.cuda.Stream()
    results = {}
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name in ("bf16_qk", "packed_core", "prepared_packed_qk"):
            f = functions[name]
            for _ in range(3):
                expected = f()
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                for _ in range(16):
                    out = f()
            g.replay()
            stream.synchronize()
            for x, y in zip(
                (out,) if name == "bf16_qk" else out, (expected,) if name == "bf16_qk" else expected, strict=True
            ):
                if not torch.equal(x, y):
                    raise RuntimeError(f"graph output mismatch on {name}")
            results[name] = timing({name: g.replay}, repeats)[name]["median_us"] / 16
            del g, out, expected
    return results


def run_case(tensors, case, repeats, balance, rotate=False, graph=False):
    batch, t, length = case
    q, k, v = tensors
    q = q[:batch, length - t : length].contiguous()
    k, v = k[:batch, :length].contiguous(), v[:batch, :length].contiguous()
    if q.shape != (batch, t, 32, 128) or k.shape != (batch, length, 8, 128) or k.shape != v.shape:
        raise ValueError("incomplete real activation batch")
    torch.cuda.synchronize()
    start = time.monotonic()
    pipe = Pipeline(length, q.device, balance=balance, rotate=rotate)
    p = pipe.prepare(q, k)
    scores, total, hashes = pipe.compute(p)
    torch.cuda.synchronize()
    startup_seconds = time.monotonic() - start
    result = {"first_call_seconds": startup_seconds, "balanced": balance}
    result["coverage"] = audit(pipe, p, total, hashes, t, length)
    result["accuracy"] = accuracy(q, k, v, scores)
    actual_attention = readout(softmax(scores), v)
    native_attention = flash(q, k, v)
    result["accuracy"]["vs_flash_relative_l2"] = relative(actual_attention, native_attention.float())
    # Confirm the timed fresh-preparation path yields exactly the audited experiment.
    other, other_total, other_hashes = pipe(q, k)
    if not (torch.equal(scores, other) and torch.equal(hashes, other_hashes) and torch.equal(total, other_total)):
        raise RuntimeError("repeat of audited launch diverged")
    functions = {
        "bf16_qk": lambda: native_qk(q, k),
        "packed_core": lambda: pipe.core(p),
        "prepared_packed_qk": lambda: pipe.compute(p),
        "fresh_packed_qk": lambda: pipe(q, k),
        "explicit_bf16_attention": lambda: readout(softmax(native_qk(q, k)), v),
        "flash_bf16_attention": lambda: flash(q, k, v),
        "fresh_packed_attention": lambda: readout(softmax(pipe(q, k)[0]), v),
    }
    timings = timing(functions, repeats)
    if graph:
        result["graph_median_us_per_call"] = graph_timing(functions, repeats)

    def ratio(x, y):
        return timings[x]["median_us"] / timings[y]["median_us"]

    result.update(
        timings=timings,
        fresh_over_bf16_qk=ratio("fresh_packed_qk", "bf16_qk"),
        prepared_over_bf16_qk=ratio("prepared_packed_qk", "bf16_qk"),
        core_over_bf16_qk=ratio("packed_core", "bf16_qk"),
        attention_over_flash=ratio("fresh_packed_attention", "flash_bf16_attention"),
        attention_over_explicit=ratio("fresh_packed_attention", "explicit_bf16_attention"),
    )
    return result


@torch.no_grad()
def main():
    from .capture import capture

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    suites = ("rotation", "prep", "cache", "fusion", "profile", "fold", "scale", "prep-sweep", "graph-ab", "factorial")
    suites += (
        "integrated",
        "isolation",
        "isolation-pad",
        "request-vllm",
        "request-profile",
        "request-five",
        "request-rotation",
        "request-kernel-ab",
    )
    parser.add_argument("--suite", choices=("smoke", "full", *suites), default="full")
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument(
        "--fusion-long-only",
        action="store_true",
        help="Isolate the batch-8 2,048-key decode A/B with CUDA stage checks",
    )
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 15, 31])
    args = parser.parse_args()
    if args.fusion_long_only and args.suite != "fusion":
        parser.error("--fusion-long-only requires --suite fusion")
    if args.repeats < 3:
        raise ValueError("at least three samples required")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("Hopper required for the QK benchmark")
    torch.set_float32_matmul_precision("highest")
    os.environ.setdefault("PACKED_AUDIT_WORKERS", "12")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = str(time.time_ns())

    def log(obj):
        line = json.dumps(obj, allow_nan=False, sort_keys=True)
        with (args.out / (stamp + ".jsonl")).open("a") as file:
            file.write(line + "\n")
        print(line, flush=True)

    tasks = [] if args.suite in suites else cases(args.suite)
    if args.suite in suites:
        args.layers = list(range(32))
    log(
        {
            "event": "start",
            "suite": args.suite,
            "layers": args.layers,
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name(),
            "kernel": "sm90a_wgmma_transposed_m64n8k32_decode_m64n64k32_prefill",
            "cuda": torch.version.cuda,
            "cases": list(tasks),
            "scope": (
                "five vLLM routes including stock and strict Pearl, local jobs"
                if args.suite == "request-five"
                else "packed QK and PV, dense and full head, local diagnostic job"
                if args.suite
                in (
                    "integrated",
                    "isolation",
                    "isolation-pad",
                    "request-vllm",
                    "request-profile",
                    "request-rotation",
                    "request-kernel-ab",
                )
                else "packed QK only, unprotected BF16 PV, diagnostic jobs and local exhaustive opening replay"
            ),
        }
    )
    if args.suite == "request-kernel-ab":
        from .request_kernel_ab import run

        run(args.model, log)
        return
    if args.suite == "request-rotation":
        from .request_rotation import run

        run(args.model, log)
        return
    if args.suite == "request-five":
        from .request_five import run

        run(args.model, log, args.out / (stamp + ".jsonl"))
        return
    if args.suite in ("request-vllm", "request-profile"):
        from .request_vllm import run

        run(args.model, log, profile=args.suite == "request-profile")
        return
    # Exercise the compiled kernel before the expensive model pass. Never time synthetic cases as real.
    from .audit import check_launch
    from .packed_qk import fp8window
    from .wgmma import launch

    torch.manual_seed(20261213)
    if args.suite in ("factorial", "integrated", "isolation", "isolation-pad"):
        from .factorial import build_extensions

        if args.suite == "isolation-pad":
            from concurrent.futures import ThreadPoolExecutor

            from .isolated_cuda import extension

            with ThreadPoolExecutor(1) as pool:
                extra = pool.submit(extension)
                build_extensions()
                extra.result()
        else:
            build_extensions()
    # Preflight the commitment path independently of the integrated GPU kernel.
    for queries in (1, 16):
        pipe = Pipeline(128, torch.device("cuda:0"))
        q = torch.randn(2, queries, 32, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(2, 128, 8, 128, device="cuda", dtype=torch.bfloat16)
        p = pipe.prepare(q, k)
        from .hopper import recover
        from .packed_qk import ticket

        local = torch.stack(
            [
                torch.stack(
                    [
                        fp8window(x.float().cpu()[:, i : i + 128], y.float().cpu()[:, i : i + 128])
                        for i in range(0, 1024, 128)
                    ]
                )
                for x, y in zip(p.ready.x, p.ready.y, strict=True)
            ]
        )
        total = torch.zeros_like(local[:, 0])
        for part in local.unbind(1):
            total += part
        hashes = torch.tensor(
            [
                [
                    list(ticket(t[i : i + 4, j : j + 64], bytes(key.cpu())))
                    for i in range(0, 4 * queries, 4)
                    for j in (0, 64)
                ]
                for t, key in zip(total, p.ready.keys, strict=True)
            ],
            dtype=torch.uint8,
        ).reshape(2, queries, 2, 32)
        checks = audit(pipe, p, total, hashes, queries, 128)
        err = relative(recover(p.ready, local.cuda(), p.sa, p.sb), native_qk(q.float(), k.float()))
        if checks["matched_admissible"] == 0 or err > 0.1:
            raise RuntimeError(f"Preparation or recovery failed: {checks}, {err}")
        log({"event": "prep_only_preflight", "queries": queries, "relative_l2": err})
    for m in (4, 16, 32):
        a = torch.randn(2, m, 1024, device="cuda").to(torch.float8_e4m3fn)
        b = torch.randn(2, 128, 1024, device="cuda").to(torch.float8_e4m3fn)
        key = torch.randint(0, 256, (2, 32), device="cuda", dtype=torch.uint8)
        local, total, digests = launch(a, b, key)
        check_launch(total, digests, key)
        if m in (4, 16):
            # Check individual scores too. A head permutation can preserve a sum.
            x, y = a[0].float().cpu(), b[0, :64].float().cpu()
            for h in range(8):
                block = slice(128 * h, 128 * (h + 1))
                expected = fp8window(x[:, block], y[:, block])
                got = local[0, h, :, :64].cpu()
                if not torch.equal(got, expected):
                    exact = x[:, block] @ y[:, block].T
                    rr, cc = (got != expected).nonzero()[0]
                    print(
                        "replay comparison",
                        int((got != expected).sum()),
                        "of",
                        expected.numel(),
                        "relative error vs fp32",
                        relative(got, exact),
                        relative(expected, exact),
                        "max diff",
                        float((got - expected).abs().max()),
                        "first diff",
                        [float(s[rr, cc]) for s in (got, expected, exact)],
                        "got",
                        got[0, :8].tolist(),
                        "expected",
                        expected[0, :8].tolist(),
                        flush=True,
                    )
                    for shift in [0, 3, 6]:
                        u, w = (
                            a.float().mul(2**shift).clamp_(-448, 448).to(a.dtype),
                            b.float().mul(2**shift).clamp_(-448, 448).to(b.dtype),
                        )
                        z = launch(u, w, key)[0][0, h, :, :64].cpu()
                        xx, yy = u[0, :, block].float().cpu(), w[0, :64, block].float().cpu()
                        print("scaled", shift, "mismatches", int((fp8window(xx, yy) != z).sum()), flush=True)
                    raise RuntimeError(f"SM90 local result differs from the H100 replay at head {h}")
        ordered = torch.zeros_like(total)
        for part in local.unbind(1):
            ordered += part
        if not torch.equal(ordered, total):
            raise RuntimeError("wrong promotion order")
        if relative(total, a.float() @ b.float().transpose(1, 2)) > 0.02:
            raise RuntimeError("kernel product layout check failed")
    log({"event": "synthetic_layout_ok"})
    if args.suite in ("isolation", "isolation-pad"):
        from functools import partial

        from .integrated import run
        from .isolated_cuda import extension
        from .isolation_ab import study

        extension()
        log({"event": "isolated_extension_ready"})
        run(
            args.model,
            log,
            min(args.repeats, 6),
            experiment=partial(study, fixed_padding=args.suite == "isolation-pad"),
        )
        return
    if args.suite == "integrated":
        from .integrated import run

        run(args.model, log, args.repeats)
        return
    if args.suite in ("prep-sweep", "graph-ab", "factorial"):
        from .prep_sweep import run

        run(args.model, log, graph_ab=args.suite == "graph-ab", factorial=args.suite == "factorial")
        return
    if args.suite in ("fusion", "profile", "fold", "scale"):
        from .fusion_ab import run

        run(
            args.model,
            log,
            args.out,
            long_only=args.fusion_long_only,
            profile=args.suite != "fusion",
            fold=args.suite in ("fold", "scale"),
            scale=args.suite == "scale",
        )
        return
    if args.suite == "cache":
        from .cache_ab import run

        run(args.model, log, args.out)
        return
    if args.suite == "prep":
        from .prep_ab import run

        run(args.model, log, args.out)
        return
    if args.suite == "rotation":
        from .rotation import run

        run(args.model, log, args.out)
        return
    data, metadata = capture(args.model, args.layers, max(c.batch for c in tasks), max(c.length for c in tasks))
    log({"event": "capture", "metadata": metadata})
    count = 0
    for c in tasks:
        if c == Case(1, 512, 512):
            from .fidelity import evaluate

            log({"event": "model_start"})
            log(evaluate(args.model, log, timing, native_qk, readout, softmax))
        for layer in args.layers:
            # Repeat representative small cases without head balancing.
            for balance in [True, False] if c.batch == 1 and c.length == 128 else [True]:
                row = dict(layer=layer, **c._asdict(), balanced=balance)
                log(dict(event="case_start", **row))
                result = run_case(data[layer], c, args.repeats, balance, graph=balance and layer == args.layers[0])
                log(dict(event="measurement", **{**row, **result}))
                count += 1
    if args.suite == "full":
        for c in [Case(1, 1, 128), Case(8, 1, 2048), Case(1, 128, 128)]:
            for layer in args.layers:
                log({"event": "rotation_start", "layer": layer, **c._asdict()})
                result = run_case(data[layer], c, args.repeats, True, rotate=True)
                log({"event": "rotation", "layer": layer, **c._asdict(), **result})
    log({"event": "complete", "measurements": count})


if __name__ == "__main__":
    main()
