"""Run the matched Hopper projection and vLLM experiments on one H100."""

import argparse
import gc
import json
import os
import statistics
import sys
from pathlib import Path

import torch
from hopper import PERIODS, Hopper, self_test
from safetensors import safe_open
from serving import INTERVALS, WIDTHS, _snapshot, run_serving
from study import differences
from torch.nn.functional import linear

BATCHES = (1, 2, 4, 8, 16)
KEY = bytes(range(32))  # Fixed public fixture for repeatability. No work credit.


def _inputs(path):
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    rng = torch.Generator().manual_seed(17)

    def weight(name):
        with safe_open(path / index[name], framework="pt") as f:
            return f.get_tensor(name)

    def rand(m, k):
        return torch.randn(m, k, generator=rng).to(device="cuda", dtype=torch.bfloat16)

    for name, parts in {
        "qkv": ["self_attn.q", "self_attn.k", "self_attn.v"],
        "o": ["self_attn.o"],
        "gate_up": ["mlp.gate", "mlp.up"],
        "down": ["mlp.down"],
        "head": [],
    }.items():
        if parts:
            w = torch.cat([weight(f"model.layers.0.{p}_proj.weight") for p in parts]).cuda()
        else:
            w = weight("lm_head.weight").cuda()
        if w.shape != WIDTHS.get(name, (128256, 4096)) or w.dtype != torch.bfloat16:
            raise ValueError(f"unexpected weight for {name}")
        for rows in (*BATCHES, 128):
            yield name, rand(rows, w.size(1)), w

    key = rand(8192, 128)
    vt = rand(8192, 128).T.contiguous()
    for rows in (1, 128):
        query = rand(rows, 128)
        yield "isolated_qk", query, key
        scores = linear(query, key).float() / (128**0.5)
        future = torch.ones_like(scores, dtype=torch.bool).triu(8192 - rows + 1)
        yield "isolated_pv", scores.masked_fill(future, -torch.inf).softmax(-1).bfloat16(), vt


def _time(graph, launches):
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for _ in range(launches):
        graph.replay()
    end.record()
    end.synchronize()
    return 1000 * begin.elapsed_time(end) / launches


def _isolated(name, x, w, kernel, log):
    graphs, results, expected_digests = {}, {}, {}
    for period in INTERVALS:

        def call(p=period):
            if p is None:
                return linear(x, w), None
            return kernel(x, w, p)

        for _ in range(3):
            call()
        graph = graphs[period] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y, digest = call()
        results[period] = y, digest
        graph.replay()
        if not torch.isfinite(y).all():
            raise RuntimeError("nonfinite projection")
        if period:
            if not digest.ne(0).any(-1).all():
                raise RuntimeError("empty digest")
            expected_digests[period] = digest.clone()

    trials = []
    for i in range(8):
        order = INTERVALS[i:] + INTERVALS[:i]
        trials.append({p: _time(graphs[p], 20) for p in order})
    m, k = x.shape
    for p, (y, digest) in results.items():
        if p and not torch.equal(digest, expected_digests[p]):
            raise RuntimeError("unstable digest")
        log(
            dict(
                event="isolated",
                operation=name,
                rows=m,
                n=w.size(0),
                k=k,
                interval=p,
                checkpoints=(k + p - 1) // p if p else 0,
                values=y.numel(),
                mismatches_a=differences(results[None][0], y),
                mismatches_b=differences(results[0][0], y),
                digest_bytes=digest.nbytes if p else 0,
                median_us=statistics.median(t[p] for t in trials),
                samples_us=[t[p] for t in trials],
                ratio_to_a=statistics.median(t[p] / t[None] for t in trials),
                ratio_to_b=statistics.median(t[p] / t[0] for t in trials),
            )
        )


@torch.inference_mode()
def run_isolated(model, kernel, log):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name, x, w in _inputs(model):
            _isolated(name, x, w, kernel, log)
    stream.synchronize()


def main(model, out):
    # Directly launching a virtualenv's Python leaves its Ninja executable off PATH.
    os.environ["PATH"] = os.pathsep.join((os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ["PATH"]))
    _snapshot(model)
    if INTERVALS != (None, 0, *PERIODS):
        raise ValueError("inconsistent interval sweep")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "bf16.jsonl").open("w") as f:

        def log(record):
            line = json.dumps(record, allow_nan=False)
            print(line, file=f, flush=True)
            if record["event"] not in {"serving_trial", "serving_audit", "isolated"}:
                print(line, flush=True)

        kernel = Hopper(KEY)
        log(dict(event="device", gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda))
        log(dict(event="checked", tiles=self_test(kernel)))
        run_isolated(model, kernel, log)
        log(dict(event="isolated_complete"))
        gc.collect()
        torch.cuda.empty_cache()
        run_serving(model, kernel, log, batches=BATCHES, repeats=3)
        log(dict(event="complete", fresh_work_credit_macs=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.model, args.out)
