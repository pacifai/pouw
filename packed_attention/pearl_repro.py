"""Stock Pearl on Blackwell. Compare small prompts with long serving workloads."""

import argparse
import io
import json
import os
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from . import request_vllm
from .capture import _local_provenance, _token_ids
from .fidelity import compare_logits
from .request_five import PIN, SOURCES, UPSTREAM, gateway, local_job, plugin_env
from .rotation import REVISION

QWEN = "d206ba732169f29bb77fbf80fc2c4b81d4d30782"
NAMES = {"llama": "LlamaForCausalLM", "qwen": "Qwen3MoeForCausalLM"}
VOCABS = {"llama": 128256, "qwen": 151936}
LENGTH = 8192
GEN = 1024
GROUPS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


def useful(model, b, length, generated):
    """Count causal attention, live projections, router, active experts and head."""
    total = length + generated - 1
    att = total * (total + 1) // 2
    if model == "llama":
        h = 4096
        layers = 32
        dense = h * (6144 + 4096 + 3 * 14336)
    elif model == "qwen":
        h = 2048
        layers = 48
        dense = h * (5120 + 4096 + 128 + 8 * 3 * 768)
    else:
        raise ValueError(model)
    body = layers * (total * dense + 2 * 4096 * att)
    head = generated * h * VOCABS[model]
    return b * (body + head)


def include(name, mode):
    layer = int(name.split(".")[2])
    op = name.split(".")[-1]
    if mode in ("on", "off"):
        return True
    if mode == "attention":
        return op in GROUPS[:2]
    if mode == "mlp":
        return op in GROUPS[2:]
    if mode == "except_down":
        return op != "down_proj"
    if mode.startswith("block"):
        return layer // 8 == int(mode[5:])
    if mode.startswith("skip"):
        return layer // 8 != int(mode[4:])
    if mode not in GROUPS:
        raise ValueError(mode)
    return op == mode


@contextmanager
def monitor(mode, model, b, length, generated):
    from vllm_miner import linear_op, pipeline
    from vllm_miner.job_prep import current_job
    from vllm_miner.settings import miner_settings, runtime_settings

    if current_job() is None or current_job().to_dict() != local_job().to_dict():
        raise RuntimeError("no matching benchmark job")
    if runtime_settings().min_mining_tokens != 1024 or tuple(runtime_settings().m_buckets) != (2048, 8192):
        raise RuntimeError("unexpected upstream settings")
    launch, attempt = pipeline._launch_stages, linear_op._try_mine
    launches = []
    counts = Counter()
    macs = Counter()
    layers = Counter()
    buckets = Counter()
    sizes = Counter()
    small = 0

    def record(*args, **kwargs):
        out = launch(*args, **kwargs)
        a = args[2] if len(args) > 2 else kwargs["a_launch"]
        launches.append((kwargs["layer_id"], a.shape[0], kwargs["record_hits"]))
        return out

    def mine(state, x2d, bias):
        nonlocal small
        m = x2d.shape[0]
        if m < 1024:
            small += 1
            out = attempt(state, x2d, bias)
            if out is not None:
                raise RuntimeError("unexpected mining below threshold")
            return out
        name = state.layer_name
        if mode not in ("on", "off") and not include(name, mode):
            counts["excluded"] += 1
            return None
        before = len(launches)
        out = attempt(state, x2d, bias)
        sizes[m] += 1
        if out is None:
            counts["disabled" if mode == "off" else "declined"] += 1
            return None
        if len(launches) != before + 1:
            raise RuntimeError("missing launch evidence")
        layer, physical, hits = launches[-1]
        if layer != state.layer_id or physical < m:
            raise RuntimeError("wrong launch")
        if not hits:
            counts["hits_disabled"] += 1
            return out
        op = name.split(".")[-1]
        counts["mined"] += 1
        buckets[physical] += 1
        macs[op] += m * state.n * state.k
        layers[name] += m
        return out

    metrics = {}
    with (
        patch.object(miner_settings(), "no_mining", mode == "off"),
        patch.object(linear_op, "_try_mine", mine),
        patch.object(pipeline, "_launch_stages", record),
    ):
        yield metrics
    if len(launches) != counts["mined"] + counts["hits_disabled"] or (mode == "off" and launches):
        raise RuntimeError("unattributed mining launches")
    counts["below_threshold"] = small
    work = useful(model, b, length, generated)
    if sum(macs.values()) > work or max(layers.values(), default=0) > b * (length + generated - 1):
        raise RuntimeError("more mining than live work")
    metrics.update(
        counts=dict(counts),
        buckets=dict(buckets),
        eligible_sizes=dict(sizes),
        macs=dict(macs),
        layer_count=len(layers),
        layer_rows=dict(Counter(layers.values())),
        total=work,
        fraction=sum(macs.values()) / work,
    )


class Probe(request_vllm.Serving):
    def __init__(self, llm, model):
        from vllm import SamplingParams

        self.llm = llm
        self.engine = llm.llm_engine
        self.runner = self.engine.model_executor.driver_worker.worker.model_runner
        self.model = self.runner.get_model()
        if (
            type(self.model).__name__ != NAMES[model]
            or type(self.runner).__module__ != "vllm.v1.worker.gpu.model_runner"
        ):
            raise RuntimeError(f"unexpected runner or model {type(self.model)} {type(self.runner)}")
        self.params = SamplingParams(temperature=0.0, max_tokens=9, ignore_eos=True, detokenize=False)
        self.prover = None


def short(base, model, log):
    tokens, hashes = _token_ids(base.llm.get_tokenizer(), 16, 137)
    tokens = tokens.cuda()
    log(dict(event="short_prompts", hashes=hashes))

    def one(mode, rep=None):
        with monitor(mode, model, 16, 128, 9) as metrics, patch.object(request_vllm, "VOCAB", VOCABS[model]):
            sample = base.generate(tokens, False, teacher=rep is None)
        return sample, metrics

    for rep in range(-1, 5):
        for mode in ("off", "on") if rep % 2 == 0 else ("on", "off"):
            r, m = one(mode, rep)
            log(dict(event="short_pair", rep=rep, mode=mode, timing=r.timings(), route=m))
            del r
    ref, _ = one("off")
    a = torch.stack(ref.logits, 1)
    labels = tokens[:, 127:]
    modes = ["on", "qkv_proj", "o_proj"]
    if model == "llama":
        modes += ["attention", "mlp", "gate_up_proj", "down_proj", "except_down"]
        modes += [f"block{i}" for i in range(4)] + [f"skip{i}" for i in range(4)]
    for mode in modes + ["on"]:
        r, m = one(mode)
        y = torch.stack(r.logits, 1)
        log(
            dict(
                event="quality",
                mode=mode,
                route=m,
                all=compare_logits(a, y, labels),
                prefill=compare_logits(a[:, :1], y[:, :1], labels[:, :2]),
                decode=compare_logits(a[:, 1:], y[:, 1:], labels[:, 1:]),
            )
        )
        del r, y


def run_batch(base, model, ids, mode, outputs, log, event, rep):
    from vllm import SamplingParams

    p = SamplingParams(temperature=0.0, max_tokens=outputs, ignore_eos=True, detokenize=False)
    b, length = ids.shape
    prompts = [{"prompt_token_ids": t} for t in ids.tolist()]
    step = base.engine.step
    finish = {}

    def timed(*args, **kwargs):
        ans = step(*args, **kwargs)
        now = time.perf_counter()
        for r in ans:
            if r.finished:
                finish[r.request_id] = now
        return ans

    with patch.object(base.engine, "step", timed), monitor(mode, model, b, length, outputs) as metrics:
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = base.llm.generate(prompts, p, use_tqdm=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    if len(result) != b or len(finish) != b or any(len(x.outputs[0].token_ids) != outputs for x in result):
        raise RuntimeError(f"bad completion counts {len(result)}, {len(finish)}, {b}")
    latencies = [finish[x.request_id] - start for x in result]
    p90 = statistics.quantiles(latencies, n=10, method="inclusive")[8] if b > 1 else latencies[0]
    log(
        dict(
            event=event,
            mode=mode,
            batch=b,
            inputs=length,
            outputs=outputs,
            rep=rep,
            seconds=elapsed,
            total_tps=b * (length + outputs) / elapsed,
            p90_tps=outputs / p90,
            p90_seconds=p90,
            route=metrics,
        )
    )
    return elapsed


def serve(model, path, folder, end, log):
    import miner_base
    import pearl_gemm
    import vllm
    import vllm_miner
    from vllm_miner.state import all_states

    root = Path(folder) / "clean"
    for module, source in zip((vllm_miner, miner_base, pearl_gemm), SOURCES, strict=True):
        if not Path(module.__file__).resolve().is_relative_to(root / source):
            raise RuntimeError(f"wrong source for {module.__name__}")
    revision = REVISION if model == "llama" else QWEN
    if _local_provenance(Path(path))["download_commit"] != revision or not vllm.__version__.startswith("0.28.0"):
        raise RuntimeError("wrong revision")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    extra = {"kv_cache_memory_bytes": 68 * 1024**3}
    log(dict(event="loading", revision=revision, vllm=vllm.__version__))
    llm = vllm.LLM(
        model=path,
        quantization="pearl",
        dtype="bfloat16",
        load_format="safetensors",
        trust_remote_code=False,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enable_chunked_prefill=True,
        tensor_parallel_size=1,
        max_num_seqs=48,
        max_model_len=LENGTH + GEN,
        max_num_batched_tokens=LENGTH,
        attention_config={"backend": "FLASH_ATTN"},
        seed=471,
        disable_log_stats=True,
        generation_config="vllm",
        **extra,
    )
    base = Probe(llm, model)
    states = all_states()
    inventory = Counter(f"{s.layer_name.split('.')[-1]}:{s.n}x{s.k}" for s in states)
    log(
        dict(
            event="inventory",
            shapes=dict(inventory),
            mineable=sum(int(s.mineable) for s in states),
            states=len(states),
            precision=base.model.model.layers[0].self_attn.qkv_proj.weight.dtype.__str__(),
        )
    )
    with torch.no_grad():
        short(base, model, log)
        ids, hashes = _token_ids(llm.get_tokenizer(), 48, LENGTH)
        log(dict(event="long_prompts", hashes=hashes))
        for order in (("off", "on"), ("on", "off")):
            for mode in order:
                run_batch(base, model, ids[:2], mode, 4, log, "long_warmup", -1)
        estimated, last_b = 50.0, 24
        for rep in range(2 if model == "qwen" else 1):
            for i, b in enumerate((24, 32, 48)):
                remaining = end - time.monotonic()
                reserve = 280 if model == "llama" else 0
                needed = max(55, estimated * 1.35 * b / last_b)
                if remaining < reserve + needed:
                    log(dict(event="budget_stop", left=remaining, required=reserve + needed, batch=b, rep=rep))
                    return
                estimated = 0.0
                last_b = b
                for mode in ("on", "off") if (i + rep) % 2 else ("off", "on"):
                    estimated += run_batch(base, model, ids[:b], mode, GEN, log, "long", rep)
    log(dict(event="model_complete"))


def download():
    cmd = [
        "/root/.local/bin/uvx",
        "--from",
        "huggingface_hub",
        "hf",
        "download",
        "Qwen/Qwen3-30B-A3B-FP8",
        "--revision",
        QWEN,
        "--local-dir",
        "/root/qwen",
    ]
    return subprocess.Popen(cmd, env=dict(os.environ, HF_HUB_OFFLINE="0", HF_HUB_DISABLE_PROGRESS_BARS="1"))


def run(out, model_path, seconds, log):
    if torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError("require datacenter Blackwell SM100")
    os.environ["PATH"] = os.pathsep.join((os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ["PATH"]))
    end = time.monotonic() + seconds - 36
    pin = PIN.read_text().strip()
    git = ["git", "-C", str(UPSTREAM)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != pin:
        raise RuntimeError("wrong upstream")
    log(
        dict(
            event="start",
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            pin=pin,
            model_path=model_path,
        )
    )
    done = Path("/root/pearl-repro-llama-complete")
    proc = download()
    try:
        with tempfile.TemporaryDirectory(prefix="pearl-repro-") as temporary:
            folder = Path(temporary)
            archive = subprocess.check_output([*git, "archive", "HEAD", *SOURCES])
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(folder / "clean", filter="data")
            for name, path in (("llama", model_path), ("qwen", "/root/qwen")):
                if name == "llama" and done.exists():
                    log(dict(event="prior_llama", run=done.read_text()))
                    continue
                if name == "qwen":
                    if proc.wait(timeout=max(1, end - time.monotonic() - 60)) != 0:
                        raise RuntimeError("FP8 model download failed")
                sock = folder / (name + ".sock")
                env = plugin_env("stock", folder / "clean", sock)
                if name == "qwen":
                    # The checkpoint leaves these router weights unquantized.
                    env["PEARL_IGNORED_LAYERS"] = r"re:^model\.layers\.\d+\.mlp\.gate$"
                    log(dict(event="router_exclusion", model=name, pattern=env["PEARL_IGNORED_LAYERS"]))
                with gateway(sock) as stats:
                    cmd = [
                        sys.executable,
                        "-u",
                        "-m",
                        "packed_attention.pearl_repro",
                        "--child",
                        name,
                        "--model",
                        path,
                        "--folder",
                        str(folder),
                        "--end",
                        str(end),
                        "--out",
                        str(out),
                    ]
                    subprocess.run(cmd, env=env, check=True)
                log(dict(event="gateway", model=name, counts=dict(stats)))
                if not stats["polls"] or stats["unexpected"] or stats["invalid_hits"]:
                    raise RuntimeError("session job inconsistency")
                if name == "llama":
                    done.write_text(out.name)
            log(dict(event="complete", seconds_left=end - time.monotonic()))
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--folder")
    parser.add_argument("--child", choices=["llama", "qwen"])
    parser.add_argument("--end", type=float)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--suite", choices=["pearl-repro"])
    args = parser.parse_args()
    if args.child:
        out = args.out
    else:
        args.out.mkdir(exist_ok=True, parents=True)
        out = args.out / f"{time.time_ns()}.jsonl"

    def log(obj):
        if args.child:
            obj["model"] = args.child
        line = json.dumps(obj, sort_keys=True, allow_nan=False)
        with out.open("a") as file:
            file.write(line + "\n")
        print(line, flush=True)

    if args.child:
        serve(args.child, args.model, args.folder, args.end, log)
    else:
        run(out, args.model, args.seconds, log)


if __name__ == "__main__":
    main()
