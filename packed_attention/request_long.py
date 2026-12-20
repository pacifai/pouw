"""Matched Llama serving runs on Hopper, with token-level mining counters."""

import argparse
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from blake3 import blake3
from miner_base.protocol import commitment_keys

from .capture import _local_provenance, _token_ids
from .pearl_repro import GEN, GROUPS, LENGTH, Probe, useful
from .request_five import PIN, SOURCES, UPSTREAM, gateway, local_job, plugin_env
from .request_ops import TAGS, Products
from .request_sm90 import DenseGemm
from .rotation import REVISION

BATCH = 24
SPACING = 1100
WIDTHS = dict(zip(GROUPS, (6144 * 4096, 4096**2, 28672 * 4096, 14336 * 4096), strict=True))
ORDER = [(i, n) for i in range(32) for n in ("qkv", "o", "gate_up", "down")]
DENSE = 32 * sum(WIDTHS.values())


def split_jobs(entries):
    """Map scheduled rows to independent 128-token prompt blocks or 4-row decode statements."""
    pre, dec, ps, ds = [], [], [], []
    restore = []
    row = 0
    for req, offset, n, serial in entries:
        if req not in range(BATCH) or n < 1 or offset < 0 or offset + n > LENGTH + GEN - 1:
            raise ValueError("invalid request")
        if offset < LENGTH:
            if offset + n > LENGTH:
                raise ValueError("prefill crossed request boundary")
            restore.extend(range(len(pre), len(pre) + n))
            count = (n + 127) // 128
            pre.extend(range(row, row + n))
            pre.extend([row + n - 1] * (count * 128 - n))
            ps.extend(req * SPACING + serial + j for j in range(count))
        else:
            if n != 1:
                raise ValueError("unexpected speculation")
            count = 1
            restore.append(-1 - len(dec))
            dec.append(row)
            ds.append(req * SPACING + serial)
        if serial < 0 or serial + count > SPACING:
            raise ValueError("request key overflow")
        row += n
    if row > LENGTH or len(ps) > 65 or len(ds) > BATCH or not row:
        raise ValueError("unexpected vLLM schedule")
    if ps:
        b = next(b for b in (16, 64, 65) if b >= len(ps))
        pre.extend([pre[-1]] * (b * 128 - len(pre)))
        ps.extend(range(BATCH * SPACING, BATCH * SPACING + b - len(ps)))
    if ds:
        dec.extend([dec[-1]] * (32 - len(ds)))
        ds.extend(range(BATCH * SPACING + 65, BATCH * SPACING + 97 - len(ds)))
    restore = [r if r >= 0 else len(pre) - r - 1 for r in restore]
    return pre, ps, dec, ds, restore


def coverage(batch, generated, prompt_rows, decode_rows):
    p = useful("llama", batch, LENGTH, 1)
    total = useful("llama", batch, LENGTH, generated)
    result = {}
    for name, counter, work in (
        ("prefill", prompt_rows, p),
        ("decode", decode_rows, total - p),
        ("total", prompt_rows + decode_rows, total),
    ):
        if not work:
            if sum(counter.values()):
                raise RuntimeError("credit without work")
            continue
        actual = {op: counter[op] * WIDTHS[op] for op in GROUPS}
        if sum(actual.values()) > work:
            raise RuntimeError("invalid coverage")
        result[name] = dict(
            fraction=sum(actual.values()) / work, covered=sum(actual.values()), total=work, by_projection=actual
        )
    return result


def owner_table(p):
    # Same child nonce construction as isolated.child, with a larger slot range.
    raw = bytearray()
    for layer, name in ORDER:
        tag = TAGS[layer, name]
        prefix = b"pouw/isolated/v1" + p.master.raw + tag.to_bytes(4, "little")
        for j in range(BATCH * SPACING + 97):
            nonce = blake3(prefix + j.to_bytes(4, "little")).digest()
            raw.extend(commitment_keys(p.master.raw[:36] + nonce + p.master.raw[68:], p.key.raw)[0])
    return torch.frombuffer(raw, dtype=torch.uint8).view(len(ORDER), -1, 32).to(p.device)


class Optimized:
    def __init__(self, model, log):
        self.p = Products(model, log, include_head=False)
        self.p.dense_gemm = DenseGemm()
        if list(self.p.modules) != ORDER:
            raise RuntimeError("wrong layer inventory")
        self.owners = owner_table(self.p)
        self.graphs = {}
        log(dict(event="keys_ready", bytes=torch.cuda.memory_allocated()))

    def configure(self, entries):
        pre, ps, dec, ds, restore = split_jobs(entries)
        if len(restore) != 8192 or not ps or min(restore) < 0 or max(restore) >= len(pre) + len(dec):
            raise RuntimeError("invalid mixed-step map")

        def idx(v):
            return torch.tensor(v, device=self.p.device, dtype=torch.long)

        self.pre, self.dec = idx(pre), idx(dec)
        self.pk = self.owners.index_select(1, idx(ps)) if ps else None
        self.dk = self.owners.index_select(1, idx(ds)) if ds else None
        self.simple = not ds and len(pre) == len(restore) and restore == list(range(len(pre)))
        self.restore = idx(restore)
        self.live = len(restore)
        return len(pre) + len(dec) * 4

    def project(self, j, x, keys, decode):
        p = self.p
        i, name = ORDER[j]
        p.step = int(decode)
        p.records = {}
        out = p.project(i, name, x, batch=len(keys), owner_keys=keys)
        r = p.records.pop((TAGS[i, name], 0))
        if (
            p.records
            or r.owners.shape != keys.shape
            or r.hashes.shape != (len(keys), 1 if decode else 32, out.size(1) // 64, 32)
        ):
            raise RuntimeError("incomplete digest grid")
        return out, r

    def decode(self, j, x):
        keys = self.dk[j]
        if j not in self.graphs:
            a, k = x.clone(), keys.clone()
            # Populate CuTe, cublas and per-shape caches outside graph capture.
            if j < 4:
                self.project(j, a, k, True)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out, rec = self.project(j, a, k, True)
            self.graphs[j] = (a, k, g, out, rec)
        a, k, g, out, _ = self.graphs[j]
        a.copy_(x)
        k.copy_(keys)
        g.replay()
        return out

    def forward(self, j, x):
        if len(x) != self.live:
            raise RuntimeError("padded or missing engine inputs")
        if self.simple:
            return self.project(j, x, self.pk[j], False)[0]
        if self.pk is None:
            return self.decode(j, x.index_select(0, self.dec))[: self.live]
        out = self.project(j, x.index_select(0, self.pre), self.pk[j], False)[0]
        if self.dk is not None:
            out = torch.cat((out, self.decode(j, x.index_select(0, self.dec))))
        return out.index_select(0, self.restore)


@contextmanager
def stock_hooks(run):
    from vllm_miner import linear_op, pipeline
    from vllm_miner.job_prep import current_job
    from vllm_miner.settings import miner_settings, runtime_settings

    if current_job() is None or current_job().to_dict() != local_job().to_dict():
        raise RuntimeError("wrong local job")
    if runtime_settings().min_mining_tokens != 1024 or tuple(runtime_settings().m_buckets) != (2048, 8192):
        raise RuntimeError("unexpected stock settings")
    launch, attempt = pipeline._launch_stages, linear_op._try_mine
    acquire = pipeline._acquire_leases
    observed = []
    cap = getattr(run, "capture", None)
    if cap:
        import pearl_gemm

        from .stock_evidence import capture_launch

        original_gemm = pearl_gemm.mixed_gemm

        def observed_gemm(*args, **kwargs):
            result = original_gemm(*args, **kwargs)
            if run.enabled:
                cap.rerun_stock(args)
            return result

    def leases(*args, **kwargs):
        result = acquire(*args, **kwargs)
        if result is None:
            run.busy += 1
            if run.mode == "wait":
                end = time.monotonic() + 0.5
                while result is None:
                    if time.monotonic() >= end:
                        raise RuntimeError("completion slot timeout")
                    time.sleep(0.00005)
                    result = acquire(*args, **kwargs)
        return result

    def record(*args, **kw):
        result = launch(*args, **kw)
        a = args[2] if len(args) > 2 else kw["a_launch"]
        held = capture_launch(result, args, kw) if cap else None
        observed.append((kw["layer_id"], a.shape[0], kw["record_hits"], held))
        return result

    def mine(state, x2d, bias):
        run.calls += 1
        out = attempt(state, x2d, bias)
        if out is not None:
            lid, physical, hits, held = observed.pop()
            if cap:
                cap.stock_call(run.calls - 1, state, held)
            op = state.layer_name.split(".")[-1]
            if (
                not hits
                or lid != state.layer_id
                or physical < len(x2d)
                or len(x2d) != run.pr + run.dr
                or state.n * state.k != WIDTHS[op]
            ):
                raise RuntimeError("unexpected mining launch")
            run.seen.add(state.layer_name)
            run.launched += 1
            run.prefill[op] += run.pr
            run.decode[op] += run.dr
            run.physical += physical
        elif run.enabled:
            run.declined[state.layer_name.split(".")[-1]] += 1
        return out

    with ExitStack() as stack:
        stack.enter_context(patch.object(miner_settings(), "no_mining", run.mode == "off"))
        stack.enter_context(patch.object(linear_op, "_try_mine", mine))
        stack.enter_context(patch.object(pipeline, "_acquire_leases", leases))
        stack.enter_context(patch.object(pipeline, "_launch_stages", record))
        if cap:
            stack.enter_context(patch.object(pearl_gemm, "mixed_gemm", observed_gemm))
        yield
    if observed:
        raise RuntimeError("unattributed stock launch")


@contextmanager
def dense_hooks(run, opt):
    def wrap(j, original):
        def call(x):
            if not run.enabled:
                return original(x)
            if j != run.calls:
                raise RuntimeError("missing or reordered projection")
            y = opt.forward(j, x)
            run.calls += 1
            return y, None

        return call

    with ExitStack() as stack:
        for j, coord in enumerate(ORDER):
            mod = opt.p.modules[coord]
            stack.enter_context(patch.object(mod, "forward", wrap(j, mod.forward)))
        yield


class Run:
    def __init__(self, base, mode, opt, teacher):
        self.base, self.mode, self.opt, self.teacher = base, mode, opt, teacher
        self.stock = mode in ("on", "off", "wait")
        self.busy = 0
        self.declined = Counter()
        self.steps = Counter()
        self.sec = Counter()
        self.rows = Counter()
        self.prefill = Counter()
        self.decode = Counter()
        self.physical = self.launches = self.nsteps = 0
        self.ids = {}
        self.pos = Counter()
        self.serial = Counter()
        self.pred = []
        self.checked = []
        self.coords = []
        self.capture_logits = None
        self.calls = 0
        self.length = LENGTH

    def prepare(self, input_batch):
        b = input_batch
        if b.num_draft_tokens or b.num_tokens != b.num_tokens_after_padding or len(set(b.req_ids)) != b.num_reqs:
            raise RuntimeError("unexpected vLLM batch")
        entries = []
        for key, n in zip(b.req_ids, b.num_scheduled_tokens, strict=True):
            i = self.ids.setdefault(key, len(self.ids))
            start = self.pos[i]
            n = int(n)
            entries.append((i, start, n, self.serial[i]))
            self.pos[i] += n
            self.serial[i] += (n + 127) // 128
        self.pr = sum(n for _, s, n, _ in entries if s < self.length)
        self.dr = b.num_tokens - self.pr
        if (
            self.dr != sum(1 for _, s, _, _ in entries if s >= self.length)
            or sum(v[2] for v in entries) != b.num_tokens
        ):
            raise RuntimeError("unable to classify batch")
        self.kind = (
            "mixed"
            if self.pr and self.dr
            else "prefill"
            if self.pr
            else "decode_full"
            if self.dr == self.batch
            else "decode_tail"
        )
        self.rows[self.kind + "_prefill"] += self.pr
        self.rows[self.kind + "_decode"] += self.dr
        self.enabled = self.mode == "dense" or (self.mode in ("on", "matched", "wait") and b.num_tokens >= 1024)
        self.calls = self.launched = 0
        self.seen = set()
        if hasattr(self, "capture"):
            self.capture.prepare(self.nsteps, entries, self.enabled)
        if self.enabled and not self.stock:
            self.physical += 128 * self.opt.configure(entries)
        if self.teacher:
            device = self.tokens.device
            req = torch.tensor([e[0] for e in entries], device=device)
            pos = torch.tensor([s + n for _, s, n, _ in entries], device=device)
            self.index = (req, pos)
            self.coords.extend((i, s + n - self.length) for i, s, n, _ in entries)
            self.checked.append((b.input_ids.clone(), torch.cat([self.tokens[i, s : s + n] for i, s, n, _ in entries])))
        self.nsteps += 1
        return self.prepare_orig(input_batch)

    def logits(self, *args, **kwargs):
        out = self.logits_orig(*args, **kwargs)
        req, pos = self.index
        if out.shape != (len(req), 128256):
            raise RuntimeError("wrong logits layout")
        if self.capture_logits is not None:
            self.capture_logits(self.nsteps - 1, self.coords[-len(req) :], out)
        labels = self.tokens[req, pos]
        ce = torch.nn.functional.cross_entropy(out.float(), labels, reduction="none")
        self.pred.append((out.argmax(1), ce))
        return out

    def sample(self, *args, **kwargs):
        res = self.sample_orig(*args, **kwargs)
        ids = res[0].sampled_token_ids
        if ids.shape != (len(self.index[0]), 1):
            raise RuntimeError("unexpected sampler")
        ids[:, 0].copy_(self.tokens[self.index])
        return res

    def step(self, *args, **kwargs):
        n = self.nsteps
        start = time.perf_counter()
        result = self.step_orig(*args, **kwargs)
        elapsed = time.perf_counter() - start
        if self.nsteps != n + 1:
            raise RuntimeError("no single complete forward")
        self.sec[self.kind] += elapsed
        self.steps[self.kind] += 1
        if self.stock:
            if self.calls != 128 or self.launched > 128 * int(self.enabled) or len(self.seen) != self.launched:
                raise RuntimeError(
                    f"wrong stock routing {self.pr=} {self.dr=} {self.calls=} {self.launched=} {self.enabled=}"
                )
            self.launches += self.launched
        elif self.enabled:
            if self.calls != 128:
                raise RuntimeError("wrong dense routing")
            for op in GROUPS:
                self.prefill[op] += 32 * self.pr
                self.decode[op] += 32 * self.dr
            self.launches += 128
        return result

    def generate(self, tokens, outputs, *, reference_length=None):
        from vllm import SamplingParams

        if reference_length is not None and (self.mode != "native" or not self.teacher):
            raise ValueError("the in-memory control requires teacher-forced native BF16")
        self.length = LENGTH if reference_length is None else reference_length
        self.batch = len(tokens)
        self.tokens = tokens.cuda()
        params = SamplingParams(temperature=0.0, max_tokens=outputs, ignore_eos=True, detokenize=False)
        prompts = [{"prompt_token_ids": row} for row in tokens[:, : self.length].tolist()]
        base = self.base
        self.step_orig = base.engine.step
        self.prepare_orig = base.runner.prepare_attn
        self.logits_orig = base.model.compute_logits
        self.sample_orig = base.runner.sample
        with ExitStack() as stack:
            stack.enter_context(patch.object(base.engine, "step", self.step))
            stack.enter_context(patch.object(base.runner, "prepare_attn", self.prepare))
            if self.teacher:
                stack.enter_context(patch.object(base.model, "compute_logits", self.logits))
                stack.enter_context(patch.object(base.runner, "sample", self.sample))
            if self.stock:
                stack.enter_context(stock_hooks(self))
            elif self.mode != "native":
                stack.enter_context(dense_hooks(self, self.opt))
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = base.llm.generate(prompts, params, use_tqdm=False)
            torch.cuda.synchronize()
            wall = time.perf_counter() - start
        if (
            len(result) != self.batch
            or len(self.ids) != self.batch
            or set(self.pos.values()) != {self.length + outputs - 1}
        ):
            raise RuntimeError("missing requests or scheduled tokens")
        actual = torch.tensor([list(r.outputs[0].token_ids) for r in result])
        if actual.shape != (self.batch, outputs) or any(
            list(r.prompt_token_ids) != p["prompt_token_ids"] for r, p in zip(result, prompts, strict=True)
        ):
            raise RuntimeError("bad generation order or length")
        info = dict(
            seconds=wall,
            step_seconds=dict(self.sec),
            steps=dict(self.steps),
            rows=dict(self.rows),
            projection_calls=self.launches,
            declined=dict(self.declined),
            slots_busy=self.busy,
            physical_projection_rows=self.physical,
            coverage=coverage(self.batch, outputs, self.prefill, self.decode) if reference_length is None else None,
        )
        if self.teacher:
            if not torch.equal(actual, tokens[:, self.length : self.length + outputs]) or not torch.equal(
                *[torch.cat(z) for z in zip(*self.checked, strict=True)]
            ):
                raise RuntimeError("teacher histories differ")
            pred, ce = [torch.cat(z).cpu() for z in zip(*self.pred, strict=True)]
            coords = torch.tensor(self.coords)
            select = coords[:, 1] >= 0
            req, t = coords[select].T
            if (
                len(req) != actual.numel()
                or len(torch.unique(req * outputs + t)) != len(req)
                or len(pred) != len(coords)
            ):
                raise RuntimeError("lost label")
            top = torch.empty_like(actual)
            loss = torch.empty_like(actual, dtype=torch.float)
            top[req, t] = pred[select]
            loss[req, t] = ce[select]
            if not torch.isfinite(loss).all():
                raise RuntimeError("non-finite loss")
            if reference_length is not None:
                self.top = top
                refs = {}
            else:
                torch.save(top, CACHE / (self.mode + ".pt"))
                refs = {
                    mode: torch.load(CACHE / (mode + ".pt"), weights_only=True)
                    for mode in ("off", "native", "on", "matched")
                    if (CACHE / (mode + ".pt")).exists()
                }
            for phase, sl in (("prefill", slice(0, 1)), ("decode", slice(1, None))):
                info[phase] = dict(
                    n=actual[:, sl].numel(),
                    correct=int((top[:, sl] == actual[:, sl]).sum()),
                    nll=float(loss[:, sl].double().mean()),
                    agree={k: int((top[:, sl] == v[:, sl]).sum()) for k, v in refs.items()},
                )
        return info


CACHE = Path("/root/long-cache")


def experiment_for(suite):
    if suite == "paired-replay":
        from .paired_capture import experiment
    elif suite == "request-long":
        from .long_profile import experiment
    else:
        raise ValueError(f"unknown long benchmark suite {suite}")
    return experiment


def serve(args, log):
    import vllm

    stock = args.child == "stock"
    if stock:
        import miner_base
        import pearl_gemm
        import vllm_miner

        for mod, src in zip((vllm_miner, miner_base, pearl_gemm), SOURCES, strict=True):
            if not Path(mod.__file__).resolve().is_relative_to(args.folder / "clean" / src):
                raise RuntimeError("incorrect archive")
    if _local_provenance(Path(args.model))["download_commit"] != REVISION or not vllm.__version__.startswith("0.28.0"):
        raise RuntimeError("wrong revision")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    log(dict(event="loading", revision=REVISION, vllm=vllm.__version__))
    llm = vllm.LLM(
        model=args.model,
        quantization="pearl" if stock else None,
        dtype="bfloat16",
        load_format="safetensors",
        trust_remote_code=False,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enable_chunked_prefill=True,
        tensor_parallel_size=1,
        max_num_seqs=BATCH,
        max_model_len=LENGTH + GEN,
        max_num_batched_tokens=LENGTH,
        attention_config={"backend": "FLASH_ATTN"},
        seed=471,
        disable_log_stats=True,
        generation_config="vllm",
        kv_cache_memory_bytes=(35 if stock else 28) * 1024**3,
    )
    base = Probe(llm, "llama")
    tokens, hashes = _token_ids(llm.get_tokenizer(), BATCH, LENGTH + GEN)
    prompts = [hashlib.sha256(struct.pack(f"<{LENGTH}I", *row)).hexdigest() for row in tokens[:, :LENGTH].tolist()]
    log(dict(event="prompts", hashes=prompts, full=hashes))
    experiment = experiment_for(args.suite)

    with torch.no_grad():
        experiment(base, stock, tokens, log, args.end)


def run(args, out, log):
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("Hopper required")
    os.environ["PATH"] = os.pathsep.join((os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ["PATH"]))
    end = time.monotonic() + args.seconds - 30
    git = ["git", "-C", str(UPSTREAM)]
    pin = PIN.read_text().strip()
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != pin:
        raise RuntimeError("wrong Pearl pin")
    # A replay can resume from its saved proofs. A profile has different
    # outputs and must never reuse the replay's completion markers.
    paired = args.suite == "paired-replay"
    cache = CACHE if paired else CACHE / "profile"
    cache.mkdir(parents=True, exist_ok=True)
    if paired:
        from .paired_finish import finish, prepare

        prepare(cache)
    log(
        dict(
            event="start",
            suite=args.suite,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            pin=pin,
        )
    )
    with tempfile.TemporaryDirectory(prefix="llama-long-") as tmp:
        folder = Path(tmp)
        archive = subprocess.check_output([*git, "archive", "HEAD", *SOURCES])
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(folder / "clean", filter="data")
        for name in ("stock", "custom"):
            done = cache / name
            if done.exists():
                log(dict(event="prior", role=name, file=done.read_text()))
                continue
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "packed_attention.request_long",
                "--suite",
                args.suite,
                "--child",
                name,
                "--model",
                args.model,
                "--folder",
                tmp,
                "--end",
                str(end),
                "--out",
                str(out),
            ]
            if name == "stock":
                sock = folder / "stock.sock"
                with gateway(sock) as stats:
                    subprocess.run(cmd, env=plugin_env("stock", folder / "clean", sock), check=True)
                log(dict(event="gateway", counts=dict(stats)))
                if not stats["polls"] or stats["unexpected"] or stats["invalid_hits"]:
                    raise RuntimeError("session job inconsistency")
            else:
                subprocess.run(cmd, check=True)
            done.write_text(out.name)
    if paired:
        finish(cache, out, log, end)
    log(dict(event="complete", seconds_left=end - time.monotonic()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--child", choices=["stock", "custom"])
    parser.add_argument("--end", type=float)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--suite", choices=["request-long", "paired-replay"], default="request-long")
    args = parser.parse_args()
    if args.suite == "request-long":
        os.environ.pop("PAIRED_MASTER_PATH", None)
    if args.child:
        out = args.out
    else:
        args.out.mkdir(exist_ok=True, parents=True)
        out = args.out / f"{time.time_ns()}.jsonl"

    def log(obj):
        line = json.dumps(dict(obj, child=args.child, ts=time.time()), sort_keys=True, allow_nan=False)
        with out.open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    if args.child:
        serve(args, log)
    else:
        run(args, out, log)


if __name__ == "__main__":
    main()
