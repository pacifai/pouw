"""Compare five batch-16 vLLM paths, with FP8 mining-off and CUDA graph controls."""

import io
import json
import os
import socketserver
import subprocess
import sys
import tarfile
import tempfile
import threading
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch

from .capture import _local_provenance, _token_ids
from .fidelity import compare_logits
from .request_ops import STEPS, TOKENS, B
from .request_routes import coverage, custom_steps, observe, plugin_steps
from .request_vllm import Serving, build, engine
from .rotation import REVISION

REPEATS = 8
UPSTREAM = Path("/opt/upstream")
PIN = Path(__file__).resolve().parents[1] / "patches/UPSTREAM"
SOURCES = ("miner/vllm-miner/src", "miner/miner-base/src", "miner/pearl-gemm/src")
ARMS = ("native", "stock", "strict", "dense", "full")
CONTROLS = ("off", "graph")


def local_job():
    from pouw.upstream import PROOF_FORMAT_VERSION, JobHeader, JobMessage, Target, WeightsKey

    from .noise_regression import A_HEADER, B_HEADER

    if os.environ.get("PAIRED_MASTER_PATH"):
        return JobMessage.from_dict(json.loads(Path(os.environ["PAIRED_MASTER_PATH"]).read_text()))
    target = Target.for_win_probability(1e-12, 4096)
    header = JobHeader(bytes.fromhex(A_HEADER)[:-4] + target.bits.to_bytes(4, "little"))
    return JobMessage.issued(header, target.value, PROOF_FORMAT_VERSION, (WeightsKey(bytes.fromhex(B_HEADER)),))


@contextmanager
def gateway(path):
    """Serve one fixed offline job with the ordinary hit path enabled."""
    from pouw.upstream import Proof

    job = local_job()
    stats = Counter()

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                req = json.loads(line)
                response = dict(jsonrpc="2.0", id=req["id"])
                if req["method"] == "getMiningInfo":
                    stats["polls"] += 1
                    response["result"] = job.to_dict()
                elif req["method"] == "submitPlainProof":
                    params = req["params"]
                    proof = Proof.decode(params["plain_proof"])
                    ok, _ = proof.wins(job.header)
                    valid = (
                        ok and params["mining_job"] == job.to_dict() and proof.weights_key in job.listed_weights_keys()
                    )
                    stats["valid_hits" if valid else "invalid_hits"] += 1
                    response["result"] = bool(valid)
                else:
                    stats["unexpected"] += 1
                    response["error"] = dict(code=-32601, message="method unavailable")
                self.wfile.write((json.dumps(response) + "\n").encode())

    with socketserver.ThreadingUnixStreamServer(str(path), Handler) as server:
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield stats
        finally:
            server.shutdown()
            thread.join()


def plugin_env(role, root, sock):
    if role not in ("stock", "strict"):
        raise ValueError(role)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MINER_", "PEARL_"))}
    env.update(
        VLLM_PLUGINS="register_pearl_mining_plugin",
        MINER_RPC_SOCKET_PATH=str(sock),
        MINER_RPC_TRANSPORT="uds",
        MINER_NO_GATEWAY="false",
        MINER_NO_MINING="false",
        MINER_SKIP_BLOCK_SUBMISSION="false",
    )
    if role == "strict":
        env.update(
            PEARL_STRICT_DENSE_COVERAGE="true",
            PEARL_PROVE_LM_HEAD="true",
            PEARL_MIN_MINING_TOKENS="4",
            PEARL_M_BUCKETS="64,2048",
            PEARL_LM_HEAD_M_BUCKETS="64",
        )
    env["PYTHONPATH"] = os.pathsep.join([*(str(root / k) for k in SOURCES), env["PYTHONPATH"]])
    return env


def run(path, log, out):
    # FlashInfer needs ninja before the first plugin engine finishes warming up.
    os.environ["PATH"] = os.pathsep.join((os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ["PATH"]))
    pin = PIN.read_text().strip()
    git = ["git", "-C", str(UPSTREAM)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != pin:
        raise RuntimeError("wrong Pearl revision")
    with tempfile.TemporaryDirectory(prefix="pouw-five-") as temporary:
        folder = Path(temporary)
        clean = folder / "clean"
        archive = subprocess.check_output([*git, "archive", "HEAD", *SOURCES])
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(clean, filter="data")
        for role in ("stock", "strict", "custom"):
            log(dict(event="role_start", role=role, pin=pin))
            cmd = [sys.executable, "-u", "-m", "packed_attention.request_five", role, str(path), str(folder), str(out)]
            if role == "custom":
                subprocess.run(cmd, check=True)
            else:
                sock = folder / (role + ".sock")
                env = plugin_env(role, clean if role == "stock" else UPSTREAM, sock)
                with gateway(sock) as stats:
                    subprocess.run(cmd, env=env, check=True)
                log(dict(event="gateway", role=role, counts=dict(stats)))
                if not stats["polls"] or stats["invalid_hits"] or stats["unexpected"]:
                    raise RuntimeError("offline job failure")
        rows = [json.loads(line) for line in Path(out).read_text().splitlines()]
        report = summary(rows)
        audits = {r["arm"]: r["report"] for r in rows if r.get("event") == "audit_complete"}
        if set(audits) != {"dense", "full"}:
            raise RuntimeError("missing audit report")
        if any(r["rejected"] for r in audits.values()):
            log(dict(event="audit_failed", comparison=report, audits=audits, remote_accepted_macs=0))
            raise RuntimeError("CPU replay rejected openings")
        log(dict(event="complete", comparison=report, audits=audits, remote_accepted_macs=0))


def summary(rows):
    from statistics import median

    data = {}
    for arm in (*ARMS, *CONTROLS):
        timed = [r for r in rows if r.get("event") == "timed" and r["arm"] == arm]
        if [r["rep"] for r in timed] != list(range(REPEATS)):
            raise RuntimeError(f"missing measurements for {arm}")
        accuracy = {r["phase"]: r["metrics"] for r in rows if r.get("event") == "accuracy" and r["arm"] == arm}
        if set(accuracy) != {"prefill", "decode", "all"}:
            raise RuntimeError(f"missing accuracy for {arm}")
        data[arm] = dict(accuracy=accuracy)
        for phase, key in (("prefill", "prefill_ms"), ("decode", "decode_ms"), ("total", "generate_ms")):
            ms = median(r["timing"][key] for r in timed)
            fractions = [r["coverage"][phase]["fraction"] for r in timed]
            data[arm][phase] = dict(
                ms=ms,
                ratio=ms / data["native"][phase]["ms"] if arm != "native" else 1,
                fraction=sum(fractions) / REPEATS,
                minimum=min(fractions),
                maximum=max(fractions),
            )
    return data


def record(arm, rep, sample, steps, log):
    event = "teacher" if rep is None else ("warmup" if rep < 0 else "timed")
    log(dict(event=event, arm=arm, rep=rep, timing=sample.timings(), coverage=coverage(steps), steps=steps))


def predictions(sample):
    return torch.stack(sample.logits, 1)


def plugins(role, base, tokens, folder, log):
    import miner_base
    import pearl_gemm
    import vllm_miner
    from vllm_miner.job_prep import current_job
    from vllm_miner.settings import runtime_settings

    root = folder / "clean" if role == "stock" else UPSTREAM
    for module, source in zip((vllm_miner, miner_base, pearl_gemm), SOURCES, strict=True):
        if not Path(module.__file__).resolve().is_relative_to(root / source):
            raise RuntimeError(f"wrong source for {module.__name__}: {module.__file__}")
    cfg = runtime_settings()
    expected = local_job().to_dict()
    log(
        dict(
            event="plugin",
            role=role,
            threshold=cfg.min_mining_tokens,
            buckets=cfg.m_buckets,
            entrypoint=os.environ["VLLM_PLUGINS"],
            upstream_sources=role == "stock",
        )
    )

    def one(arm, rep):
        if current_job() is None or current_job().to_dict() != expected:
            raise RuntimeError("missing or wrong offline job")
        with observe(arm) as calls:
            sample = base.generate(tokens, False, teacher=rep is None)
        steps = plugin_steps(calls, arm, cfg.min_mining_tokens)
        record(arm, rep, sample, steps, log)
        if rep is None:
            torch.save({"ids": tokens.cpu(), "logits": predictions(sample).cpu()}, folder / (arm + ".pt"))

    arms = ("off", "stock") if role == "stock" else ("strict",)
    for rep in range(-2, REPEATS):
        for arm in arms[::-1] if rep % 2 else arms:
            one(arm, rep)
    for arm in arms:
        one(arm, None)


def score(arm, a, b, tokens, log):
    labels = tokens[:, TOKENS - 1 :]
    for name, span, label in (
        ("prefill", slice(0, 1), labels[:, :2]),
        ("decode", slice(1, None), labels[:, 1:]),
        ("all", slice(None), labels),
    ):
        log(dict(event="accuracy", phase=name, arm=arm, metrics=compare_logits(a[:, span], b[:, span], label)))


def custom(base, tokens, folder, log):
    from .request_audit import replay
    from .request_profile import Experiments, byte_check, match_native

    serving = Experiments(base)
    prover = serving.prover

    def one(arm, rep):
        prover.dense_only = arm == "dense"
        mode = arm if arm in ("native", "graph") else "eager"
        sample = serving.measure(tokens, mode, teacher=rep is None)
        steps = (
            [dict(routed={}, launches=0) for _ in range(STEPS)]
            if arm == "native"
            else custom_steps(sample.frames, prover.dense_only)
        )
        record(arm, rep, sample, steps, log)
        return sample

    order = ("native", "dense", "full", "graph")
    ref = {arm: one(arm, -1) for arm in order[:3]}
    byte_check(ref["full"], one("graph", -1))
    for rep in range(REPEATS):
        i = rep % len(order)
        for arm in order[i:] + order[:i]:
            sample = one(arm, rep)
            if arm == "native":
                match_native(ref["native"], sample)
            else:
                byte_check(ref["full" if arm == "graph" else arm], sample, dense_only=arm == "dense")
            del sample

    a = predictions(one("native", None))
    score("native", a, a, tokens, log)
    for arm in ("stock", "off", "strict"):
        result = torch.load(folder / (arm + ".pt"), map_location="cpu", weights_only=True)
        if not torch.equal(tokens.cpu(), result["ids"]):
            raise RuntimeError("prompts or teacher tokens changed")
        score(arm, a, result["logits"].to(tokens.device), tokens, log)
    for arm in ("dense", "full", "graph"):
        sample = one(arm, None)
        score(arm, a, predictions(sample), tokens, log)
        if arm == "full":
            teacher = sample
        if arm == "graph":
            byte_check(teacher, sample)
    del sample, teacher, a
    serving.release()
    for arm in ("dense", "full"):
        prover.dense_only = arm == "dense"
        log(dict(event="audit_arm", arm=arm))
        report = replay(prover, ref[arm].frames, lambda r: log(dict(r, arm=arm)), report_rejections=True)
        log(dict(event="audit_complete", arm=arm, report=report))


def child_main(role, path, folder, out):
    import vllm

    def log(obj):
        line = json.dumps(obj, allow_nan=False, sort_keys=True)
        with Path(out).open("a") as file:
            file.write(line + "\n")
        print(line, flush=True)

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if _local_provenance(Path(path))["download_commit"] != REVISION or not vllm.__version__.startswith("0.28.0"):
        raise RuntimeError("wrong checkpoint or vLLM version")
    plugin = role in ("stock", "strict")
    if role == "custom":
        build(path, log)
    elif not plugin:
        raise ValueError(role)
    reserve = {"stock": 6912, "strict": 2048, "custom": 0}[role]
    llm = engine(path, plugin=plugin, mining_reserve_mib=reserve)
    base = Serving(llm, log, make_products=not plugin)
    tokens, prompts = _token_ids(llm.get_tokenizer(), B, TOKENS + STEPS)
    log(dict(event="prompts", role=role, hashes=prompts))
    with torch.no_grad():
        if plugin:
            plugins(role, base, tokens.cuda(), Path(folder), log)
        else:
            custom(base, tokens.cuda(), Path(folder), log)


if __name__ == "__main__":
    child_main(*sys.argv[1:])
