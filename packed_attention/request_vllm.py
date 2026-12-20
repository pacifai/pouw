"""Strict single-GPU vLLM 0.28.0 comparison on Llama 3.1 8B Instruct."""

import statistics
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from .capture import _local_provenance, _token_ids
from .fidelity import compare_logits
from .request_ops import CHUNK, DECODE, STEPS, TOKENS, VOCAB, B, Products, counts
from .rotation import REVISION


@dataclass
class Run:
    elapsed: list = field(default_factory=list)
    inputs: list = field(default_factory=list)
    positions: list = field(default_factory=list)
    logits: list = field(default_factory=list)
    selections: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    ids: tuple = ()
    wall_ms: float = 0.0

    def timings(self):
        if len(self.elapsed) != STEPS:
            raise RuntimeError("incorrect step count")
        return dict(
            prefill_ms=self.elapsed[0],
            decode_ms=statistics.mean(self.elapsed[1:]),
            engine_ms=sum(self.elapsed),
            generate_ms=self.wall_ms,
            decode_steps_ms=self.elapsed[1:],
        )

    def check(self, tokens, sampled, protected, teacher):
        if len(self.frames) != (STEPS if protected else 0) or any(
            len(a) != STEPS for a in (self.elapsed, self.inputs, self.positions, self.selections, self.logits)
        ):
            raise RuntimeError("incomplete vLLM generation")
        if not torch.equal(self.inputs[0].reshape(B, TOKENS), tokens[:, :TOKENS]):
            raise RuntimeError("prefill order or inputs changed")
        expected = tokens[:, TOKENS : TOKENS + STEPS] if teacher else torch.stack(self.logits, 1).argmax(-1)
        if not torch.equal(expected, sampled):
            raise RuntimeError("sampler did not consume the measured logits")
        if not torch.equal(torch.stack(self.inputs[1:], 1), sampled[:, :-1]):
            raise RuntimeError("decode did not consume preceding tokens")
        for step, p in enumerate(self.positions):
            first = TOKENS + step - 1 if step else 0
            pos = torch.arange(first, TOKENS + step, device=p.device)
            if not torch.equal(p, pos.repeat(B)):
                raise RuntimeError("unexpected token positions")
            sel = torch.arange(B, device=p.device) * len(pos) + len(pos) - 1
            if not torch.equal(sel, self.selections[step]):
                raise RuntimeError("vLLM did not select exactly the final hidden states")
        if not torch.isfinite(torch.stack(self.logits)).all():
            raise ValueError("nonfinite logits")


def compare(ref, other, peers=B):
    if len(ref.frames) != STEPS or len(other.frames) != STEPS:
        raise RuntimeError("missing proof records")
    for step, (a, b) in enumerate(zip(ref.frames, other.frames, strict=True)):
        if tuple(a) != tuple(b):
            raise RuntimeError("different work order")
        if not torch.equal(ref.logits[step][:peers], other.logits[step][:peers]):
            raise RuntimeError(f"unstable logits in step {step}")
        checks = []
        for k, r in a.items():
            s = b[k]
            checks.extend((u[:peers] == v[:peers]).all() for u, v in ((r.owners, s.owners), (r.hashes, s.hashes)))
        if not torch.stack(checks).all():
            raise RuntimeError(f"unstable commitments or tile digests in step {step}")


class Serving:
    def __init__(self, llm, log, *, make_products=True):
        self.llm = llm
        self.engine = llm.llm_engine
        self.runner = self.engine.model_executor.driver_worker.worker.model_runner
        self.model = self.runner.get_model()
        log(dict(event="runner", runner=type(self.runner).__module__, model=type(self.model).__name__))
        if type(self.runner).__module__ != "vllm.v1.worker.gpu.model_runner":
            raise RuntimeError("requires the V2 GPU model runner")
        if self.model.__class__.__name__ != "LlamaForCausalLM":
            raise RuntimeError("unsupported model")
        self.prover = Products(self.model, log) if make_products else None
        from vllm import SamplingParams

        self.params = SamplingParams(temperature=0.0, max_tokens=STEPS, ignore_eos=True, detokenize=False)

    def hooks(self, stack):
        prod = self.prover

        def linear(i, name):
            def call(x):
                return prod.project(i, name, x), None

            return call

        for (i, name), mod in prod.modules.items():
            stack.enter_context(patch.object(mod, "forward", linear(i, name)))

        def attend(i, module):
            def call(query, key, value):
                return prod.attention(i, module, query, key, value, self.blocks, self.slots)

            return call

        if not prod.dense_only:
            for i, layer in enumerate(self.model.model.layers):
                module = layer.self_attn.attn
                stack.enter_context(patch.object(module, "forward", attend(i, module)))

        def head(lm_head, hidden_states, embedding_bias=None):
            if lm_head is not self.model.lm_head or embedding_bias is not None or hidden_states.shape != (B, 4096):
                raise ValueError("unsupported head inputs")
            return torch.cat([prod.project(j, "head", hidden_states) for j in range(0, VOCAB, CHUNK)], 1)

        stack.enter_context(patch.object(self.model.logits_processor, "_apply_head", head))

    def generate(self, tokens, protected, teacher=False):
        run = Run()
        prompts = [{"prompt_token_ids": row} for row in tokens[:, :TOKENS].tolist()]
        step_impl = self.engine.step
        prepare_impl = self.runner.prepare_attn
        sample_impl = self.runner.sample
        logits_impl = self.model.compute_logits
        prod = self.prover

        def step(*args, **kwargs):
            torch.cuda.synchronize()
            n = len(run.inputs)
            start = perf_counter()
            outputs = step_impl(*args, **kwargs)
            torch.cuda.synchronize()
            elapsed = (perf_counter() - start) * 1000
            if len(run.inputs) != n + 1 or len(run.logits) != n + 1:
                raise RuntimeError("expected one complete model pass per vLLM step")
            run.elapsed.append(elapsed)
            return outputs

        def prepare(input_batch):
            batch = input_batch
            n = len(run.inputs)
            t = 1 if n else TOKENS
            if (
                n >= STEPS
                or batch.num_reqs != B
                or batch.num_draft_tokens
                or batch.num_tokens != B * t
                or (batch.num_tokens_after_padding != B * t or list(batch.num_scheduled_tokens) != [t] * B)
            ):
                raise RuntimeError(
                    f"unexpected batch: {n} {batch.num_reqs} {batch.num_tokens} {batch.num_tokens_after_padding}"
                )
            if not n:
                run.ids = tuple(batch.req_ids)
            if len(set(run.ids)) != B or tuple(batch.req_ids) != run.ids:
                raise RuntimeError("requests changed order inside generation")
            run.inputs.append(batch.input_ids.clone())
            run.positions.append(batch.positions.clone())
            run.selections.append(batch.logits_indices.clone())
            blocks, slots = prepare_impl(input_batch)
            if len(blocks) != 1 or slots.shape[0] != 1:
                raise RuntimeError("one KV cache group required")
            self.blocks, self.slots = blocks[0], slots[0]
            if protected:
                prod.start(n)
            return blocks, slots

        def logits(*args, **kwargs):
            out = logits_impl(*args, **kwargs)
            if out.shape != (B, VOCAB):
                raise RuntimeError("unexpected logits")
            run.logits.append(out.clone())
            if protected:
                run.frames.append(prod.finish())
            return out

        def sample(*args, **kwargs):
            result = sample_impl(*args, **kwargs)
            if teacher:
                # Only this separate accuracy run supplies the real next token
                # after recording the model prediction and before KV continuation.
                ids = result[0].sampled_token_ids
                if ids.shape != (B, 1):
                    raise RuntimeError("single-step teacher forcing required")
                ids[:, 0].copy_(tokens[:, TOKENS + len(run.logits) - 1])
            return result

        with ExitStack() as stack:
            for obj, name, fn in (
                (self.engine, "step", step),
                (self.runner, "prepare_attn", prepare),
                (self.model, "compute_logits", logits),
                (self.runner, "sample", sample),
            ):
                stack.enter_context(patch.object(obj, name, fn))
            if protected:
                self.hooks(stack)
            torch.cuda.synchronize()
            start = perf_counter()
            outputs = self.llm.generate(prompts, self.params, use_tqdm=False)
            torch.cuda.synchronize()
            run.wall_ms = (perf_counter() - start) * 1000
        if len(outputs) != B or any(len(x.outputs) != 1 or len(x.outputs[0].token_ids) != STEPS for x in outputs):
            raise RuntimeError("incomplete generation")
        sampled = torch.tensor([list(x.outputs[0].token_ids) for x in outputs], device=tokens.device)
        run.check(tokens, sampled, protected, teacher)
        return run


def summarize(pairs):
    median = statistics.median
    out = {}
    for key in ("prefill_ms", "decode_ms", "engine_ms", "generate_ms"):
        out[key] = dict(
            native=median(a[key] for a, b in pairs),
            proof=median(b[key] for a, b in pairs),
            paired_ratio=median(b[key] / a[key] for a, b in pairs),
        )
    return out


def accuracy(serving, tokens, log):
    native = serving.generate(tokens, False, teacher=True)
    proof = serving.generate(tokens, True, teacher=True)
    a, b = (torch.stack(r.logits, 1) for r in (native, proof))
    labels = tokens[:, TOKENS - 1 :]
    for name, span, label in (
        ("prefill", slice(0, 1), labels[:, :2]),
        ("decode", slice(1, None), labels[:, 1:]),
        ("all", slice(None), labels),
    ):
        log(dict(event="accuracy", phase=name, **compare_logits(a[:, span], b[:, span], label)))


def study(serving, tokens, log):
    from .request_audit import replay

    native = serving.generate(tokens, False)
    log(dict(event="native_warmup", **native.timings()))
    ref = serving.generate(tokens, True)
    ledger = [counts(t) for t in range(STEPS)]
    log(dict(event="proof_warmup", **ref.timings(), macs=ledger, peak_bytes=torch.cuda.max_memory_allocated()))
    pairs = []
    for j in range(6):
        times = {}
        for arm in [True, False] if j % 2 else [False, True]:
            sample = serving.generate(tokens, arm)
            if arm:
                compare(ref, sample)
            elif not torch.equal(torch.stack(native.logits), torch.stack(sample.logits)):
                raise RuntimeError("native logits not repeatable")
            times[arm] = sample.timings()
            del sample
        pairs.append((times[False], times[True]))
        log(dict(event="pair", pair=j, native_first=not j % 2, native=times[False], proof=times[True]))
    summary = summarize(pairs)
    log(dict(event="provisional", **summary))
    accuracy(serving, tokens, log)
    other = tokens.clone()
    other[-1, 32:] = tokens[0, 32:]
    if torch.equal(other[:, :TOKENS], tokens[:, :TOKENS]):
        raise RuntimeError("invalid peer change")
    changed = serving.generate(other, True)
    compare(ref, changed, B - 1)
    del changed
    log(dict(event="peer_test", unchanged_requests=B - 1, steps=STEPS, identical=True))
    report = replay(serving.prover, ref.frames, log)
    log(
        dict(
            event="complete",
            audit=report,
            **summary,
            batch=B,
            prompt=TOKENS,
            decode_steps=DECODE,
            routed_fraction=1.0,
            useful_macs=sum(sum(c.values()) for c in ledger),
            proof_steps=STEPS,
            remote_accepted_macs=0,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
    )


def build(path, log):
    from concurrent.futures import ThreadPoolExecutor

    from vllm import __version__

    from . import gpu_seed, wgmma
    from .request_cuda import extension

    info = _local_provenance(Path(path))
    if info["download_commit"] != REVISION or not __version__.startswith("0.28.0"):
        raise RuntimeError(f"wrong model or vLLM version {__version__}")
    log(
        dict(
            event="build",
            version=__version__,
            revision=REVISION,
            decode_value_padding="fixed_signs",
            decode_pv="reversed_odd_sum_difference",
            qkv_stride=97,
        )
    )
    from torch.utils import cpp_extension  # noqa: F401

    with ThreadPoolExecutor(3) as pool:
        builds = [pool.submit(f) for f in (extension, wgmma._extension, gpu_seed._extension)]
        for build in builds:
            build.result()
    log(dict(event="built"))


def engine(path, *, plugin=False, mining_reserve_mib=0):
    from vllm import LLM

    return LLM(
        model=path,
        quantization="pearl" if plugin else None,
        dtype="bfloat16",
        load_format="safetensors",
        trust_remote_code=False,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enable_chunked_prefill=False,
        tensor_parallel_size=1,
        max_num_seqs=B,
        max_model_len=256,
        max_num_batched_tokens=B * TOKENS,
        # The plugin deducts its temporary workspace before vLLM allocates the KV cache.
        kv_cache_memory_bytes=(2048 + mining_reserve_mib) * 1024**2,
        attention_config={"backend": "FLASH_ATTN"},
        seed=471,
        disable_log_stats=True,
        generation_config="vllm",
    )


def run(path, log, *, profile=False):
    build(path, log)
    llm = engine(path)
    tokens, prompts = _token_ids(llm.get_tokenizer(), B, TOKENS + STEPS)
    log(dict(event="prompts", hashes=prompts))
    with torch.no_grad():
        if profile:
            from .request_profile import profile_study

            profile_study(Serving(llm, log), tokens.cuda(), log)
        else:
            study(Serving(llm, log), tokens.cuda(), log)
