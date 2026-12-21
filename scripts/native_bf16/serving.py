"""Matched vLLM runs with native attention and optional BF16 projection checkpoints."""

import hashlib
import statistics
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

PROMPT = 128
STEPS = 9
VOCAB = 128256
REVISION = "a2856192dd7c25b842431f39c179a6c2c2f627d1"
INTERVALS = (None, 0, 16, 32, 64, 128, 256, 512)
WIDTHS = {"qkv": (6144, 4096), "o": (4096, 4096), "gate_up": (28672, 4096), "down": (4096, 14336)}
ORDER = tuple((i, name) for i in range(32) for name in ("qkv", "attention", "o", "gate_up", "down")) + ((32, "head"),)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _snapshot(path):
    shards = sorted(path.glob("*.safetensors"))
    require(shards and (path / "config.json").is_file(), "missing model files")
    for file in [path / "config.json", *shards]:
        record = path / ".cache/huggingface/download" / (file.name + ".metadata")
        require(
            record.is_file() and record.read_text().partition("\n")[0] == REVISION, f"wrong revision for {file.name}"
        )


def _tokens(tokenizer, batch):
    text = (
        "A town library wants to open earlier during exams. Readers can book a desk, borrow books or use a quiet "
        "room. Staff track visitor counts and waiting times each hour. Describe a plan to compare weekdays and "
        "weekends while keeping enough staff for the evening classes. Explain what evidence would change the plan. "
    )
    rows = [
        tokenizer(f"Case {i + 1}. " + 4 * text, add_special_tokens=True, return_attention_mask=False)["input_ids"][
            : PROMPT + STEPS
        ]
        for i in range(batch)
    ]
    require(len({tuple(r[:PROMPT]) for r in rows}) == batch, "prompts should be distinct")
    require(all(len(r) == PROMPT + STEPS for r in rows), "short prompt")
    return torch.tensor(rows, dtype=torch.long)


def _different(x, y):
    require(x.shape == y.shape and x.dtype == y.dtype, "incompatible outputs")
    dtype = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[x.dtype]
    return torch.count_nonzero(x.view(dtype) != y.view(dtype))


def _layers(ref, actual):
    require(len(ref) == len(actual) == STEPS * len(ORDER), "missing activation")
    counts = torch.stack([_different(x, y) for x, y in zip(ref, actual, strict=True)]).view(STEPS, -1)
    results = []
    for step, row in enumerate(counts.tolist()):
        start = step * len(ORDER)
        first = next((ORDER[i] for i, count in enumerate(row) if count), None)
        results.append(
            dict(
                step=step,
                values=sum(x.numel() for x in ref[start : start + len(ORDER)]),
                mismatches=sum(row),
                differing_calls=sum(bool(count) for count in row),
                first_difference=first,
            )
        )
    return results


def _logits(ref, actual):
    require(ref.shape == actual.shape and len(ref) == STEPS, "incomplete logit history")
    return {
        "values_per_step": ref[0].numel(),
        "mismatches": torch.stack([_different(x, y) for x, y in zip(ref, actual, strict=True)]).tolist(),
        "top1_changes": (ref.argmax(-1) != actual.argmax(-1)).sum(-1).tolist(),
    }


@dataclass
class Trial:
    interval: int | None
    audit: bool
    step: int = -1
    calls: int = 0
    elapsed: list = field(default_factory=list)
    logits: list = field(default_factory=list)
    activations: list = field(default_factory=list)
    digests: list = field(default_factory=list)
    batch_data: list = field(default_factory=list)
    wall_ms: float = 0

    def record(self, tag, output, digest=None):
        require(0 <= self.step < STEPS and self.calls < len(ORDER) and ORDER[self.calls] == tag, "wrong call order")
        self.calls += 1
        if self.interval and tag[1] != "attention":
            tiles = ((output.size(0) + 3) // 4) * (output.size(1) // 64)
            require(
                digest is not None
                and digest.dtype in (torch.uint8, torch.int32)
                and digest.device == output.device
                and digest.nbytes == tiles * 32,
                "missing checkpoint digest",
            )
            if self.audit:
                self.digests.append(digest.reshape(tiles, -1).ne(0).any(-1).all())
        else:
            require(digest is None, "unexpected digest")
        if self.audit:
            self.activations.append(output.clone())

    def validate(self, tokens, sampled):
        require(len(self.batch_data) == len(self.elapsed) == len(self.logits) == STEPS, "incomplete generation")
        if self.audit and self.interval:
            projections = sum(name != "attention" for _, name in ORDER)
            require(
                len(self.digests) == projections * STEPS and torch.stack(self.digests).all(), "empty checkpoint stream"
            )
        require(torch.equal(sampled, tokens[:, PROMPT:]), "sampler did not use the forced history")
        for t, (inputs, positions, indices) in enumerate(self.batch_data):
            start = PROMPT + t - 1 if t else 0
            expected = tokens[:, start : PROMPT + t]
            pos = torch.arange(start, PROMPT + t, device=tokens.device).repeat(len(tokens))
            selected = (torch.arange(len(tokens), device=tokens.device) + 1) * expected.size(1) - 1
            require(torch.equal(inputs, expected.flatten()), "input history changed")
            require(torch.equal(positions, pos) and torch.equal(indices, selected), "input layout changed")
        logits = torch.stack(self.logits)
        require(torch.isfinite(logits).all(), "nonfinite logits")
        return logits

    def timings(self):
        return dict(
            prefill_ms=self.elapsed[0],
            decode_ms=statistics.mean(self.elapsed[1:]),
            decode_steps_ms=self.elapsed[1:],
            generate_ms=self.wall_ms,
        )


class Serving:
    def __init__(self, llm, params, kernel):
        self.llm, self.params, self.kernel = llm, params, kernel
        self.engine = llm.llm_engine
        self.runner = self.engine.model_executor.driver_worker.worker.model_runner
        self.model = self.runner.get_model()
        require(type(self.runner).__module__ == "vllm.v1.worker.gpu.model_runner", "expected vLLM V2 runner")
        require(type(self.model).__name__ == "LlamaForCausalLM" and len(self.model.model.layers) == 32, "wrong model")
        self.modules = {}
        for i, layer in enumerate(self.model.model.layers):
            self.modules[i, "qkv"] = layer.self_attn.qkv_proj
            self.modules[i, "attention"] = layer.self_attn.attn
            self.modules[i, "o"] = layer.self_attn.o_proj
            self.modules[i, "gate_up"] = layer.mlp.gate_up_proj
            self.modules[i, "down"] = layer.mlp.down_proj
        for (_, name), mod in self.modules.items():
            if name != "attention":
                require(mod.weight.shape == WIDTHS[name] and getattr(mod, "bias", None) is None, "invalid linear")
                require(mod.weight.dtype == torch.bfloat16, "wrong weight dtype")
        weight = self.model.lm_head.weight
        require(weight.shape == (VOCAB, 4096) and weight.dtype == torch.bfloat16, "unexpected vocabulary head")

    def _projection(self, tag, mod, trial):
        original = mod.forward

        def run(x):
            if trial.interval is None:
                y, bias = original(x)
                require(bias is None, "unexpected bias")
                digest = None
            else:
                y, digest = self.kernel(x, mod.weight, trial.interval)
            require(y.shape == (len(x), mod.weight.size(0)) and y.dtype == torch.bfloat16, "projection output")
            trial.record(tag, y, digest)
            return y, None

        return run

    @staticmethod
    def _attention(tag, mod, trial):
        original = mod.forward

        def run(*args, **kwargs):
            y = original(*args, **kwargs)
            trial.record(tag, y)
            return y

        return run

    def generate(self, tokens, interval, *, audit):
        batch = len(tokens)
        trial = Trial(interval, audit)
        prompts = [{"prompt_token_ids": row} for row in tokens[:, :PROMPT].tolist()]
        engine_step = self.engine.step
        prepare_attn = self.runner.prepare_attn
        sampler = self.runner.sample
        compute_logits = self.model.compute_logits
        apply_head = self.model.logits_processor._apply_head
        request_ids = None

        def step(*args, **kwargs):
            torch.cuda.synchronize()
            trial.step += 1
            trial.calls = 0
            start = perf_counter()
            result = engine_step(*args, **kwargs)
            torch.cuda.synchronize()
            trial.elapsed.append(1000 * (perf_counter() - start))
            require(trial.calls == len(ORDER) and len(trial.logits) == trial.step + 1, "incomplete model step")
            return result

        def prepare(input_batch):
            nonlocal request_ids
            b = input_batch
            count = 1 if trial.step else PROMPT
            require(
                trial.step == len(trial.batch_data)
                and b.num_reqs == batch
                and not b.num_draft_tokens
                and b.num_tokens == b.num_tokens_after_padding == batch * count
                and list(b.num_scheduled_tokens) == [count] * batch,
                "unexpected scheduling or padding",
            )
            if request_ids is None:
                request_ids = tuple(b.req_ids)
            require(len(set(request_ids)) == batch and tuple(b.req_ids) == request_ids, "request order changed")
            trial.batch_data.append((b.input_ids.clone(), b.positions.clone(), b.logits_indices.clone()))
            return prepare_attn(b)

        def head(lm_head, hidden_states, *args, **kwargs):
            require(
                lm_head is self.model.lm_head
                and (args, kwargs) in (((), {}), ((None,), {}), ((), {"embedding_bias": None})),
                "unexpected vocabulary head",
            )
            if interval is None:
                y, digest = apply_head(lm_head, hidden_states, *args, **kwargs), None
            else:
                y, digest = self.kernel(hidden_states, lm_head.weight, interval)
            require(y.shape == (batch, VOCAB), "wrong head shape")
            trial.record((32, "head"), y, digest)
            return y

        def logits(*args, **kwargs):
            y = compute_logits(*args, **kwargs)
            require(y.shape == (batch, VOCAB), "wrong logit shape")
            trial.logits.append(y.clone())
            return y

        def sample(*args, **kwargs):
            output = sampler(*args, **kwargs)
            ids = output[0].sampled_token_ids
            require(ids.shape == (batch, 1), "unexpected sampler output")
            ids[:, 0].copy_(tokens[:, PROMPT + trial.step])
            return output

        with ExitStack() as stack:
            for tag, module in self.modules.items():
                wrapper = self._attention if tag[1] == "attention" else self._projection
                stack.enter_context(patch.object(module, "forward", wrapper(tag, module, trial)))
            for obj, name, fn in (
                (self.engine, "step", step),
                (self.runner, "prepare_attn", prepare),
                (self.runner, "sample", sample),
                (self.model, "compute_logits", logits),
                (self.model.logits_processor, "_apply_head", head),
            ):
                stack.enter_context(patch.object(obj, name, fn))
            torch.cuda.synchronize()
            start = perf_counter()
            outputs = self.llm.generate(prompts, self.params, use_tqdm=False)
            torch.cuda.synchronize()
            trial.wall_ms = 1000 * (perf_counter() - start)
        sampled = torch.tensor([list(o.outputs[0].token_ids) for o in outputs], device=tokens.device)
        return trial, trial.validate(tokens, sampled)


def _summary(times, interval):
    result = {}
    for key in ("prefill_ms", "decode_ms", "generate_ms"):
        result[key] = dict(
            median=statistics.median(t[interval][key] for t in times),
            ratio_to_a=statistics.median(t[interval][key] / t[None][key] for t in times),
            ratio_to_b=statistics.median(t[interval][key] / t[0][key] for t in times),
        )
    return result


@torch.no_grad()
def _batch(serving, tokens, log, repeats):
    batch = len(tokens)
    refs, logits = {}, {}
    for interval in INTERVALS:
        trial, logits[interval] = serving.generate(tokens, interval, audit=True)
        against = {
            name: dict(layers=_layers(layers, trial.activations), logits=_logits(logits[key], logits[interval]))
            for key, (name, layers) in refs.items()
        }
        log(dict(event="serving_audit", batch=batch, interval=interval, against=against, digests=len(trial.digests)))
        if interval in (None, 0):
            refs[interval] = ("A" if interval is None else "B", trial.activations)
        del trial
    del refs

    times = []
    for repeat in range(repeats):
        times.append({})
        offset = repeat * 3 % len(INTERVALS)
        order = INTERVALS[offset:] + INTERVALS[:offset]
        for index, interval in enumerate(order):
            trial, out = serving.generate(tokens, interval, audit=False)
            times[-1][interval] = trial.timings()
            log(
                dict(
                    event="serving_trial",
                    batch=batch,
                    repeat=repeat,
                    order=index,
                    interval=interval,
                    against_a=_logits(logits[None], out),
                    against_b=_logits(logits[0], out),
                    against_warmup=_logits(logits[interval], out),
                    **trial.timings(),
                )
            )
            del trial, out
    for interval in INTERVALS:
        log(dict(event="serving_summary", batch=batch, interval=interval, **_summary(times, interval)))


def run_serving(model_path, kernel, log, batches=(1, 2, 4, 8, 16), repeats=3):
    from vllm import LLM, SamplingParams, __version__

    require(__version__.startswith("0.28.0"), "requires vLLM 0.28.0")
    require(batches and min(batches) > 0 and repeats > 0, "empty benchmark")
    _snapshot(Path(model_path))
    torch.cuda.empty_cache()
    llm = LLM(
        model=str(model_path),
        dtype="bfloat16",
        load_format="safetensors",
        trust_remote_code=False,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enable_chunked_prefill=False,
        tensor_parallel_size=1,
        max_num_seqs=max(batches),
        max_model_len=256,
        max_num_batched_tokens=max(max(batches) * PROMPT, 256),
        kv_cache_memory_bytes=2048 * 1024**2,
        attention_config={"backend": "FLASH_ATTN"},
        seed=471,
        disable_log_stats=True,
        generation_config="vllm",
    )
    tokens = _tokens(llm.get_tokenizer(), max(batches))
    log(
        dict(
            event="serving_start",
            vllm=__version__,
            revision=REVISION,
            token_sha256=hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
            prompt_tokens=PROMPT,
            decode_steps=STEPS - 1,
            projections_per_step=129,
            checkpoint_scope="dense+head",
            attention="native uninstrumented FlashAttention",
            teacher_forced=True,
            timed_capture="input schedule and raw logits cloned on device",
            decode_ms="mean of eight synchronized engine steps",
            batches=batches,
            repeats=repeats,
            intervals=INTERVALS,
        )
    )
    params = SamplingParams(temperature=0.0, max_tokens=STEPS, ignore_eos=True, detokenize=False)
    serving = Serving(llm, params, kernel)
    for batch in batches:
        _batch(serving, tokens[:batch].cuda(), log, repeats)
    log(dict(event="serving_complete", peak_bytes=torch.cuda.max_memory_allocated()))
