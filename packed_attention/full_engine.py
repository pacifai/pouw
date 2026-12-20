"""Scheduled vLLM serving on Hopper with explicit per-phase proof coverage."""

import hashlib
import json
import math
import struct
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .full_policy import DENSE, DYNAMIC
from .full_rows import join_rows, rotate_rows

LAYERS = 32
BLOCK = 128
VOCAB = 128256
CHUNK = 16384
ORDER = [(i, op) for i in range(LAYERS) for op in ("qkv", "attention", "o", "gate_up", "down")]


@dataclass
class Layout:
    prompt: list
    decode: list
    head: list
    selected: list
    gather_prompt: list
    gather_decode: list
    restore: list
    rows: int


def layout(entries, length):
    """Map scheduled input rows to the supported 128-row and four-row launches."""
    prompt, decode, head, selected = [], [], [], []
    pre, dec, restore = [], [], []
    offset = 0
    for j, (req, pos, n, _) in enumerate(entries):
        if n < 1 or pos < 0 or (pos < length and pos + n > length):
            raise ValueError("invalid scheduled range")
        if pos < length:
            restore.extend(range(len(pre), len(pre) + n))
            for k in range(0, n, BLOCK):
                prompt.append((req, pos + k, min(n - k, BLOCK), 0, 1))
            pre.extend(range(offset, offset + n))
            pre.extend([offset + n - 1] * (-n % BLOCK))
        else:
            if n != 1:
                raise ValueError("speculative decode is unsupported")
            restore.append(-len(dec) - 1)
            decode.append((req, pos, 1, 0, 1))
            dec.append(offset)
        if pos + n >= length:
            head.append((req, pos + n - 1, 1, 0, 1))
            selected.append(j)
        offset += n
    if not 0 < offset <= length or not head or len(prompt) > 65 or len(dec) > 32:
        raise ValueError("unsupported step shape")
    if prompt:
        padded = next(b for b in (16, 64, 65) if b >= len(prompt))
        pre.extend([pre[-1]] * (padded * BLOCK - len(pre)))
    if decode:
        dec.extend([dec[-1]] * ((16 if len(dec) <= 16 else 32) - len(dec)))
    restore = [i if i >= 0 else len(pre) - i - 1 for i in restore]
    padded_order = pre + dec
    if [padded_order[r] for r in restore] != list(range(offset)):
        raise ValueError("row permutation incomplete")
    return Layout(prompt, decode, head, selected, pre, dec, restore, offset)


def _project(p, i, name, x, is_prompt, keys, rows=None):
    from .request_ops import TAGS

    tag = TAGS[i, name]
    batch = len(keys)
    if p.records is not None or p.dense_gemm is None:
        raise RuntimeError("unfinished launch or missing digest kernel")
    p.step = int(not is_prompt)
    p.records = {}
    if rows is not None:
        if not is_prompt or len(rows) != batch * BLOCK:
            raise ValueError("incorrect fused projection row map")
        p.fast_input = lambda operand: rotate_rows(operand, rows)
    try:
        out = p.project(i, name, x, batch=batch, owner_keys=keys)
    finally:
        p.fast_input = None
    r = p.records.pop((tag, 0))
    m, n = BLOCK if is_prompt else 4, out.size(1)
    if (
        p.records
        or r.hashes.shape != (batch, m // 4, n // 64, 32)
        or r.owners.shape != (batch, 32)
        or r.codes.shape != (batch, m, x.size(1))
        or r.scales.shape != (batch, m, x.size(1) // 8)
        or out.shape != (batch * (BLOCK if is_prompt else 1), p.blocks[tag].p.n)
    ):
        raise RuntimeError(f"missing projection evidence for {(i, name)}")
    p.records = None
    return out, r


def _warm_prompts(p, plan, length, policy):
    import torch

    from .full_graphs import compare
    from .request_ops import TAGS

    seen = set()
    for entries in plan:
        step = layout(entries, length)
        shape = step.rows, len(step.gather_prompt), len(step.gather_decode)
        if not step.prompt or shape in seen or policy.prefill.isdisjoint(DENSE):
            continue
        seen.add(shape)
        rows = torch.tensor(step.gather_prompt, device=p.device)
        restore = torch.tensor(step.restore, device=p.device)
        for name in DENSE:
            if name not in policy.prefill:
                continue
            block = p.blocks[TAGS[0, name]]
            x = torch.randn((step.rows, block.p.k), dtype=torch.bfloat16, device=p.device)
            keys = torch.randint(256, (len(rows) // BLOCK, 32), device=p.device, dtype=torch.uint8)
            expected, ref = _project(p, 0, name, x.index_select(0, rows), True, keys)
            top, got = _project(p, 0, name, x, True, keys, rows)
            decode = None
            if step.decode:
                decode = x.new_empty((len(step.gather_decode), block.p.n)).normal_()
                expected = torch.cat((expected, decode))
            merged = join_rows(p, top, decode, restore, name == "qkv")
            compare((expected.index_select(0, restore), ref), (merged, got))
    return sorted(seen)


class Generation:
    def __init__(self, base, p, sink, log, length, outputs):
        self.base, self.p, self.sink, self.log = base, p, sink, log
        self.length, self.outputs = length, outputs
        self.ids, self.pos, self.serial = {}, Counter(), Counter()
        self.pages, self.written = {}, set()
        self.steps, self.seconds, self.rows = Counter(), Counter(), Counter()
        self.predictions = []
        self.schedule = hashlib.sha256()
        self.step_index = 0
        self.state = "idle"

    def check_slots(self):
        # Pending openings can still refer to earlier KV rows.
        cache = self.base.model.model.layers[0].self_attn.attn.kv_cache
        size = cache.size(2)
        count = max(math.ceil((s + n) / size) for _, s, n, _ in self.entries)
        tables = self.tables[: len(self.entries), :count].tolist()
        expected = []
        for (req, start, n, _), table in zip(self.entries, tables, strict=True):
            end = start + n
            pages = table[: math.ceil(end / size)]
            if self.pages.get(req, []) != pages[: math.ceil(start / size)]:
                raise RuntimeError("previously written cache pages changed")
            self.pages[req] = pages
            expected.extend(pages[t // size] * size + t % size for t in range(start, end))
        if expected != self.slots.reshape(-1).tolist() or min(expected) < 0 or max(expected) >= cache.size(0) * size:
            raise RuntimeError("invalid cache slot assignment")
        active = {r for r, _, _, _ in self.entries}
        if any(self.pos[r] != self.length + self.outputs - 1 for r in self.pages if r not in active):
            raise RuntimeError("a live request disappeared from the cache")
        current = [page for r in active for page in self.pages[r]]
        if len(set(current)) != len(current) or len(set(expected)) != len(expected):
            raise RuntimeError("overlapping active KV pages")
        # vLLM can recycle a finished request's pages in the draining batch.
        # Resolve every pending opening before the first write to a reused row.
        overlap = self.written.intersection(expected)
        if overlap:
            if self.sink.window:
                self.sink.flush()
            self.log(
                dict(event="cache_recycle", step=self.step_index, rows=len(overlap), verified_windows=self.sink.seq)
            )
            # The next window will re-read each surviving request's entire
            # prefix, including rows first written before this flush.
            self.written = {
                self.pages[r][t // size] * size + t % size for r, start, _, _ in self.entries for t in range(start)
            }
        self.written.update(expected)

    def prepare(self, input_batch):
        import torch

        b = input_batch
        if (
            self.state != "pending"
            or b.num_draft_tokens
            or b.num_tokens != b.num_tokens_after_padding
            or len(set(b.req_ids)) != b.num_reqs
            or len(b.req_ids) != b.num_reqs
        ):
            raise RuntimeError("unexpected vLLM input batch")
        entries = []
        for key, n in zip(b.req_ids, b.num_scheduled_tokens, strict=True):
            req = self.ids.setdefault(key, len(self.ids))
            start, n = self.pos[req], int(n)
            if req >= self.batch or start + n > self.length + self.outputs - 1:
                raise RuntimeError("unexpected request or input position")
            entries.append((req, start, n, self.serial[req]))
            self.pos[req] += n
            self.serial[req] += (n + BLOCK - 1) // BLOCK
        self.entries = entries
        self.plan = plan = layout(entries, self.length)
        self.schedule.update(json.dumps(entries).encode())
        expected = torch.cat([self.tokens[r, s : s + n] for r, s, n, _ in entries])

        def idx(xs):
            return torch.tensor(xs, device=self.p.device, dtype=torch.long)

        expected_pos = idx([s + k for _, s, n, _ in entries for k in range(n)])
        ends = idx([s + n for _, s, n, _ in entries])
        indices = idx([n for _, _, n, _ in entries]).cumsum(0) - 1
        if (
            plan.rows != b.num_tokens
            or not torch.equal(b.input_ids, expected)
            or not torch.equal(b.positions, expected_pos)
            or not torch.equal(b.logits_indices, indices)
        ):
            raise RuntimeError("input history, positions or vocabulary selection changed")
        self.req = idx([r for r, _, _, _ in entries])
        self.labels = self.tokens[self.req, ends]
        self.ends = ends
        self.pre = idx(plan.gather_prompt)
        self.dec = idx(plan.gather_decode)
        self.restore = idx(plan.restore)
        self.selected = idx(plan.selected)
        self.prepare_selection(idx)
        self.simple = not plan.decode and len(self.pre) == plan.rows
        self.kind = (
            "mixed"
            if plan.prompt and plan.decode
            else "prefill"
            if plan.prompt
            else "decode_full"
            if len(plan.decode) == self.batch
            else "decode_tail"
        )
        self.rows[self.kind + "_prefill"] += plan.rows - len(plan.decode)
        self.rows[self.kind + "_decode"] += len(plan.decode)
        blocks, slots = self.original_prepare(input_batch)
        if len(blocks) != 1 or slots.shape[0] != 1:
            raise RuntimeError("expected one KV cache group")
        self.tables, self.slots = blocks[0], slots[0]
        self.check_slots()
        self.ordinal = 0
        self.sink.kind = self.kind
        self.sink.step(self.step_index, entries)
        self.state = "layers"
        return blocks, slots

    def prepare_selection(self, idx):
        policy, plan = self.sink.policy, self.plan
        if plan.prompt and plan.decode and not policy.shadow and (policy.decode - policy.prefill).intersection(DENSE):
            # Native prompt rows are compact. Only the proof kernels need padding.
            pre = [j for j, r in enumerate(plan.restore) if r < len(plan.gather_prompt)]
            self.native_pre = idx(pre)
            order = pre + plan.gather_decode[: len(plan.decode)]
            self.live_restore = idx(sorted(range(plan.rows), key=order.__getitem__))
        live = list(zip(plan.selected, plan.head, strict=True))
        self.covered_head = [c for _, c in live if policy.enabled("head", c[1] < self.length)]
        if len(self.covered_head) == len(live):
            self.head_indices = self.selected
        elif self.covered_head:
            self.head_indices = idx([j for j, c in live if policy.enabled("head", c[1] < self.length)])
            self.native_head = idx([j for j, c in live if not policy.enabled("head", c[1] < self.length)])

    def require(self, i, name):
        if self.state != "layers" or self.ordinal >= len(ORDER) or ORDER[self.ordinal] != (i, name):
            raise RuntimeError(f"missing or reordered operation at {self.step_index}/{self.ordinal}, got {(i, name)}")
        self.ordinal += 1
        if name == "qkv":
            self.sink.layer(self.step_index, i)

    def project(self, i, name, x, coords, prefill):
        padded = len(self.pre) // BLOCK if prefill else len(x)
        keys = self.sink.keys(i, name, coords, padded)
        if keys.shape != (padded, 32):
            raise RuntimeError("wrong number of activation keys")
        if prefill:
            y, r = _project(self.p, i, name, x, True, keys, self.pre)
        else:
            y, r = self.p.graphs.dense(i, name, x, keys)
        self.sink.record(i, name, coords, r)
        return y

    def linear(self, i, name, original):
        import torch

        policy = self.sink.policy

        def compute(x):
            if x.size(0) != self.plan.rows:
                raise RuntimeError("missing or padded input rows")
            prompt = bool(self.plan.prompt) and name in policy.prefill
            decode_proof = bool(self.plan.decode) and name in policy.decode
            if not prompt and not decode_proof:
                return original(x)
            native = original(x) if policy.shadow else None
            if not prompt:
                y = self.project(i, name, x.index_select(0, self.dec), self.plan.decode, False)
                if policy.shadow:
                    return native
                if not self.plan.prompt:
                    return y[: self.plan.rows], None
                pre, bias = original(x.index_select(0, self.native_pre))
                if bias is not None:
                    raise RuntimeError("unexpected projection bias")
                rows = torch.cat((pre, y[: len(self.plan.decode)]))
                return rows.index_select(0, self.live_restore), None

            if decode_proof:
                main = torch.cuda.current_stream()
                self.side.wait_stream(main)
            top = self.project(i, name, x, self.plan.prompt, True)
            decode = None
            if decode_proof:
                # Keep ledger statements ordered. The side stream needs only
                # the input, so the two GPU projections can run concurrently.
                with torch.cuda.stream(self.side):
                    decode = self.project(i, name, x.index_select(0, self.dec), self.plan.decode, False)
                main.wait_stream(self.side)
            if policy.shadow:
                return native
            if self.plan.decode and not decode_proof:
                decode, bias = original(x.index_select(0, self.dec[: len(self.plan.decode)]))
                if bias is not None:
                    raise RuntimeError("unexpected projection bias")
                if len(decode) < len(self.dec):
                    decode = torch.cat((decode, decode[-1:].expand(len(self.dec) - len(decode), -1)))
            if self.simple and name != "qkv":
                return top, None
            return join_rows(self.p, top, decode, self.restore, name == "qkv"), None

        def run(x):
            self.require(i, name)
            start = self.sink.timing.start()
            y = compute(x)
            self.sink.timing.end(self.kind, name, start)
            return y

        return run

    def attention(self, i, module):
        from .full_attention import attend

        original = module.forward
        policy = self.sink.policy

        def run(query, key, value):
            self.require(i, "attention")
            y = None
            proof_pre = not policy.prefill.isdisjoint(DYNAMIC)
            proof_dec = not policy.decode.isdisjoint(DYNAMIC)
            if policy.shadow or (self.plan.prompt and not proof_pre) or (self.plan.decode and not proof_dec):
                start = self.sink.timing.start()
                y = original(query, key, value)
                self.sink.timing.end(self.kind, "attention", start)
            if (self.plan.prompt and proof_pre) or (self.plan.decode and proof_dec):
                y = attend(
                    self.p, i, module, query, key, value, self.tables, self.slots, self.entries, self.sink, native=y
                )
            if y.shape != (self.plan.rows, 4096):
                raise RuntimeError("incomplete attention result")
            return y

        return run

    def head(self, lm_head, hidden_states, *args, **kwargs):
        if (
            self.state != "layers"
            or self.ordinal != len(ORDER)
            or lm_head is not self.base.model.lm_head
            or (args, kwargs) not in (((), {}), ((None,), {}), ((), {"embedding_bias": None}))
            or hidden_states.shape != (len(self.entries), 4096)
        ):
            raise RuntimeError("missing model product or unexpected head input")
        start = self.sink.timing.start()
        coords = self.covered_head
        if self.sink.policy.shadow or not coords:
            logits = self.original_head(lm_head, hidden_states, *args, **kwargs)
            if coords:
                self.project_head(hidden_states, coords)
        else:
            logits = self.project_head(hidden_states, coords)
            if len(coords) < len(self.entries):
                # vLLM discards the sampler slot for a still-incomplete prompt chunk.
                logits = logits.new_zeros((len(self.entries), VOCAB)).index_copy_(0, self.head_indices, logits)
                if len(coords) != len(self.plan.head):
                    other = self.original_head(
                        lm_head, hidden_states.index_select(0, self.native_head), *args, **kwargs
                    )
                    logits.index_copy_(0, self.native_head, other)
        self.sink.timing.end(self.kind, "head", start)
        self.state = "head"
        return logits

    def project_head(self, hidden_states, coords):
        import torch

        x = hidden_states.index_select(0, self.head_indices)
        pad = (16 if len(x) <= 16 else 32) - len(x)
        if pad:
            x = torch.cat([x, x[-1:].expand(pad, -1)])
        chunks = [self.project(i, "head", x, coords, False)[: len(coords)] for i in range(0, VOCAB, CHUNK)]
        if not self.sink.policy.shadow:
            return torch.cat(chunks, dim=1)

    def logits(self, *args, **kwargs):
        import torch

        out = self.original_logits(*args, **kwargs)
        if self.state != "head" or out.shape != (len(self.entries), VOCAB):
            raise RuntimeError("missing vocabulary projection")
        ix = self.selected
        actual = out.index_select(0, ix)
        if self.sink.policy.shadow:
            self.reference.check_logits(self.step_index, self.req[ix], self.ends[ix] - self.length, actual)
        loss = torch.nn.functional.cross_entropy(actual.float(), self.labels[ix], reduction="none")
        self.predictions.append((self.req[ix], self.ends[ix] - self.length, actual.argmax(1), loss))
        self.state = "logits"
        return out

    def sampler(self, *args, **kwargs):
        result = self.original_sampler(*args, **kwargs)
        ids = result[0].sampled_token_ids
        if self.state != "logits" or ids.shape != (len(self.entries), 1):
            raise RuntimeError("unexpected sampler")
        ids[:, 0].copy_(self.labels)
        self.state = "sampled"
        return result

    def step(self, *args, **kwargs):
        if self.state != "idle":
            raise RuntimeError("overlapping engine steps")
        self.state = "pending"
        self.sink.executing_step = self.step_index
        start = time.perf_counter()
        result = self.original_step(*args, **kwargs)
        if self.state != "sampled":
            raise RuntimeError("engine skipped a protected stage")
        self.sink.end_step(self.step_index)
        if self.step_index % 32 == 31 and not self.sink.window:
            self.sink.timing.flush()
        self.steps[self.kind] += 1
        self.seconds[self.kind] += time.perf_counter() - start
        self.step_index += 1
        self.state = "idle"
        if self.step_index < 4 or self.step_index % 32 == 0:
            self.log(dict(event="engine_step", step=self.step_index, kind=self.kind, inputs=sum(self.pos.values())))
        return result

    def generate(self, tokens, reference):
        import torch
        from vllm import SamplingParams

        self.side = torch.cuda.Stream(device=self.p.device)
        self.reference = reference
        self.tokens = tokens.cuda()
        self.batch = len(tokens)
        prompts = [{"prompt_token_ids": row} for row in tokens[:, : self.length].tolist()]
        params = SamplingParams(temperature=0.0, max_tokens=self.outputs, ignore_eos=True, detokenize=False)
        b = self.base
        self.original_step = b.engine.step
        self.original_prepare = b.runner.prepare_attn
        self.original_logits = b.model.compute_logits
        self.original_head = b.model.logits_processor._apply_head
        self.original_sampler = b.runner.sample
        with ExitStack() as stack:
            for obj, method, fn in (
                (b.engine, "step", self.step),
                (b.runner, "prepare_attn", self.prepare),
                (b.model, "compute_logits", self.logits),
                (b.runner, "sample", self.sampler),
                (b.model.logits_processor, "_apply_head", self.head),
            ):
                stack.enter_context(patch.object(obj, method, fn))
            for (i, name), mod in self.p.modules.items():
                stack.enter_context(patch.object(mod, "forward", self.linear(i, name, mod.forward)))
            for i, layer in enumerate(b.model.model.layers):
                module = layer.self_attn.attn
                stack.enter_context(patch.object(module, "forward", self.attention(i, module)))
            torch.cuda.synchronize()
            start = time.perf_counter()
            results = b.llm.generate(prompts, params, use_tqdm=False)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        if (
            self.state != "idle"
            or len(results) != self.batch
            or len(self.ids) != self.batch
            or set(self.pos.values()) != {self.length + self.outputs - 1}
            or any(
                len(r.outputs) != 1 or list(r.prompt_token_ids) != p["prompt_token_ids"]
                for r, p in zip(results, prompts, strict=True)
            )
        ):
            raise RuntimeError("generation incomplete")
        actual = torch.tensor([list(r.outputs[0].token_ids) for r in results])
        if not torch.equal(actual, tokens[:, self.length :]):
            raise RuntimeError("teacher-forced output changed")
        req, t, top, loss = [torch.cat(z).cpu() for z in zip(*self.predictions, strict=True)]
        flat = req * self.outputs + t
        if not torch.equal(flat.sort().values, torch.arange(actual.numel())) or not torch.isfinite(loss).all():
            raise RuntimeError("missing, repeated or non-finite prediction")
        info = dict(
            policy=self.sink.policy.as_dict(),
            batch=self.batch,
            length=self.length,
            outputs=self.outputs,
            schedule=self.schedule.hexdigest(),
            steps=dict(self.steps),
            rows=dict(self.rows),
            step_seconds=dict(self.seconds),
            generation_seconds=elapsed,
            projection_calls=self.step_index * LAYERS * 4,
            attention_calls=self.step_index * LAYERS,
            head_rows=len(flat),
            peak_device_bytes=torch.cuda.max_memory_allocated(),
            graph_replays=self.p.graphs.report(),
            device_seconds=self.sink.timing.report(),
        )
        for phase, select in (("prefill", t == 0), ("decode", t > 0)):
            info[phase] = dict(
                n=int(select.sum()),
                correct=int((top[select] == actual[req[select], t[select]]).sum()),
                nll=float(loss[select].double().mean()) if select.any() else None,
            )
        reference.attach(info, req, t, top)
        if self.sink.policy.shadow:
            info["logit_check"] = reference.logit_report()
        self.log(dict(event="full_generation", **info))
        self.sink.executing_step = None
        self.sink.finish()
        info["end_to_end_seconds"] = time.perf_counter() - start
        self.log(dict(event="full_execution", **info))
        return info


def serve(model_path, sink, log, *, batch=24, length=8192, outputs=1024):
    import torch
    import vllm

    from . import request_ops
    from .capture import _local_provenance, _token_ids
    from .full_control import measure
    from .pearl_repro import Probe
    from .request_sm90 import DenseGemm
    from .rotation import REVISION

    if torch.cuda.get_device_capability() != (9, 0) or not vllm.__version__.startswith("0.28.0"):
        raise RuntimeError("expected Hopper and vLLM 0.28.0")
    if _local_provenance(Path(model_path))["download_commit"] != REVISION:
        raise RuntimeError("unexpected model revision")
    if not 1 <= batch <= 24 or not 128 <= length <= 8192 or not 1 <= outputs <= 1024:
        raise ValueError("unsupported workload")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cache = max(4, 1 + math.ceil(batch * (length + outputs) / 8192))
    log(dict(event="loading", revision=REVISION, vllm=vllm.__version__, cache_gib=cache))
    llm = vllm.LLM(
        model=str(model_path),
        dtype="bfloat16",
        load_format="safetensors",
        trust_remote_code=False,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enable_chunked_prefill=True,
        tensor_parallel_size=1,
        max_num_seqs=batch,
        max_model_len=length + outputs,
        max_num_batched_tokens=length,
        attention_config={"backend": "FLASH_ATTN"},
        seed=471,
        disable_log_stats=True,
        generation_config="vllm",
        kv_cache_memory_bytes=cache * 1024**3,
    )
    base = Probe(llm, "llama")
    tokens, hashes = _token_ids(llm.get_tokenizer(), batch, length + outputs)
    prompts = [hashlib.sha256(struct.pack(f"<{length}I", *row)).hexdigest() for row in tokens[:, :length].tolist()]
    with torch.no_grad():
        reference = measure(base, tokens, sink.plan, outputs, check_logits=sink.policy.shadow)
    log(dict(event="prompts", hashes=prompts, full=hashes, bf16=reference.metrics))

    def shared_job():
        msg = sink.master
        key = msg.listed_weights_keys()[0]
        job = SimpleNamespace(
            incomplete_header_bytes=msg.header.raw,
            parent_header=key.raw,
            target=getattr(msg.target, "value", msg.target),
        )
        return job, (key, msg.header)

    with torch.no_grad():
        with patch.object(request_ops, "diagnostic_job", shared_job):
            p = request_ops.Products(base.model, log, rotation="all", include_head=True)
        p.dense_gemm = DenseGemm()
        p.fused_attention = True
        if (
            p.dense_only
            or p.rotate is None
            or p.time is None
            or not all(b.rotate_dense for b in p.blocks.values())
            or set(p.modules) != {(i, n) for i, n in ORDER if n != "attention"}
            or len(p.blocks) != 4 * LAYERS + math.ceil(VOCAB / CHUNK)
        ):
            raise RuntimeError("incomplete product inventory or disabled rotation")
        from .full_attention import warm_attention
        from .full_graphs import Graphs

        policy = sink.policy
        prompt_shapes = _warm_prompts(p, sink.plan.plan, length, policy)
        active = policy.prefill | policy.decode
        if not active.isdisjoint(DYNAMIC):
            warm_attention(p, raw_keys=policy.raw_cache and "qk" in active)
        p.graphs = Graphs(p, sink.plan.plan, length, policy)
        torch.cuda.empty_cache()
        log(
            dict(
                event="full_warm",
                compiled=len(p.dense_gemm.cache),
                free_bytes=torch.cuda.mem_get_info()[0],
                fused_prompt_shapes=prompt_shapes,
                dense_graphs=len(p.graphs.projections),
                attention_graphs=len(p.graphs.packed),
                replay_checks_per_graph=2,
            )
        )
        from .full_timing import Timings

        sink.timing = Timings()
        sink.ready(p, hashes)
        return Generation(base, p, sink, log, length, outputs).generate(tokens, reference)
