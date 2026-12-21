"""Small-model CPU control using BF16 linear in both arms."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from noise_serving import _batch, _tokens
from rank32 import BenchmarkKernel
from serving import PROMPT, STEPS, Trial, require

WEIGHTS = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
BATCHES = (1, 2, 4, 8, 16)


def _product(x, w):
    return torch.nn.functional.linear(x, w).float()


def _fp32_reference(x, w):
    return torch.nn.functional.linear(x.float(), w.float())


class CpuServing:
    def __init__(self, model, product):
        self.model = model
        self.layers = {name: mod for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)}
        require(len(self.layers) == 211 and "lm_head" in self.layers, "expected seven projections per layer and head")
        self.kernel = BenchmarkKernel(product, "cpu")

    def _linear(self, name, mod, noisy):
        def run(x):
            self.calls.append(name)
            y = self.kernel.linear(x.reshape(-1, x.shape[-1]), mod.weight, name, noisy)
            return y.reshape(*x.shape[:-1], y.size(-1))

        return run

    def run(self, serving, tokens, seed, noisy):
        self.kernel.begin(seed)
        trial = Trial(0, False)
        past = None
        with ExitStack() as stack:
            for name, mod in self.layers.items():
                stack.enter_context(patch.object(mod, "forward", self._linear(name, mod, noisy)))
            start = perf_counter()
            for step in range(STEPS):
                self.calls = []
                pos = PROMPT + step
                ids = tokens[:, pos - 1 if step else 0 : pos].contiguous()
                t = perf_counter()
                result = self.model(ids, past_key_values=past, use_cache=True, num_logits_to_keep=1)
                past = result.past_key_values
                trial.logits.append(result.logits[:, -1, :].clone())
                trial.elapsed.append((perf_counter() - t) * 1000)
                require(
                    len(self.calls) == len(self.layers) and set(self.calls) == set(self.layers), "missing projection"
                )
            trial.wall_ms = (perf_counter() - start) * 1000
        return trial, torch.stack(trial.logits)


@torch.inference_mode()
def run(model_path, log, fp32_reference=False):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    with (model_path / "model.safetensors").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == WEIGHTS, "wrong model")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, use_safetensors=True, local_files_only=True, trust_remote_code=False
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    tokens = _tokens(tokenizer, sum(BATCHES))
    log(
        dict(
            event="start",
            model="SmolLM2-135M",
            product="cpu_fp32_reference" if fp32_reference else "cpu_bf16_output",
            device="cpu",
            threads=torch.get_num_threads(),
            torch=torch.__version__,
            transformers=transformers.__version__,
            token_sha256=hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
        )
    )
    dispatch = CpuServing(model, _fp32_reference if fp32_reference else _product)
    start = perf_counter()
    for name, layer in dispatch.layers.items():
        require(layer.bias is None, "unexpected bias")
        dispatch.kernel.prepare(layer.weight, name)
    log(dict(event="prepare", matrices=len(dispatch.layers), elapsed_ms=(perf_counter() - start) * 1000))
    for group in tokens.split(BATCHES):
        if not fp32_reference:
            native = model(group[:, :PROMPT].contiguous(), use_cache=True, num_logits_to_keep=1).logits[:, -1, :]
            _, clean = dispatch.run(None, group, 0, False)
            require(
                torch.equal(native.view(torch.int16), clean[0].view(torch.int16)), "clean output differs from original"
            )
        _batch(None, group, log, repeats=3, dispatch=dispatch)
    log(dict(event="complete"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fp32-reference", action="store_true", help="Multiply BF16 values in FP32 in both arms")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "model.jsonl").open("w") as f:

        def log(row):
            line = json.dumps(row, allow_nan=False)
            print(line, file=f, flush=True)
            if row["event"] != "noise_serving_trial":
                print(line, flush=True)

        run(args.model, log, args.fp32_reference)
