"""Capture real Llama 3.1 8B attention operands without repeating KV heads.

Runtime dependencies match upstream: torch 2.13 and transformers 5.14.1,
plus accelerate and safetensors. Prefer an already downloaded local checkpoint.
Remote repositories are accessed anonymously, with remote Python code disabled.

PACKED_CAPTURE_MICROBATCH defaults to 2. PACKED_CAPTURE_REVISION optionally
pins a remote checkpoint revision. This module never saves prompts or tensors.
Run ``python -m packed_attention.capture --self-test`` for a CPU-only hook test
using a tiny randomly initialized model, without downloading a checkpoint.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import struct
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

DEFAULT_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct"
TESTED_TRANSFORMERS = "5.14.1"
_CAPTURE_LOCK = threading.Lock()

# Authored prose fixtures, not random tokens or a sample from a benchmark dataset.
_PASSAGES = (
    "A town library is planning a reading room beside its garden. The librarians want daylight at the tables, "
    "quiet areas for students, and shelves that children can reach. The current proposal places the entrance "
    "near the bus stop and keeps the oldest trees. Residents have asked how the room will stay cool in summer "
    "and how people with limited mobility will move between the garden and the building.",
    "A river monitoring team records water temperature and rainfall every morning. After several dry weeks, "
    "a storm changed both the water level and the amount of sediment. The team compares measurements from "
    "upstream and downstream stations before deciding whether the change reflects a damaged sensor or a real "
    "event. Their report needs to distinguish observations from explanations and identify what to measure next.",
    "Two friends are planning a railway journey through several small cities. They prefer walking to taking "
    "taxis, want time to visit a museum, and need to return before Sunday evening. One route offers a direct "
    "train but little time at the destination. Another has a connection and a longer visit. They are comparing "
    "travel time, flexibility, and the chance that a missed connection will disrupt the rest of the trip.",
    "A bakery is testing a bread recipe with whole grain flour. The baker changes the resting time while "
    "keeping the amount of water, the oven temperature, and the loaf size constant. Each loaf is weighed "
    "before and after baking. Customers describe the crust and texture without knowing which recipe they "
    "received. The baker wants a clear account of what this small experiment can and cannot establish.",
    "An astronomy club is observing the Moon with a small telescope. Members sketch the shadows near the "
    "boundary between the illuminated and dark regions and compare their sketches on successive nights. "
    "They discuss why the same crater looks different as the lighting changes. New members also ask why "
    "the Moon can be visible during the day and why its apparent position changes over the course of a month.",
    "A software team maintains a service that helps volunteers organize deliveries. During a busy morning, "
    "some requests arrived twice and one address was corrected after a driver had left. The team is reviewing "
    "how identifiers, retries, and status updates should work. They want a design that handles interruptions "
    "without losing a delivery or assigning the same task to two drivers at the same time.",
    "A community garden grows beans, tomatoes, herbs, and flowers in several raised beds. Volunteers record "
    "watering schedules and harvest dates, but the beds receive different amounts of sunlight. Some plants "
    "grew slowly after a cold week. Before changing the fertilizer, the gardeners want to compare possible "
    "causes and decide which observations would make next season's records easier to interpret.",
    "A local history group is cataloging photographs of a market square. Some images have dates written on "
    "the back, while others must be dated using signs, vehicles, and changes to the buildings. Different "
    "sources occasionally disagree. The group wants captions that explain what is known, preserve uncertainty, "
    "and give future researchers enough information to check the evidence for themselves.",
)


class _CaptureComplete(Exception):
    pass


def _token_ids(tokenizer, batch: int, length: int):
    import torch

    rows = []
    for index in range(batch):
        text = f"Case {index + 1}: Read the notes and explain the options, evidence, and next steps.\n\n"
        turn = 0
        while True:
            text += _PASSAGES[(index + turn) % len(_PASSAGES)] + "\n\n"
            turn += 1
            # Tokenize whole natural-language paragraphs; never append padding IDs.
            ids = tokenizer(text, add_special_tokens=True, return_attention_mask=False)["input_ids"]
            if len(ids) >= length:
                rows.append(ids[:length])
                break
            if turn > 256:
                raise RuntimeError("Tokenizer did not produce enough tokens from the prose fixtures")
    hashes = [hashlib.sha256(struct.pack(f"<{len(row)}I", *row)).hexdigest() for row in rows]
    if len(set(hashes)) != batch:
        raise ValueError("Sequence length is too short to retain distinct prompts; increase length")
    return torch.tensor(rows, dtype=torch.long), hashes


def _capture_prefill(decoder, input_ids, layers: list[int], microbatch: int):
    """Intercept actual SDPA inputs. Also used with a tiny CPU model by the self-test."""
    import torch
    from transformers.models.llama import modeling_llama

    if not _CAPTURE_LOCK.acquire(blocking=False):
        raise RuntimeError("Concurrent capture calls in one process are unsupported")
    original = modeling_llama.ALL_ATTENTION_FUNCTIONS
    try:
        dispatch = type(original)()
        sdpa = original["sdpa"]
        parameter = next(decoder.parameters())
        device, dtype = parameter.device, parameter.dtype
        if dtype != torch.bfloat16 or decoder.config._attn_implementation != "sdpa":
            raise ValueError("Capture requires a BF16 model with the SDPA attention implementation")
        batch, length = input_ids.shape
        heads = decoder.config.num_attention_heads
        kv_heads = decoder.config.num_key_value_heads
        head_dim = decoder.layers[0].self_attn.head_dim
        outputs = {
            layer: tuple(
                torch.empty((batch, length, count, head_dim), dtype=dtype, device=device)
                for count in (heads, kv_heads, kv_heads)
            )
            for layer in layers
        }
        selected = {id(decoder.layers[layer].self_attn): layer for layer in layers}
        last = max(layers)
        start, count = 0, 0
        seen: set[int] = set()

        def capture_sdpa(module, query, key, value, *args, **kwargs):
            layer = selected.get(id(module))
            if layer is not None:
                if layer in seen:
                    raise RuntimeError(f"Attention layer {layer} executed more than once in a prefill")
                for name, tensor, wanted_heads, destination in zip(
                    ("q", "k", "v"), (query, key, value), (heads, kv_heads, kv_heads), outputs[layer]
                ):
                    if tensor.shape != (count, wanted_heads, length, head_dim):
                        raise RuntimeError(f"Unexpected {name} layout at layer {layer}: {tuple(tensor.shape)}")
                    if tensor.dtype != dtype or tensor.device != device:
                        raise RuntimeError(f"Unexpected {name} dtype/device at layer {layer}")
                    destination[start : start + count].copy_(tensor.transpose(1, 2))
                seen.add(layer)
                if layer == last:
                    raise _CaptureComplete
            return sdpa(module, query, key, value, *args, **kwargs)

        dispatch["sdpa"] = capture_sdpa
        modeling_llama.ALL_ATTENTION_FUNCTIONS = dispatch
        with torch.inference_mode():
            for start in range(0, batch, microbatch):
                count = min(microbatch, batch - start)
                seen = set()
                try:
                    decoder(input_ids=input_ids[start : start + count].to(device), use_cache=False)
                except _CaptureComplete:
                    pass
                else:
                    raise RuntimeError("The model did not enter the expected Llama SDPA capture hook")
                if seen != set(layers):
                    raise RuntimeError(f"Capture missed layers: {sorted(set(layers) - seen)}")
            for layer, values in outputs.items():
                if any(not bool(torch.isfinite(tensor).all()) for tensor in values):
                    raise RuntimeError(f"Nonfinite attention operands at layer {layer}")
        return outputs
    finally:
        modeling_llama.ALL_ATTENTION_FUNCTIONS = original
        _CAPTURE_LOCK.release()


def _local_provenance(path: Path) -> dict:
    if not path.is_dir():
        return {}
    result = {}
    for name in ("config.json", "tokenizer_config.json", "model.safetensors.index.json"):
        file = path / name
        if file.is_file():
            result[name + "_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    metadata = path / ".cache/huggingface/download/config.json.metadata"
    if metadata.is_file():
        lines = metadata.read_text().splitlines()
        first = lines[0] if lines else ""
        if len(first) == 40 and all(c in "0123456789abcdef" for c in first):
            result["download_commit"] = first
    if len(path.name) == 40 and all(c in "0123456789abcdef" for c in path.name):
        result["snapshot_commit"] = path.name
    result["weight_file_sizes"] = {p.name: p.stat().st_size for p in sorted(path.glob("*.safetensors"))}
    result["weight_file_content_hashes_computed"] = False
    return result


def capture(
    model: str, layers: list[int], batch: int, length: int
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], dict]:
    """Return BF16 CUDA Q/K/V[B,L,heads,128] from real Llama 3.1 8B prefills.

    Q and K are captured after RoPE, V before attention, all before KV-head
    repetition. Positions run from zero to length-1; no KV cache or token padding
    is used. Calls must not overlap other Transformers Llama inference in the
    same process. Model loading and capture are setup work, not benchmark timing.
    """
    import torch
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    if type(batch) is not int or not 1 <= batch <= 64 or type(length) is not int or not 1 <= length <= 2048:
        raise ValueError("Require integer batch in 1..64 and length in 1..2048")
    if not layers or any(type(layer) is not int or not 0 <= layer < 32 for layer in layers):
        raise ValueError("layers must be a nonempty list of Llama layer indexes 0..31")
    if len(set(layers)) != len(layers):
        raise ValueError("Duplicate layer indexes are not allowed")
    layers = sorted(layers)
    microbatch = int(os.environ.get("PACKED_CAPTURE_MICROBATCH", "2"))
    if not 1 <= microbatch <= 64:
        raise ValueError("PACKED_CAPTURE_MICROBATCH must be in 1..64")
    microbatch = min(microbatch, batch)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("Capture requires the selected CUDA device to be a Hopper GPU (SM90)")
    device = torch.device("cuda", torch.cuda.current_device())
    local = Path(model).expanduser()
    source = str(local.resolve()) if local.is_dir() else model
    revision = os.environ.get("PACKED_CAPTURE_REVISION")
    options = {"token": False, "trust_remote_code": False, "local_files_only": local.is_dir()}
    if revision is not None and not local.is_dir():
        options["revision"] = revision
    started = time.monotonic()
    config = AutoConfig.from_pretrained(source, **options)
    shape = (
        config.model_type,
        config.hidden_size,
        config.num_hidden_layers,
        config.num_attention_heads,
        config.num_key_value_heads,
        getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads,
    )
    rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
    if shape != ("llama", 4096, 32, 32, 8, 128) or rope.get("rope_type", rope.get("type")) != "llama3":
        raise ValueError(f"Expected Llama 3.1 8B with 32 Q/8 KV heads and llama3 RoPE; got {shape}")
    if getattr(config, "quantization_config", None):
        raise ValueError("Use a BF16 checkpoint, not a prequantized checkpoint")
    if not local.is_dir() and getattr(config, "_commit_hash", None):
        options["revision"] = config._commit_hash
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    input_ids, token_hashes = _token_ids(tokenizer, batch, length)
    output_bytes = len(layers) * batch * length * (32 + 8 + 8) * 128 * 2
    metadata = {
        "schema": "packed-attention-capture-v1",
        "model": source,
        "revision_requested": revision,
        "resolved_commit": getattr(config, "_commit_hash", None),
        "checkpoint_files": _local_provenance(local),
        "config_sha256": hashlib.sha256(config.to_json_string(use_diff=False).encode()).hexdigest(),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device),
        "device_index": device.index,
        "capture_point": "actual SDPA inputs: post-RoPE Q/K, unrepeated V",
        "dtype": "bfloat16",
        "layout": "batch,length,heads,head_dim",
        "query_heads": 32,
        "kv_heads": 8,
        "head_dim": 128,
        "layers": layers,
        "batch": batch,
        "length": length,
        "microbatch": microbatch,
        "output_bytes": output_bytes,
        "prompt_source": "bundled authored natural-language fixtures v1; not a dataset sample",
        "prompt_style": "plain-text prefill with tokenizer special tokens; no chat template",
        "token_ids_sha256": token_hashes,
        "distinct_token_sequences": len(set(token_hashes)),
        "positions": [0, length - 1],
        "token_padding": False,
        "use_cache": False,
        "retained_decoder_layers": max(layers) + 1,
    }
    decoder = None
    try:
        decoder, loading = AutoModel.from_pretrained(
            source,
            config=config,
            dtype=torch.bfloat16,
            device_map={"": str(device)},
            attn_implementation="sdpa",
            use_safetensors=True,
            output_loading_info=True,
            **options,
        )
        if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
            raise RuntimeError("Checkpoint did not completely initialize the Llama decoder")
        # The requested prefix is identical to a complete forward; nothing after
        # the final selected attention layer is needed to obtain its Q/K/V.
        decoder.layers = decoder.layers[: max(layers) + 1]
        decoder.eval()
        gc.collect()
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if output_bytes + (4 << 30) > free_bytes:
            raise RuntimeError(
                "Captured tensors plus 4 GiB working reserve exceed free VRAM; request fewer layers/batches"
            )
        metadata["model_setup_seconds"] = time.monotonic() - started
        capture_started = time.monotonic()
        outputs = _capture_prefill(decoder, input_ids, layers, microbatch)
        torch.cuda.synchronize(device)
        metadata["capture_seconds"] = time.monotonic() - capture_started
        return outputs, metadata
    finally:
        del decoder
        gc.collect()
        torch.cuda.empty_cache()


def _self_test() -> None:
    """Validate real Transformers hooks on a tiny CPU model; no checkpoint download."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaModel, PreTrainedTokenizerFast
    from transformers.models.llama import modeling_llama

    torch.set_num_threads(2)
    torch.manual_seed(3401)
    config = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    config._attn_implementation = "sdpa"
    decoder = LlamaModel(config).to(dtype=torch.bfloat16).eval()
    input_ids = torch.randint(0, config.vocab_size, (3, 17))
    original = modeling_llama.ALL_ATTENTION_FUNCTIONS
    expected = {}
    projected = {}
    positions = {}
    handles = []
    for layer in (0, 1):
        attention = decoder.layers[layer].self_attn

        def prehook(module, args, kwargs, layer=layer):
            positions[layer] = kwargs["position_embeddings"]

        handles.append(attention.register_forward_pre_hook(prehook, with_kwargs=True))
        for name in ("q", "k", "v"):

            def hook(module, args, output, layer=layer, name=name):
                projected[layer, name] = output.detach().clone()

            handles.append(getattr(attention, name + "_proj").register_forward_hook(hook))
    try:
        with torch.inference_mode():
            decoder(input_ids=input_ids, use_cache=False)
            for layer in (0, 1):
                q, k, v = [projected[layer, name].view(3, 17, -1, 16).transpose(1, 2) for name in ("q", "k", "v")]
                q, k = modeling_llama.apply_rotary_pos_emb(q, k, *positions[layer])
                expected[layer] = tuple(t.transpose(1, 2).contiguous() for t in (q, k, v))
    finally:
        for handle in handles:
            handle.remove()
    for microbatch in (1, 2, 3):
        actual = _capture_prefill(decoder, input_ids, [0, 1], microbatch)
        assert modeling_llama.ALL_ATTENTION_FUNCTIONS is original
        for layer in (0, 1):
            for value, reference in zip(actual[layer], expected[layer]):
                assert value.dtype == torch.bfloat16 and value.is_contiguous()
                torch.testing.assert_close(value, reference, atol=0, rtol=0)
        assert actual[1][1].shape == (3, 17, 2, 16)

    def fail(*args):
        raise RuntimeError("injected failure")

    handle = decoder.layers[0].self_attn.q_proj.register_forward_hook(fail)
    try:
        try:
            _capture_prefill(decoder, input_ids, [1], 2)
        except RuntimeError as error:
            assert str(error) == "injected failure"
        else:
            raise AssertionError("Expected injected failure")
        assert modeling_llama.ALL_ATTENTION_FUNCTIONS is original
    finally:
        handle.remove()
    _capture_prefill(decoder, input_ids, [1], 2)
    vocabulary = {"[UNK]": 0, "Case": 1, **{str(i): i + 1 for i in range(1, 65)}}
    raw_tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    raw_tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw_tokenizer, unk_token="[UNK]")
    tokens, hashes = _token_ids(tokenizer, 64, 128)
    assert tokens.shape == (64, 128) and len(set(hashes)) == 64
    try:
        _token_ids(tokenizer, 2, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Identical truncated token sequences must be rejected")
    print(
        json.dumps(
            {
                "self_test": "passed",
                "microbatches": [1, 2, 3],
                "exact_projection_rope_checks": 18,
                "unrepeated_kv": True,
                "exception_restoration": True,
                "distinct_prompt_test": 64,
                "checkpoint_downloaded": False,
            }
        )
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    _self_test()
