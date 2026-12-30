import os
import threading
import time

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from pouw.setup import declared_weights
from pouw.setup.declared_weights import LIVE_WEIGHTS_KEYS, DeclaredWeights
from pouw.upstream import QuantizedMatrix, WeightsKey

THREADS = 8


def test_concurrent_misses_hash_each_matrix_once(monkeypatch):
    rng = np.random.default_rng(0)
    declared = DeclaredWeights.quantize({f"m{i}": rng.standard_normal((64, 32), dtype=np.float32) for i in range(3)})
    calls = []
    real = QuantizedMatrix.roots
    start = threading.Barrier(THREADS)

    def counted(matrix, key):
        calls.append(key)
        return real(matrix, key)

    key = WeightsKey.new(None, now=0, random_bytes=os.urandom)
    roots = declared.matrices["m1"].roots(key)
    monkeypatch.setattr(QuantizedMatrix, "roots", counted)
    results = []

    def check():
        start.wait()
        results.append(declared.match(key, (64, 32), roots))

    threads = [threading.Thread(target=check) for _ in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results == ["m1"] * THREADS
    assert len(calls) == 3


def test_weight_tree_asked_for_by_many_threads_is_built_once(monkeypatch):
    declared, built = DeclaredWeights.quantize({"m": np.zeros((64, 32), dtype=np.float32)}), []
    monkeypatch.setattr(declared_weights, "WeightTree", lambda matrix, key: built.append(key) or time.sleep(0.05))
    key = WeightsKey(bytes(WeightsKey.BYTES))
    threads = [threading.Thread(target=declared.tree, args=(key, "m")) for _ in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert built == [key]


def test_weight_trees_are_kept_for_the_keys_in_use():
    declared = DeclaredWeights.quantize({"m": np.zeros((64, 32), dtype=np.float32)})
    keys = [WeightsKey(bytes([i]) * WeightsKey.BYTES) for i in range(LIVE_WEIGHTS_KEYS + 1)]
    first = declared.tree(keys[0], "m")
    assert declared.tree(keys[0], "m") is first
    second = declared.tree(keys[1], "m")
    for key in keys[2:-1]:
        declared.tree(key, "m")
    # The first key is used again, so the last one displaces the second.
    assert declared.tree(keys[0], "m") is first
    declared.tree(keys[-1], "m")
    assert declared.tree(keys[0], "m") is first and declared.tree(keys[1], "m") is not second


def test_failed_build_is_tried_again(monkeypatch):
    declared, key = DeclaredWeights.quantize({"m": np.zeros((64, 32), dtype=np.float32)}), WeightsKey(bytes(108))
    with monkeypatch.context() as broken:
        broken.setattr(declared_weights, "WeightTree", lambda matrix, key: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            declared.tree(key, "m")
    assert declared.tree(key, "m") is not None


def test_only_bf16_layer_matrices_are_declared(tmp_path):
    layer = "model.layers.0.self_attn.o_proj"
    tensors = {
        f"{layer}.weight": torch.zeros(8, 16, dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros(8, 16, dtype=torch.bfloat16),
        f"{layer}.bias": torch.zeros(8, dtype=torch.bfloat16),
        "model.embed_tokens.weight": torch.zeros(8, 16, dtype=torch.bfloat16),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    declared = DeclaredWeights.from_safetensors([tmp_path / "model.safetensors"]).matrices
    assert set(declared) == {f"{layer}.weight", "lm_head.weight"}

    tensors[f"{layer}.weight"] = tensors[f"{layer}.weight"].to(torch.float32)
    save_file(tensors, str(tmp_path / "float32.safetensors"))
    with pytest.raises(ValueError, match="only a bf16 checkpoint"):
        DeclaredWeights.from_safetensors([tmp_path / "float32.safetensors"])


def _as_vllm_shards(checkpoint, gpu, count):
    """One GPU's matrices, cut from the bf16 weights as vLLM's parallel linear layers cut them."""
    layer = "model.layers.0"

    def outputs(name):
        w = checkpoint[f"{layer}.{name}.weight"]
        return w[gpu * len(w) // count : (gpu + 1) * len(w) // count]

    def inputs(name):
        w = checkpoint[f"{layer}.{name}.weight"]
        k = w.shape[1]
        return w[:, gpu * k // count : (gpu + 1) * k // count]

    return {
        f"{layer}.self_attn.qkv_proj.weight": np.concatenate([outputs(f"self_attn.{p}_proj") for p in "qkv"]),
        f"{layer}.mlp.gate_up_proj.weight": np.concatenate([outputs("mlp.gate_proj"), outputs("mlp.up_proj")]),
        f"{layer}.self_attn.o_proj.weight": inputs("self_attn.o_proj"),
        f"{layer}.mlp.down_proj.weight": inputs("mlp.down_proj"),
        "lm_head.weight": checkpoint["lm_head.weight"][gpu * 96 // count : (gpu + 1) * 96 // count],
    }


@pytest.mark.parametrize("count", [2, 4])
def test_each_tensor_parallel_shard_is_declared_as_vllm_cuts_it(count):
    rng = np.random.default_rng(0)
    shapes = {"self_attn.q_proj": (64, 128), "self_attn.k_proj": (16, 128), "self_attn.v_proj": (16, 128)}
    shapes |= {"self_attn.o_proj": (64, 128), "mlp.gate_proj": (32, 128), "mlp.up_proj": (32, 128)}
    shapes |= {"mlp.down_proj": (64, 256)}
    checkpoint = {
        f"model.layers.0.{name}.weight": rng.standard_normal(shape, dtype=np.float32) for name, shape in shapes.items()
    }
    checkpoint["lm_head.weight"] = rng.standard_normal((96, 128), dtype=np.float32)
    declared = DeclaredWeights.quantize(checkpoint, tensor_parallel=count).matrices
    assert len(declared) == 5 * count
    for gpu in range(count):
        for name, shard in _as_vllm_shards(checkpoint, gpu, count).items():
            held = declared[f"{name}, shard {gpu + 1} of {count}"]
            expected = QuantizedMatrix.quantize(shard)
            assert np.array_equal(held.codes, expected.codes) and np.array_equal(held.scales, expected.scales), name


def test_matrix_that_does_not_split_evenly_is_refused():
    odd = {"model.layers.0.self_attn.o_proj.weight": np.zeros((8, 24), dtype=np.float32)}
    with pytest.raises(ValueError, match="doesn't split 2 ways along its inputs"):
        DeclaredWeights.quantize(odd, tensor_parallel=2)
