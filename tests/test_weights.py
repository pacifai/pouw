import os
import threading

import numpy as np
import pytest

from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import EncodedMatrix, WeightsKey

THREADS = 8


def test_concurrent_misses_hash_each_matrix_once(monkeypatch):
    rng = np.random.default_rng(0)
    declared = DeclaredWeights.encode({f"m{i}": rng.standard_normal((64, 32), dtype=np.float32) for i in range(3)})
    calls = []
    real = EncodedMatrix.roots
    start = threading.Barrier(THREADS)

    def counted(matrix, key):
        calls.append(key)
        return real(matrix, key)

    key = WeightsKey.new(None, target_bits=0x1D00FFFF, issued_at=0, random_bytes=os.urandom)
    roots = declared.matrices["m1"].roots(key)
    monkeypatch.setattr(EncodedMatrix, "roots", counted)
    results = []

    def check():
        start.wait()
        results.append(declared.match(key, 64, 32, roots))

    threads = [threading.Thread(target=check) for _ in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results == ["m1"] * THREADS
    assert len(calls) == 3


def test_only_bf16_layer_matrices_are_declared(tmp_path):
    import torch
    from safetensors.torch import save_file

    layer = "model.layers.0.self_attn.o_proj"
    tensors = {
        f"{layer}.weight": torch.zeros(8, 16, dtype=torch.bfloat16),
        f"{layer}.bias": torch.zeros(8, dtype=torch.bfloat16),
        "model.embed_tokens.weight": torch.zeros(8, 16, dtype=torch.bfloat16),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    assert list(DeclaredWeights.from_safetensors([tmp_path / "model.safetensors"]).matrices) == [f"{layer}.weight"]

    tensors[f"{layer}.weight"] = tensors[f"{layer}.weight"].to(torch.float32)
    save_file(tensors, str(tmp_path / "float32.safetensors"))
    with pytest.raises(ValueError, match="only a bf16 checkpoint"):
        DeclaredWeights.from_safetensors([tmp_path / "float32.safetensors"])


def test_verifier_refuses_to_start_with_nothing_declared(tmp_path):
    import torch
    from safetensors.torch import save_file

    from pouw.cli import main

    save_file({"model.embed_tokens.weight": torch.zeros(8, 16, dtype=torch.bfloat16)}, str(tmp_path / "m.safetensors"))
    with pytest.raises(SystemExit, match="no transformer layer matrices"):
        main(["verify", "--weights", str(tmp_path / "m.safetensors")])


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
    declared = DeclaredWeights.encode(checkpoint, tensor_parallel=count).matrices
    assert len(declared) == 4 * count
    for gpu in range(count):
        for name, shard in _as_vllm_shards(checkpoint, gpu, count).items():
            held = declared[f"{name}, shard {gpu + 1} of {count}"]
            expected = EncodedMatrix.encode(shard)
            assert np.array_equal(held.codes, expected.codes) and np.array_equal(held.scales, expected.scales), name


def test_matrix_that_does_not_split_evenly_is_refused():
    odd = {"model.layers.0.self_attn.o_proj.weight": np.zeros((8, 24), dtype=np.float32)}
    with pytest.raises(ValueError, match="doesn't split 2 ways along its inputs"):
        DeclaredWeights.encode(odd, tensor_parallel=2)
