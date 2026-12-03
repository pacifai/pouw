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
