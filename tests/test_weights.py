import threading

import numpy as np
import pytest
from safetensors.numpy import save_file

from pouw.cli import main
from pouw.setup import declared_weights as weights
from pouw.setup.declared_weights import DeclaredWeights

THREADS = 8


def test_concurrent_misses_hash_each_matrix_once(monkeypatch):
    rng = np.random.default_rng(0)
    declared = DeclaredWeights({f"m{i}": rng.integers(-63, 64, size=(64, 32), dtype=np.int8) for i in range(3)})
    calls = []
    real = weights.matrix_root
    start = threading.Barrier(THREADS)

    def counted(matrix, key):
        calls.append(key)
        return real(matrix, key)

    monkeypatch.setattr(weights, "matrix_root", counted)
    key = bytes(32)
    root = real(declared.tensors["m1"], key)
    results = []

    def check():
        start.wait()
        results.append(declared.match(key, 64, 32, root))

    threads = [threading.Thread(target=check) for _ in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results == ["m1"] * THREADS
    assert len(calls) == 3


def test_verifier_refuses_to_start_with_nothing_declared(tmp_path):
    save_file({"model.embed_tokens.weight": np.zeros((8, 16), dtype=np.float32)}, str(tmp_path / "m.safetensors"))
    with pytest.raises(SystemExit, match="no weight matrices"):
        main(["verify", "--weights", str(tmp_path / "m.safetensors")])
