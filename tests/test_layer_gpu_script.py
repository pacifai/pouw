"""The check of scripts/layer_gpu_test.py, on what a GPU would leave behind, computed here on the CPU."""

import importlib.util
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from helpers import K, random_weights

from pouw.beacon.issuer import KeyIssuer
from pouw.prover import FILTERED_HASH
from pouw.upstream import NoisyProduct, QuantizedMatrix, gpu_format

SCRIPTS = Path(__file__).parent.parent / "scripts"
ROWS, N, LEAF = 16, 256, 128


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("layer_gpu_test", SCRIPTS / "layer_gpu_test.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def multiplied(script, monkeypatch):
    """A layer as the script holds it, the keys, and what a GPU of the given type would keep of a multiplication."""
    keys = KeyIssuer(a_interval_s=1, w_interval_s=300, keep_s=10**9).issue(1000.0)
    layer = object.__new__(script.Layer)
    layer.name, layer.device, layer.declared = "a layer", "cpu", QuantizedMatrix.quantize(random_weights((N, K)))
    layer.state = SimpleNamespace(n=N, k=K)

    def keep(gpu_type):
        A = QuantizedMatrix.quantize(script.activations(ROWS, K, "cpu").float().numpy())
        product = NoisyProduct(keys, A, layer.declared, gpu_format(gpu_type, LEAF))
        tiles = [(row, column) for row in range(0, ROWS, 4) for column in range(0, N, 64)]
        hashes = [product.open(*t).recompute_hashes(keys.activations_key)[0] or FILTERED_HASH for t in tiles]
        as_tensor = lambda raw: torch.frombuffer(bytearray(raw), dtype=torch.uint8)  # noqa: E731
        codes, scales = A.planes()
        roots = map(as_tensor, product.a_roots)
        kept = SimpleNamespace(codes=codes, scales=scales, digests=as_tensor(b"".join(hashes)))
        kept.root_codes, kept.root_scales = roots
        stand_ins = {
            "kept_launch": {"kept_launch": lambda *_: kept},
            "lottery": {"activation_commit_leaf": lambda *_: LEAF},
        }
        for package in ("vllm_miner", "vllm_miner.mining"):
            monkeypatch.setitem(sys.modules, package, ModuleType(package))
        for name, contents in stand_ins.items():
            module = ModuleType(f"vllm_miner.mining.{name}")
            vars(module).update(contents)
            monkeypatch.setitem(sys.modules, module.__name__, module)
        return kept

    return SimpleNamespace(layer=layer, keys=keys, keep=keep)


def check(multiplied, gpu_type):
    with ThreadPoolExecutor(2) as pool:
        return multiplied.layer.check(ROWS, multiplied.keys, gpu_type, 8, pool)


@pytest.mark.parametrize("gpu_type", ["H100", "B200"])
def test_true_hashes_pass(script, multiplied, gpu_type):
    multiplied.keep(gpu_type)
    found, wrong, same_roots = check(multiplied, gpu_type)
    assert same_roots and wrong == [] and found[script.SAME] > 0 and not found[script.WRONG]
    assert script.too_many_wrong(found, script.MOST_WRONG) is None


def test_another_gpus_hashes_swapped_hashes_and_changed_activations_fail(script, multiplied):
    multiplied.keep("H100")
    found, wrong, _ = check(multiplied, "B200")
    assert "hashes are wrong" in script.too_many_wrong(found, script.MOST_WRONG_AT_ONE_SIZE)
    assert all(max(whole["found_at"]) < 0 for whole in wrong)

    kept = multiplied.keep("B200")
    kept.digests.copy_(kept.digests.view(-1, 32).roll(1, dims=0).reshape(-1))
    found, wrong, _ = check(multiplied, "B200")
    assert found[script.WRONG] == len(wrong) and all(max(whole["found_at"]) >= 0 for whole in wrong) and wrong

    kept = multiplied.keep("B200")
    kept.codes[0, 0] += 1
    assert not check(multiplied, "B200")[2]


def test_outcomes_and_the_tiles_at_the_corners(script):
    own, other = b"a" * 32, b"b" * 32
    cases = [(own, [own]), (own, [other, own]), (own, [None]), (own, [other, None]), (own, [other])]
    found = Counter(script.outcome(*case) for case in cases)
    assert found == {script.SAME: 1, script.SECOND: 1, script.FILTERED: 2, script.WRONG: 1}
    tiles = script.tiles_to_check(16, 4, 10)
    assert {(0, 0), (0, 3), (15, 0), (15, 3)} <= set(tiles) and max(np.array(tiles).max(axis=0) - (15, 3)) == 0
