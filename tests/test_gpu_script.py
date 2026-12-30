"""The tile check of scripts/gpu_test.py, on what a GPU would leave behind, computed here on the CPU."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from pouw.beacon.issuer import KeyIssuer
from pouw.prover import FILTERED_HASH
from pouw.upstream import NoisyProduct, QuantizedMatrix

K, ROWS = 1024, 8
SHAPES = {
    "self_attn.q_proj": (64, K),
    "self_attn.k_proj": (32, K),
    "self_attn.v_proj": (32, K),
    "self_attn.o_proj": (64, K),
    "mlp.gate_proj": (96, K),
    "mlp.up_proj": (96, K),
    "mlp.down_proj": (64, 1536),
}


@pytest.fixture(scope="module")
def script():
    path = Path(__file__).parent.parent / "scripts" / "gpu_test.py"
    spec = importlib.util.spec_from_file_location("gpu_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def after_a_pass(script, monkeypatch, tmp_path):
    """A check of a small model, and the state its layers would be in after a pass under the given keys."""
    rng, tensors = np.random.default_rng(0), {}
    for layer in script.LAYERS:
        for name, shape in SHAPES.items():
            tensors[f"model.layers.{layer}.{name}.weight"] = shape
    tensors["lm_head.weight"] = (256, K)
    tensors = {
        n: torch.from_numpy(rng.standard_normal(s, np.float32) * 0.02).to(torch.bfloat16) for n, s in tensors.items()
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    issuer = KeyIssuer(a_interval_s=1, w_interval_s=script.W_INTERVAL_S, keep_s=10**9)
    check = script.TileCheck(tmp_path, issuer, script.LAYERS)

    def multiply(keys, key_age=0, real=ROWS, newer=None):
        launches, kept = [], {}
        for i, (name, B) in enumerate(check.weights.matrices.items()):
            batch = np.random.default_rng(i).standard_normal((ROWS, B.shape[1]), dtype=np.float32)
            batch[real:] = 0
            batch[0, 5] = 500
            A = QuantizedMatrix.quantize(batch)
            product = NoisyProduct(keys, A, B, key_age=key_age)
            tiles = [(r, c) for r in range(0, ROWS, 4) for c in range(0, B.shape[0], 64)]
            hashes = [product.open(*t).recompute_hashes(keys.activations_key)[0] or FILTERED_HASH for t in tiles]
            as_tensor = lambda raw: torch.frombuffer(bytearray(raw), dtype=torch.uint8)  # noqa: E731
            codes, scales = A.planes()
            kept[name] = SimpleNamespace(
                codes=codes,
                scales=scales,
                root_codes=as_tensor(product.a_roots[0]),
                root_scales=as_tensor(product.a_roots[1]),
                digests=as_tensor(b"".join(hashes)),
            )
            launches.append(
                SimpleNamespace(
                    layer_name=name.removesuffix(".weight"),
                    m=ROWS,
                    n=B.shape[0],
                    k=B.shape[1],
                    commit_leaf=1024,
                    incomplete_header=keys.activations_key.raw,
                    ancestor_header=keys.weights_keys[key_age].raw,
                    kept=kept[name],
                )
            )
        script.keep_last_pass()(launches)
        # The key that the plugin holds by the time of the check, which can be a newer one.
        job = SimpleNamespace(incomplete_header_bytes=(newer or keys).activations_key.raw)
        states = [SimpleNamespace(job_ctx=SimpleNamespace(job=job))]
        layer_state = ModuleType("vllm_miner.layer_state")
        layer_state.all_states = lambda: states
        monkeypatch.setitem(sys.modules, "vllm_miner", ModuleType("vllm_miner"))
        monkeypatch.setitem(sys.modules, "vllm_miner.layer_state", layer_state)
        noisy = [{"n": n, "k": k, "rows": ROWS} for n, k in {(s.n, s.k) for s in launches}]
        return {"tokens": real, "reqs": real, "noisy": noisy}, kept

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    return SimpleNamespace(check=check, issuer=issuer, multiply=multiply)


def test_true_hashes_pass_under_a_new_and_an_older_weights_key(script, after_a_pass):
    keys = after_a_pass.issuer.issue(1000.0)
    step, _ = after_a_pass.multiply(keys)
    found = after_a_pass.check.run(step)
    assert found["problems"] == [] and found["leaves"] == [1024] and found["padding_rows"] == 0
    assert len(after_a_pass.check.weights.matrices) == 9 and found["uneven_tiles"] >= 9

    keys = after_a_pass.issuer.issue(1000.0 + script.W_INTERVAL_S)
    step, _ = after_a_pass.multiply(keys, key_age=1)
    assert after_a_pass.check.run(step)["problems"] == []


def test_padding_is_told_by_what_it_holds(after_a_pass):
    step, kept = after_a_pass.multiply(after_a_pass.issuer.issue(1000.0), real=3)
    found = after_a_pass.check.run(step)
    assert (found["padding_rows"], found["padding_rows_not_zero"], found["problems"]) == (9 * 5, 0, [])
    # vLLM fills its graphs with rows of its own, which needn't be zeros.
    assert after_a_pass.check.run({**step, "tokens": 2})["padding_rows_not_zero"] == 8


def test_wrong_hashes_and_a_layer_without_noise_are_reported(script, after_a_pass):
    step, kept = after_a_pass.multiply(after_a_pass.issuer.issue(1000.0))
    kept["lm_head.weight"].digests.fill_(1)
    script.LAST_PASS[:] = [launch for launch in script.LAST_PASS if launch.k == K]
    found = after_a_pass.check.run(step)
    assert "model.layers.0.mlp.down_proj.weight ran without noise" in found["problems"]
    assert not any(part in p for p in found["problems"] for part in ("qkv_proj", "o_proj", "gate_up", "lm_head"))
    assert found["differ"].keys() == {"lm_head.weight"}
    assert 0 < len(found["differ"]["lm_head.weight"]) <= found["checked"]["lm_head.weight"]


def test_a_pass_is_checked_under_its_own_key_whatever_came_since(after_a_pass):
    keys, newer = after_a_pass.issuer.issue(1000.0), after_a_pass.issuer.issue(1005.0)
    step, _ = after_a_pass.multiply(keys, newer=newer)
    found = after_a_pass.check.run(step)
    assert found["newer_key_since"] and found["problems"] == [] and found["differ"] == {}


def test_layers_of_one_pass_under_two_keys_are_a_problem(script, after_a_pass):
    step, _ = after_a_pass.multiply(after_a_pass.issuer.issue(1000.0))
    script.LAST_PASS[0].incomplete_header = after_a_pass.issuer.issue(1005.0).activations_key.raw
    assert after_a_pass.check.run(step)["problems"] == ["the layers of one pass ran under 2 activations keys"]


def test_summary_tells_steady_keys_from_changing_ones(script, after_a_pass):
    step, _ = after_a_pass.multiply(after_a_pass.issuer.issue(1000.0))
    steady = {"keys": script.STEADY, "note": "a note", "requests": 1, "tokens": ROWS, **after_a_pass.check.run(step)}
    step, kept = after_a_pass.multiply(after_a_pass.issuer.issue(1005.0))
    kept["lm_head.weight"].digests.fill_(1)
    changing = {**steady, "keys": script.CHANGING, **after_a_pass.check.run(step)}
    # The verifier refuses the same tiles, which is as it should be.
    assert changing["problems"] == []
    assert script.tiles_summary([steady, {**steady, "keys": script.CHANGING}], ["x", 0.5])[1] == []
    lines, problems = script.tiles_summary([steady, changing], ["x", 0.5])
    assert len(problems) == 1 and problems[0].startswith(f"{script.CHANGING}: ")
    # One in a thousand passes, and more fails.
    for wrong, fails in ((1, False), (2, True)):
        counts = {"checked": {"lm_head.weight": 1000}, "differ": {"lm_head.weight": [3] * wrong}}
        rounds = [steady, {**steady, "keys": script.CHANGING, **counts}]
        assert bool(script.tiles_summary(rounds, ["x", 0.5])[1]) == fails


def test_most_uneven_row_is_found(script, after_a_pass):
    step, kept = after_a_pass.multiply(after_a_pass.issuer.issue(1000.0))
    codes, scales = QuantizedMatrix.quantize(np.eye(ROWS, 1536, dtype=np.float32)).planes()
    kept["model.layers.31.mlp.down_proj.weight"].codes, kept["model.layers.31.mlp.down_proj.weight"].scales = (
        codes,
        scales,
    )
    assert script.layer_with_the_most_uneven_row(step["tokens"]) == (31, "model.layers.31.mlp.down_proj", 1.0)


def test_summary_names_what_failed(script):
    four = [{"n": n, "k": 1, "launches": 2} for n in range(4)]
    head = {"n": 9, "k": 1, "launches": 1}
    steps = [{"tokens": 1, "noisy": [*four, head]}, {"tokens": 1, "noisy": [*four, head, head]}]
    lines, problems = script.noise_summary(steps, layers=2)
    assert "   up to 1 tokens: 2 of 2" in lines and problems == []
    steps += [{"tokens": 100, "noisy": four}]
    assert script.noise_summary(steps, layers=2)[1] == ["a pass of up to 256 tokens ran without some noise"]
