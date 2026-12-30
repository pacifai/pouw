"""The checks of scripts/moe_gpu_test.py, on what a GPU would leave behind, computed here on the CPU."""

import importlib.util
import json
from dataclasses import replace
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from helpers import EXPERTS_PER_ROW, K, M, chosen_routing, expert_weights, issue, new_verifier, random_routing
from safetensors.torch import save_file

from pouw.commitment import Claim
from pouw.prover import FILTERED_HASH, random_activations
from pouw.setup.block_fp8 import decode
from pouw.upstream import EXPERT_FORMAT, Keys, NoisyProduct

EXPERTS, LEAF = 4, 512


@pytest.fixture(scope="module")
def script():
    path = Path(__file__).parent.parent / "scripts" / "moe_gpu_test.py"
    spec = importlib.util.spec_from_file_location("moe_gpu_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _checkpoint(folder, layers):
    """An expert layer's bf16 matrices, once for each of the layers, in two files."""
    tensors = {
        name.replace("layers.0", f"layers.{layer}"): torch.from_numpy(weights).to(torch.bfloat16)
        for layer in layers
        for name, weights in expert_weights(EXPERTS).items()
    }
    files = {"a.safetensors": sorted(tensors)[::2], "b.safetensors": sorted(tensors)[1::2]}
    for file, names in files.items():
        save_file({name: tensors[name] for name in names}, str(folder / file))
    index = {"weight_map": {name: file for file, names in files.items() for name in names}}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    return {name: weights.float().numpy() for name, weights in tensors.items()}


def test_declares_the_experts_of_three_layers(script, tmp_path):
    tensors = _checkpoint(tmp_path, range(2, 7))
    layers = script.expert_layers(tmp_path)
    assert layers == [2, 4, 6]
    declared = script.declared_experts(tmp_path, layers, False, EXPERTS_PER_ROW).matrices
    expected = new_verifier(tensors).weights.matrices
    assert set(declared) == {f"model.layers.{layer}.mlp.experts.gate_up_proj.weight" for layer in layers}
    assert all((matrix.codes == expected[name].codes).all() for name, matrix in declared.items())


def test_the_small_model_is_one_that_the_plugin_and_the_verifier_read(script, tmp_path):
    config = script.SMALL | {"num_hidden_layers": 1, "num_experts": 8, "vocab_size": 128}
    script.write_small_model(tmp_path, config)
    ((name, matrix),) = script.declared_experts(tmp_path, [0], False, 8).matrices.items()
    assert name == "model.layers.0.mlp.experts.gate_up_proj.weight"
    assert (matrix.experts, *matrix.shape) == (8, 8 * 2 * 2048, 2048)
    assert script.configured(tmp_path, "vocab_size") == 128
    # With 8 experts to a row, the plugin's kernels for generation take experts of this size alone.
    sizes = [script.SMALL[name] for name in ("num_experts_per_tok", "moe_intermediate_size", "num_experts")]
    assert sizes == [8, 2048, 32]


def test_eight_bits_keep_the_small_models_weights(script):
    weights = torch.randn(256, 128, generator=torch.Generator().manual_seed(1))
    decoded = decode(*script.to_fp8(weights), power_of_two_scales=False)
    assert (decoded.float() - weights).abs().max() < 0.07 * weights.abs().max()


def test_a_true_pass_is_credited_and_a_wrong_hash_or_routing_is_reported(script, monkeypatch, capsys):
    monkeypatch.setattr(script, "PICKS", 20)
    verifier = new_verifier(expert_weights(EXPERTS))
    ((name, matrix),) = verifier.weights.matrices.items()
    router = verifier.weights.routers[name]
    keys, routing = Keys.read(issue(verifier)), chosen_routing(EXPERTS)
    A = random_activations(M, K, 7)
    format = replace(EXPERT_FORMAT, activations_leaf=LEAF)
    product = NoisyProduct(keys, A, matrix, format, routing=routing)
    claim = Claim(*product.shape, product.a_roots, product.b_roots, product.weights_key, product.routing)
    hashes = [
        product.open(*claim.corner(tile)).recompute_hash(keys.activations_key) or FILTERED_HASH
        for tile in range(claim.tiles)
    ]

    def tensor(raw):
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8)

    codes, scales = A.planes()
    kept = SimpleNamespace(
        codes=codes,
        scales=scales,
        root_codes=tensor(product.a_roots[0]),
        root_scales=tensor(product.a_roots[1]),
        tokens=torch.tensor([row for rows in routing for row in rows], dtype=torch.int32),
        m_indptr=torch.tensor([0, *accumulate(map(len, routing))], dtype=torch.int32),
        commitments=tensor(product.routing.root + bytes(32)),
        tile_hashes=lambda tile_rows: tensor(b"".join(hashes)).view(-1, 32),
    )

    again, same, own, problems = script.check_layer(name, matrix, router, keys, 0, kept, LEAF)
    assert again == claim and own == hashes and not problems
    assert not script.check_commitment(verifier, keys, {again: same}, own)
    assert "of its work" in capsys.readouterr().out

    kept.commitments = tensor(bytes(64))
    *_, problems = script.check_layer(name, matrix, router, keys, 0, kept, LEAF)
    assert problems == [f"{name}: the GPU's Merkle root of the routing differs"]
    kept.commitments, true = tensor(product.routing.root + bytes(32)), list(hashes)
    hashes[:] = [bytes([i % 256]) * 32 for i in range(claim.tiles)]
    *_, problems = script.check_layer(name, matrix, router, keys, 0, kept, LEAF)
    assert len(problems) == 1 and problems[0].endswith("tiles have another hash")
    hashes[:] = true[:-1]
    *_, problems = script.check_layer(name, matrix, router, keys, 0, kept, LEAF)
    assert problems == [f"{name}: {claim.tiles - 1} hashes for {claim.tiles} tiles"]


def test_a_choice_that_the_router_would_not_make_is_reported(script, capsys):
    verifier = new_verifier(expert_weights(EXPERTS))
    ((name, router),) = verifier.weights.routers.items()
    A = random_activations(M, K, 7)
    assert not script.check_router(name, router, A, chosen_routing(EXPERTS))
    assert "0 others in 8 bits" in capsys.readouterr().out
    made_up = script.check_router(name, router, A, random_routing(EXPERTS))
    assert len(made_up) == 1 and "the router check refuses" in made_up[0]


def test_only_a_norm_between_two_steps_can_round_either_way(script):
    verifier = new_verifier(expert_weights(EXPERTS))
    ((name, matrix),) = verifier.weights.matrices.items()
    # Rows whose values are all the same, so that their norm is that value: 129.5 units in the last place, or 130.
    for norm, either in ((129.5 / 128, True), (130.0 / 128, False), (131.5 / 128, False), (133.5 / 128, True)):
        opened = SimpleNamespace(activations=SimpleNamespace(values=lambda norm=norm: np.full((4, K), norm)))
        opened.rows = ([], [])
        assert script.rounds_either_way(opened, matrix) == either
