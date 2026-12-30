"""The patches to upstream's plugin, and how it reads an fp8 checkpoint, as far as a machine without a GPU can run them.

The plugin's own code runs here with stand-ins for its GPU kernels and for the
compiler of its mixture-of-experts code. What the kernels compute needs a GPU.
"""

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from miner_base.protocol import Device
from safetensors.torch import save_file

from pouw.commitment import Claim
from pouw.coverage import RunCoverage
from pouw.setup import block_fp8
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import QuantizedMatrix, Routing

PLUGIN = Path("/opt/upstream/miner/vllm-miner/src")
RANK, M, N, K = 32, 128, 256, 1024
CPU = torch.device("cpu")

pytestmark = pytest.mark.skipif(not PLUGIN.exists(), reason="upstream's sources are only in the test image")


@pytest.fixture
def plugin(monkeypatch):
    """Imports a module of the plugin afresh, so that it reads the environment the test has set."""
    triton = ModuleType("triton")
    triton.jit = lambda function: function
    triton.language = ModuleType("triton.language")
    triton.language.constexpr = int
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", triton.language)
    monkeypatch.syspath_prepend(str(PLUGIN))
    for name in [name for name in sys.modules if name.partition(".")[0] == "vllm_miner"]:
        monkeypatch.delitem(sys.modules, name)
    yield lambda name: importlib.import_module(f"vllm_miner.{name}")
    for name in [name for name in sys.modules if name.partition(".")[0] == "vllm_miner"]:
        del sys.modules[name]


@pytest.fixture
def vllm_s_largest_fp8(monkeypatch):
    """The one function of vLLM that the plugin's decoding calls. The test image has no vLLM."""
    name = "vllm.model_executor.layers.quantization.utils.quant_utils"
    parts = name.split(".")
    for end in range(1, len(parts) + 1):
        monkeypatch.setitem(sys.modules, ".".join(parts[:end]), ModuleType(".".join(parts[:end])))
    largest = torch.finfo(torch.float8_e4m3fn).max
    sys.modules[name].get_fp8_min_max = lambda: (-largest, largest)


# Whole blocks, partial ones, and a block whose values are all tiny.
@pytest.mark.parametrize("shape", [(256, 1024), (192, 1000), (100, 64)])
@pytest.mark.parametrize("power_of_two_scales", [False, True])
def test_fp8_checkpoint_decodes_as_the_plugin_decodes_it(plugin, vllm_s_largest_fp8, shape, power_of_two_scales):
    rows = plugin("b_side.proof_rows")
    generator = torch.Generator().manual_seed(sum(shape))
    codes = (torch.randn(shape, generator=generator) * 20).to(torch.float8_e4m3fn)
    blocks = [-(-size // 128) for size in shape]
    scales = torch.rand(blocks, generator=generator) * 1e-3 + 1e-5
    scales[0, 0] = 1e-9
    theirs = codes, scales
    if power_of_two_scales:
        theirs = rows._requant_ue8m0_cpu(codes, scales, (128, 128))
    expected = rows.BlockFp8Rows(*theirs, 128, 128)[slice(0, shape[0])]
    decoded = block_fp8.decode(codes, scales, power_of_two_scales)
    assert torch.equal(decoded.view(torch.int16), expected.view(torch.int16))


def test_fp8_expert_layer_is_declared_as_the_plugin_reads_it(plugin, tmp_path):
    rows = plugin("b_side.proof_rows")
    prefix, generator = "model.layers.3.mlp.experts", torch.Generator().manual_seed(0)
    tensors = {}
    for expert in range(12):
        for part in ("gate_proj", "up_proj"):
            name = f"{prefix}.{expert}.{part}.weight"
            tensors[name] = (torch.randn(128, K, generator=generator) * 20).to(torch.float8_e4m3fn)
            tensors[f"{name}_scale_inv"] = torch.rand(1, K // 128, generator=generator) * 1e-3 + 1e-5
    tensors["model.layers.3.mlp.gate.weight"] = torch.randn(12, K, generator=generator).to(torch.bfloat16)
    # The checkpoint's files can part a matrix from its scales.
    files = {"a.safetensors": sorted(tensors)[::2], "b.safetensors": sorted(tensors)[1::2]}
    for file, names in files.items():
        save_file({name: tensors[name] for name in names}, str(tmp_path / file))
    index = {"weight_map": {name: file for file, names in files.items() for name in names}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    read = rows.CheckpointExpertRows(prefix, range(12), 256, str(tmp_path), None, block=(128, 128), interleave=16)
    expected = QuantizedMatrix.quantize(read(slice(0, 12 * 256)))
    declared = DeclaredWeights.from_safetensors(sorted(tmp_path.glob("*.safetensors"))).matrices
    assert list(declared) == [f"{prefix}.gate_up_proj.weight"]
    (matrix,) = declared.values()
    assert matrix.experts == 12
    assert np.array_equal(matrix.codes, expected.codes) and np.array_equal(matrix.scales, expected.scales)


def layer(n=N, k=K, layer_id=1):
    weight = torch.empty(0)
    return SimpleNamespace(
        n=n, k=k, lottery_n=n, experts=0, layer_id=layer_id, weight=weight, committed_device=Device.HOPPER
    )


@pytest.mark.parametrize("low, high, sizes", [(None, None, [2048, 3072, 4096]), ("4", "256", [64, 128, 256])])
def test_batch_sizes_that_run_noisy_follow_the_environment(plugin, monkeypatch, low, high, sizes):
    for name, value in (("MINER_DENSE_MIN_ROWS", low), ("MINER_DENSE_MAX_ROWS", high)):
        if value is not None:
            monkeypatch.setenv(name, value)
    graphs = plugin("mining.graphs")
    assert list(graphs.mined_buckets("dense")) == sizes


def test_step_log_gives_the_coverage(plugin, monkeypatch, tmp_path):
    monkeypatch.setenv("MINER_LOG_STEPS", str(tmp_path / "steps.jsonl"))
    log = plugin("step_log").LOG
    config = {
        "num_attention_heads": 4,
        "num_hidden_layers": 1,
        "hidden_size": 64,
        "intermediate_size": 128,
        "vocab_size": 100,
    }
    qkv_proj, o_proj = layer(192, 64, layer_id=1), layer(64, 64, layer_id=2)
    monkeypatch.setattr(plugin("layer_state"), "lookup_state_by_layer_id", {1: qkv_proj, 2: o_proj}.__getitem__)
    log.add_replay([(1, 128 * 192 * 64), (2, 128 * 64 * 64)])
    batch = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="a", num_computed_tokens=0)],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["b"], num_computed_tokens=[7]),
        num_scheduled_tokens={"a": 99, "b": 1},
        total_num_scheduled_tokens=100,
    )
    log.add_step(batch, SimpleNamespace(num_tokens=128, cg_mode=SimpleNamespace(name="PIECEWISE")))
    log.flush()

    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "serving_since").write_text("0")
    report = RunCoverage(tmp_path).report()
    assert report["ops"]["qkv_proj"]["noisy_share"] * report["macs"] == pytest.approx(100 * 192 * 64)
    assert report["ops"]["o_proj"]["padding_share"] * report["macs"] == pytest.approx(28 * 64 * 64)
    assert report["ops"]["down_proj"]["noisy_share"] == 0
    assert report["ops"]["attention"]["macs"] == (99 * 100 // 2 + 1 * 7 + 1) * 2 * 64


@pytest.fixture
def launch(plugin, monkeypatch):
    """Runs the plugin's launch of the four kernels with stand-ins, and returns what the multiply kernel was given."""
    kernels, given = ModuleType("pearl_gemm"), {}

    def pre_quant(a, codes, scales, config=None):
        codes.fill_(3)
        scales.fill_(0.5)

    def tensor_hash_plus_stats(codes, scales, key_a, seed_b, root_codes, root_scales, *_, **__):
        root_codes.fill_(7)
        root_scales.fill_(8)

    def mixed_gemm(*args, **kwargs):
        given.update(kwargs, codes=args[10], scales=args[11])

    kernels.R = RANK
    kernels.pre_quant, kernels.tensor_hash_plus_stats, kernels.mixed_gemm = (
        pre_quant,
        tensor_hash_plus_stats,
        mixed_gemm,
    )
    kernels.noisy_quant = lambda *_, **__: None
    kernels.noisy_quant_workspace_shapes = lambda *_: ((1,), (1,))
    kernels.pre_quant_output_shapes = lambda m, k: ((m, k), (m, k // 8))
    kernels.tensor_hash_decode_commit_leaf = lambda *_: None
    kernels.tensor_hash_workspace_bytes = lambda *_: RANK
    monkeypatch.setitem(sys.modules, "pearl_gemm", kernels)
    pipeline = plugin("mining.pipeline")
    monkeypatch.setattr(pipeline, "pipeline_configs", lambda *_, **__: (None,) * 4)
    monkeypatch.setattr(pipeline, "device_config_name", lambda _: "cpu")
    names = "key_a_dev seed_b_dev f1_hl f2 b_peel inv_alpha_b threshold_dev"
    buffers = SimpleNamespace(b_prime=torch.empty(N, K), **dict.fromkeys(names.split()))
    config = plugin("mining.lottery").mining_configuration(K, N, device=Device.HOPPER)

    def run(keep):
        a = torch.zeros(M, K, dtype=torch.bfloat16)
        pipeline._launch_stages(buffers, config, a, None, layer_id=1, record_hits=True, keep=keep)
        return given

    return run


def test_kept_launch_holds_what_a_commitment_needs(plugin, monkeypatch, launch):
    kept_launch = plugin("mining.kept_launch")
    monkeypatch.setattr(kept_launch, "ENABLED", True)
    monkeypatch.setattr(kept_launch.graphs, "layer_buckets", lambda _: (64, M, 2 * M))
    state = layer()
    kept_launch.allocate(state)
    keep = kept_launch.kept_launch(state, M)
    # One 32-byte hash for each tile of 4 by 64 outputs.
    assert keep.digests.shape == (M // 4 * (N // 64) * 32,)

    given = launch(keep)
    whole = kept_launch.kept_launch(state, 2 * M)
    assert given["digests"].data_ptr() == whole.digests.data_ptr()
    assert given["codes"].data_ptr() == whole.codes.data_ptr() and given["scales"].data_ptr() == whole.scales.data_ptr()
    assert (whole.codes[:M] == 3).all() and not whole.codes[M:].any() and (whole.scales[:M] == 0.5).all()
    assert (whole.root_codes == 7).all() and (whole.root_scales == 8).all()


def test_launch_keeps_nothing_unless_asked(plugin, monkeypatch, launch):
    kept_launch = plugin("mining.kept_launch")
    monkeypatch.setattr(kept_launch.graphs, "layer_buckets", lambda _: (64, M))
    kept_launch.allocate(layer())
    assert kept_launch.kept_launch(layer(), M) is None
    assert launch(None)["digests"] is None


@pytest.fixture
def expert_launch(plugin, monkeypatch, launch):
    """As launch, for two experts of an expert layer, with a stand-in for the multiply kernel of such layers."""
    pipeline, given = plugin("mining.pipeline"), {}
    monkeypatch.setattr(pipeline, "_grouped_mixed_gemm", lambda *_, **kwargs: given.update(kwargs))
    buffers = SimpleNamespace(b_prime=torch.empty(2 * N, K), key_a_dev=None, seed_b_dev=None, f1_hl=None, f2=None)
    config = plugin("mining.lottery").mining_configuration(K, 2 * N, 2, device=Device.BLACKWELL)

    def run(a, routing, keep):
        pipeline._launch_stages(buffers, config, a, None, layer_id=1, record_hits=True, routing=routing, m=M, keep=keep)
        return given

    return run


def test_expert_layer_keeps_its_routing_and_its_hashes_in_the_commitment_s_order(plugin, monkeypatch, expert_launch):
    kept_launch = plugin("mining.kept_launch")
    monkeypatch.setattr(kept_launch, "ENABLED", True)
    monkeypatch.setattr(kept_launch.graphs, "layer_buckets", lambda _: (M,))
    state = layer(n=2 * N)
    state.experts, state.top_k, state.committed_device = 2, 1, Device.BLACKWELL
    kept_launch.allocate(state)
    keep = kept_launch.kept_launch(state, M)

    # The first expert takes 57 of the 128 rows, so one of them fills no tile. The batch has 100 rows.
    tokens = torch.cat([torch.arange(57), torch.arange(57, M)]).to(torch.int32)
    routing = SimpleNamespace(tokens=tokens, m_indptr=torch.tensor([0, 57, M], dtype=torch.int32))
    routing.commitments, routing.experts = torch.full((64,), 9, dtype=torch.uint8), 2
    planes = plugin("mining.pipeline").PlanesInput(
        torch.ones(100, K, dtype=torch.int8), torch.ones(100, K // 8, dtype=torch.bfloat16)
    )
    given = expert_launch(planes, routing, keep)
    assert given["digests"].data_ptr() == keep.digests.data_ptr()
    assert keep.codes[:100].all() and not keep.codes[100:].any()
    assert torch.equal(keep.tokens, tokens) and (keep.commitments == 9).all()

    claim = Claim(M, 2 * N, K, None, None, None, Routing(tuple(keep.m_indptr[1:].tolist()), bytes(32)))
    # Where the kernel writes the hash of the tile at row r and column c of the expert that starts at row s.
    by_row = keep.digests.view(-1, N // 64, 32)
    for tile in range(claim.tiles):
        entry, col = claim.corner(tile)
        start = claim.routing.entries(col // N).start
        by_row[start // 4 + (entry - start) // 4, col % N // 64] = tile
    hashes = keep.tile_hashes(tile_rows=4)
    assert hashes.shape == (claim.tiles, 32) and claim.tiles == (57 // 4 + 71 // 4) * (N // 64)
    assert torch.equal(hashes[:, 0], torch.arange(claim.tiles, dtype=torch.uint8))
