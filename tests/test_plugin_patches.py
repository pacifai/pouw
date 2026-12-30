"""The patches to upstream's plugin, as far as a machine without a GPU can run them.

The plugin's own code runs here with stand-ins for its GPU kernels and for the
compiler of its mixture-of-experts code. What the kernels compute needs a GPU.
"""

import importlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from miner_base.protocol import Device

from pouw.coverage import RunCoverage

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


def layer(n=N, k=K, layer_id=1):
    weight = torch.empty(0)
    return SimpleNamespace(
        layer_name=f"layer {layer_id}",
        n=n,
        k=k,
        lottery_n=n,
        experts=0,
        layer_id=layer_id,
        weight=weight,
        committed_device=Device.HOPPER,
    )


@pytest.mark.parametrize("low, high, sizes", [(None, None, [2048, 3072, 4096]), ("4", "256", [64, 128, 256])])
def test_batch_sizes_that_run_noisy_follow_the_environment(plugin, monkeypatch, low, high, sizes):
    for name, value in (("MINER_DENSE_MIN_ROWS", low), ("MINER_DENSE_MAX_ROWS", high)):
        if value is not None:
            monkeypatch.setenv(name, value)
    graphs = plugin("mining.graphs")
    assert list(graphs.mined_buckets("dense")) == sizes


@pytest.mark.parametrize("requests, sizes", [(1, [64]), (100, [64, 128]), (5000, [64, 128, 256, 384, 512, 768, 1024])])
def test_output_layer_has_a_batch_size_for_every_number_of_requests(plugin, monkeypatch, requests, sizes):
    monkeypatch.setenv("PEARL_NOISY_OUTPUT_LAYER", "1")
    graphs = plugin("mining.graphs")
    monkeypatch.setattr(graphs, "_max_requests", requests)
    monkeypatch.setattr(graphs, "_captures_graphs", True)
    head = SimpleNamespace(layer_name="lm_head", experts=0)
    assert list(graphs.layer_buckets(head)) == sizes == list(graphs.serving_buckets(head))
    # The other layers keep their own limits, and a hit's buffer holds the larger of the two.
    assert list(graphs.layer_buckets(SimpleNamespace(layer_name="model.layers.0", experts=0))) == [2048, 3072, 4096]
    monkeypatch.setattr(graphs, "DENSE_MIN_TOKENS", 1)
    monkeypatch.setattr(graphs, "DENSE_MAX_BUCKET", 64)
    assert graphs.hit_signal_rows() == max(sizes)


@pytest.fixture
def output_layer(plugin, monkeypatch):
    """The output layer's graphs over a fake CUDA graph, which records its products and repeats them when replayed."""
    recording, replays = [], []

    class Graph:
        def __init__(self):
            self.products = []

        def replay(self):
            for x, out in self.products:
                out.copy_(x @ head.weight.T)

    @contextmanager
    def record(graph, pool):
        recording.append(graph)
        yield
        recording.pop()

    def apply_linear(x, weight, bias):
        out = x @ weight.T
        if recording:
            recording[-1].products.append((x, out))
        return out

    def run_mined_replay(manifest, replay):
        replays.append(manifest)
        replay()

    hooks, vllm = ModuleType("vllm_miner.mining.graph_hooks"), ModuleType("vllm.utils.torch_utils")
    hooks._record_capture = lambda full, run: (run(), ((head.layer_id, 1),))
    hooks._run_mined_replay = run_mined_replay
    vllm.weak_ref_tensor = lambda tensor: tensor
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.utils", ModuleType("vllm.utils"))
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", vllm)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", record)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)
    monkeypatch.setattr(torch.ops, "pearl", SimpleNamespace(apply_linear=apply_linear), raising=False)

    module, graphs = plugin("mining.output_layer"), plugin("mining.graphs")
    monkeypatch.setitem(sys.modules, "vllm_miner.mining.graph_hooks", hooks)
    monkeypatch.setattr(graphs, "_max_requests", 100)
    monkeypatch.setattr(graphs, "_captures_graphs", True)
    weight = torch.randint(-1, 2, (N, 64)).to(torch.bfloat16)
    head = SimpleNamespace(layer_name="lm_head", layer_id=7, n=N, k=64, experts=0, weight=weight)
    monkeypatch.setattr(module, "all_states", lambda: [head])
    return SimpleNamespace(module=module, head=head, replays=replays)


@torch.inference_mode()
def test_output_layer_runs_noisy_at_every_batch_size(output_layer):
    module, head = output_layer.module, output_layer.head
    # 300 rows are more than the largest graph takes, so they need three. An empty batch needs none.
    for rows, replays in ((100, 1), (1, 1), (65, 1), (300, 3), (0, 0)):
        x = torch.randint(-1, 2, (rows, 64)).to(torch.bfloat16)
        plain = module.forward(head, x, None)
        assert not output_layer.replays, "the layer has no graph to run noisy in yet"
        module.capture()
        noisy = module.forward(head, x, torch.ones(N, dtype=torch.bfloat16))
        assert output_layer.replays == [((head.layer_id, 1),)] * replays
        assert noisy.shape == (rows, N) and torch.equal(noisy, plain + 1)
        output_layer.replays.clear()
        module._captured.clear()


@torch.inference_mode()
def test_output_layer_keeps_no_rows_of_the_batch_before(output_layer):
    module, head = output_layer.module, output_layer.head
    module.capture()
    x = torch.randint(1, 3, (60, 64)).to(torch.bfloat16)
    first = module.forward(head, x, None)
    before = first.clone()
    second = module.forward(head, x[:3] * 2, None)
    graphs = module._captured[head.layer_id]
    # What a commitment hashes: this batch's rows, then zeros.
    assert torch.equal(graphs.inputs[:3], x[:3] * 2) and not graphs.inputs[3:64].any()
    assert torch.equal(first, before) and torch.equal(second, before[:3] * 2)


class AnyModule(ModuleType):
    """Stands for a module of vLLM: every name in it is an empty class of its own."""

    __path__ = ()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        setattr(self, name, type(name, (), {}))
        return getattr(self, name)


@pytest.fixture
def quant_method(plugin, monkeypatch):
    """The plugin's module that picks how each layer multiplies, without vLLM."""
    layers = "vllm.model_executor.layers"
    names = ["vllm", "vllm.config", "vllm.model_executor", layers]
    names += [f"{layers}.{name}" for name in ("fused_moe", "fused_moe.activation", "fused_moe.config", "linear")]
    names += [f"{layers}.{name}" for name in ("quantization", "quantization.base_config", "quantization.fp8")]
    names += [f"{layers}.vocab_parallel_embedding"]
    for name in names:
        monkeypatch.setitem(sys.modules, name, AnyModule(name))
    config = SimpleNamespace(model_config=SimpleNamespace(head_dtype=torch.bfloat16))
    sys.modules["vllm.config"].get_current_vllm_config = lambda: config
    linear = sys.modules[f"{layers}.linear"].UnquantizedLinearMethod
    linear.create_weights = lambda self, layer, *sizes, **attributes: setattr(layer, "sizes", sizes)
    sys.modules[f"{layers}.quantization.base_config"].QuantizationConfig._ignore_unexpected_suffixes = ()
    monkeypatch.setenv("PEARL_NOISY_OUTPUT_LAYER", "1")
    module = plugin("plugin.quant_method")

    def head(vocabulary=N, padded=N, head_dtype=torch.bfloat16, prefix="lm_head", source=None):
        config.model_config.head_dtype = head_dtype
        layer = module.ParallelLMHead()
        layer.org_vocab_size, layer.num_embeddings_padded = vocabulary, padded
        method = module.PearlConfig(source)._non_linear_method(layer, prefix, None)
        if method is not None:
            method.create_weights(layer, K, [padded], K, padded, torch.bfloat16)
        return method, layer

    return SimpleNamespace(module=module, head=head)


def test_output_layer_is_quantized_like_a_dense_layer(quant_method, monkeypatch):
    method, layer = quant_method.head()
    assert isinstance(method, quant_method.module.PearlLinearMethod) and (method._n, method._k) == (N, K)
    assert layer.sizes[0] == K
    monkeypatch.setattr(quant_method.module.runtime_settings(), "noisy_output_layer", False)
    assert quant_method.head()[0] is None


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"vocabulary": N - 1}, "padded or added vocabulary"),
        ({"head_dtype": torch.float32}, "bfloat16 weights and head_dtype"),
        ({"prefix": "language_model.lm_head"}, "output layer named lm_head"),
        ({"source": SimpleNamespace()}, "unquantized checkpoint"),
    ],
)
def test_output_layer_that_cannot_run_noisy_is_refused(quant_method, changes, reason):
    with pytest.raises(ValueError, match=reason):
        quant_method.head(**changes)


def test_output_layer_tied_to_the_embeddings_is_refused(quant_method):
    method, layer = quant_method.head()
    with pytest.raises(ValueError, match="tied to the embeddings"):
        method.tie_weights(layer, None)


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
    layers = {1: layer(192, 64, layer_id=1), 2: layer(64, 64, layer_id=2), 3: layer(100, 64, layer_id=3)}
    monkeypatch.setattr(plugin("layer_state"), "lookup_state_by_layer_id", layers.__getitem__)
    log.add_replay([(1, 128 * 192 * 64), (2, 128 * 64 * 64)])
    batch = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="a", num_computed_tokens=0)],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["b"], num_computed_tokens=[7]),
        num_scheduled_tokens={"a": 99, "b": 1},
        total_num_scheduled_tokens=100,
    )
    log.open_step(batch, SimpleNamespace(num_tokens=128, cg_mode=SimpleNamespace(name="PIECEWISE")))
    # The sampling step, after the forward pass, multiplies by the output layer.
    log.add_replay([(3, 64 * 100 * 64)])
    log.close_step()
    log.add_replay([(1, 128 * 192 * 64)])
    log.close()

    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "serving_since").write_text("0")
    report = RunCoverage(tmp_path).report()
    assert report["ops"]["qkv_proj"]["noisy_share"] * report["macs"] == pytest.approx(100 * 192 * 64)
    assert report["ops"]["o_proj"]["padding_share"] * report["macs"] == pytest.approx(28 * 64 * 64)
    assert report["ops"]["down_proj"]["noisy_share"] == 0
    assert report["ops"]["lm_head"]["noisy_share"] * report["macs"] == pytest.approx(2 * 100 * 64)
    assert report["noisy_launches"] == 3
    assert report["ops"]["attention"]["macs"] == (99 * 100 // 2 + 1 * 7 + 1) * 2 * 64


def test_rows_that_vllm_adds_to_a_batch_reach_the_noise_as_zeros(plugin, monkeypatch):
    path = "vllm.model_executor.layers.fused_moe.router.base_router".split(".")
    for end in range(1, len(path) + 1):
        monkeypatch.setitem(sys.modules, ".".join(path[:end]), AnyModule(".".join(path[:end])))
    added = torch.tensor([False] * 5 + [True] * 200)
    router = sys.modules[".".join(path)]
    router.get_moe_padding_mask = lambda rows: added[:rows]

    linear_op, given = plugin("mining.linear_op"), []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(linear_op, "_captured_admission", lambda state, rows: (rows, None))
    monkeypatch.setattr(linear_op, "mine_launch_captured", lambda state, ctx, bucket, x, bias: given.append(x))
    batch = torch.randn(64, K).to(torch.bfloat16)
    before = batch.clone()
    linear_op._try_mine(layer(), batch, None)
    assert torch.equal(given[0][:5], batch[:5]) and not given[0][5:].any() and torch.equal(batch, before)
    # Where vLLM marks no rows, as in its sampling step, the batch stays as it is.
    router.get_moe_padding_mask = lambda rows: None
    linear_op._try_mine(layer(), batch, None)
    assert torch.equal(given[1], batch)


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


def test_every_pass_hands_its_launches_to_the_committer_once(plugin, monkeypatch):
    fed, consumer = [], ModuleType("consumer")
    consumer.start = lambda: fed.append
    monkeypatch.setitem(sys.modules, "consumer", consumer)
    monkeypatch.setenv("MINER_FEED_LAUNCHES", "consumer:start")
    launch_feed, layer_state = plugin("mining.launch_feed"), plugin("layer_state")
    states = {1: layer(), 2: layer(layer_id=2), 3: layer(layer_id=3)}
    for state in states.values():
        job = SimpleNamespace(incomplete_header_bytes=b"activations key")
        state.job_ctx = SimpleNamespace(job=job, b_proof=SimpleNamespace(ancestor_header=b"weights key"))
    states[3].job_ctx = None  # Upstream stopped adding noise to it.
    monkeypatch.setattr(layer_state, "lookup_state_by_layer_id", states.get)
    monkeypatch.setattr(launch_feed, "kept_launch", lambda state, m: (state.layer_id, m))
    monkeypatch.setattr(launch_feed, "activation_commit_leaf", lambda m, k, device: 128)

    launch_feed.add_replay([(1, M * N * K)])
    launch_feed.hand_over()
    assert fed == []  # Nothing is handed over before the plugin's hooks are installed.
    launch_feed.start()
    launch_feed.add_replay([(1, M * N * K), (3, M * N * K)])
    launch_feed.add_replay([(2, 64 * N * K)])
    launch_feed.hand_over()
    launch_feed.hand_over()
    ((first, second),) = fed
    assert (first.layer_name, first.m, first.n, first.k, first.kept) == ("layer 1", M, N, K, (1, M))
    assert (second.layer_name, second.m, second.commit_leaf, second.kept) == ("layer 2", 64, 128, (2, 64))
    assert (first.incomplete_header, first.ancestor_header) == (b"activations key", b"weights key")


def test_launch_keeps_nothing_unless_asked(plugin, monkeypatch, launch):
    kept_launch = plugin("mining.kept_launch")
    monkeypatch.setattr(kept_launch.graphs, "layer_buckets", lambda _: (64, M))
    kept_launch.allocate(layer())
    assert kept_launch.kept_launch(layer(), M) is None
    assert launch(None)["digests"] is None


def test_new_keys_reach_a_layer_in_and_out_of_inference_mode(plugin, monkeypatch):
    """vLLM's first passes run in inference mode, and the plugin's last preparation before serving outside it."""
    prepare, given = plugin("b_side.prepare"), []
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None, query=lambda: True))
    on_gpu = SimpleNamespace(is_cuda=True, copy_=lambda source, non_blocking=False: given.append(bytes(source.numpy())))
    with torch.inference_mode():
        made_inside = torch.empty(32, dtype=torch.uint8)
        prepare._enqueue_bytes(on_gpu, prepare._as_bytes_tensor(b"a" * 32))
    with pytest.raises(RuntimeError, match="inference"):
        made_inside.zero_()
    prepare._enqueue_bytes(on_gpu, prepare._as_bytes_tensor(b"b" * 32))
    assert given == [b"a" * 32, b"b" * 32]
