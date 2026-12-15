"""Output-head routing and shared bucket limits, with GPU calls substituted."""

import ast
import importlib
import io
import subprocess
import sys
import tarfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import override

import pytest
import torch


@pytest.fixture(scope="module")
def plugin(tmp_path_factory):
    source = Path("/opt/upstream/miner/vllm-miner/src/vllm_miner")
    if not source.exists():
        pytest.skip("the Docker image supplies the pinned upstream plugin")
    root = tmp_path_factory.mktemp("head-plugin")
    target = root / "miner/vllm-miner/src/vllm_miner"
    patches = Path(__file__).resolve().parents[1] / "patches"
    archive = subprocess.check_output(
        [
            "git",
            "-C",
            "/opt/upstream",
            "archive",
            (patches / "UPSTREAM").read_text().strip(),
            "miner/vllm-miner/src/vllm_miner",
        ]
    )
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(root, filter="data")
    for name in (
        "0003-log-linear-calls.patch",
        "0004-log-forward-steps.patch",
        "0008-cpu-winner-handoff.patch",
        "0010-strict-dense-coverage.patch",
        "0011-prove-output-head.patch",
    ):
        subprocess.run(["git", "apply", str(patches / name)], cwd=root, check=True)
    name = "_lm_head_plugin"
    package = ModuleType(name)
    package.__path__ = [str(target)]
    sys.modules[name] = package
    modules = {part: importlib.import_module(f"{name}.{part}") for part in ("settings", "state", "pipeline", "memory")}
    try:
        yield SimpleNamespace(source=target, name=name, **modules)
    finally:
        for module in tuple(sys.modules):
            if module == name or module.startswith(name + "."):
                del sys.modules[module]


@pytest.fixture
def adapter(plugin, monkeypatch):
    # Execute the real adapter definitions without importing vLLM's CUDA runtime.
    class UnquantizedLinearMethod:
        def create_weights(self, layer, k, partitions, input_size, output_size, dtype, **attrs):
            layer.register_parameter("weight", torch.nn.Parameter(torch.zeros(sum(partitions), k, dtype=dtype)))
            for name, value in attrs.items():
                setattr(layer.weight, name, value)

        def process_weights_after_loading(self, layer):
            pass

    class QuantizationConfig:
        packed_modules_mapping = {}
        _ignore_unexpected_suffixes = ()

    class ParallelLMHead(torch.nn.Module):
        def __init__(self, vocab=128):
            super().__init__()
            self.org_vocab_size = self.num_embeddings = vocab

    config = SimpleNamespace(prove_lm_head=True, ignored_layers=(), lm_head_m_buckets=(64, 256, 1024))
    module = ModuleType(plugin.name + ".adapter")
    module.__package__ = plugin.name
    module.__dict__.update(
        torch=torch,
        override=override,
        UnquantizedLinearMethod=UnquantizedLinearMethod,
        LinearMethodBase=UnquantizedLinearMethod,
        QuantizationConfig=QuantizationConfig,
        ParallelLMHead=ParallelLMHead,
        LinearBase=type("LinearBase", (torch.nn.Module,), {}),
        RoutedExperts=type("RoutedExperts", (torch.nn.Module,), {}),
        runtime_settings=lambda: config,
        is_layer_ignored=lambda prefix, ignored: prefix in ignored,
        _DIRECT_WEIGHT_READ_SUFFIXES=(".kv_b_proj",),
        _LOGGER=SimpleNamespace(info=lambda *a: None, warning=lambda *a: None),
        replace_parameter=lambda layer, name, value: setattr(layer, name, value),
        suspend_submissions_until_capture_complete=lambda: None,
        register_state=lambda state: None,
        unregister_state=lambda state: None,
        can_mine_layer=lambda *args: True,
        reject_dense_fallback=importlib.import_module(plugin.name + ".strict_coverage").reject_dense_fallback,
    )
    names = {"_snapshot_tensors", "_restore_tensors", "PearlLinearMethod", "PearlLMHeadMethod", "PearlConfig"}
    parsed = ast.parse((plugin.source / "vllm_pearl_config.py").read_text())
    tree = ast.Module(body=[n for n in parsed.body if getattr(n, "name", None) in names], type_ignores=[])
    future = compile("from __future__ import annotations\n", "<future>", "exec").co_flags
    exec(compile(tree, "vllm_pearl_config.py", "exec", flags=future), module.__dict__)
    runtime = importlib.import_module(plugin.name + ".runtime")
    monkeypatch.setattr(runtime, "mining_disabled_by_runtime_failure", lambda: False)
    return SimpleNamespace(module=module, config=config, head=ParallelLMHead, runtime=runtime)


def test_head_routing_is_opt_in_and_refuses_unsupported_checkpoints(adapter):
    a = adapter.module
    head = adapter.head()
    adapter.config.prove_lm_head = False
    assert a.PearlConfig().get_quant_method(head, "lm_head") is None
    adapter.config.prove_lm_head = True
    assert isinstance(a.PearlConfig().get_quant_method(head, "lm_head"), a.PearlLMHeadMethod)
    assert a.PearlConfig().get_quant_method(torch.nn.Embedding(128, 32), "model.embed_tokens") is None
    with pytest.raises(ValueError, match="root lm_head"):
        a.PearlConfig().get_quant_method(head, "nested.lm_head")
    source = SimpleNamespace(get_quant_method=lambda *args: None)
    with pytest.raises(ValueError, match="unquantized"):
        a.PearlConfig(source).get_quant_method(head, "lm_head")
    adapter.config.ignored_layers = ("lm_head",)
    with pytest.raises(ValueError, match="conflicts"):
        a.PearlConfig().get_quant_method(head, "lm_head")


@pytest.mark.parametrize("failure", ["dtype", "padding", "added"])
def test_head_rejects_inexact_declarations_before_loading(adapter, failure):
    layer = adapter.head()
    dtype, output_size = torch.bfloat16, 128
    if failure == "dtype":
        dtype = torch.float32
    elif failure == "padding":
        output_size = 192
    else:
        layer.num_embeddings = 192
    with pytest.raises(ValueError):
        adapter.module.PearlLMHeadMethod("lm_head").create_weights(layer, 32, [128], 32, output_size, dtype)
    assert not hasattr(layer, "weight")


def test_head_uses_noisy_output_and_sets_bounds_before_registration(adapter, plugin, monkeypatch):
    a = adapter.module
    method, layer = a.PearlLMHeadMethod("lm_head"), adapter.head()
    loader = object()
    method.create_weights(layer, 32, [128], 32, 128, torch.bfloat16, weight_loader=loader)
    assert method._n == 128 and method._k == 32 and layer.weight.weight_loader is loader
    source = layer.weight.detach().clone()
    state = SimpleNamespace(
        mineable=True,
        weight=torch.zeros(128, 32, dtype=torch.int8),
        weight_scale=torch.ones(128, 4, dtype=torch.bfloat16),
    )
    created, registered = [], []
    a.create_layer_state = lambda name, weight: created.append((name, weight.clone())) or state
    a.register_state = lambda value: registered.append(value.m_buckets)
    method.process_weights_after_loading(layer)
    assert created[0][0] == "lm_head" and torch.equal(created[0][1], source)
    assert registered == [(64, 256, 1024)] and method._state is state
    sentinel = torch.randn(3, 128, dtype=torch.bfloat16)
    linear_op = ModuleType(plugin.name + ".linear_op")
    monkeypatch.setitem(sys.modules, linear_op.__name__, linear_op)
    calls = []
    monkeypatch.setattr(
        torch.ops.pearl,
        "apply_linear",
        lambda *args: calls.append(args) or sentinel,
        raising=False,
    )
    x = torch.randn(3, 32, dtype=torch.bfloat16)
    assert method.apply(layer, x) is sentinel
    assert calls == [(x, layer.weight, None)]


@pytest.mark.parametrize("failure", ["runtime", "shape", "allocation"])
def test_head_initialization_cannot_silently_keep_unproved_bf16(adapter, monkeypatch, failure):
    a = adapter.module
    method, layer = a.PearlLMHeadMethod("lm_head"), adapter.head()
    method.create_weights(layer, 32, [128], 32, 128, torch.bfloat16)
    if failure == "runtime":
        monkeypatch.setattr(adapter.runtime, "mining_disabled_by_runtime_failure", lambda: True)
    elif failure == "shape":
        a.can_mine_layer = lambda *args: False
    else:
        a.create_layer_state = lambda *args: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("injected"))
    with pytest.raises(RuntimeError, match="mineable head"):
        method.process_weights_after_loading(layer)
    with pytest.raises(ValueError, match="untied"):
        method.tie_weights(layer, torch.nn.Embedding(128, 32))


def test_head_buckets_are_bounded_by_shared_signal_capacity(plugin, monkeypatch):
    settings = plugin.settings.RuntimeSettings()
    assert not settings.prove_lm_head and settings.lm_head_m_buckets == (64, 256, 1024)
    with pytest.raises(ValueError, match="hit-signal capacity"):
        plugin.settings.RuntimeSettings(prove_lm_head=True, m_buckets=(64, 256))
    for buckets in ((), (63,), (0,)):
        with pytest.raises(ValueError):
            plugin.settings.RuntimeSettings(lm_head_m_buckets=buckets)
    monkeypatch.setenv("PEARL_PROVE_LM_HEAD", "true")
    monkeypatch.setenv("PEARL_LM_HEAD_M_BUCKETS", "64,128,512")
    assert plugin.settings.RuntimeSettings().lm_head_m_buckets == (64, 128, 512)


def test_head_dispatch_and_memory_use_the_same_per_layer_bounds(plugin, monkeypatch):
    settings = plugin.settings.RuntimeSettings(m_buckets=(2048, 4096, 6144, 8192), prove_lm_head=True)
    for module in (plugin.settings,):
        monkeypatch.setattr(module, "_settings", settings)
    head = SimpleNamespace(
        n=128256,
        k=4096,
        weight=SimpleNamespace(device="cpu"),
        experts=0,
        top_k=0,
        mineable=True,
        m_buckets=settings.lm_head_m_buckets,
    )
    dense = SimpleNamespace(n=28672, k=4096, weight=SimpleNamespace(device="cpu"), experts=0, top_k=0, mineable=True)
    assert plugin.pipeline.pick_bucket(1, head) == 64
    assert plugin.pipeline.pick_bucket(257, head) == 1024
    assert plugin.pipeline.pick_bucket(1025, head) is None
    assert plugin.pipeline.pick_bucket(257, dense) == 2048
    calls = []
    monkeypatch.setattr(plugin.memory, "all_states", lambda: [head, dense])
    monkeypatch.setattr(plugin.memory, "miner_settings", lambda: SimpleNamespace(no_mining=False))
    monkeypatch.setattr(plugin.memory, "_launch_bytes", lambda m, n, *args: calls.append((m, n)) or 2 * m * n)
    assert plugin.memory.estimate_peak_mining_bytes() > 0
    assert {m for m, n in calls if n == head.n} == {64, 256, 1024}
    assert {m for m, n in calls if n == dense.n} == {2048, 4096, 6144, 8192}


def test_head_warmup_compiles_only_its_dispatch_buckets(plugin, monkeypatch):
    from miner_base.protocol import Device

    p = plugin.pipeline
    state = SimpleNamespace(
        n=128256,
        k=4096,
        experts=0,
        top_k=0,
        layer_id=1,
        layer_name="lm_head",
        weight=torch.empty(1),
        buffers=object(),
        committed_device=Device.HOPPER,
        m_buckets=(64, 256, 1024),
    )
    monkeypatch.setattr(p, "_ready_variants", set())
    monkeypatch.setattr(p, "_failed_variants", set())
    monkeypatch.setattr(p, "mining_producer_admission_open", lambda: True)
    monkeypatch.setattr(p, "_hit_signal_for", lambda device: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None, synchronize=lambda: None))
    compiled = []
    monkeypatch.setattr(
        p, "_launch_stages", lambda buffers, config, dummy, *args, **kwargs: compiled.append(dummy.shape[0])
    )
    assert p.warmup_layer_variants(state)
    assert compiled == [64, 256, 1024]
