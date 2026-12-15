"""Strict dense dispatch waits outside launch locks and refuses ordinary fallback."""

import ast
import importlib
import io
import json
import subprocess
import sys
import tarfile
import threading
from contextlib import contextmanager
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
    root = tmp_path_factory.mktemp("strict-dense-plugin")
    target = root / "miner/vllm-miner/src/vllm_miner"
    patches = Path(__file__).resolve().parents[1] / "patches"
    archive = subprocess.run(
        [
            "git",
            "-C",
            "/opt/upstream",
            "archive",
            (patches / "UPSTREAM").read_text().strip(),
            "miner/vllm-miner/src/vllm_miner",
        ],
        check=True,
        capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
        tree.extractall(root, filter="data")
    for name in (
        "0003-log-linear-calls.patch",
        "0004-log-forward-steps.patch",
        "0008-cpu-winner-handoff.patch",
        "0010-strict-dense-coverage.patch",
    ):
        subprocess.run(["git", "apply", str(patches / name)], cwd=root, check=True)
    # Other fixtures also register upstream's custom op in this Python process.
    linear_path = target / "linear_op.py"
    linear_path.write_text(
        linear_path.read_text()
        .replace('Library("pearl", "DEF")', 'Library("_strict_dense_test", "DEF")')
        .replace('register_fake("pearl::apply_linear")', 'register_fake("_strict_dense_test::apply_linear")')
    )
    sys.path.insert(0, str(target.parent))
    names = ("linear_op", "pipeline", "capture", "settings", "strict_coverage", "job_prep", "runtime", "plugin")
    try:
        yield SimpleNamespace(source=target, **{name: importlib.import_module(f"vllm_miner.{name}") for name in names})
    finally:
        sys.path.remove(str(target.parent))
        for name in tuple(sys.modules):
            if name == "vllm_miner" or name.startswith("vllm_miner."):
                del sys.modules[name]


@pytest.fixture
def env(plugin, monkeypatch):
    config = plugin.settings.RuntimeSettings(
        strict_dense_coverage=True,
        strict_dense_timeout_s=0.05,
        m_buckets=(64, 256),
        completion_inflight_limit=1,
        winner_check_inflight_limit=1,
    )
    miner = SimpleNamespace(no_mining=False, no_gateway=False, skip_block_submission=False)
    for module in (plugin.linear_op, plugin.pipeline, plugin.capture, plugin.strict_coverage, plugin.runtime):
        monkeypatch.setattr(module, "runtime_settings", lambda: config, raising=False)
    monkeypatch.setattr(plugin.linear_op, "miner_settings", lambda: miner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(plugin.pipeline, "variant_ready", lambda *args: True)
    monkeypatch.setattr(plugin.pipeline, "_COMPLETION_LEASES", plugin.pipeline.LeasePool("strict-test-completion"))
    monkeypatch.setattr(plugin.pipeline, "WINNER_LEASES", plugin.pipeline.LeasePool("strict-test-winner"))
    monkeypatch.setattr(plugin.pipeline, "record", lambda *args, **kwargs: None)
    monkeypatch.setattr(plugin.capture, "_pending_completions", [])
    for key in ("_process_global_depth", "_launch_suspension_depth", "_active_producers"):
        monkeypatch.setattr(plugin.capture, key, 0)
    for key in ("_admission_closed", "_capture_launch_suspended", "_producer_permanently_suspended"):
        monkeypatch.setattr(plugin.capture, key, False)
    contexts, disabled, fallbacks = [], [], []
    weight = torch.ones(64, 64, dtype=torch.bfloat16)
    state = SimpleNamespace(
        layer_name="model.layers.0.self_attn.o_proj",
        mineable=True,
        experts=0,
        weight=weight,
        n=64,
        k=64,
        w_fp8=weight,
        w_fp8_scale=torch.ones(1),
        disable_mining=disabled.append,
    )
    job = SimpleNamespace(name="initial")
    monkeypatch.setattr(plugin.job_prep, "current_job", lambda: job)

    def context(state, current):
        contexts.append(current)
        return None if current is None else SimpleNamespace(job=current)

    monkeypatch.setattr(plugin.job_prep, "current_context", context)
    monkeypatch.setattr(plugin.linear_op, "lookup_state", lambda weight: state)

    @contextmanager
    def attempt(device):
        yield SimpleNamespace(mark_success=lambda *args: None)

    monkeypatch.setattr(plugin.linear_op, "mining_attempt", attempt)
    monkeypatch.setattr(plugin.pipeline, "run_mining_forward", lambda state, ctx, x, bias, bucket: x + 1)

    def fallback(x, *args):
        fallbacks.append(x)
        return x + 2

    monkeypatch.setattr(plugin.linear_op, "fp8_fallback_gemm", fallback)
    yield SimpleNamespace(
        **vars(plugin),
        config=config,
        miner=miner,
        state=state,
        contexts=contexts,
        disabled=disabled,
        fallbacks=fallbacks,
        job=job,
    )
    assert plugin.capture._active_producers == 0
    assert plugin.pipeline._COMPLETION_LEASES.held() == plugin.pipeline.WINNER_LEASES.held() == 0


def apply(env, rows=1):
    x = torch.zeros(rows, 64, dtype=torch.bfloat16)
    return env.linear_op._apply_linear_impl(x, env.state.weight, None)


@pytest.mark.parametrize("rows,bucket", [(1, 64), (2, 64), (3, 64), (4, 64), (65, 256)])
def test_small_batches_use_padded_proof_enabled_dispatch(env, monkeypatch, tmp_path, rows, bucket):
    launches = []
    monkeypatch.setattr(
        env.pipeline,
        "run_mining_forward",
        lambda state, ctx, x, bias, padded: launches.append((len(x), padded)) or x + 1,
    )
    log = env.linear_op._LinearLog(str(tmp_path / "linear.jsonl"))
    monkeypatch.setattr(env.linear_op, "_linear_log", log)
    assert torch.equal(apply(env, rows), torch.ones(rows, 64, dtype=torch.bfloat16))
    assert launches == [(rows, bucket)] and not env.fallbacks
    log.flush()
    row = json.loads((tmp_path / "linear.jsonl").read_text())
    assert (row["m"], row["rows"], row["outcome"], row["layer"]) == (
        rows,
        bucket,
        "noisy",
        env.state.layer_name,
    )


def test_default_mode_keeps_small_batch_fallback(env):
    env.config.strict_dense_coverage = False
    assert torch.equal(apply(env), torch.full((1, 64), 2, dtype=torch.bfloat16))
    assert len(env.fallbacks) == 1 and not env.contexts


@pytest.mark.parametrize("reason", ["layer_not_mineable", "mining_off", "no_job", "kernel_not_ready", "large_batch"])
def test_permanent_declines_fail_without_fallback(env, monkeypatch, reason):
    if reason == "layer_not_mineable":
        env.state.mineable = False
    elif reason == "mining_off":
        env.miner.no_mining = True
    elif reason == "no_job":
        monkeypatch.setattr(env.job_prep, "current_job", lambda: None)
    elif reason == "kernel_not_ready":
        monkeypatch.setattr(env.pipeline, "variant_ready", lambda *args: False)
    with pytest.raises(env.strict_coverage.StrictDenseCoverageError, match=reason):
        apply(env, 257 if reason == "large_batch" else 1)
    assert not env.fallbacks


@pytest.mark.parametrize("flag", ["no_gateway", "skip_block_submission"])
def test_strict_mode_requires_submission_enabled(env, flag):
    setattr(env.miner, flag, True)
    with pytest.raises(env.strict_coverage.StrictDenseCoverageError, match="submission is disabled"):
        apply(env)
    assert not env.fallbacks


@pytest.mark.parametrize("failure", [ValueError("bad launch"), torch.cuda.OutOfMemoryError("no memory")])
def test_launch_errors_propagate_without_fallback(env, monkeypatch, failure):
    def launch(*args):
        raise failure

    monkeypatch.setattr(env.pipeline, "run_mining_forward", launch)
    with pytest.raises(env.strict_coverage.StrictDenseCoverageError):
        apply(env)
    assert not env.fallbacks


def test_defensive_fallback_guard(env, monkeypatch):
    monkeypatch.setattr(env.linear_op, "_try_mine", lambda *args: None)
    with pytest.raises(env.strict_coverage.StrictDenseCoverageError, match="fallback refused"):
        apply(env)
    assert not env.fallbacks


@pytest.mark.parametrize("pool", ["completion", "winner"])
def test_lease_wait_releases_job_lock_and_producer_and_refreshes_job(env, monkeypatch, pool):
    p = env.pipeline
    env.config.strict_dense_timeout_s = 2
    condition = threading.Condition(threading.Lock())
    current = [env.job]
    waiting, released = threading.Event(), threading.Event()

    @contextmanager
    def admission(job):
        with condition:
            yield SimpleNamespace(launch=job is current[0], retain_winner=True)

    manager = SimpleNamespace(mining_launch_admission=admission)
    monkeypatch.setattr(p, "get_async_manager", lambda: manager)
    monkeypatch.setattr(env.job_prep, "current_job", lambda: current[0])
    held_pool = p._COMPLETION_LEASES if pool == "completion" else p.WINNER_LEASES
    assert held_pool.try_acquire(1)

    def admitted(manager, decision, state, ctx, bucket, rows, fill, **kwargs):
        acquired = p._acquire_leases(decision)
        if acquired is None:
            return None
        p.WINNER_LEASES.release()
        p._COMPLETION_LEASES.release()
        return SimpleNamespace(output=torch.ones(rows, 64, dtype=torch.bfloat16))

    monkeypatch.setattr(p, "_mine_admitted_launch", admitted)
    monkeypatch.setattr(
        p,
        "run_mining_forward",
        lambda state, ctx, x, bias, bucket: p.mine_launch(state, ctx, bucket, len(x), lambda _: None),
    )

    def finish_previous_launch():
        assert waiting.wait(2)
        with condition:
            current[0] = SimpleNamespace(name="replacement")
            held_pool.release()
        released.set()

    worker = threading.Thread(target=finish_previous_launch)
    worker.start()

    def sleep(delay):
        assert env.capture._active_producers == 0
        assert condition.acquire(blocking=False)
        condition.release()
        waiting.set()
        assert released.wait(2)

    monkeypatch.setattr(env.strict_coverage.time, "sleep", sleep)
    try:
        assert torch.equal(apply(env), torch.ones(1, 64, dtype=torch.bfloat16))
    finally:
        waiting.set()
        worker.join(2)
    assert not worker.is_alive()
    assert [job.name for job in env.contexts] == ["initial", "replacement"]
    assert not env.fallbacks and not env.disabled


def test_wait_timeout_is_explicit_and_leaves_no_producer(env, monkeypatch):
    env.capture.close_mining_admission()
    clock = iter((0.0, 0.0, 0.06))
    monkeypatch.setattr(env.strict_coverage.time, "monotonic", lambda: next(clock))
    waits = []

    def sleep(delay):
        assert env.capture._active_producers == 0
        waits.append(delay)

    monkeypatch.setattr(env.strict_coverage.time, "sleep", sleep)
    with pytest.raises(env.strict_coverage.StrictDenseCoverageError, match="timed out.*admission_closed"):
        apply(env)
    assert waits == [0.001] and not env.fallbacks


def test_startup_bypass_is_scoped_and_not_a_permanent_fail_open(env):
    env.state.mineable = False
    with env.strict_coverage.startup_fallback():
        assert torch.equal(apply(env), torch.full((1, 64), 2, dtype=torch.bfloat16))
    with pytest.raises(env.strict_coverage.StrictDenseCoverageError, match="layer_not_mineable"):
        apply(env)
    assert len(env.fallbacks) == 1


def test_strict_dispatch_requires_readiness_even_when_warmup_was_disabled(env, monkeypatch):
    env.config.warmup_compile = False
    monkeypatch.setattr(env.pipeline, "variant_ready", lambda *args: False)
    with pytest.raises(env.strict_coverage.StrictDenseCoverageError, match="kernel_not_ready"):
        apply(env)
    assert not env.fallbacks


def test_startup_bypass_is_not_shared_with_another_thread(env):
    active = []
    with env.strict_coverage.startup_fallback():
        worker = threading.Thread(target=lambda: active.append(env.strict_coverage.strict_dense_active(env.state)))
        worker.start()
        worker.join(2)
        assert not env.strict_coverage.strict_dense_active(env.state)
    assert not worker.is_alive() and active == [True]


@pytest.mark.parametrize("ready", [False, True])
def test_worker_warmup_requires_successful_preparation_and_restores_scope(env, monkeypatch, ready):
    env.state.mineable = False
    monkeypatch.setattr(env.runtime, "_prepare_mining", lambda: ready)
    wrapper = env.runtime._make_worker_warmup_wrapper(lambda self: apply(env))
    if ready:
        wrapper(None)
    else:
        with pytest.raises(env.strict_coverage.StrictDenseCoverageError, match="startup preparation"):
            wrapper(None)
    assert env.strict_coverage.strict_dense_active(env.state)
    assert len(env.fallbacks) == 1


def test_runtime_init_error_cannot_silently_disable_strict_mode(env, monkeypatch):
    def fail():
        raise RuntimeError("startup failed")

    monkeypatch.setattr(env.runtime, "ensure_pearl_runtime_initialized", fail)
    monkeypatch.setattr(env.runtime, "rollback_pearl_runtime_startup", lambda: True)
    monkeypatch.setattr(env.settings, "runtime_settings", lambda: env.config)
    wrapper = SimpleNamespace(vllm_config=SimpleNamespace(device_config=SimpleNamespace(device_type="cuda")))
    with pytest.raises(RuntimeError, match="startup failed"):
        env.plugin._init_runtime_if_cuda(wrapper)


def test_strict_settings_are_opt_in_and_validate_deadline(plugin, monkeypatch):
    monkeypatch.delenv("PEARL_STRICT_DENSE_COVERAGE", raising=False)
    monkeypatch.delenv("PEARL_STRICT_DENSE_TIMEOUT_S", raising=False)
    assert plugin.settings.RuntimeSettings().strict_dense_coverage is False
    monkeypatch.setenv("PEARL_STRICT_DENSE_COVERAGE", "true")
    assert plugin.settings.RuntimeSettings().strict_dense_coverage is True
    for timeout in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            plugin.settings.RuntimeSettings(strict_dense_timeout_s=timeout)


@pytest.fixture
def adapter(env):
    # Run the actual adapter methods with CPU stubs for vLLM's CUDA imports.
    class UnquantizedLinearMethod:
        def process_weights_after_loading(self, layer):
            layer.native_prepared = True

        def apply(self, layer, x, bias):
            return "native fallback"

    module = ModuleType("vllm_miner.strict_adapter_test")
    module.__package__ = "vllm_miner"
    module.__dict__.update(
        torch=torch,
        override=override,
        UnquantizedLinearMethod=UnquantizedLinearMethod,
        LinearMethodBase=UnquantizedLinearMethod,
        QuantizationConfig=type("QuantizationConfig", (), {}),
        LinearBase=type("LinearBase", (torch.nn.Module,), {}),
        runtime_settings=lambda: env.config,
        is_layer_ignored=lambda prefix, ignored: prefix in ignored,
        reject_dense_fallback=env.strict_coverage.reject_dense_fallback,
        _DIRECT_WEIGHT_READ_SUFFIXES=(".kv_b_proj",),
        _LOGGER=SimpleNamespace(info=lambda *args: None, warning=lambda *args: None),
        can_mine_layer=lambda *args: True,
    )
    names = {"_snapshot_tensors", "_restore_tensors", "PearlLinearMethod", "PearlConfig"}
    parsed = ast.parse((env.source / "vllm_pearl_config.py").read_text())
    tree = ast.Module(body=[node for node in parsed.body if getattr(node, "name", None) in names], type_ignores=[])
    future = compile("from __future__ import annotations\n", "<future>", "exec").co_flags
    exec(compile(tree, "vllm_pearl_config.py", "exec", flags=future), module.__dict__)
    return module


@pytest.mark.parametrize("failure", ["runtime", "shape", "reconstruction", "allocation"])
def test_dense_weight_loading_cannot_choose_native_fallback(env, adapter, monkeypatch, failure):
    method, layer = adapter.PearlLinearMethod("model.layers.0.proj"), torch.nn.Linear(64, 64, dtype=torch.bfloat16)
    method._n = method._k = 64
    monkeypatch.setattr(env.runtime, "mining_disabled_by_runtime_failure", lambda: failure == "runtime")
    adapter.can_mine_layer = lambda *args: failure != "shape"
    if failure == "reconstruction":
        method._load_bf16_weight = lambda *args: None
    if failure == "allocation":

        def oom(*args):
            raise torch.cuda.OutOfMemoryError("allocation failed")

        adapter.create_layer_state = oom
    with env.strict_coverage.startup_fallback():
        with pytest.raises(env.strict_coverage.StrictDenseCoverageError, match="could not register"):
            method.process_weights_after_loading(layer)
    assert not getattr(layer, "native_prepared", False)


@pytest.mark.parametrize("source", [False, True])
def test_unregistered_dense_apply_cannot_bypass_strict_guard(env, adapter, source):
    delegated = SimpleNamespace(apply=lambda *args: pytest.fail("source fallback ran")) if source else None
    method = adapter.PearlLinearMethod("model.layers.0.proj", delegated)
    method._serve_via_source = source
    with pytest.raises(env.strict_coverage.StrictDenseCoverageError, match="no proof-enabled state"):
        method.apply(None, torch.zeros(1, 64))


@pytest.mark.parametrize("prefix,ignored", [("model.layers.0.proj", True), ("kv_b_proj", False)])
def test_dense_config_cannot_silently_exclude_projections(env, adapter, prefix, ignored):
    env.config.ignored_layers = (prefix,) if ignored else ()
    with pytest.raises(env.strict_coverage.StrictDenseCoverageError):
        adapter.PearlConfig().get_quant_method(adapter.LinearBase(), prefix)
