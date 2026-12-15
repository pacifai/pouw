"""Strict telemetry is durable after real steps without another inference request."""

import ast
import importlib
import io
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def plugin(tmp_path_factory):
    source = Path("/opt/upstream/miner/vllm-miner/src/vllm_miner")
    if not source.exists():
        pytest.skip("the Docker image supplies the pinned upstream plugin")
    root = tmp_path_factory.mktemp("strict-flush-plugin")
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
        "0011-prove-output-head.patch",
        "0012-strict-log-flush.patch",
    ):
        subprocess.run(["git", "apply", str(patches / name)], cwd=root, check=True)
    name = "_strict_flush_plugin"
    package = ModuleType(name)
    package.__path__ = [str(target)]
    sys.modules[name] = package
    modules = {part: importlib.import_module(f"{name}.{part}") for part in ("settings", "strict_coverage", "step_log")}
    try:
        yield SimpleNamespace(source=target, name=name, **modules)
    finally:
        for module in tuple(sys.modules):
            if module == name or module.startswith(name + "."):
                del sys.modules[module]


@pytest.fixture
def logs(plugin, monkeypatch, tmp_path):
    config = plugin.settings.RuntimeSettings(strict_dense_coverage=True)
    monkeypatch.setattr(plugin.settings, "_settings", config)
    no_atexit = SimpleNamespace(register=lambda fn: None)
    monkeypatch.setattr(plugin.step_log, "atexit", no_atexit)
    # The logger class needs no CUDA custom-op registration.
    parsed = ast.parse((plugin.source / "linear_op.py").read_text())
    tree = ast.Module(
        body=[node for node in parsed.body if getattr(node, "name", None) == "_LinearLog"], type_ignores=[]
    )
    namespace = {
        "time": time,
        "json": json,
        "atexit": no_atexit,
        "strict_dense_active": plugin.strict_coverage.strict_dense_active,
    }
    exec(compile(tree, "linear_op.py", "exec"), namespace)
    linear = namespace["_LinearLog"](str(tmp_path / "linear.jsonl"))
    linear.padded_rows = 64
    linear_module = ModuleType(plugin.name + ".linear_op")
    linear_module._linear_log = linear
    monkeypatch.setitem(sys.modules, linear_module.__name__, linear_module)
    step = plugin.step_log._StepLog(str(tmp_path / "steps.jsonl"))
    monkeypatch.setattr(plugin.step_log.time, "monotonic", lambda: 10.0)
    step.flushed = 10.0
    batch = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="request", num_computed_tokens=32)],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={"request": 4},
        total_num_scheduled_tokens=4,
    )
    shape = SimpleNamespace(num_tokens=64, cg_mode=SimpleNamespace(name="NONE"))
    return SimpleNamespace(
        **vars(plugin),
        config=config,
        step=step,
        linear=linear,
        linear_module=linear_module,
        batch=batch,
        shape=shape,
        path=tmp_path,
    )


def add_projection(logs):
    logs.linear.add(4, 64, 64, True, layer="model.layers.0.self_attn.o_proj")


def test_strict_step_flushes_both_buffers_inside_normal_interval(logs):
    add_projection(logs)
    assert not (logs.path / "linear.jsonl").exists()
    logs.step.add(logs.batch, logs.shape)
    step = json.loads((logs.path / "steps.jsonl").read_text())
    linear = json.loads((logs.path / "linear.jsonl").read_text())
    assert (step["tokens"], step["pairs"]) == (4, 138)
    assert (linear["m"], linear["rows"]) == (4, 64)
    assert logs.step.rows == logs.linear.rows == []


def test_output_head_after_step_is_flushed_without_next_forward(logs):
    logs.step.add(logs.batch, logs.shape)
    logs.linear.add(1, 128256, 4096, True, layer="lm_head")
    row = json.loads((logs.path / "linear.jsonl").read_text())
    assert row["layer"] == "lm_head" and row["m"] == 1 and not logs.linear.rows


def test_default_mode_retains_existing_buffering(logs):
    logs.config.strict_dense_coverage = False
    add_projection(logs)
    logs.linear.add(1, 128256, 4096, True, layer="lm_head")
    logs.step.add(logs.batch, logs.shape)
    assert not (logs.path / "linear.jsonl").exists()
    assert not (logs.path / "steps.jsonl").exists()
    assert len(logs.linear.rows) == 2 and len(logs.step.rows) == 1


def test_startup_scope_does_not_force_head_or_step_flush(logs):
    with logs.strict_coverage.startup_fallback():
        logs.linear.add(1, 128256, 4096, True, layer="lm_head")
        logs.step.add(logs.batch, logs.shape)
    assert not (logs.path / "linear.jsonl").exists()
    assert not (logs.path / "steps.jsonl").exists()


def test_strict_step_tolerates_absent_linear_logger(logs):
    logs.linear_module._linear_log = None
    logs.step.add(logs.batch, logs.shape)
    assert (logs.path / "steps.jsonl").exists()


def test_linear_flush_failure_is_not_silently_swallowed(logs, monkeypatch):
    def fail():
        raise OSError("log storage failed")

    monkeypatch.setattr(logs.linear, "flush", fail)
    with pytest.raises(OSError, match="log storage failed"):
        logs.step.add(logs.batch, logs.shape)


def test_runner_hook_excludes_dummy_forward_and_flushes_actual_step(logs, monkeypatch):
    modules = {}
    for name in ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu", "vllm.v1.worker.gpu.model_runner"):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        modules[name] = module
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(modules[parent], child, module)
    runner_module = modules["vllm.v1.worker.gpu.model_runner"]
    runner_module.dispatch_cg_and_sync_dp = lambda: (logs.shape, None)

    class Runner:
        def execute_model(self, batch, intermediate=None, dummy_run=False):
            runner_module.dispatch_cg_and_sync_dp()
            add_projection(logs)
            return "output"

    runner_module.GPUModelRunner = Runner
    logs.step_log.install(str(logs.path / "hook_steps.jsonl"))
    runner = Runner()
    with logs.strict_coverage.startup_fallback():
        assert runner.execute_model(logs.batch, dummy_run=True) == "output"
    assert not (logs.path / "hook_steps.jsonl").exists()
    assert not (logs.path / "linear.jsonl").exists()
    assert runner.execute_model(logs.batch) == "output"
    assert len((logs.path / "hook_steps.jsonl").read_text().splitlines()) == 1
    assert len((logs.path / "linear.jsonl").read_text().splitlines()) == 2
    assert not logs.linear.rows
