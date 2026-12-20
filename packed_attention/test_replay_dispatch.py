"""CPU checks for the long profiler and paired replay entry points."""

import io
import os
import shlex
import sys
import tarfile
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from . import run_pod


@pytest.mark.parametrize(
    "suite, module",
    [
        ("request-kernel-ab", "benchmark"),
        ("request-long", "request_long"),
        ("paired-replay", "request_long"),
        ("full-long", "full_run"),
        ("pv-diagnostic", "full_run"),
        ("pearl-repro", "pearl_repro"),
    ],
)
def test_suite_command(suite, module):
    args = SimpleNamespace(benchmark_arg=[f"--suite={suite}"], model_repo="fixture", model_revision="pin")
    cmd = shlex.split(run_pod.commands(args)["benchmark"])
    assert cmd[cmd.index("-m") + 1] == f"packed_attention.{module}"
    assert cmd[-1] == f"--suite={suite}"
    assert "VLLM_ENABLE_V1_MULTIPROCESSING=0" in cmd
    assert (args.benchmark_arg in run_pod.TIMED_SUITES) == (suite != "request-kernel-ab")


def test_long_experiments(monkeypatch):
    from . import request_long

    # Both experiment modules depend on Triton on the GPU host.
    for suite, module in (("request-long", "long_profile"), ("paired-replay", "paired_capture")):
        experiment = Mock()
        monkeypatch.setitem(sys.modules, f"{__package__}.{module}", SimpleNamespace(experiment=experiment))
        assert request_long.experiment_for(suite) is experiment
    with pytest.raises(ValueError):
        request_long.experiment_for("full-long")


def test_profile_and_replay_use_separate_checkpoints(monkeypatch, tmp_path):
    from . import paired_finish, request_long

    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w"):
        pass
    commands = []
    monkeypatch.setenv("PATH", os.environ["PATH"])
    monkeypatch.setattr(request_long, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(request_long.torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(request_long.torch.cuda, "get_device_name", lambda: "H100")
    monkeypatch.setattr(request_long, "plugin_env", lambda *args: {})
    stats = dict(polls=1, unexpected=0, invalid_hits=0)
    monkeypatch.setattr(request_long, "gateway", lambda sock: nullcontext(stats))
    prepare, finish = Mock(), Mock()
    monkeypatch.setattr(paired_finish, "prepare", prepare)
    monkeypatch.setattr(paired_finish, "finish", finish)
    pin = request_long.PIN.read_text()
    monkeypatch.setattr(
        request_long,
        "subprocess",
        SimpleNamespace(
            check_output=lambda cmd, **kwargs: archive.getvalue() if "archive" in cmd else pin,
            run=lambda cmd, **kwargs: commands.append((cmd[cmd.index("--suite") + 1], cmd[cmd.index("--child") + 1])),
        ),
    )
    for suite in ("request-long", "paired-replay"):
        args = SimpleNamespace(suite=suite, seconds=120, model="fixture")
        request_long.run(args, tmp_path / f"{suite}.jsonl", Mock())
        assert commands == [(suite, "stock"), (suite, "custom")]
        commands.clear()
        assert prepare.call_count == finish.call_count == int(suite == "paired-replay")
