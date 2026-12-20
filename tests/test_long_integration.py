"""The long benchmark entry point can be exercised without a GPU or a model."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from packed_attention import full_run
from packed_attention.full_policy import Policy


def test_offline_plan(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-B", "-S", "-m", "packed_attention.full_run", "--plan", "--out", str(tmp_path / "run")]
    full = json.loads(subprocess.check_output(command, cwd=repo))
    assert full["policy"] == Policy().as_dict()
    assert set(full["stages"]) == {"smoke", "long"}
    assert full["stages"]["long"]["total"]["scheduled_macs"] == 1_823_609_827_885_056
    assert full["stages"]["long"]["decode"]["selected_output_fraction"] == 1
    policy = Policy.parse("dense,head", "none", "bf16-shadow")
    partial = json.loads(subprocess.check_output(command + policy.argv(), cwd=repo))
    assert partial["policy"] == policy.as_dict()
    long = partial["stages"]["long"]
    assert long["prefill"]["selected_fraction"] == pytest.approx(0.8666536228374667)
    assert long["decode"]["selected_macs"] == 0 and long["total"]["selected_output_fraction"] == 0
    assert long["total"]["selected_macs"] == long["prefill"]["selected_macs"]
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("bad", [[], ["--seconds=nan"], ["--seconds=0"], ["--seconds=inf"]])
def test_prepared_host_budget_is_explicit(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(sys, "argv", ["full_run", "--model", "fixture", "--out", str(tmp_path / "run"), *bad])
    with pytest.raises(SystemExit) as error:
        full_run.main()
    assert error.value.code == 2 and not (tmp_path / "run").exists()


def test_retry_scoped_by_output_policy_and_stage(tmp_path, monkeypatch):
    policy = Policy.parse("dense", "qk")
    calls = []

    def child(cmd, *, check):
        assert check and cmd[-3:] == policy.argv()
        name = cmd[cmd.index("--child") + 1]
        calls.append(name)
        batch, length, outputs = full_run.GEOMETRY[name]
        row = dict(mode=name, batch=batch, length=length, outputs=outputs, policy=policy.as_dict())
        path = Path(cmd[cmd.index("--out") + 1])
        path.write_text("".join(json.dumps(dict(row, event=e)) + "\n" for e in ("start", "complete")))

    monkeypatch.setenv("PATH", os.environ["PATH"])
    monkeypatch.setattr(full_run.subprocess, "run", child)

    def run(folder, *extra):
        cmd = ["full_run", "--model=fixture", "--seconds=600", "--out", str(tmp_path / folder)]
        monkeypatch.setattr(sys, "argv", cmd + policy.argv() + list(extra))
        full_run.main()

    run("first", "--smoke-only")
    assert calls == ["smoke"]
    run("first")
    assert calls == ["smoke", "long"]
    run("second", "--smoke-only")
    assert calls == ["smoke", "long", "smoke"]
    policy = Policy.parse("head", "none", "bf16-shadow")
    run("second", "--smoke-only")
    assert calls == ["smoke", "long", "smoke", "smoke"]
    for ledger in (tmp_path / "second").glob("*.jsonl"):
        ledger.write_text('{"event":"aborted"}')
    with pytest.raises(RuntimeError, match="incomplete stage marker"):
        run("second", "--smoke-only")
    assert len(calls) == 4
