"""Rental limits and cleanup tested without an account or network calls."""

import importlib.util
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def runner(monkeypatch):
    stubs = {
        "runpod": {},
        "runpod.cli": {},
        "runpod.cli.utils": {},
        "runpod.cli.utils.rp_info": {"get_pod_ssh_ip_port": None},
        "dotenv": {"load_dotenv": None},
        "fabric": {"Connection": None},
    }
    for name, attrs in stubs.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[1] / "runpod/record.py"
    spec = importlib.util.spec_from_file_location("rental_runner_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("price", [5.01, float("nan"), float("inf"), -1, "unknown", None])
def test_unacceptable_price_fails_before_any_rental(runner, price):
    runner.runpod.get_gpu = lambda gpu: {"price": {"secure": price}}
    args = SimpleNamespace(gpu="test", cloud="SECURE", max_gpu_price=5, max_hours=4, yes=True)
    with pytest.raises(SystemExit) as error:
        runner.confirm_price(args)
    assert error.value.code == 2


def test_acceptable_price_requires_no_network_mutation(runner):
    runner.runpod.get_gpu = lambda gpu: {"price": {"secure": 4.39}}
    args = SimpleNamespace(gpu="test", cloud="SECURE", max_gpu_price=5, max_hours=4, yes=True)
    runner.confirm_price(args)


@pytest.mark.parametrize("other", [[], ["--coverage"], ["--benchmark-ab", "compact"]])
def test_attention_smoke_is_an_exclusive_diagnostic_mode(runner, monkeypatch, other):
    recorded = []
    monkeypatch.setattr(runner, "load_dotenv", lambda path: None)
    monkeypatch.setattr(runner.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(runner, "record", recorded.append)
    monkeypatch.setenv("RUNPOD_API_KEY", "unit-test-placeholder")
    monkeypatch.setattr(
        sys, "argv", ["record.py", "--attention-smoke", "--max-hours", "1.5", "--max-gpu-price", "5", *other]
    )
    if other:
        with pytest.raises(SystemExit) as error:
            runner.main()
        assert error.value.code == 1 and not recorded
    else:
        runner.main()
        assert recorded[0].attention_smoke
        assert recorded[0].max_hours == 1.5 and recorded[0].max_gpu_price == 5


@pytest.mark.parametrize("exit_code", [0, 7, TimeoutError])
def test_attention_smoke_detaches_fetches_without_session_and_always_terminates(runner, monkeypatch, exit_code):
    commands, events = [], []
    conn = SimpleNamespace(
        host="test-host",
        port=22,
        close=lambda: events.append("closed"),
        run=lambda command, **kwargs: commands.append(command) or SimpleNamespace(exited=0),
    )
    monkeypatch.setattr(runner, "confirm_price", lambda args: None)
    monkeypatch.setattr(runner, "rent", lambda args: "owned-pod")
    monkeypatch.setattr(runner, "wait_for_ssh", lambda *args: conn)
    monkeypatch.setattr(runner, "ship", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "connect", lambda *args: nullcontext(conn))
    monkeypatch.setattr(runner, "fetch", lambda *args, **kwargs: events.append(("fetch", kwargs["with_session"])))
    monkeypatch.setattr(runner, "terminate", lambda pod: events.append(("terminate", pod)))

    def detached(host, port, key, command, timeout, *, label):
        assert (host, port, key) == ("test-host", 22, "unused")
        assert events == ["closed"]
        assert timeout == runner.ATTENTION_SMOKE_TIMEOUT_S and label == "Attention diagnostic"
        commands.append(command)
        if exit_code is TimeoutError:
            raise TimeoutError("diagnostic timed out")
        return exit_code

    monkeypatch.setattr(runner, "run_detached_benchmark", detached)
    args = SimpleNamespace(max_hours=1.5, key="unused", attention_smoke=True)
    if exit_code is TimeoutError:
        with pytest.raises(TimeoutError):
            runner.record(args)
    elif exit_code:
        with pytest.raises(SystemExit) as error:
            runner.record(args)
        assert error.value.code == 3
    else:
        runner.record(args)
    setup = next(c for c in commands if "setup_pod.sh" in c)
    assert "env SKIP_MODEL_DOWNLOAD=1 bash" in setup
    command = next(c for c in commands if "smoke_full_attention.py" in c)
    inner = shlex.split(command)[2]
    assert inner.startswith("mkdir -p /root/runs/attention-smoke && ")
    assert inner.endswith(" > /root/runs/attention-smoke/smoke.log 2>&1")
    tokens = shlex.split(inner.split("&& ", 1)[1].rsplit(" > ", 1)[0])
    assert tokens == [
        "env",
        "PYTHONPATH=/root/pouw/src",
        "/opt/upstream/.venv/bin/python",
        "-u",
        "/root/pouw/scripts/smoke_full_attention.py",
        "--query-tokens",
        "2",
        "--kv-tokens",
        "64",
        "--iterations",
        "2",
    ]
    assert not any("record_session.sh" in c or "benchmark_serving_ab.py" in c for c in commands)
    assert events == ["closed", ("fetch", False), ("terminate", "owned-pod")]


@pytest.mark.parametrize("setup_seconds,remaining", [(4500, 300), (4800, 0)])
def test_attention_smoke_reserves_fetch_time_within_original_deadline(runner, monkeypatch, setup_seconds, remaining):
    state = SimpleNamespace(time=0)
    events = []
    monkeypatch.setattr(runner.time, "monotonic", lambda: state.time)

    def remote(command, **kwargs):
        if "setup_pod.sh" in command:
            state.time += setup_seconds
        return SimpleNamespace(exited=0)

    conn = SimpleNamespace(host="test-host", port=22, run=remote, close=lambda: None)
    monkeypatch.setattr(runner, "confirm_price", lambda args: None)
    monkeypatch.setattr(runner, "rent", lambda args: "owned-pod")
    monkeypatch.setattr(runner, "wait_for_ssh", lambda *args: conn)
    monkeypatch.setattr(runner, "ship", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "connect", lambda *args: nullcontext(conn))
    monkeypatch.setattr(runner, "fetch", lambda *args, **kwargs: events.append(("fetch", kwargs["with_session"])))
    monkeypatch.setattr(runner, "terminate", lambda pod: events.append(("terminate", pod)))

    def detached(host, port, key, command, timeout, **kwargs):
        events.append(("diagnostic", timeout))
        return 0

    monkeypatch.setattr(runner, "run_detached_benchmark", detached)
    args = SimpleNamespace(max_hours=1.5, key="unused", attention_smoke=True)
    if remaining:
        runner.record(args)
        assert events[0] == ("diagnostic", remaining)
    else:
        with pytest.raises(SystemExit) as error:
            runner.record(args)
        assert error.value.code == 3
        assert not any(event[0] == "diagnostic" for event in events)
    assert events[-2:] == [("fetch", False), ("terminate", "owned-pod")]


def test_deadline_retries_errors_until_termination_is_confirmed(runner):
    calls, waits = [], []
    states = iter([{"status": "RUNNING"}, {"status": "RUNNING"}, None])
    runner.runpod.get_pod = lambda pod: next(states)

    def terminate(pod):
        calls.append(pod)
        if len(calls) == 1:
            raise ConnectionError("temporary failure")

    runner.runpod.terminate_pod = terminate
    cancelled = SimpleNamespace(is_set=lambda: False, wait=lambda seconds: waits.append(seconds))
    runner._deadline_terminate("owned-pod", cancelled)
    assert calls == ["owned-pod", "owned-pod"]
    assert waits == [15]


def test_cleanup_accepts_a_pod_already_removed_by_watchdog(runner):
    def gone(pod):
        raise RuntimeError("already terminated")

    runner.runpod.terminate_pod = gone
    runner.runpod.get_pod = lambda pod: None
    runner.terminate("owned-pod")


def test_remote_stop_command_has_valid_shell_syntax(runner):
    command = runner.START.format(cap_s=14400)
    subprocess.run(["bash", "-n"], input=command, text=True, check=True)
    assert "until curl -fsS --max-time 20" in command
    assert "sleep 15" in command


def test_shipping_excludes_env_files_and_the_configured_private_key(runner, monkeypatch, tmp_path):
    names = [".env", "creds.env", ".env.example", "private_key", "app.py"]
    for name in names:
        (tmp_path / name).write_text("test fixture")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "commit_id", lambda: "test-commit")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="\0".join(names).encode()))
    uploads = []
    conn = SimpleNamespace(put=lambda stream, path: uploads.append(stream.read()), run=lambda *a, **k: None)
    runner.ship(conn, excluded_paths=(tmp_path / "private_key",))
    with tarfile.open(fileobj=io.BytesIO(uploads[0]), mode="r:gz") as archive:
        assert set(archive.getnames()) == {".env.example", "app.py", ".commit"}


@pytest.mark.parametrize("fetch_fails", [False, True])
def test_setup_failure_fetches_logs_before_terminating_even_if_fetch_fails(runner, monkeypatch, fetch_fails):
    events = []
    conn = SimpleNamespace(
        host="test-host",
        port=22,
        run=lambda command, **kw: SimpleNamespace(exited=int("setup_pod.sh" in command)),
    )
    monkeypatch.setattr(runner, "confirm_price", lambda args: None)
    monkeypatch.setattr(runner, "rent", lambda args: "owned-pod")
    monkeypatch.setattr(runner, "wait_for_ssh", lambda *args: conn)
    monkeypatch.setattr(runner, "ship", lambda *args, **kw: None)
    monkeypatch.setattr(runner, "connect", lambda *args: nullcontext(conn))
    monkeypatch.setattr(runner, "terminate", lambda pod: events.append(("terminate", pod)))

    def fetch(*args, **kwargs):
        events.append(("fetch", kwargs["with_session"]))
        if fetch_fails:
            raise ConnectionError("temporary download failure")

    monkeypatch.setattr(runner, "fetch", fetch)
    args = SimpleNamespace(max_hours=4, key="unused", coverage=False, benchmark_ab="compact,queue")
    with pytest.raises(ConnectionError if fetch_fails else SystemExit):
        runner.record(args)
    assert events == [("fetch", False), ("terminate", "owned-pod")]


@pytest.mark.parametrize(
    "phase,repeats,loads,prompts,exit_code",
    [
        ("poll", None, None, 200, 0),
        ("poll", 2, ["saturated"], 1000, 0),
        ("poll-slots", 2, ["saturated"], 1000, 0),
        ("poll-slots", 2, ["saturated"], 1000, 7),
    ],
)
def test_benchmark_options_are_forwarded_only_when_requested(
    runner, monkeypatch, phase, repeats, loads, prompts, exit_code
):
    commands, terminated = [], []
    closed = []

    def remote(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(exited=0)

    conn = SimpleNamespace(host="test-host", port=22, run=remote, close=lambda: closed.append(True))
    monkeypatch.setattr(runner, "confirm_price", lambda args: None)
    monkeypatch.setattr(runner, "rent", lambda args: "owned-pod")
    monkeypatch.setattr(runner, "wait_for_ssh", lambda *args: conn)
    monkeypatch.setattr(runner, "ship", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "fetch", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "terminate", terminated.append)
    monkeypatch.setattr(runner, "connect", lambda *args: nullcontext(conn))

    def detached(host, port, key, command, timeout):
        assert (host, port, key) == ("test-host", 22, "unused")
        assert closed == [True]
        assert timeout == 20 * 60 + 120
        commands.append(command)
        return exit_code

    monkeypatch.setattr(runner, "run_detached_benchmark", detached)
    args = SimpleNamespace(
        max_hours=4,
        key="unused",
        coverage=False,
        benchmark_ab=phase,
        ab_max_minutes=20,
        ab_win=2e-8,
        ab_prompts=prompts,
        ab_repeats=repeats,
        ab_loads=loads,
    )
    if exit_code:
        with pytest.raises(SystemExit) as error:
            runner.record(args)
        assert error.value.code == 3
    else:
        runner.record(args)
    command = next(c for c in commands if "benchmark_serving_ab.py" in c)
    assert not any("SKIP_MODEL_DOWNLOAD" in c for c in commands)
    tokens = shlex.split(command)
    assert tokens[tokens.index("--phase") + 1] == phase
    assert tokens[tokens.index("--win") + 1] == "2e-08"
    assert tokens[tokens.index("--prompts") + 1] == str(prompts)
    if repeats is None:
        assert "--repeats" not in tokens and "--loads" not in tokens
    else:
        assert tokens[tokens.index("--repeats") + 1] == "2"
        assert tokens[tokens.index("--loads") + 1 :] == ["saturated"]
    assert terminated == ["owned-pod"]


@pytest.mark.parametrize("repeats", ["2", "0", "-1"])
@pytest.mark.parametrize("phase", ["poll", "poll-slots"])
def test_poll_cli_validates_repeats_before_recording(runner, monkeypatch, repeats, phase):
    recorded = []
    monkeypatch.setattr(runner, "load_dotenv", lambda path: None)
    monkeypatch.setattr(runner.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(runner, "record", recorded.append)
    monkeypatch.setenv("RUNPOD_API_KEY", "unit-test-placeholder")
    monkeypatch.setattr(
        sys, "argv", ["record.py", "--benchmark-ab", phase, "--ab-repeats", repeats, "--ab-loads", "saturated"]
    )
    if repeats == "2":
        runner.main()
        assert recorded[0].benchmark_ab == phase
        assert recorded[0].ab_repeats == 2
        assert recorded[0].ab_loads == ["saturated"]
        assert recorded[0].ab_prompts == 200
    else:
        with pytest.raises(SystemExit) as error:
            runner.main()
        assert error.value.code == 1
        assert recorded == []


@pytest.mark.parametrize("prompts", ["1000", "0", "-1"])
def test_prompt_count_is_validated_before_recording(runner, monkeypatch, prompts):
    recorded = []
    monkeypatch.setattr(runner, "load_dotenv", lambda path: None)
    monkeypatch.setattr(runner.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(runner, "record", recorded.append)
    monkeypatch.setenv("RUNPOD_API_KEY", "unit-test-placeholder")
    monkeypatch.setattr(sys, "argv", ["record.py", "--benchmark-ab", "poll", "--ab-prompts", prompts])
    if prompts == "1000":
        runner.main()
        assert recorded[0].ab_prompts == 1000
    else:
        with pytest.raises(SystemExit) as error:
            runner.main()
        assert error.value.code == 1
        assert recorded == []


def test_connections_bound_authentication_and_channel_opening(runner, monkeypatch):
    captured = {}
    monkeypatch.setattr(runner, "Connection", lambda host, **kwargs: captured.update(host=host, **kwargs))
    runner.connect("test-host", 22, "test-key")
    assert captured["connect_timeout"] == 15
    assert captured["connect_kwargs"]["banner_timeout"] == 15
    assert captured["connect_kwargs"]["auth_timeout"] == 15
    assert captured["connect_kwargs"]["channel_timeout"] == runner.SSH_COMMAND_TIMEOUT_S


@pytest.mark.parametrize("exit_code", [0, 7])
def test_detached_wrapper_records_real_exit_code_atomically(runner, tmp_path, exit_code):
    status, pid = tmp_path / "status file.json", tmp_path / "pid file"
    command = shlex.join(["bash", "-c", f"exit {exit_code}"])
    result = subprocess.run(["bash"], input=runner.benchmark_wrapper(command, str(status), str(pid)), text=True)
    assert result.returncode == exit_code
    assert json.loads(status.read_text()) == {"exit_code": exit_code}
    assert not Path(str(status) + ".tmp").exists()
    assert not Path(str(pid) + ".tmp").exists()
    assert int(pid.read_text()) > 0


@pytest.fixture
def detached_remote(runner, monkeypatch):
    state = SimpleNamespace(
        time=0, replies=[], connections=[], uploads=[], launches=[], probes=[], lost_launch_reply=False
    )
    monkeypatch.setattr(runner.time, "monotonic", lambda: state.time)
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: setattr(state, "time", state.time + seconds))
    monkeypatch.setattr(runner.secrets, "token_hex", lambda length: "fixture")

    class Remote:
        def __init__(self):
            self.closed = False
            state.connections.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def sftp(self):
            return SimpleNamespace(get_channel=lambda: SimpleNamespace(settimeout=lambda timeout: None))

        def put(self, stream, path):
            state.uploads.append((path, stream.read()))

        def run(self, command, *, hide, timeout):
            assert hide and 0 < timeout <= runner.SSH_COMMAND_TIMEOUT_S
            if command.startswith("nohup setsid"):
                state.launches.append(command)
                assert "> /root/runs-ab.log 2>&1 < /dev/null &" in command
                if state.lost_launch_reply:
                    raise ConnectionError("reply lost after launch")
                return SimpleNamespace(stdout="")
            state.probes.append(command)
            reply = state.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return SimpleNamespace(stdout=json.dumps(reply))

    monkeypatch.setattr(runner, "connect", lambda *args: Remote())
    return state


@pytest.mark.parametrize("exit_code", [0, 7])
@pytest.mark.parametrize("lost_launch_reply", [False, True])
def test_detached_poll_reconnects_without_relaunching(runner, detached_remote, exit_code, lost_launch_reply):
    state = detached_remote
    state.lost_launch_reply = lost_launch_reply
    state.replies = [ConnectionError("temporary disconnect"), {"running": True}, {"exit_code": exit_code}]
    assert runner.run_detached_benchmark("host", 22, "key", "true", 60) == exit_code
    assert len(state.launches) == len(state.uploads) == 1
    assert len(state.connections) == 4
    assert all(connection.closed for connection in state.connections)
    assert state.time == 30


@pytest.mark.parametrize(
    "reply,timeout,match",
    [
        ({"running": False}, 30, "disappeared"),
        ({"starting": True}, 90, "did not start"),
        ({"exit_code": True}, 30, "invalid detached benchmark exit status"),
    ],
)
def test_detached_poll_rejects_missing_or_invalid_completion(runner, detached_remote, reply, timeout, match):
    detached_remote.replies = [reply] * 8
    with pytest.raises((RuntimeError, ValueError), match=match):
        runner.run_detached_benchmark("host", 22, "key", "true", timeout)


def test_detached_poll_preserves_time_budget(runner, detached_remote):
    detached_remote.replies = [{"running": True}]
    with pytest.raises(TimeoutError, match="time budget"):
        runner.run_detached_benchmark("host", 22, "key", "true", 10)
    assert detached_remote.time == 10
    assert len(detached_remote.launches) == 1


def test_rendered_status_probe_reports_start_running_exit_and_disappearance(runner, detached_remote, tmp_path):
    detached_remote.replies = [{"exit_code": 0}]
    runner.run_detached_benchmark("host", 22, "key", "true", 10)
    command = detached_remote.probes[0].replace("/root/runs/benchmark-ab-fixture", str(tmp_path / "fixture"))

    def probe():
        result = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=True)
        return json.loads(result.stdout)

    assert probe() == {"starting": True}
    pid, status = tmp_path / "fixture.pid", tmp_path / "fixture.json"
    pid.write_text(str(os.getpid()))
    assert probe() == {"running": True}
    status.write_text('{"exit_code":7}')
    assert probe() == {"exit_code": 7}
    status.unlink()
    pid.write_text("999999999")
    assert probe() == {"running": False}
    publish_on_exit = f"kill() {{ printf '%s' '{{\"exit_code\":0}}' > {shlex.quote(str(status))}; return 1; }}; "
    result = subprocess.run(["bash", "-c", publish_on_exit + command], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == {"exit_code": 0}


def test_fetch_bounds_tar_and_sftp_and_extracts_logs(runner, monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as stream:
        info = tarfile.TarInfo("runs/test.log")
        info.size = 3
        stream.addfile(info, io.BytesIO(b"log"))
    timeouts = []

    def remote(command, *, hide, timeout):
        assert "tar czf" in command and hide
        timeouts.append(("tar", timeout))

    conn = SimpleNamespace(
        run=remote,
        sftp=lambda: SimpleNamespace(
            get_channel=lambda: SimpleNamespace(settimeout=lambda timeout: timeouts.append(("sftp", timeout)))
        ),
        get=lambda source, destination: Path(destination).write_bytes(archive.getvalue()),
    )
    assert runner.fetch(conn, "fixture", with_session=False) is None
    assert timeouts == [("tar", runner.FETCH_TAR_TIMEOUT_S), ("sftp", runner.SFTP_TIMEOUT_S)]
    assert (tmp_path / "runs/fixture/runs/test.log").read_text() == "log"
    assert not (tmp_path / "runs/fixture/runs.tar.gz").exists()
