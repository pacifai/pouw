"""The opt-in upstream handoff releases GPU leases without losing CPU work."""

import collections
import importlib
import json
import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def plugin(tmp_path_factory):
    source = Path("/opt/upstream/miner/vllm-miner/src/vllm_miner")
    if not source.exists():
        pytest.skip("the Docker image supplies the pinned upstream plugin")
    root = tmp_path_factory.mktemp("completion-plugin")
    target = root / "miner/vllm-miner/src/vllm_miner"
    shutil.copytree(source, target)
    patch = Path(__file__).resolve().parents[1] / "patches/0008-cpu-winner-handoff.patch"
    check = subprocess.run(["git", "apply", "--check", str(patch)], cwd=root, capture_output=True)
    if check.returncode == 0:
        subprocess.run(["git", "apply", str(patch)], cwd=root, check=True)
    else:
        subprocess.run(["git", "apply", "--reverse", "--check", str(patch)], cwd=root, check=True)
    sys.path.insert(0, str(target.parent))
    try:
        yield SimpleNamespace(
            pipeline=importlib.import_module("vllm_miner.pipeline"),
            winners=importlib.import_module("vllm_miner.winners"),
            capture=importlib.import_module("vllm_miner.capture"),
            settings=importlib.import_module("vllm_miner.settings"),
            metrics=importlib.import_module("vllm_miner.completion_metrics"),
        )
    finally:
        sys.path.remove(str(target.parent))
        for name in tuple(sys.modules):
            if name == "vllm_miner" or name.startswith("vllm_miner."):
                del sys.modules[name]


@pytest.fixture
def env(plugin, monkeypatch):
    p = plugin.pipeline
    config = SimpleNamespace(
        completion_inflight_limit=1,
        winner_check_inflight_limit=1,
        cpu_winner_handoff=True,
        cpu_winner_queue_limit=1,
        completion_metrics=False,
    )
    monkeypatch.setattr(p, "runtime_settings", lambda: config)
    monkeypatch.setattr(plugin.metrics, "runtime_settings", lambda: config)
    monkeypatch.setattr(p, "_COMPLETION_LEASES", p.LeasePool("test completion"))
    monkeypatch.setattr(p, "WINNER_LEASES", p.LeasePool("test winner"))
    monkeypatch.setattr(p, "_completion_queue", queue.Queue(maxsize=256))
    monkeypatch.setattr(p, "_pending_completions_count", 0)
    monkeypatch.setattr(p, "_cpu_winner_thread", None)
    monkeypatch.setattr(p, "_cpu_winner_queue", None)
    monkeypatch.setattr(plugin.capture, "_pending_completions", collections.deque())
    monkeypatch.setattr(plugin.capture, "_admission_closed", False)
    errors = ModuleType("pearl_gemm")
    errors.HitSignalPoisonedError = type("HitSignalPoisonedError", (RuntimeError,), {})
    monkeypatch.setitem(sys.modules, "pearl_gemm", errors)
    records = []
    monkeypatch.setattr(p, "record", lambda kind, stage, **data: records.append((kind, stage, data)))
    result = SimpleNamespace(**vars(plugin), config=config, gates=[], threads=[], records=records, credits=[])
    yield result
    for gate in result.gates:
        gate.set()
    for thread in result.threads:
        thread.join(timeout=3)
        assert not thread.is_alive()
    assert p.wait_for_mining_continuations_idle(3)
    assert p._COMPLETION_LEASES.held() == p.WINNER_LEASES.held() == 0


class Event:
    def __init__(self, wait=None, error=None):
        self.wait, self.error = wait, error
        self.entered = threading.Event()

    def synchronize(self):
        self.entered.set()
        if self.wait is not None:
            assert self.wait.wait(3)
        if self.error is not None:
            raise self.error


class Signal:
    def __init__(self, hit):
        self.hit = hit
        self.taken = threading.Event()

    def take_owned_hit(self, owner=None):
        hit, self.hit = self.hit, None
        if hit is not None and hit.valid:
            hit = SimpleNamespace(**{**vars(hit), "codes": hit.codes.clone(), "scales": hit.scales.clone()})
        self.taken.set()
        return hit


def _gate(env):
    gate = threading.Event()
    env.gates.append(gate)
    return gate


def _work(env, handle, *, event=None, hit=True, moe=None):
    p = env.pipeline
    assert p._acquire_leases(SimpleNamespace(retain_winner=True)) is not None
    payload = SimpleNamespace(valid=True, codes=torch.ones(1, 8), scales=torch.ones(1, 1)) if hit else None
    callback = env.winners.WinnerCheckCallback(
        signal=Signal(payload),
        leases=p.WINNER_LEASES,
        manager=SimpleNamespace(),
        pow_key_host=None if moe is None else torch.zeros(32, dtype=torch.uint8),
        moe=moe,
    )
    callback._handle_hit = handle
    p._start_launch_completion(
        event or Event(),
        callback,
        p.WINNER_LEASES.release,
        manager=SimpleNamespace(increment_credited_hashes=env.credits.append),
        credited_hashes=17,
        holds_completion_lease=True,
    )
    return p._completion_queue.get_nowait()


def _run(env, work):
    thread = threading.Thread(target=env.pipeline._run_completion_work, args=(work,), daemon=True)
    env.threads.append(thread)
    thread.start()
    return thread


def test_handoff_settings_are_opt_in_and_bound_queue_entries(plugin, monkeypatch):
    for key in ("PEARL_CPU_WINNER_HANDOFF", "PEARL_CPU_WINNER_QUEUE_LIMIT", "PEARL_COMPLETION_METRICS"):
        monkeypatch.delenv(key, raising=False)
    settings = plugin.settings.RuntimeSettings()
    assert not settings.cpu_winner_handoff and not settings.completion_metrics
    assert settings.cpu_winner_queue_limit == 8
    for size in (0, 257):
        with pytest.raises(ValueError):
            plugin.settings.RuntimeSettings(cpu_winner_queue_limit=size)
    monkeypatch.setenv("PEARL_CPU_WINNER_HANDOFF", "true")
    assert plugin.settings.RuntimeSettings().cpu_winner_handoff


@pytest.mark.parametrize("handoff", [False, True])
def test_real_launch_admission_and_shutdown_tracking_have_separate_lifetimes(env, handoff):
    env.config.cpu_winner_handoff = handoff
    p = env.pipeline
    entered, finish = threading.Event(), _gate(env)

    def handle(hit):
        entered.set()
        assert finish.wait(3)

    work = _work(env, handle)
    thread = _run(env, work)
    assert entered.wait(3)
    assert not p.completions_idle() and not work.token.query()
    assert not p.wait_for_mining_continuations_idle(0)
    admitted = p._acquire_leases(SimpleNamespace(retain_winner=True))
    assert (admitted is not None) == handoff
    if admitted is not None:
        p.WINNER_LEASES.release()
        p._COMPLETION_LEASES.release()
        thread.join(3)
        assert not thread.is_alive()
    env.capture.close_mining_admission()
    assert not env.capture.mining_producer_admission_open()
    assert not env.capture.wait_for_mining_producers_idle(0)
    finish.set()
    assert p.wait_for_mining_continuations_idle(3)
    assert env.capture.wait_for_mining_producers_idle(3)
    assert work.token.query() and env.credits == [17]


def test_event_and_owned_copy_finish_before_either_lease_is_released(env):
    p = env.pipeline
    gpu_ready, cpu_ready, finish = _gate(env), threading.Event(), _gate(env)
    event = Event(wait=gpu_ready)
    observed = []

    def handle(hit):
        observed.append(hit.codes.clone())
        cpu_ready.set()
        assert finish.wait(3)

    work = _work(env, handle, event=event)
    original = work.callback.signal.hit.codes
    _run(env, work)
    assert event.entered.wait(3)
    assert p._COMPLETION_LEASES.held() == p.WINNER_LEASES.held() == 1
    assert not work.callback.signal.taken.is_set()
    gpu_ready.set()
    assert cpu_ready.wait(3)
    original.zero_()
    assert torch.equal(observed[0], torch.ones(1, 8))
    assert p._COMPLETION_LEASES.held() == p.WINNER_LEASES.held() == 0
    finish.set()


def test_full_cpu_queue_blocks_without_dropping_work_or_retaining_gpu_leases(env, monkeypatch):
    p = env.pipeline
    entered, finish = threading.Event(), _gate(env)
    completed = []

    def handle_first(hit):
        entered.set()
        assert finish.wait(3)
        completed.append(0)

    first = _work(env, handle_first)
    _run(env, first)
    assert entered.wait(3)
    second = _work(env, lambda hit: completed.append(1))
    second_thread = _run(env, second)
    second_thread.join(3)
    assert not second_thread.is_alive() and p._cpu_winner_queue.full()
    publishing = threading.Event()
    put = p._cpu_winner_queue.put

    def publish(item):
        publishing.set()
        put(item)

    monkeypatch.setattr(p._cpu_winner_queue, "put", publish)
    third = _work(env, lambda hit: completed.append(2))
    third_thread = _run(env, third)
    assert publishing.wait(3)
    # The owned record is waiting outside the bounded queue; neither GPU pool owns it.
    assert p._COMPLETION_LEASES.held() == p.WINNER_LEASES.held() == 0
    assert third_thread.is_alive() and not p.completions_idle()
    assert p._acquire_leases(SimpleNamespace(retain_winner=True)) is not None
    p.WINNER_LEASES.release()
    p._COMPLETION_LEASES.release()
    finish.set()
    assert p.wait_for_mining_continuations_idle(3)
    assert completed == [0, 1, 2] and env.credits == [17, 17, 17]
    assert all(work.token.query() for work in (first, second, third))


@pytest.mark.parametrize("failure", ["event", "copy", "cpu", "worker_start"])
def test_failures_release_exactly_once_and_keep_the_worker_usable(env, monkeypatch, failure):
    p = env.pipeline

    def broken(*args):
        raise RuntimeError("synthetic failure")

    work = _work(env, broken if failure == "cpu" else lambda hit: None)
    if failure == "event":
        work.event.error = RuntimeError("event failed")
    elif failure == "copy":
        monkeypatch.setattr(work.callback.signal, "take_owned_hit", broken)
    elif failure == "worker_start":
        monkeypatch.setattr(p, "_ensure_cpu_winner_worker_started", broken)
    _run(env, work)
    assert p.wait_for_mining_continuations_idle(3)
    assert work.token.query()
    assert p._COMPLETION_LEASES.held() == p.WINNER_LEASES.held() == 0
    after = _work(env, lambda hit: None)
    _run(env, after)
    assert p.wait_for_mining_continuations_idle(3) and after.token.query()


def test_no_hit_finishes_without_starting_a_cpu_worker(env):
    work = _work(env, lambda hit: pytest.fail("empty signal reached CPU validation"), hit=False)
    _run(env, work)
    assert env.pipeline.wait_for_mining_continuations_idle(3)
    assert env.pipeline._cpu_winner_thread is None and work.token.query()


def test_moe_retains_the_original_gpu_ownership_path(env):
    entered, finish = threading.Event(), _gate(env)

    def handle(hit):
        entered.set()
        assert finish.wait(3)

    work = _work(env, handle, moe=object())
    _run(env, work)
    assert entered.wait(3)
    assert env.pipeline._COMPLETION_LEASES.held() == env.pipeline.WINNER_LEASES.held() == 1
    assert env.pipeline._cpu_winner_thread is None
    finish.set()


def test_many_handoffs_preserve_every_credit_and_complete_each_token_once(env):
    completed, works = [], []
    for index in range(64):
        work = _work(env, lambda hit, index=index: completed.append(index))
        env.pipeline._run_completion_work(work)
        works.append(work)
    assert env.pipeline.wait_for_mining_continuations_idle(3)
    assert completed == list(range(64))
    assert env.credits == [17] * 64 and all(work.token.query() for work in works)
    assert any(stage == "cpu_queued" for _, stage, _ in env.records)


def test_metrics_have_wall_clock_timestamps_and_cannot_break_ownership(env, monkeypatch):
    logged = []
    env.config.completion_metrics = True
    monkeypatch.setattr(env.metrics, "_LOGGER", SimpleNamespace(info=logged.append))
    env.metrics.record("POUW_COMPLETION", "probe", completion_held=1)
    payload = json.loads(logged[0].split(" ", 1)[1])
    assert payload["timestamp"] > 1_700_000_000 and payload["completion_held"] == 1

    def broken_log(message):
        raise OSError("sink closed")

    monkeypatch.setattr(env.metrics, "_LOGGER", SimpleNamespace(info=broken_log))
    monkeypatch.setattr(env.pipeline, "record", env.metrics.record)
    work = _work(env, lambda hit: None)
    _run(env, work)
    assert env.pipeline.wait_for_mining_continuations_idle(3) and work.token.query()
