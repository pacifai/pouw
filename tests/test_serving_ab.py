"""The serving experiment isolates flags and excludes warm-up from its report."""

import datetime as dt
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "benchmark_serving_ab", Path(__file__).resolve().parents[1] / "scripts/benchmark_serving_ab.py"
)
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


def settings(tmp_path, phase="compact"):
    return SimpleNamespace(
        phase=phase,
        repeats=None,
        loads=["saturated", "prompt-heavy"],
        out=tmp_path,
        model="/root/model",
        win=1e-9,
        prompts=200,
        seed=42,
        max_minutes=60,
        hourly_usd=None,
        candidate_buckets="1024,3072,5120,8192",
        diagnostics=False,
    )


def test_compact_plan_is_paired_with_existing_four_bucket_baseline(tmp_path):
    plan = bench.build_plan(settings(tmp_path))
    assert plan["run_count"] == 12
    assert [r["arm"] for r in plan["runs"][:6]] == ["full", "compact", "full", "compact", "compact", "full"]
    for a, b in zip(plan["runs"][::2], plan["runs"][1::2]):
        assert a["load"] == b["load"] and a["repeat"] == b["repeat"]
        differing = {key for key in a["env"] if a["env"][key] != b["env"][key]}
        assert differing == {"LABEL", "MINER_PROOF_METRICS_PATH", "MINER_COMPACT_KNOWN_WEIGHTS"}
    for r in plan["runs"]:
        assert r["env"]["PEARL_M_BUCKETS"] == "2048,4096,6144,8192"
        assert r["env"]["MINER_SKIP_PROOF_SELF_CHECK"] == "true"
        assert r["env"]["WIN"] == "1e-09"
        assert r["env"]["PEARL_COMPLETION_METRICS"] == "false"
        assert r["env"]["PEARL_KEEP_GIL_ATOMIC_POLL"] == "false"
        assert r["env"]["BENCH_FLUSH_LOGS"] == "1"


@pytest.mark.parametrize("audit", [None, {"passed": False, "errors": ["attention is unprotected"]}])
def test_full_coverage_plan_rejects_missing_or_failed_audit(tmp_path, audit):
    args = settings(tmp_path)
    args.require_full_coverage = True
    plan = bench.build_plan(args)
    assert plan["require_full_coverage"]
    result = {"label": "compact-saturated-r1-full"}
    if audit is not None:
        result["full_coverage_audit"] = audit
    with pytest.raises(RuntimeError, match="not full-coverage measurements"):
        bench.enforce_full_coverage(plan, result)
    bench.enforce_full_coverage({"require_full_coverage": False}, result)


def test_queue_factorial_and_padding_are_separate(tmp_path):
    queue = bench.build_plan(settings(tmp_path, "queue"))
    assert queue["run_count"] == 16
    assert {r["arm"] for r in queue["runs"]} == {"full", "compact", "queue", "both"}
    padding = bench.build_plan(settings(tmp_path, "padding"))
    assert padding["run_count"] == 12
    for r in padding["runs"]:
        assert r["env"]["MINER_COMPACT_KNOWN_WEIGHTS"] == "false"
        assert r["env"]["PEARL_CPU_WINNER_HANDOFF"] == "false"
        expected = "1024,3072,5120,8192" if r["arm"] == "padcandidate" else bench.BASE_BUCKETS
        assert r["env"]["PEARL_M_BUCKETS"] == expected


def test_compact_then_queue_plan_omits_padding(tmp_path):
    plan = bench.build_plan(settings(tmp_path, "compact,queue"))
    assert plan["run_count"] == 28
    assert [r["phase"] for r in plan["runs"]] == ["compact"] * 12 + ["queue"] * 16
    assert all(r["env"]["PEARL_M_BUCKETS"] == bench.BASE_BUCKETS for r in plan["runs"])
    assert all(r["arm"] in bench.ARMS for r in plan["runs"])
    assert all(r["env"]["PEARL_KEEP_GIL_ATOMIC_POLL"] == "false" for r in plan["runs"])
    assert all(r["env"]["PEARL_COMPLETION_INFLIGHT_LIMIT"] == "8" for r in plan["runs"])
    assert all(r["env"]["PEARL_WINNER_CHECK_INFLIGHT_LIMIT"] == "8" for r in plan["runs"])


def test_poll_is_a_separate_full_transport_factorial(tmp_path):
    args = settings(tmp_path, "poll")
    args.loads = ["saturated"]
    plan = bench.build_plan(args)
    assert plan["run_count"] == 8
    assert [r["arm"] for r in plan["runs"]] == [
        "full",
        "queue",
        "atomic",
        "atomic-queue",
        "atomic-queue",
        "atomic",
        "queue",
        "full",
    ]
    for run in plan["runs"]:
        assert run["env"]["MINER_COMPACT_KNOWN_WEIGHTS"] == "false"
        assert run["env"]["PEARL_KEEP_GIL_ATOMIC_POLL"] == str(run["arm"].startswith("atomic")).lower()
        assert run["env"]["PEARL_CPU_WINNER_HANDOFF"] == str("queue" in run["arm"]).lower()
        assert run["env"]["PEARL_M_BUCKETS"] == bench.BASE_BUCKETS
    args.repeats = 1
    assert bench.build_plan(args)["run_count"] == 4


def test_poll_slots_changes_only_atomic_poll_and_both_pool_limits(tmp_path):
    args = settings(tmp_path, "poll-slots")
    assert bench.build_plan(args)["run_count"] == 16
    args.loads, args.prompts = ["saturated"], 1000
    plan = bench.build_plan(args)
    assert plan["run_count"] == 8
    assert plan["estimated_minutes_after_setup"] == pytest.approx(8 * (260 + 1000 / 20) / 60)
    assert [r["arm"] for r in plan["runs"]] == [
        "full",
        "atomic",
        "slots",
        "atomic-slots",
        "atomic-slots",
        "slots",
        "atomic",
        "full",
    ]
    baseline = plan["runs"][0]["env"]
    for run in plan["runs"]:
        env = run["env"]
        assert env["MINER_COMPACT_KNOWN_WEIGHTS"] == env["PEARL_CPU_WINNER_HANDOFF"] == "false"
        assert env["PEARL_KEEP_GIL_ATOMIC_POLL"] == str(run["arm"].startswith("atomic")).lower()
        limit = "16" if "slots" in run["arm"] else "8"
        assert env["PEARL_COMPLETION_INFLIGHT_LIMIT"] == env["PEARL_WINNER_CHECK_INFLIGHT_LIMIT"] == limit
        assert env["PROMPTS"] == "1000"
        assert {key for key in env if env[key] != baseline[key]} <= {
            "LABEL",
            "MINER_PROOF_METRICS_PATH",
            "BENCH_SEED",
            "PEARL_KEEP_GIL_ATOMIC_POLL",
            "PEARL_COMPLETION_INFLIGHT_LIMIT",
            "PEARL_WINNER_CHECK_INFLIGHT_LIMIT",
        }
    args.repeats = 1
    assert bench.build_plan(args)["run_count"] == 4


def test_all_keeps_its_original_phases_and_explicitly_disables_atomic_poll(tmp_path):
    plan = bench.build_plan(settings(tmp_path, "all"))
    assert plan["run_count"] == 40
    assert {r["phase"] for r in plan["runs"]} == {"compact", "queue", "padding"}
    assert all(r["env"]["PEARL_KEEP_GIL_ATOMIC_POLL"] == "false" for r in plan["runs"])


@pytest.mark.parametrize(
    "phase,pairs",
    [
        ("poll", {("full", "queue"), ("full", "atomic"), ("queue", "atomic-queue"), ("atomic", "atomic-queue")}),
        ("poll-slots", {("full", "atomic"), ("slots", "atomic-slots"), ("full", "slots"), ("atomic", "atomic-slots")}),
    ],
)
def test_poll_reports_each_factor_with_the_other_held_fixed(tmp_path, phase, pairs):
    args = settings(tmp_path, phase)
    args.loads, args.repeats = ["saturated"], 1
    plan = bench.build_plan(args)
    results = [{"label": run["label"], "client": {"request_throughput": 10}} for run in plan["runs"]]
    effects = bench.paired_effects(plan, results)
    assert {(r["control"], r["treatment"]) for r in effects} == pairs


@pytest.mark.parametrize("extra_log,tokens", [("", None), ("GPU KV cache size: 278,960 tokens", 278960)])
def test_memory_config_does_not_treat_early_available_memory_as_actual_kv(extra_log, tokens):
    result = bench.memory_config("Available KV cache memory: 40.8 GiB\n" + extra_log)
    assert result == {
        "kv_available_before_reservation_bytes": None,
        "kv_available_after_reservation_bytes": None,
        "mining_reserved_bytes": None,
        "mining_reserved_gib_logged": None,
        "gpu_kv_cache_tokens": tokens,
    }


def test_summary_excludes_warmup_and_keeps_late_drain_proofs(tmp_path):
    for name, value in (
        ("measurement_start", 100),
        ("measurement_end", 110),
        ("drain_end", 130),
        ("serving_since", 100),
    ):
        (tmp_path / name).write_text(str(value))
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "hidden_size": 64,
                "intermediate_size": 128,
                "vocab_size": 100,
            }
        )
    )
    (tmp_path / "benchmark.json").write_text(
        json.dumps(
            {
                "duration": 8,
                "completed": 20,
                "failed": 0,
                "request_throughput": 2.5,
                "p50_ttft_ms": 12,
                "p95_ttft_ms": 20,
                "p50_e2el_ms": 30,
                "p95_e2el_ms": 60,
            }
        )
    )
    step = {"tokens": 2, "padded": 2, "reqs": 1, "pairs": 0, "graph": "NONE"}
    call = {"m": 2, "rows": 4, "n": 64, "k": 64, "outcome": "noisy"}
    accepted = {"accepted": True, "weight": "model.layers.0.self_attn.o_proj.weight", "work": 1000}
    rows = {
        "steps": [{"time": t, **step} for t in (99, 101, 111)],
        "gemm_shapes": [{"time": t, **call} for t in (99, 101, 111)],
        "verifier": [
            {"time": 99, **accepted},
            {"time": 115, **accepted},
            {"time": 116, "accepted": False, "check": "on_time"},
            {"time": 131, **accepted},
        ],
        "proof_metrics": [
            {"timestamp": 115, "encode_s": 0.001, "rpc_s": 0.03, "proof_payload_bytes": 1234},
            {"timestamp": 90, "rpc_s": 100},
        ],
    }
    for name, data in rows.items():
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
    (tmp_path / "vllm.log").write_text(
        "Available KV cache memory: 40.8 GiB\n"
        "\x1b[37mReserved 6.75 GiB for bounded Pearl mining work; "
        "KV availability 43812472730 -> 36564715418 bytes\x1b[0m\n"
        "GPU KV cache size: 278,960 tokens, Maximum concurrency for 8,192 tokens per request: 34.05x\n"
        'prefix POUW_COMPLETION {"timestamp":101,"queue_wait_s":0.2,"queue_depth":2}\n'
        'prefix POUW_COMPLETION {"timestamp":90,"queue_wait_s":100}\n'
    )
    stamp = dt.datetime.fromtimestamp(101, dt.timezone.utc).strftime("%Y/%m/%d %H:%M:%S.%f")
    (tmp_path / "gpu.csv").write_text(f"{stamp}, 0, GPU-test, 1234, 80, 300, 60, 1500\n")
    result = bench.summarize_run(tmp_path)
    assert result["client"]["p95_e2el_ms"] == 60
    assert result["coverage"]["steps"] == result["coverage"]["linear_calls_logged"] == 1
    assert result["coverage"]["padding_share"] == result["coverage"]["noisy_share"]
    assert result["proofs"]["accepted"] == result["proofs"]["late"] == 1
    assert result["proof_transport"]["rpc_s"]["median"] == 0.03
    assert result["completion"]["queue_wait_s"]["median"] == 0.2
    assert result["gpu"]["memory_used_mib"]["max"] == 1234
    assert result["memory_config"] == {
        "kv_available_before_reservation_bytes": 43812472730,
        "kv_available_after_reservation_bytes": 36564715418,
        "mining_reserved_bytes": 7247757312,
        "mining_reserved_gib_logged": 6.75,
        "gpu_kv_cache_tokens": 278960,
    }


@pytest.mark.parametrize("completion_tokens", [64, 1])
def test_logger_flush_requires_complete_small_batch(tmp_path, monkeypatch, completion_tokens):
    sleeps = []
    monkeypatch.setattr(bench.time, "sleep", sleeps.append)

    def respond(request, timeout):
        payload = json.loads(request.data)
        assert payload == {
            "model": "/root/model",
            "prompt": "Hi",
            "max_tokens": 64,
            "temperature": 0,
            "ignore_eos": True,
        }
        assert timeout == 60
        return io.StringIO(
            json.dumps({"choices": [{}], "usage": {"prompt_tokens": 2, "completion_tokens": completion_tokens}})
        )

    monkeypatch.setattr(bench.urllib.request, "urlopen", respond)
    destination = tmp_path / "flush.json"
    if completion_tokens == 64:
        bench.flush_log_buffers("/root/model", destination)
    else:
        with pytest.raises(RuntimeError, match="64 output tokens"):
            bench.flush_log_buffers("/root/model", destination)
    assert sleeps == [2.1]
    assert json.loads(destination.read_text())["usage"]["completion_tokens"] == completion_tokens


def test_gpu_csv_times_are_utc_even_on_non_utc_host(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    if hasattr(bench.time, "tzset"):
        bench.time.tzset()
    try:
        path = tmp_path / "gpu.csv"
        path.write_text("1970/01/01 00:01:41.000, 0, GPU-test, 1234, 80, 300, 60, 1500\n")
        assert bench.gpu_metrics(path, 100, 110)["memory_used_mib"]["max"] == 1234
    finally:
        monkeypatch.undo()
        if hasattr(bench.time, "tzset"):
            bench.time.tzset()


def test_paired_effects_compare_within_the_same_load_and_repeat(tmp_path):
    plan = bench.build_plan(settings(tmp_path))
    full, compact = plan["runs"][:2]
    results = [
        {"label": full["label"], "client": {"request_throughput": 10, "p95_ttft_ms": 100}},
        {"label": compact["label"], "client": {"request_throughput": 11, "p95_ttft_ms": 90}},
    ]
    effects = bench.paired_effects(plan, results)
    assert len(effects) == 1
    assert effects[0]["relative_change"]["request_throughput"] == pytest.approx(0.1)
    assert effects[0]["relative_change"]["p95_ttft_ms"] == pytest.approx(-0.1)
