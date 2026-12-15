import json

import pytest

from pouw.record.coverage import Model, RunCoverage

CONFIG = {
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "vocab_size": 100,
}


def write_run(tmp_path, steps, gemms, verdicts, vllm_log=""):
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    (tmp_path / "serving_since").write_text("100")
    (tmp_path / "vllm.log").write_text(vllm_log)
    for name, rows in [("steps", steps), ("gemm_shapes", gemms), ("verifier", verdicts)]:
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def step(t, tokens, reqs=1, pairs=0, graph="NONE"):
    return {
        "time": t,
        "tokens": tokens,
        "padded": tokens,
        "reqs": reqs,
        "decode_reqs": 0,
        "pairs": pairs,
        "graph": graph,
    }


def call(t, m, n, outcome="noisy", rows=None):
    return {"time": t, "m": m, "rows": rows or m, "n": n, "k": 64, "outcome": outcome}


def test_model_counts_every_layer_of_each_linear_op(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    model = Model.from_config(tmp_path / "config.json")
    assert model.nk("qkv_proj") == (128, 64)
    assert model.per_token("qkv_proj") == 2 * 128 * 64


def test_work_is_split_by_the_plugins_reasons(tmp_path):
    big, small, bucket = 1536, 16, 2048
    run = write_run(
        tmp_path,
        steps=[step(50, big), step(101, big, reqs=2, pairs=10), step(102, small), step(104, small, graph="FULL")],
        gemms=[
            # The big pass: o_proj noisy in both layers, qkv_proj noisy in one and refused in the other.
            call(101, big, 64, rows=bucket),
            call(101, big, 64, rows=bucket),
            call(101, big, 128, rows=bucket),
            call(101, big, 128, "admission_closed"),
            call(101, big, 256, rows=bucket),
            # The small eager pass, with one o_proj call missing from the log.
            call(102, small, 64, "small_batch"),
            call(102, small, 128, "small_batch"),
            call(102, small, 128, "small_batch"),
        ],
        verdicts=[
            {"time": 101, "accepted": True, "weight": "model.layers.0.mlp.gate_up_proj.weight", "work": 1000},
            {"time": 99, "accepted": True, "weight": "model.layers.0.mlp.gate_up_proj.weight", "work": 1000},
            {"time": 101, "accepted": False, "check": "on_time", "weight": None, "work": 0},
        ],
        vllm_log="FP8 proof handed to the gateway\n" * 3 + "winner was not jackpot-admissible\n",
    )
    r = RunCoverage(run).report()
    total = r["macs"]
    qkv, o = r["ops"]["qkv_proj"], r["ops"]["o_proj"]
    assert qkv["macs"] == (big + 2 * small) * 2 * 128 * 64
    assert qkv["noisy_share"] * total == big * 128 * 64
    assert qkv["padding_share"] * total == (bucket - big) * 128 * 64
    assert qkv["uncovered_share"]["admission_closed"] * total == big * 128 * 64
    assert qkv["uncovered_share"]["small_batch"] * total == 2 * small * 128 * 64
    assert qkv["uncovered_share"]["cuda_graph"] * total == 2 * small * 128 * 64
    assert "unlogged" not in qkv["uncovered_share"]
    assert o["noisy_share"] * total == 2 * big * 64 * 64
    assert o["uncovered_share"]["unlogged"] * total == small * 64 * 64
    assert r["ops"]["gate_up_proj"]["proven_share"] * total == 1000
    assert r["ops"]["gate_up_proj"]["proofs"] == 1
    assert r["ops"]["lm_head"]["macs"] == (2 + 1 + 1) * 100 * 64
    assert r["ops"]["lm_head"]["uncovered_share"] == {"format": r["ops"]["lm_head"]["share"]}
    assert r["ops"]["attention"]["macs"] == 10 * 2 * 4 * 16 * 2
    assert r["rejected_by_check"] == {"on_time": 1}
    assert r["winners"] == {"sent": 3, "dropped_by_acceptance_rule": 1, "stale": 0}
    assert r["seconds"] == 3 and r["proven_per_s"] == 1000 / 3
    assert sum(r["uncovered_share"].values()) + r["noisy_share"] == pytest.approx(1)
    table = RunCoverage.table(r)
    assert "admission_closed" in table and "winning tiles: 3 sent, 1 dropped by acceptance rule, 0 stale" in table


def _all_linears(model, tokens):
    return [
        {
            "time": 101,
            "m": tokens,
            "rows": tokens,
            "n": model.nk(op)[0],
            "k": model.nk(op)[1],
            "outcome": "noisy",
            "layer": f"model.layers.{layer}.{'self_attn' if op in ('qkv_proj', 'o_proj') else 'mlp'}.{op}",
        }
        for layer in range(model.layers)
        for op in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
    ]


def test_head_is_counted_but_complete_linears_cannot_hide_unprotected_attention(tmp_path):
    run = write_run(tmp_path, [step(101, 4, pairs=10)], [], [])
    model = Model.from_config(run / "config.json")
    gemms = _all_linears(model, 4)
    gemms.append({"time": 101, "m": 1, "rows": 64, "n": 100, "k": 64, "outcome": "noisy", "layer": "lm_head"})
    write_run(tmp_path, [step(101, 4, pairs=10)], gemms, [])
    report = RunCoverage(run).report()
    assert not report["ops"]["lm_head"]["uncovered_share"]
    assert report["ops"]["lm_head"]["padding_share"] * report["macs"] == pytest.approx(63 * 100 * 64)
    audit = report["full_coverage_audit"]
    assert not audit["passed"]
    assert audit["errors"] and all(error.startswith("attention:") for error in audit["errors"])


def test_full_coverage_rejects_duplicate_or_mislabeled_operation_records(tmp_path):
    run = write_run(tmp_path, [step(101, 4, pairs=10)], [], [])
    model = Model.from_config(run / "config.json")
    gemms = _all_linears(model, 4)
    gemms += [gemms[0].copy(), {**gemms[0], "layer": "lm_head"}]
    write_run(tmp_path, [step(101, 4, pairs=10)], gemms, [])
    errors = RunCoverage(run).full_coverage_audit()["errors"]
    assert any("qkv_proj:" in error and "required" in error for error in errors)
    assert any("unknown or mismatched" in error for error in errors)


def test_full_coverage_rejects_empty_logs(tmp_path):
    report = RunCoverage(write_run(tmp_path, [], [], [])).report()
    assert not report["full_coverage_audit"]["passed"]
    assert "empty modeled workload" in report["full_coverage_audit"]["errors"]


def test_same_shape_duplicate_cannot_replace_another_layers_missing_call(tmp_path):
    run = write_run(tmp_path, [step(101, 4, pairs=10)], [], [])
    gemms = _all_linears(Model.from_config(run / "config.json"), 4)
    gemms[4] = gemms[0].copy()
    write_run(tmp_path, [step(101, 4, pairs=10)], gemms, [])
    report = RunCoverage(run).report()
    assert not report["ops"]["qkv_proj"]["uncovered_share"]
    assert not report["full_coverage_audit"]["passed"]
    errors = report["full_coverage_audit"]["errors"]
    assert any("model.layers.1.self_attn.qkv_proj: 0 logged rows" in error for error in errors)
    assert any("model.layers.0.self_attn.qkv_proj: 8 logged rows" in error for error in errors)
