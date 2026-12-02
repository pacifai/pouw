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
    "quantization_config": {
        "config_groups": {
            "fp8": {"weights": {"num_bits": 8, "type": "float"}, "targets": ["re:.*down_proj$"]},
            "int7": {
                "weights": {"num_bits": 7, "type": "int"},
                "targets": ["re:.*o_proj$", "re:.*gate_proj$", r"re:model\.layers\.1\.self_attn\.[qkv]_proj$"],
            },
        }
    },
}


def write_run(tmp_path, steps, gemms, verdicts):
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    (tmp_path / "serving_since").write_text("100")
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


def test_model_reads_which_layers_are_int7(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    model = Model.from_config(tmp_path / "config.json")
    assert model.int7 == {
        "qkv_proj": {1},
        "o_proj": {0, 1},
        "gate_up_proj": {0, 1},
        "down_proj": set(),
    }
    assert model.nk("qkv_proj") == (128, 64)
    assert model.per_token("qkv_proj") == (128 * 64, 128 * 64)


def test_work_is_split_by_reason(tmp_path):
    big, small = 2048, 16
    run = write_run(
        tmp_path,
        steps=[step(50, big), step(101, big, reqs=2, pairs=10), step(102, small), step(103, small, graph="FULL")],
        gemms=[
            {"time": 101, "m": big, "n": 64, "k": 64, "noisy": True},
            {"time": 101, "m": big, "n": 64, "k": 64, "noisy": True},
            {"time": 101, "m": big, "n": 256, "k": 64, "noisy": True},
            {"time": 101, "m": big, "n": 256, "k": 64, "noisy": True},
            {"time": 101, "m": big, "n": 128, "k": 64, "noisy": False},
            {"time": 102, "m": small, "n": 64, "k": 64, "noisy": False},
        ],
        verdicts=[
            {"time": 101, "accepted": True, "weight": "model.layers.0.mlp.gate_up_proj.weight", "work": 1000},
            {"time": 99, "accepted": True, "weight": "model.layers.0.mlp.gate_up_proj.weight", "work": 1000},
            {"time": 101, "accepted": False, "check": "on_time", "weight": None, "work": 0},
        ],
    )
    r = RunCoverage(run).report()
    qkv = r["ops"]["qkv_proj"]
    assert qkv["macs"] == (big + 2 * small) * 2 * 128 * 64
    assert qkv["uncovered_share"]["other"] * r["macs"] == big * 128 * 64
    assert qkv["uncovered_share"]["small_batch"] * r["macs"] == small * 128 * 64
    assert qkv["uncovered_share"]["cuda_graph"] * r["macs"] == small * 128 * 64
    assert r["ops"]["o_proj"]["noisy_share"] * r["macs"] == 2 * big * 64 * 64
    assert r["ops"]["gate_up_proj"]["proven_share"] * r["macs"] == 1000
    assert r["ops"]["gate_up_proj"]["proofs"] == 1
    assert r["ops"]["lm_head"]["macs"] == (2 + 1 + 1) * 100 * 64
    assert r["ops"]["attention"]["macs"] == 10 * 2 * 4 * 16 * 2
    assert r["rejected_by_check"] == {"on_time": 1}
    assert sum(r["uncovered_share"].values()) + r["noisy_share"] == pytest.approx(1)
