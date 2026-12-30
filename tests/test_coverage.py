import json

import pytest

from pouw.coverage import Model, RunCoverage

CONFIG = {
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "vocab_size": 100,
}


def write_run(tmp_path, steps):
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    (tmp_path / "serving_since").write_text("100")
    (tmp_path / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
    return tmp_path


def step(t, tokens, reqs=1, pairs=0, graph="FULL", noisy=()):
    launches = [{"n": n, "k": k, "experts": 0, "rows": rows, "launches": count} for n, k, rows, count in noisy]
    return {
        "time": t,
        "tokens": tokens,
        "padded": tokens,
        "reqs": reqs,
        "decode_reqs": 0,
        "pairs": pairs,
        "graph": graph,
        "noisy": launches,
    }


def test_model_counts_every_layer_of_each_linear_op(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    model = Model.from_config(tmp_path / "config.json")
    assert model.nk("qkv_proj") == (128, 64)
    assert model.per_token("qkv_proj") == 2 * 128 * 64


def test_work_is_split_by_what_each_forward_pass_ran_noisy(tmp_path):
    big, small, bucket = 1536, 16, 2048
    qkv, o, gate_up, down = (128, 64), (64, 64), (256, 64), (64, 128)
    run = write_run(
        tmp_path,
        [
            step(50, big, noisy=[(*qkv, bucket, 2)]),
            # Two layers: every multiplication noisy but one qkv_proj and both down_proj.
            step(
                101,
                big,
                reqs=2,
                pairs=10,
                graph="PIECEWISE",
                noisy=[(*qkv, bucket, 1), (*o, bucket, 2), (*gate_up, bucket, 2)],
            ),
            step(102, small),
            step(104, small, graph="NONE"),
        ],
    )
    r = RunCoverage(run).report()
    total = r["macs"]
    ops = r["ops"]
    tokens = big + 2 * small
    assert ops["qkv_proj"]["macs"] == tokens * 2 * 128 * 64
    assert ops["qkv_proj"]["noisy_share"] * total == pytest.approx(big * 128 * 64)
    assert ops["qkv_proj"]["padding_share"] * total == pytest.approx((bucket - big) * 128 * 64)
    assert ops["qkv_proj"]["uncovered_share"]["plain_in_graph"] * total == pytest.approx((big + 2 * small) * 128 * 64)
    assert ops["qkv_proj"]["uncovered_share"]["no_graph"] * total == pytest.approx(2 * small * 128 * 64)
    assert ops["o_proj"]["noisy_share"] * total == pytest.approx(2 * big * 64 * 64)
    assert ops["down_proj"]["noisy_share"] == 0
    assert ops["down_proj"]["macs"] == tokens * 2 * down[0] * down[1]
    assert ops["lm_head"]["macs"] == (2 + 1 + 1) * 100 * 64
    assert ops["lm_head"]["uncovered_share"] == {"skipped_layer": ops["lm_head"]["share"]}
    assert ops["attention"]["macs"] == 10 * 2 * 4 * 16 * 2
    assert r["noisy_launches"] == 5 and r["steps_by_graph_mode"] == {"PIECEWISE": 1, "FULL": 1, "NONE": 1}
    assert r["seconds"] == 3 and r["noisy_per_s"] == pytest.approx(r["noisy_share"] * total / 3)
    assert sum(r["uncovered_share"].values()) + r["noisy_share"] == pytest.approx(1)
    table = RunCoverage.table(r)
    assert "plain_in_graph" in table and "over 3 s" in table


def test_output_layer_is_covered_by_the_requests_it_ran_noisy(tmp_path):
    head = (100, 64)
    run = write_run(
        tmp_path,
        [
            # One row for each request, filled up to 64, also when the pass itself ran outside a graph.
            step(101, 1000, reqs=5, noisy=[(*head, 64, 1)]),
            step(102, 5, reqs=5, graph="NONE", noisy=[(*head, 64, 1)]),
            step(103, 5, reqs=5),
        ],
    )
    r = RunCoverage(run).report()
    op, total = r["ops"]["lm_head"], r["macs"]
    assert op["macs"] == 15 * 100 * 64
    assert op["noisy_share"] * total == pytest.approx(10 * 100 * 64)
    assert op["padding_share"] * total == pytest.approx(2 * 59 * 100 * 64)
    assert op["uncovered_share"]["skipped_layer"] * total == pytest.approx(5 * 100 * 64)
