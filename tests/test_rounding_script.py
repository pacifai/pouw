"""The counts of scripts/rounding_test.py, on what a GPU would leave behind, computed here on the CPU."""

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest
from test_gpu_script import ROWS, after_a_pass, script  # noqa: F401

from pouw.prover import FILTERED_HASH

SCRIPTS = Path(__file__).parent.parent / "scripts"


@pytest.fixture
def rounding(monkeypatch, script):  # noqa: F811
    monkeypatch.setitem(sys.modules, "gpu_test", script)
    spec = importlib.util.spec_from_file_location("rounding_test", SCRIPTS / "rounding_test.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def check(rounding, after_a_pass, tmp_path):  # noqa: F811
    check = rounding.RoundingCheck(tmp_path, after_a_pass.issuer, time.time() + 600)
    check.declare((0, 31))
    assert check.matrices.keys() == after_a_pass.check.weights.matrices.keys()
    return check


def test_each_outcome_is_told_apart(rounding):
    own, other = b"a" * 32, b"b" * 32
    assert rounding.outcome(own, [own]) == rounding.SAME
    assert rounding.outcome(own, [own, other]) == rounding.SAME
    assert rounding.outcome(own, [other, own]) == rounding.SECOND
    assert rounding.outcome(own, [other]) == rounding.NEITHER
    assert rounding.outcome(own, [other, other]) == rounding.NEITHER
    assert rounding.outcome(FILTERED_HASH, [None]) == rounding.FILTERED
    assert rounding.outcome(FILTERED_HASH, [other, None]) == rounding.SECOND
    assert rounding.outcome(FILTERED_HASH, [other]) == rounding.NEITHER
    assert rounding.outcome(own, [None]) == rounding.FILTERED_THERE


def test_the_tiles_hold_every_row_of_both_matrices(rounding):
    for rows, columns in ((3, 8), (8, 3), (1, 1)):
        tiles = rounding.tiles_that_hold_every_row(rows, columns)
        assert {row for row, _ in tiles} == set(range(rows))
        assert {column for _, column in tiles} == set(range(columns))
        assert len(tiles) == max(rows, columns)


def test_honest_tiles_are_all_explained(rounding, check, after_a_pass, tmp_path):  # noqa: F811
    step, _ = after_a_pass.multiply(after_a_pass.issuer.issue(1000.0))
    check.run(step)
    lines = rounding.write(tmp_path, check)
    assert check.problems == [] and check.unexplained == []
    assert set(check.counts) == {"qkv_proj", "o_proj", "gate_up_proj", "down_proj", "lm_head"}
    assert lines[-1].startswith("EXPLAINED") and "0 of" not in lines[-1]
    rows = sum(matrix.shape[0] for matrix in check.matrices.values())
    assert any(line.endswith(f"and {rows:,} different rows of weights") for line in lines)


def test_a_wrong_hash_is_unexplained_and_kept_whole(rounding, check, after_a_pass, tmp_path):  # noqa: F811
    keys = after_a_pass.issuer.issue(1000.0)
    step, kept = after_a_pass.multiply(keys)
    kept["lm_head.weight"].digests.fill_(1)
    kept["model.layers.0.self_attn.o_proj.weight"].root_codes.fill_(1)
    check.run(step)
    lines = rounding.write(tmp_path, check)
    wrong = check.counts["lm_head"][rounding.NEITHER]
    assert wrong and lines[-1].startswith(f"UNEXPLAINED: {wrong} of")
    assert all(counts[rounding.NEITHER] == 0 for kind, counts in check.counts.items() if kind != "lm_head")
    assert any("Merkle roots" in line for line in lines)
    first = json.loads((tmp_path / "unexplained.json").read_text())[0]
    assert first["matrix"] == "lm_head.weight" and first["gpu"] == "01" * 32 and first["opened_tile"]


def test_padding_is_left_out_and_the_time_limit_holds(rounding, check, after_a_pass):  # noqa: F811
    step, _ = after_a_pass.multiply(after_a_pass.issuer.issue(1000.0), real=3)
    check.run(step)
    assert set(check.rows_of_activations.values()) == {3, 6}
    assert 3 < ROWS
    check.deadline, before = time.time() - 1, dict(check.counts["lm_head"])
    check.run(step)
    assert dict(check.counts["lm_head"]) == before
