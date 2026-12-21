"""The settings file: a value of the wrong type or out of range stops the verifier from starting."""

import tomllib
from dataclasses import asdict, fields
from pathlib import Path

import pytest

from pouw.cli import main
from pouw.setup.checkpoint_download import Checkpoint
from pouw.setup.protocol_settings import ProtocolSettings

CONFIG = Path(__file__).parents[1] / "pouw.toml"


def test_settings_load_with_whole_numbers_for_floats(tmp_path):
    path = tmp_path / "settings.toml"
    path.write_text("win_probability = 1e-6\nmax_job_age_s = 30\nattribute_gpus = true\n")
    settings = ProtocolSettings.load(path)
    assert (settings.win_probability, settings.max_job_age_s, settings.attribute_gpus) == (1e-6, 30, True)


@pytest.mark.parametrize(
    "line",
    [
        'attribute_gpus = "false"',
        "attribute_gpus = 0",
        "target_k = 4096.5",
        "target_k = true",
        "target_k = 0",
        "max_job_age_s = nan",
        "max_job_age_s = inf",
        "max_job_age_s = -1",
        "job_interval_s = 0",
        "weights_key_interval_s = 0",
        "tensor_parallel = 0",
        "max_hidden_share = 0",
        "max_hidden_share = 1",
        "max_hidden_share = 1e-6",
        "win_probability = 0",
        "win_probability = 2",
    ],
)
def test_wrong_type_or_range_is_an_error_that_names_the_file(tmp_path, line):
    path = tmp_path / "settings.toml"
    path.write_text(line + "\n")
    with pytest.raises(ValueError, match=f"settings.toml: {line.split()[0]}"):
        ProtocolSettings.load(path)


def test_config_file_lists_every_setting_at_its_default():
    listed = tomllib.loads(CONFIG.read_text())
    assert set(listed.pop("model")) == {f.name for f in fields(Checkpoint)}
    assert set(listed) == {f.name for f in fields(ProtocolSettings)}
    assert ProtocolSettings.load(CONFIG) == ProtocolSettings()
    assert Checkpoint.load(CONFIG) == Checkpoint()


def test_settings_command_prints_a_file_with_replaced_values_that_loads_back(tmp_path, capsys):
    main(["settings", "--settings", str(CONFIG), "--set", "win_probability=1e-6", "--set", "attribute_gpus=true"])
    path = tmp_path / "settings.toml"
    path.write_text(capsys.readouterr().out)
    expected = {**asdict(ProtocolSettings()), "win_probability": 1e-6, "attribute_gpus": True}
    assert asdict(ProtocolSettings.load(path)) == expected
    assert Checkpoint.load(path) == Checkpoint()
    main(["settings", "--settings", str(path), "--get", "attribute_gpus", "tensor_parallel", "model.repo"])
    assert capsys.readouterr().out.split() == ["true", "1", Checkpoint().repo]


def test_replaced_value_out_of_range_and_unknown_model_key_are_errors(tmp_path):
    with pytest.raises(ValueError, match="win_probability"):
        ProtocolSettings.load(CONFIG, {"win_probability": 2})
    path = tmp_path / "settings.toml"
    path.write_text('[model]\nname = "x"\n')
    with pytest.raises(ValueError, match="unknown .model. keys name"):
        Checkpoint.load(path)


def test_model_key_that_is_not_a_table_is_an_error(tmp_path):
    path = tmp_path / "settings.toml"
    path.write_text('model = "x"\n')
    with pytest.raises(ValueError, match="must be a table"):
        ProtocolSettings.load(path)
    with pytest.raises(ValueError, match="must be a table"):
        Checkpoint.load(path)


def test_replaced_value_out_of_range_names_the_replaced_key():
    with pytest.raises(ValueError, match="with win_probability replaced: win_probability"):
        ProtocolSettings.load(CONFIG, {"win_probability": 2})


def test_settings_command_refuses_an_unknown_key():
    with pytest.raises(SystemExit, match="unknown keys win_prob"):
        main(["settings", "--settings", str(CONFIG), "--get", "win_prob"])


def test_old_picks_setting_names_the_setting_that_replaced_it(tmp_path):
    path = tmp_path / "settings.toml"
    path.write_text("picks_per_commitment = 4414\n")
    with pytest.raises(ValueError, match="picks_per_commitment is now max_hidden_share"):
        ProtocolSettings.load(path)
