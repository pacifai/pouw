"""The settings file: a value of the wrong type or out of range stops the verifier from starting."""

import tomllib
from dataclasses import fields
from pathlib import Path

import pytest

from pouw.cli import main
from pouw.setup.checkpoint_download import Checkpoint
from pouw.setup.protocol_settings import ProtocolSettings

CONFIG = Path(__file__).parents[1] / "pouw.toml"


def test_settings_load_with_whole_numbers_for_floats(tmp_path):
    path = tmp_path / "settings.toml"
    path.write_text("max_hidden_share = 1e-3\nmax_job_age_s = 30\n")
    settings = ProtocolSettings.load(path)
    assert (settings.max_hidden_share, settings.max_job_age_s) == (1e-3, 30)


@pytest.mark.parametrize(
    "line",
    [
        'tensor_parallel = "1"',
        "tensor_parallel = 1.5",
        "tensor_parallel = true",
        "max_job_age_s = nan",
        "max_job_age_s = inf",
        "max_job_age_s = -1",
        "job_interval_s = 0",
        "weights_key_interval_s = 0",
        "tensor_parallel = 0",
        "max_hidden_share = 0",
        "max_hidden_share = 1",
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


def test_settings_command_prints_a_file_that_loads_back(tmp_path, capsys):
    path, printed = tmp_path / "settings.toml", tmp_path / "printed.toml"
    path.write_text("max_hidden_share = 1e-3\n")
    main(["settings", "--settings", str(path)])
    printed.write_text(capsys.readouterr().out)
    assert ProtocolSettings.load(printed) == ProtocolSettings(max_hidden_share=1e-3)
    assert Checkpoint.load(printed) == Checkpoint()
    main(["settings", "--settings", str(path), "--get", "tensor_parallel", "model.repo"])
    assert capsys.readouterr().out.split() == ["1", Checkpoint().repo]


def test_unknown_model_key_is_an_error(tmp_path):
    path = tmp_path / "settings.toml"
    path.write_text('[model]\nname = "x"\n')
    with pytest.raises(ValueError, match="unknown .model. keys name"):
        Checkpoint.load(path)
