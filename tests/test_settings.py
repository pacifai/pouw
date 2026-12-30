"""The config file: a mistyped or impossible value stops a command from starting."""

import tomllib
from dataclasses import fields
from pathlib import Path

import pytest

from pouw.cli import main
from pouw.setup.checkpoint_download import Checkpoint
from pouw.setup.settings import GPU_TYPES, Settings
from pouw.upstream import GpuType

CONFIG = Path(__file__).parents[1] / "pouw.toml"


@pytest.fixture
def config(tmp_path):
    """Writes a config file, and returns its path."""

    def write(text):
        path = tmp_path / "settings.toml"
        path.write_text(text + "\n")
        return path

    return write


def test_settings_load_with_whole_numbers_for_floats(config):
    settings = Settings.load(config("proven_share = 0.999\nmax_key_age_s = 30"))
    assert (settings.proven_share, settings.max_key_age_s) == (0.999, 30)


@pytest.mark.parametrize(
    "line",
    [
        'tensor_parallel = "1"',
        "tensor_parallel = 1.5",
        "tensor_parallel = true",
        "tensor_parallel = 0",
        "wrong_tile_voids = 1",
        'gpu_type = "B300"',
        "gpu_type = 100",
        "max_key_age_s = nan",
        "max_key_age_s = inf",
        "max_key_age_s = -1",
        "a_interval_s = 0",
        "w_interval_s = 0",
        "w_interval_s = 0.5",
        "proven_share = 0",
        "proven_share = 1",
        "proven_share = 0.99999",
    ],
)
def test_wrong_type_or_range_is_an_error_that_names_the_file(config, line):
    with pytest.raises(ValueError, match=f"settings.toml: {line.split()[0]}"):
        Settings.load(config(line))


def test_config_file_lists_every_setting_at_its_default():
    listed = tomllib.loads(CONFIG.read_text())
    assert set(listed.pop("model")) == {f.name for f in fields(Checkpoint)}
    assert set(listed) == {f.name for f in fields(Settings)}
    assert Settings.load(CONFIG) == Settings()
    assert Checkpoint.load(CONFIG) == Checkpoint()


def test_every_gpu_type_that_upstreams_library_knows_can_be_set():
    assert set(GPU_TYPES) == set(GpuType)


def test_unknown_key_is_an_error(config):
    with pytest.raises(ValueError, match="unknown keys max_hidden_share; known: a_interval_s"):
        Settings.load(config("max_hidden_share = 0.01"))
    with pytest.raises(ValueError, match="unknown keys name; known: repo"):
        Checkpoint.load(config('[model]\nname = "x"'))


def test_model_that_is_no_table_or_no_text_is_an_error(config):
    for load in (Settings.load, Checkpoint.load):
        with pytest.raises(ValueError, match="model is a table"):
            load(config('model = "x"'))
    with pytest.raises(ValueError, match="model.repo is 7; it takes a string"):
        Checkpoint.load(config("[model]\nrepo = 7"))


def test_settings_command_prints_the_values_asked_for_and_refuses_an_unknown_key(config, capsys):
    path = str(config("tensor_parallel = 2"))
    main(["settings", "tensor_parallel", "model.repo", "--settings", path])
    assert capsys.readouterr().out.split() == ["2", Checkpoint().repo]
    with pytest.raises(SystemExit, match="unknown keys proven; known: a_interval_s"):
        main(["settings", "proven", "--settings", path])
