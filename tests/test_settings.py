"""The settings file: a value of the wrong type or out of range stops the verifier from starting."""

import pytest

from pouw.setup.protocol_settings import ProtocolSettings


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
        "weights_key_interval_s = inf",
        "weights_key_interval_s = 0",
        "qk_batches = false",
        "qk_products_per_batch = true",
        "committed_tiles = 1",
        "win_probability = 0",
        "win_probability = 2",
    ],
)
def test_wrong_type_or_range_is_an_error_that_names_the_file(tmp_path, line):
    path = tmp_path / "settings.toml"
    path.write_text(line + "\n")
    with pytest.raises(ValueError, match=f"settings.toml: {line.split()[0]}"):
        ProtocolSettings.load(path)
