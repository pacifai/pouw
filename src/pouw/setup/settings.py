"""The settings the verifier fixes before the prover starts serving.

The verifier and the beacon read them from the top level of a TOML file. Keys
left out of the file keep their defaults, and pouw.toml lists every one. The
file's [model] table belongs to checkpoint_download.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TypeVar

# How long the verifier waits for a commitment's openings, once its activations key is no longer fresh. Recomputing
# 4,414 tiles takes about 330 seconds of one core.
OPENING_WINDOW_S = 600.0
T = TypeVar("T")
TOML_TYPES = {"float": (float, int), "int": (int,), "bool": (bool,)}
MODEL_TABLE = "model"
# The most of a commitment's work that a prover can be asked to prove. It takes 443,593 picks for each commitment, and
# a typo such as 0.999999 would take 44 million.
MAX_PROVEN_SHARE = 0.9999


@dataclass(frozen=True)
class Settings:
    # A_INTERVAL and W_INTERVAL in the protocol: seconds between new activations keys, and between new weights keys.
    a_interval_s: float = 5.0
    w_interval_s: int = 300
    # How old an activations key may be when a commitment under it arrives.
    max_key_age_s: float = 15.0
    # The part of a commitment's work that must be proven for it to earn credit. It decides the number of picks.
    proven_share: float = 0.99
    # GPUs that vLLM splits each weight matrix across.
    tensor_parallel: int = 1
    # Whether the server multiplies an fp8 checkpoint with DeepGEMM's kernels on a B200, which change its weights.
    power_of_two_scales: bool = False
    # How many experts a mixture-of-experts model's router sends each row of activations to.
    experts_per_row: int = 8

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if type(value) not in TOML_TYPES[f.type]:
                raise ValueError(f"{f.name} is {value!r}; it takes a {f.type}")
            if f.type != "bool" and not 0 < value < math.inf:
                raise ValueError(f"{f.name} is {value}; it takes a positive, finite number")
        if self.proven_share > MAX_PROVEN_SHARE:
            raise ValueError(f"proven_share is {self.proven_share}; it takes a share up to {MAX_PROVEN_SHARE}")

    @classmethod
    def load(cls, path: Path | None) -> Settings:
        values, _ = read_config(path)
        return from_table(cls, values, path)


def read_config(path: Path | None) -> tuple[dict, dict]:
    """The config file's protocol settings, and its [model] table."""
    values = {} if path is None else tomllib.loads(path.read_text())
    model = values.pop(MODEL_TABLE, {})
    if not isinstance(model, dict):
        raise ValueError(f"{path}: {MODEL_TABLE} is a table, [{MODEL_TABLE}]")
    return values, model


def from_table(cls: type[T], table: dict, path: Path | None) -> T:
    """A dataclass made from a table of the config file. Raises ValueError, naming the file, for what it refuses."""
    known = [f.name for f in fields(cls)]
    if unknown := sorted(set(table) - set(known)):
        raise ValueError(f"{path}: unknown keys {', '.join(unknown)}; known: {', '.join(known)}")
    try:
        return cls(**table)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
