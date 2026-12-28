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

A_INTERVAL_S = 5.0
MAX_KEY_AGE_S = 15.0
W_INTERVAL_S = 300.0
# How long the verifier waits for a commitment's openings, once its activations key is no longer fresh. Recomputing
# 4,414 tiles takes about 330 seconds of one core.
OPENING_WINDOW_S = 600.0
TOML_TYPES = {"float": (float, int), "int": (int,)}
MODEL_TABLE = "model"


@dataclass(frozen=True)
class Settings:
    a_interval_s: float = A_INTERVAL_S
    max_key_age_s: float = MAX_KEY_AGE_S
    w_interval_s: float = W_INTERVAL_S
    # GPUs that vLLM splits each weight matrix across.
    tensor_parallel: int = 1
    # The largest share of a commitment's work that could be false and go
    # uncaught. A smaller share takes more picks, each a tile the prover opens and the verifier checks.
    max_hidden_share: float = 0.01

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if type(value) not in TOML_TYPES[f.type]:
                raise ValueError(f"{f.name} is {value!r}; it takes a {f.type}")
        positive = ("a_interval_s", "max_key_age_s", "w_interval_s", "tensor_parallel")
        if not 0 < self.max_hidden_share < 1:
            raise ValueError(f"max_hidden_share is {self.max_hidden_share}; it takes a share between 0 and 1")
        for name in positive:
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name} is {getattr(self, name)}; it takes a positive, finite number")

    @classmethod
    def load(cls, path: Path | None) -> Settings:
        values = {} if path is None else tomllib.loads(path.read_text())
        values.pop(MODEL_TABLE, None)
        source = path or "settings"
        known = [f.name for f in fields(cls)]
        unknown = sorted(set(values) - set(known))
        if unknown:
            raise ValueError(f"{source}: unknown settings {', '.join(unknown)}; known: {', '.join(known)}")
        try:
            return cls(**values)
        except ValueError as e:
            raise ValueError(f"{source}: {e}") from e
