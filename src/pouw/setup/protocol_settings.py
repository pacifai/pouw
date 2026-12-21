"""The settings the verifier fixes before the prover starts serving.

The verifier and the relay read them from the top level of the same TOML
file, so the relay's late cheat waits for the maximum age the verifier
enforces. Keys left out of the file keep their defaults, and pouw.toml lists
every one. The file's [model] table belongs to checkpoint_download.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from ..upstream import Target

JOB_INTERVAL_S = 5.0
MAX_JOB_AGE_S = 15.0
WEIGHTS_KEY_INTERVAL_S = 300.0
TOML_TYPES = {"float": (float, int), "int": (int,), "bool": (bool,)}
MODEL_TABLE = "model"
# The smallest max_hidden_share, so a typo can't ask for millions of picks: 0.0001 takes 443,593.
MIN_HIDDEN_SHARE = 0.0001
# Settings that were renamed, so an old settings file says what replaced them.
RENAMED = {"picks_per_commitment": "max_hidden_share"}


@dataclass(frozen=True)
class ProtocolSettings:
    # Chance that one of the GPU prover's tiles wins, at inner dimension target_k. At the
    # default, a fully loaded H100 wins about once in four seconds.
    win_probability: float = 1e-9
    target_k: int = 4096
    job_interval_s: float = JOB_INTERVAL_S
    max_job_age_s: float = MAX_JOB_AGE_S
    weights_key_interval_s: float = WEIGHTS_KEY_INTERVAL_S
    # Give each self-reported GPU ID its own jobs.
    attribute_gpus: bool = False
    # GPUs that vLLM splits each weight matrix across.
    tensor_parallel: int = 1
    # What picks the tiles to prove: each tile's own hash, or a hash of the prover's commitment to every tile.
    committed_tiles: bool = False
    # With committed tiles: the largest share of a commitment's work that could be false and go
    # uncaught. A smaller share takes more picks, each a tile the prover opens and the verifier checks.
    max_hidden_share: float = 0.01

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if type(value) not in TOML_TYPES[f.type]:
                raise ValueError(f"{f.name} is {value!r}; it takes a {f.type}")
        if not 0 < self.win_probability <= 1:
            raise ValueError(f"win_probability is {self.win_probability}; it takes a chance above 0, up to 1")
        positive = ("target_k", "job_interval_s", "max_job_age_s", "weights_key_interval_s", "tensor_parallel")
        if not MIN_HIDDEN_SHARE <= self.max_hidden_share < 1:
            raise ValueError(
                f"max_hidden_share is {self.max_hidden_share}; it takes a share from {MIN_HIDDEN_SHARE}, below 1"
            )
        for name in positive:
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name} is {getattr(self, name)}; it takes a positive, finite number")

    @classmethod
    def load(cls, path: Path | None, overrides: dict | None = None) -> ProtocolSettings:
        """The settings in the file at path, with each override replacing the file's value."""
        values = {} if path is None else tomllib.loads(path.read_text())
        if not isinstance(values.pop(MODEL_TABLE, {}), dict):
            raise ValueError(f"{path}: [{MODEL_TABLE}] must be a table")
        values |= overrides or {}
        source = f"{path or 'defaults'} with {', '.join(overrides)} replaced" if overrides else path or "settings"
        renamed = [f"{old} is now {RENAMED[old]}" for old in sorted(RENAMED.keys() & values.keys())]
        if renamed:
            raise ValueError(f"{source}: {'; '.join(renamed)}; see docs/decisions/0010-hidden-share-setting.md")
        known = [f.name for f in fields(cls)]
        unknown = sorted(set(values) - set(known))
        if unknown:
            raise ValueError(f"{source}: unknown settings {', '.join(unknown)}; known: {', '.join(known)}")
        try:
            return cls(**values)
        except ValueError as e:
            raise ValueError(f"{source}: {e}") from e

    def target(self) -> Target:
        return Target.for_win_probability(self.win_probability, self.target_k)
