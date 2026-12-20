"""The settings the verifier fixes before the prover starts serving.

The verifier and the relay read them from the same TOML file, so the relay's
late cheat waits for the maximum age the verifier enforces. Keys left out of
the file keep their defaults.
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
QK_PRODUCTS_PER_BATCH = 16 * 32
TOML_TYPES = {"float": (float, int), "int": (int,), "bool": (bool,)}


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
    # With committed tiles: draws that pick the tiles a commitment opens. A commitment with a share f
    # of its work false passes (1 - f)^picks of its tries. At 4,414, hiding 1% takes 2^64 tries.
    picks_per_commitment: int = 4414
    # One shared allowance for the verifier run, across jobs and GPU IDs.
    qk_batches: int = 0
    qk_products_per_batch: int = QK_PRODUCTS_PER_BATCH

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if type(value) not in TOML_TYPES[f.type]:
                raise ValueError(f"{f.name} is {value!r}; it takes a {f.type}")
        if self.qk_batches and not self.committed_tiles:
            raise ValueError("qk_batches requires committed_tiles = true")
        if not 0 < self.win_probability <= 1:
            raise ValueError(f"win_probability is {self.win_probability}; it takes a chance above 0, up to 1")
        for name in ("target_k", "job_interval_s", "max_job_age_s", "weights_key_interval_s"):
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name} is {getattr(self, name)}; it takes a positive, finite number")

    @classmethod
    def load(cls, path: Path | None) -> ProtocolSettings:
        if path is None:
            return cls()
        values = tomllib.loads(path.read_text())
        known = [f.name for f in fields(cls)]
        unknown = sorted(set(values) - set(known))
        if unknown:
            raise ValueError(f"{path}: unknown settings {', '.join(unknown)}; known: {', '.join(known)}")
        try:
            return cls(**values)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e

    def target(self) -> Target:
        return Target.for_win_probability(self.win_probability, self.target_k)
