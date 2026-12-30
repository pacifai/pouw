"""The router of a mixture-of-experts layer, and whether it chooses an expert for a row of activations.

The router multiplies a row by its own weights, one row for each expert, and
the experts with the largest products take the row. vLLM gives the router the
same bf16 row that an expert's first multiplication starts from. An opened tile
shows that row in 8 bits, so two experts whose products are almost equal can
change places. The check allows for that, by the size of the row's rounding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..upstream import QuantizedMatrix

# How far an expert may fall behind, in standard deviations of what rounding the row changes. A row that the server
# routed as the model does goes past it about once in 10^15 times if the errors were random and independent.
TOLERANCE = 8.0


@dataclass(frozen=True)
class Router:
    # (experts, k) float64, with bf16 values.
    weights: np.ndarray
    # How many experts take each row.
    experts_per_row: int

    def __post_init__(self) -> None:
        if not 0 < self.experts_per_row <= len(self.weights):
            raise ValueError(f"a router of {len(self.weights)} experts can't choose {self.experts_per_row} for a row")

    @classmethod
    def declare(cls, weights: np.ndarray | torch.Tensor, experts_per_row: int) -> Router:
        """The router from its matrix in a checkpoint, which vLLM holds in bf16."""
        return cls(torch.as_tensor(weights).to(torch.bfloat16).to(torch.float64).numpy(), experts_per_row)

    def chooses(self, rows: QuantizedMatrix, expert: int) -> bool:
        """Whether every one of the rows can have gone to this expert."""
        return bool((self.behind(rows, expert) <= TOLERANCE).all())

    def behind(self, rows: QuantizedMatrix, expert: int) -> np.ndarray:
        """How far the expert is behind the last one that each row goes to, in standard deviations of the rounding.

        It is 0 or less for an expert that the 8-bit row itself chooses, and
        infinite for a row that isn't finite.
        """
        values, errors = rows.values(), rows.rounding_errors()
        between = self.weights - self.weights[expert]
        with np.errstate(invalid="ignore", over="ignore"):
            leads, spread = values @ between.T, np.sqrt(errors**2 @ (between**2).T)
        behind = np.divide(leads, spread, out=np.zeros_like(leads), where=spread != 0)
        last = np.partition(behind, -self.experts_per_row, axis=1)[:, -self.experts_per_row]
        return np.where(np.isfinite(values).all(axis=1), last, np.inf)
