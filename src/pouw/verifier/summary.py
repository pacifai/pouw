"""Summarize a verifier log: its commitments, their openings, and the work they are credited."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from .commitments import GRINDING_BITS

BISECTIONS = 60


class CommittedWork:
    """The work a log of commitments and opened picks stands for.

    Each commitment stands alone. Its picks are draws from all the work it
    commits, and work is bad if its tile is false or has no hash. A prover is
    taken to try up to 2^GRINDING_BITS commitments and send the one whose picks
    look best. If every pick was opened, the commitment is credited its work
    less the largest share of bad work that such a prover could have hidden
    behind the picks the log shows. A commitment with a pick left unopened is
    credited nothing. Lines that answer no accepted commitment count for
    nothing either way.
    """

    def __init__(self, verdicts: list[dict]):
        commitments = [v for v in verdicts if "picks" in v]
        self.commitments = {c["commitment"]: c for c in commitments if c["accepted"]}
        self.refused = len(commitments) - len(self.commitments)
        openings = [v for v in verdicts if "picks" not in v and v.get("commitment") in self.commitments]
        self.opened = [v for v in openings if v["accepted"]]
        self.rejected = len(openings) - len(self.opened)
        self.complete = {v["commitment"] for v in self.opened if v["completes"]}
        self.bad_draws = Counter()
        for v in self.opened:
            self.bad_draws[v["commitment"]] += 0 if v["hashed"] else v["draws"]

    @staticmethod
    def bad_share(bad: int, draws: int) -> float:
        """The largest share of bad work for which draws showing only `bad` of it is one try in 2^GRINDING_BITS.

        The chance that draws of a share p show a share q or less is at most
        exp(-draws * KL(q, p)), where KL is the relative entropy of two coins.
        """
        seen, budget = bad / draws, GRINDING_BITS * math.log(2) / draws

        def divergence(p: float) -> float:
            kept = (1 - seen) * math.log((1 - seen) / (1 - p)) if seen < 1 else 0.0
            return kept + (seen * math.log(seen / p) if seen else 0.0)

        low, high = seen, 1.0
        for _ in range(BISECTIONS):
            middle = (low + high) / 2
            low, high = (middle, high) if middle < 1 and divergence(middle) <= budget else (low, middle)
        return high

    def credit(self, name: str) -> float:
        commitment = self.commitments[name]
        if name not in self.complete:
            return 0.0
        return commitment["work"] * (1 - self.bad_share(self.bad_draws[name], commitment["picks"]))

    def credited(self) -> float:
        return sum(self.credit(name) for name in self.commitments)

    def summary(self) -> str:
        committed = self.commitments.values()
        lines = [
            f"commitments: {len(committed)}  refused: {self.refused}",
            f"tiles committed: {sum(c['tiles'] for c in committed)}  "
            f"multiply-adds committed: {sum(c['work'] for c in committed):.3g}",
            f"fully opened: {len(self.complete)}  tiles opened: {len(self.opened)}  rejected openings: {self.rejected}",
            f"credited multiply-adds: {self.credited():.3g}",
        ]
        return "\n".join(lines)


def summarize(log: Path) -> str:
    rows = log.read_text().splitlines() if log.exists() else []
    verdicts = [json.loads(row) for row in rows if row.strip()]
    return CommittedWork(verdicts).summary() if verdicts else "no submissions"
