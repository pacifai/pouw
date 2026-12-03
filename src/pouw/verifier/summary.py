"""Summarize a verifier log: verdicts by check, and the work the accepted proofs imply."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .commitments import GRINDING_BITS

TERA = 1e12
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
    if not verdicts:
        return "no submissions"
    if any("picks" in v for v in verdicts):
        return CommittedWork(verdicts).summary()
    accepted = [v for v in verdicts if v["accepted"]]
    rejected = Counter(v["check"] for v in verdicts if not v["accepted"])
    lines = [f"submissions: {len(verdicts)}  accepted: {len(accepted)}  rejected: {sum(rejected.values())}"]
    lines += [f"  failed {check}: {n}" for check, n in rejected.most_common()]
    if accepted:
        lines += _work(accepted, verdicts)
    return "\n".join(lines)


def _work(accepted: list[dict], verdicts: list[dict]) -> list[str]:
    tiles = sum(1 / v["win_probability"] for v in accepted)
    macs = sum(v["work"] for v in accepted)
    by_projection = Counter(v["weight"].split(".")[-2] for v in accepted)
    lines = [
        f"distinct weight matrices proven: {len({v['weight'] for v in accepted})}",
        "accepted by projection: " + ", ".join(f"{p} {n}" for p, n in sorted(by_projection.items())),
        f"activation rows (m) seen: {sorted({v['m'] for v in accepted})}",
        f"estimated tiles: {tiles:.3g}  estimated multiply-adds: {macs:.3g}",
    ]
    span = max(v["time"] for v in verdicts) - min(v["time"] for v in verdicts)
    if span > 0:
        lines.append(f"over {span:.0f} s between first and last submission: {macs / span / TERA:.1f} T multiply-adds/s")
    if any(v.get("gpu_id") for v in accepted):
        lines += ["by GPU ID (self-reported):", *_per_gpu(accepted)]
    return lines


def _per_gpu(accepted: list[dict]) -> list[str]:
    totals: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    for v in accepted:
        gpu = totals[v.get("gpu_id") or "no GPU ID"]
        gpu[0] += 1
        gpu[1] += v["work"]
    return [f"  {gpu}: accepted {n}  estimated multiply-adds: {macs:.3g}" for gpu, (n, macs) in sorted(totals.items())]
