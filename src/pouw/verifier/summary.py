"""Summarize a verifier log: verdicts by check, and the work the accepted proofs imply."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

TERA = 1e12
# How sure the committed-tiles estimate is that no more than its allowance of committed tiles is false.
CONFIDENCE = 0.99


class CommittedWork:
    """The work a log of commitments and proven picks stands for.

    The picks are a random sample of every committed tile. If each one was
    proven, then with CONFIDENCE at most ln(1 / (1 - CONFIDENCE)) / picks of
    the committed tiles are false, and the rest are credited in full. A pick
    of an accepted commitment that was never proven shows false tiles, and
    credits nothing. Lines that answer no accepted commitment count for
    nothing either way.
    """

    def __init__(self, verdicts: list[dict]):
        commitments = [v for v in verdicts if "picks" in v]
        self.commitments = [c for c in commitments if c["accepted"]]
        self.refused = len(commitments) - len(self.commitments)
        self.picks = {(c["commitment"], tile) for c in self.commitments for tile in c["picks"]}
        proofs = [v for v in verdicts if "picks" not in v and (v.get("commitment"), v.get("tile")) in self.picks]
        self.proven = {(v["commitment"], v["tile"]): v["hashed"] for v in proofs if v["accepted"]}
        self.rejected = sum(not v["accepted"] for v in proofs)

    def credited(self) -> float:
        hashed = sum(self.proven.values())
        if not hashed or len(self.proven) < len(self.picks):
            return 0.0
        allowance = math.log(1 / (1 - CONFIDENCE)) / hashed
        return sum(c["work"] for c in self.commitments) * hashed / len(self.proven) * max(0.0, 1 - allowance)

    def summary(self) -> str:
        committed = sum(c["work"] for c in self.commitments)
        lines = [
            f"commitments: {len(self.commitments)}  refused: {self.refused}",
            f"tiles committed: {sum(c['tiles'] for c in self.commitments)}  multiply-adds committed: {committed:.3g}",
            f"picks: {len(self.picks)}  proven: {len(self.proven)}  unproven: {len(self.picks) - len(self.proven)}  "
            f"rejected proofs: {self.rejected}",
            f"credited multiply-adds, at {CONFIDENCE:.0%} confidence: {self.credited():.3g}",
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
