"""Adds up a verifier's log: the commitments it accepted, and the work it credited."""

from __future__ import annotations

import json
from pathlib import Path


def report(log: Path) -> str:
    verdicts = [json.loads(line) for line in log.read_text().splitlines()]
    openings = [v for v in verdicts if "tile" in v]
    commitments = [v for v in verdicts if "tile" not in v]
    committed = [v for v in commitments if v["accepted"]]
    opened = [v for v in openings if v["accepted"]]
    credits = [v["credit"] for v in opened if v["credit"] is not None]
    return "\n".join(
        [
            f"commitments: {len(committed)}  refused: {len(commitments) - len(committed)}",
            f"tiles opened: {len(opened)}  filtered: {sum(v['filtered'] for v in opened)}  "
            f"refused: {len(openings) - len(opened)}",
            f"commitments with every pick opened: {len(credits)}",
            f"multiply-adds committed: {sum(v['work'] for v in committed):.3g}  credited: {sum(credits):.3g}",
        ]
    )
