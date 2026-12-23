"""A transcript: a prover's commitments and openings as lines of a file, for a verifier to check later.

Each line is a call as the prover would send it to a verifier,
{"method": ..., "params": ...}. A commitTiles line carries the job as the
beacon signed it, and the beacon's timestamp of the commitment's digest.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

from .json_rpc import MAX_REQUEST_BYTES

# The commitTiles field for the beacon's timestamp of the commitment's digest.
TIMESTAMP = "timestamp"


def append(file: TextIO, method: str, params: dict) -> None:
    file.write(json.dumps({"method": method, "params": params}) + "\n")


def records(path: Path) -> Iterator[tuple[object, object]]:
    """Each line's method and params, whatever they hold, and (None, None) for a line that is no call."""
    with path.open("rb") as file:
        while line := file.readline(MAX_REQUEST_BYTES + 1):
            try:
                record = json.loads(line)
            except (ValueError, RecursionError):
                record = None
            yield (record.get("method"), record.get("params")) if isinstance(record, dict) else (None, None)
