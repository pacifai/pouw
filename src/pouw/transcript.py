"""A transcript: a prover's commitments and openings as lines of a file, for a verifier to check later.

Each line is a call as the prover would send it to a verifier,
{"method": ..., "params": ...}. A commitment's line also carries the keys as
the beacon signed them, and the beacon's timestamp of its digest.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

from .json_rpc import MAX_REQUEST_BYTES

# The prover commits to every tile it computed under an activations key.
COMMIT = "commit"
# The prover opens one picked tile.
OPEN = "open"
# The commitment's field for the beacon's timestamp of its digest.
TIMESTAMP = "timestamp"


def append(file: TextIO, method: str, params: dict | str) -> None:
    """Adds a call. A string is taken as params that are JSON already."""
    params = params if isinstance(params, str) else json.dumps(params)
    file.write(f'{{"method": {json.dumps(method)}, "params": {params}}}\n')


def records(path: Path) -> Iterator[tuple[object, object]]:
    """Each line's method and params, whatever they hold, and (None, None) for a line that is no call."""
    with path.open("rb") as file:
        while line := file.readline(MAX_REQUEST_BYTES + 1):
            try:
                record = json.loads(line)
            except (ValueError, RecursionError):
                record = None
            yield (record.get("method"), record.get("params")) if isinstance(record, dict) else (None, None)
