"""The verifier's service: issues keys, answers commitments and openings, and logs one JSON line per verdict."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from ..beacon.issuer import KeyIssuer
from ..transcript import COMMIT, OPEN, records
from ..upstream import GET_KEYS, REPORT_WORK
from .check import Verdict, Verifier

# Checking an opening takes nearly all of the verifier's time, and each one stands alone.
PARALLEL = frozenset({OPEN})


class VerifierService:
    """Answers a prover's calls.

    A commitment waits for the openings sent before it on the same connection,
    so a prover sends its commitments on a connection of their own.
    """

    def __init__(self, verifier: Verifier, issuer: KeyIssuer | None = None, log_path: Path | None = None):
        self.verifier = verifier
        self.issuer = issuer
        self.log_path = log_path
        self._logging = threading.Lock()

    def dispatch(self, method: str, params: object, now: float | None = None) -> dict:
        """Answers one call. A commitment arrives at now, the time its call did, however long it waited for a thread."""
        if method == GET_KEYS and self.issuer is not None:
            return self.issuer.issue().message()
        if method == REPORT_WORK:
            return {}
        if method == COMMIT:
            return self._answer(self.verifier.commit(params, now))
        if method == OPEN:
            return self._answer(self.verifier.open(params))
        raise ValueError(f"Method {method} not found")

    def check_transcript(self, path: Path) -> None:
        """Judges each commitment and opening of a transcript, and skips every other line.

        Openings are checked at once on every core, each after its commitment.
        """
        workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        openings: deque[Future] = deque()
        with ThreadPoolExecutor(workers) as pool:
            for method, params in records(path):
                if method == COMMIT:
                    self.dispatch(method, params)
                elif method == OPEN:
                    openings.append(pool.submit(self.dispatch, method, params))
                if len(openings) > 2 * workers:
                    openings.popleft().result()
            for opening in openings:
                opening.result()

    def _answer(self, verdict: Verdict) -> dict:
        line = json.dumps({"time": time.time(), **asdict(verdict)})
        with self._logging:
            print(line, flush=True)
            if self.log_path is not None:
                with self.log_path.open("a") as f:
                    f.write(line + "\n")
        return {"accepted": verdict.accepted, "reason": verdict.reason}
