"""The verifier's service: answers the plugin's calls, and logs one JSON line per verdict."""

from __future__ import annotations

import json
import socketserver
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import BinaryIO, Callable

from ..json_rpc import answer, start_server
from ..upstream import PluginCall
from .checks import Verdict, Verifier
from .commitments import CommitmentCall, CommitVerdict

# The calls that check a proof. They take nearly all of the verifier's time, and each stands alone.
PROOF_CHECKS = frozenset({PluginCall.SUBMIT_PROOF, CommitmentCall.OPEN})


class VerifierService:
    def __init__(
        self,
        verifier: Verifier,
        log_path: Path | None = None,
        on_submission: Callable[[float, dict], None] | None = None,
    ):
        self.verifier = verifier
        self.log_path = log_path
        self.on_submission = on_submission
        self._logging = threading.Lock()

    def start(self, socket_path: str | None = None, tcp: tuple[str, int] | None = None) -> socketserver.BaseServer:
        return start_server(self.handle, socket_path, tcp)

    def handle(self, rfile: BinaryIO, wfile: BinaryIO) -> None:
        answer(rfile, wfile, self.dispatch, PROOF_CHECKS)

    def dispatch(self, method: str, params: object, now: float | None = None) -> dict:
        """Answers one call. A proof's job is aged at now, the time the call arrived, so that a wait
        for a free worker thread doesn't make an on-time proof late."""
        now = time.time() if now is None else now
        if method == PluginCall.GET_JOB:
            return self.verifier.issue(params).message().to_dict()
        if method == PluginCall.SUBMIT_PROOF:
            if self.on_submission is not None:
                self.on_submission(now, params)
            verdict = self.verifier.check_submission(params, now)
            self._log(verdict)
            return {"accepted": verdict.accepted, "reason": verdict.reason}
        if method == CommitmentCall.COMMIT and hasattr(self.verifier, "commit"):
            verdict = self.verifier.commit(params, now)
            self._log(verdict)
            return {"accepted": verdict.accepted, "reason": verdict.reason}
        if method == CommitmentCall.OPEN and hasattr(self.verifier, "open"):
            verdict = self.verifier.open(params, now)
            self._log(verdict)
            return {"accepted": verdict.accepted, "reason": verdict.reason}
        raise ValueError(f"Method {method} not found")

    def _log(self, verdict: Verdict | CommitVerdict) -> None:
        line = json.dumps({"time": time.time(), **asdict(verdict)})
        with self._logging:
            print(line, flush=True)
            if self.log_path is not None:
                with self.log_path.open("a") as f:
                    f.write(line + "\n")
