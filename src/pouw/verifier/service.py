"""The verifier's service: answers the plugin's calls, and logs one JSON line per verdict."""

from __future__ import annotations

import json
import socketserver
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import BinaryIO

from ..json_rpc import answer, start_server
from ..upstream import PluginCall
from .checks import Verdict
from .commitments import CommitmentCall, CommittedTilesVerifier, CommitVerdict

# The call that checks a proof. It takes nearly all of the verifier's time, and each one stands alone.
PROOF_CHECKS = frozenset({CommitmentCall.OPEN})


class VerifierService:
    def __init__(self, verifier: CommittedTilesVerifier, log_path: Path | None = None):
        self.verifier = verifier
        self.log_path = log_path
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
            return self.verifier.issuer.current().message().to_dict()
        if method == CommitmentCall.COMMIT:
            verdict = self.verifier.commit(params, now)
            self._log(verdict)
            return {"accepted": verdict.accepted, "reason": verdict.reason}
        if method == CommitmentCall.OPEN:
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
