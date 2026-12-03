"""The verifier's service: answers the plugin's calls, and logs one JSON line per verdict."""

from __future__ import annotations

import json
import socketserver
import time
from dataclasses import asdict
from pathlib import Path
from typing import BinaryIO, Callable

from ..json_rpc import answer, start_server
from ..upstream import PluginCall
from .checks import Verdict, Verifier
from .commitments import CommitmentCall, CommitVerdict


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

    def start(self, socket_path: str | None = None, tcp: tuple[str, int] | None = None) -> socketserver.BaseServer:
        return start_server(self.handle, socket_path, tcp)

    def handle(self, rfile: BinaryIO, wfile: BinaryIO) -> None:
        answer(rfile, wfile, self.dispatch)

    def dispatch(self, method: str, params: object) -> dict:
        if method == PluginCall.GET_JOB:
            return self.verifier.issue(params).message().to_dict()
        if method == PluginCall.SUBMIT_PROOF:
            now = time.time()
            if self.on_submission is not None:
                self.on_submission(now, params)
            verdict = self.verifier.check_submission(params, now)
            self._log(verdict)
            return {"accepted": verdict.accepted, "reason": verdict.reason}
        if method == CommitmentCall.COMMIT and hasattr(self.verifier, "commit"):
            verdict = self.verifier.commit(params)
            self._log(verdict)
            return {key: getattr(verdict, key) for key in ("accepted", "reason", "commitment", "picks")}
        if method == CommitmentCall.REVEAL and hasattr(self.verifier, "reveal"):
            verdict = self.verifier.reveal(params)
            self._log(verdict)
            return {"accepted": verdict.accepted, "reason": verdict.reason}
        raise ValueError(f"Method {method} not found")

    def _log(self, verdict: Verdict | CommitVerdict) -> None:
        line = json.dumps({"time": time.time(), **asdict(verdict)})
        print(line, flush=True)
        if self.log_path is not None:
            with self.log_path.open("a") as f:
                f.write(line + "\n")
