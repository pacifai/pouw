"""Newline-delimited JSON-RPC, as upstream's plugin speaks it to its gateway."""

from __future__ import annotations

import json
import os
import queue
import socket
import socketserver
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO, Callable

DEFAULT_SOCKET = "/tmp/pearlgw.sock"
# Room for a commitment to every multiplication of a busy GPU's five seconds, at about 500 bytes a claim.
MAX_REQUEST_BYTES = 64 << 20
# Calls of one connection that are answered at once, and that a client may leave unanswered.
MAX_PARALLEL_CALLS = 8
# How long an answer waits for a client that has stopped reading, before the connection ends.
SEND_TIMEOUT_S = 30
# The longest request id an answer repeats.
MAX_ID_CHARS = 64
# The longest error message an answer carries, since a message can repeat what the client sent.
MAX_ERROR_CHARS = 256

# Takes the method, its params, and the time the request arrived.
Dispatch = Callable[[str, dict, float], object]


class RpcClient:
    def __init__(self, socket_path: str | None = None, tcp: tuple[str, int] | None = None):
        if tcp:
            self._sock = socket.create_connection(tcp)
        else:
            self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._sock.connect(socket_path or DEFAULT_SOCKET)
        self._r = self._sock.makefile("r", encoding="utf-8")
        self._w = self._sock.makefile("w", encoding="utf-8")
        self._id = 0

    def call(self, method: str, params: dict | None = None):
        return self.call_each(method, [params or {}])[0]

    def call_each(self, method: str, params: list[dict | str]) -> list:
        """One call for each params, a few sent ahead of their answers, and the results in the order given.

        A string is taken as params that are JSON already.
        """
        results = []
        for start in range(0, len(params), MAX_PARALLEL_CALLS):
            sent = []
            for one in params[start : start + MAX_PARALLEL_CALLS]:
                self._id += 1
                sent.append(self._id)
                call = json.dumps({"jsonrpc": "2.0", "method": method, "id": self._id})
                self._w.write(f'{call[:-1]}, "params": {one if isinstance(one, str) else json.dumps(one)}}}\n')
            self._w.flush()
            by_id = {}
            for _ in sent:
                line = self._r.readline()
                response = json.loads(line) if line else {"id": None, "error": {"message": "connection closed"}}
                if response.get("id") not in sent:
                    raise RuntimeError(response.get("error", {}).get("message", "answer to no call sent"))
                by_id[response["id"]] = response
            for request_id in sent:
                if "error" in by_id[request_id]:
                    raise RuntimeError(by_id[request_id]["error"]["message"])
                results.append(by_id[request_id]["result"])
        return results

    def close(self) -> None:
        self._r.close()
        self._w.close()
        self._sock.close()


def answer(rfile: BinaryIO, wfile: BinaryIO, dispatch: Dispatch, parallel: frozenset[str] = frozenset()) -> None:
    """Answers each request line with dispatch(method, params, arrival time), and an exception as an error.

    Calls of the methods in parallel are answered on the server's worker
    threads, up to MAX_PARALLEL_CALLS of a connection at once, so their
    answers can come out of order. Any other call waits for those to finish,
    and is answered before the next line is read. A line longer than
    MAX_REQUEST_BYTES gets an error, and ends the connection, as does an
    answer the client doesn't take within SEND_TIMEOUT_S.
    """
    calls = _ParallelCalls(wfile, dispatch)
    try:
        while not calls.client_gone and (line := rfile.readline(MAX_REQUEST_BYTES + 1)):
            if len(line) > MAX_REQUEST_BYTES:
                calls.finish()
                calls.respond({"error": {"code": -32600, "message": f"request over {MAX_REQUEST_BYTES} bytes"}}, None)
                return
            if not line.strip():
                continue
            received = time.time()
            try:
                request = json.loads(line)
                method = request.get("method")
            except Exception as e:
                calls.finish()
                calls.respond({"error": {"code": -32000, "message": str(e)[:MAX_ERROR_CHARS]}}, None)
                continue
            if isinstance(method, str) and method in parallel:
                calls.start(request, received)
            else:
                calls.finish()
                calls.answer(request, received)
    finally:
        calls.close()


class _ParallelCalls:
    """One connection's calls in progress, and the one place its answers are written."""

    # Every connection's parallel calls share these threads, so their number bounds the checks running at once.
    _workers = ThreadPoolExecutor(max_workers=os.cpu_count() or 1, thread_name_prefix="rpc-call")

    def __init__(self, wfile: BinaryIO, dispatch: Dispatch):
        self._wfile = wfile
        self._dispatch = dispatch
        self._writing = threading.Lock()
        self._slots = threading.BoundedSemaphore(MAX_PARALLEL_CALLS)
        self._answers: queue.SimpleQueue[tuple[dict, object] | None] = queue.SimpleQueue()
        self._writer: threading.Thread | None = None
        self.client_gone = False

    def start(self, request: dict, received: float) -> None:
        """Answers request on a worker thread, once fewer than MAX_PARALLEL_CALLS of this connection wait."""
        self._slots.acquire()
        if self._writer is None:
            self._writer = threading.Thread(target=self._write_answers, daemon=True)
            self._writer.start()

        def run() -> None:
            self._answers.put((self._response(request, received), request.get("id")))

        try:
            self._workers.submit(run)
        except RuntimeError:
            run()

    def finish(self) -> None:
        """Waits for every call in progress."""
        for _ in range(MAX_PARALLEL_CALLS):
            self._slots.acquire()
        for _ in range(MAX_PARALLEL_CALLS):
            self._slots.release()

    def close(self) -> None:
        self.finish()
        self._answers.put(None)

    def answer(self, request: dict, received: float) -> None:
        self.respond(self._response(request, received), request.get("id"))

    def _response(self, request: dict, received: float) -> dict:
        try:
            return {"result": self._dispatch(request["method"], request.get("params") or {}, received)}
        except BaseException as e:  # a worker thread has nowhere to raise to, and the client waits for an answer
            return {"error": {"code": -32000, "message": str(e)[:MAX_ERROR_CHARS]}}

    def _write_answers(self) -> None:
        """Writes the worker threads' answers on the connection's own thread, so that a client that
        stops reading keeps its own calls waiting and no worker."""
        while (answered := self._answers.get()) is not None:
            try:
                self.respond(*answered)
            finally:
                self._slots.release()

    def respond(self, response: dict, request_id: object) -> None:
        if not (isinstance(request_id, int) or (isinstance(request_id, str) and len(request_id) <= MAX_ID_CHARS)):
            request_id = None
        with self._writing:
            if self.client_gone:
                return
            try:
                self._wfile.write((json.dumps({"jsonrpc": "2.0", **response, "id": request_id}) + "\n").encode())
                self._wfile.flush()
            except (OSError, ValueError):
                self.client_gone = True  # it left, or stopped taking answers


class _UnixServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


class _TcpServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_server(
    dispatch: Dispatch,
    socket_path: str | None = None,
    tcp: tuple[str, int] | None = None,
    parallel: frozenset[str] = frozenset(),
) -> socketserver.BaseServer:
    """Answers each connection's calls on its own thread, in the background, as answer does."""

    class _Handler(socketserver.StreamRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.request.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", SEND_TIMEOUT_S, 0))

        def handle(self) -> None:
            answer(self.rfile, self.wfile, dispatch, parallel)

    if tcp:
        server: socketserver.BaseServer = _TcpServer(tcp, _Handler)
    else:
        path = socket_path or DEFAULT_SOCKET
        Path(path).unlink(missing_ok=True)
        server = _UnixServer(path, _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def stop_server(server: socketserver.BaseServer) -> None:
    server.shutdown()
    server.server_close()
