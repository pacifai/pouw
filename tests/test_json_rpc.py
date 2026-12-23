"""The RPC layer: calls answered in order, and the calls a service names answered at once."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from pouw import json_rpc
from pouw.json_rpc import MAX_PARALLEL_CALLS, RpcClient, answer, start_server, stop_server

SLOW_S = 0.2


class Service:
    """Answers "slow" after SLOW_S and "fast" at once, and keeps what it saw."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = self.most_running = 0
        self.order = []

    def dispatch(self, method, params, received):
        if method == "waited":
            return time.time() - received
        if method not in ("slow", "fast", "fail"):
            raise ValueError(f"Method {method} not found")
        with self.lock:
            self.running += 1
            self.most_running = max(self.most_running, self.running)
        if method == "slow":
            time.sleep(SLOW_S)
        if method == "fail":
            raise ValueError(f"no {params['n']}")
        with self.lock:
            self.running -= 1
            self.order.append((method, params.get("n")))
        return params.get("n")


@pytest.fixture(autouse=True)
def enough_workers(monkeypatch):
    """The server sizes its pool by the machine's cores. These calls only sleep, so give them a full pool."""
    pool = ThreadPoolExecutor(MAX_PARALLEL_CALLS)
    monkeypatch.setattr(json_rpc._ParallelCalls, "_workers", pool)
    yield
    pool.shutdown(wait=False)


@pytest.fixture
def served(tmp_path):
    service, sock = Service(), str(tmp_path / "rpc.sock")
    server = start_server(lambda r, w: answer(r, w, service.dispatch, frozenset({"slow", "fail"})), sock)
    client = RpcClient(sock)
    yield service, client
    try:
        client.close()
    except OSError:
        pass  # a test ended the connection
    stop_server(server)


def test_parallel_calls_run_at_once_and_results_keep_the_order_given(served):
    service, client = served
    started = time.perf_counter()
    assert client.call_each("slow", [{"n": i} for i in range(MAX_PARALLEL_CALLS)]) == list(range(MAX_PARALLEL_CALLS))
    assert time.perf_counter() - started < SLOW_S * MAX_PARALLEL_CALLS / 2
    assert service.most_running == MAX_PARALLEL_CALLS


def test_a_call_learns_when_it_arrived_however_long_it_waited_for_a_thread(tmp_path, monkeypatch):
    monkeypatch.setattr(json_rpc._ParallelCalls, "_workers", ThreadPoolExecutor(1))
    service, sock = Service(), str(tmp_path / "rpc.sock")
    server = start_server(lambda r, w: answer(r, w, service.dispatch, frozenset({"slow", "waited"})), sock)
    client = RpcClient(sock)
    try:
        client._w.write('{"method": "slow", "id": 1, "params": {}}\n{"method": "waited", "id": 2, "params": {}}\n')
        client._w.flush()
        answers = {a["id"]: a["result"] for a in (json.loads(client._r.readline()) for _ in range(2))}
        assert answers[2] > SLOW_S / 2
    finally:
        client.close()
        stop_server(server)


def test_no_more_calls_run_at_once_than_the_limit(served):
    service, client = served
    for _ in range(3 * MAX_PARALLEL_CALLS):
        client._id += 1
        client._w.write(f'{{"method": "slow", "id": {client._id}, "params": {{"n": {client._id}}}}}\n')
    client._w.flush()
    answered = {json.loads(client._r.readline())["result"] for _ in range(3 * MAX_PARALLEL_CALLS)}
    assert answered == set(range(1, 3 * MAX_PARALLEL_CALLS + 1))
    assert service.most_running == MAX_PARALLEL_CALLS


def test_other_call_waits_for_parallel_calls_and_is_answered_before_the_next_line(served):
    service, client = served
    lines = [("slow", 1), ("slow", 2), ("fast", 3), ("slow", 4), ("fast", 5)]
    for method, n in lines:
        client._w.write(f'{{"method": "{method}", "id": {n}, "params": {{"n": {n}}}}}\n')
    client._w.flush()
    for _ in lines:
        client._r.readline()
    position = {n: service.order.index((method, n)) for method, n in lines}
    assert max(position[1], position[2]) < position[3] < position[5]
    assert position[3] < position[4]


def test_error_in_a_parallel_call_is_its_own_answer(served):
    service, client = served
    client._w.write(
        '{"method": "fail", "id": 1, "params": {"n": 1}}\n{"method": "slow", "id": 2, "params": {"n": 2}}\n'
    )
    client._w.write("not json\n")
    client._w.flush()
    answers = [json.loads(client._r.readline()) for _ in range(3)]
    by_id = {a["id"]: a for a in answers}
    assert by_id[1]["error"]["message"] == "no 1" and by_id[2]["result"] == 2 and "error" in by_id[None]
    with pytest.raises(RuntimeError, match="no 7"):
        client.call_each("fail", [{"n": 7}])


def test_client_that_leaves_with_calls_in_progress_costs_nothing_more(served, tmp_path):
    service, _ = served
    leaver = RpcClient(str(tmp_path / "rpc.sock"))
    for i in range(MAX_PARALLEL_CALLS):
        leaver._w.write(f'{{"method": "slow", "id": {i}, "params": {{"n": {i}}}}}\n')
    leaver._w.flush()
    leaver.close()
    time.sleep(2 * SLOW_S)
    assert service.running == 0 and len(service.order) == MAX_PARALLEL_CALLS


def test_oversized_line_ends_the_connection_after_the_calls_in_progress(served, monkeypatch):
    service, client = served
    monkeypatch.setattr(json_rpc, "MAX_REQUEST_BYTES", 200)
    client._w.write('{"method": "slow", "id": 1, "params": {"n": 1}}\n' + "x" * 300 + "\n")
    client._w.flush()
    first, second = (json.loads(client._r.readline()) for _ in range(2))
    assert first["result"] == 1 and "over 200 bytes" in second["error"]["message"]
    assert client._r.readline() == ""


def test_line_that_names_no_method_gets_an_error_and_the_connection_goes_on(served):
    service, client = served
    for line in ('{"method": [], "id": 1}', '{"method": {}}', "[1, 2]", "[" * 100_000, '{"id": 2}'):
        client._w.write(line + "\n")
        client._w.flush()
        assert "error" in json.loads(client._r.readline())
    assert client.call("fast", {"n": 9}) == 9


def test_answer_repeats_only_a_short_id(served):
    service, client = served
    long_id = "x" * (json_rpc.MAX_ID_CHARS + 1)
    client._w.write(json.dumps({"method": "fast", "id": long_id, "params": {"n": 1}}) + "\n")
    client._w.write(json.dumps({"method": "fast", "id": {"a": 1}, "params": {"n": 2}}) + "\n")
    client._w.flush()
    answers = [json.loads(client._r.readline()) for _ in range(2)]
    assert [a["id"] for a in answers] == [None, None] and [a["result"] for a in answers] == [1, 2]


def test_client_call_fails_cleanly_when_the_answer_is_to_no_call_or_never_comes(served, monkeypatch):
    service, client = served
    monkeypatch.setattr(json_rpc, "MAX_REQUEST_BYTES", 200)
    with pytest.raises(RuntimeError, match="over 200 bytes"):
        client.call("fast", {"n": "x" * 300})
    with pytest.raises((RuntimeError, OSError)):
        client.call("fast", {"n": 1})


def test_client_that_stops_reading_loses_its_connection_and_no_one_else_s(tmp_path, monkeypatch):
    monkeypatch.setattr(json_rpc, "SEND_TIMEOUT_S", 1)
    done = threading.Event()

    def dispatch(method, params, received):
        if method == "big":
            return "x" * (1 << 20)
        done.set()
        return params["n"]

    sock = str(tmp_path / "rpc.sock")
    server = start_server(lambda r, w: answer(r, w, dispatch, frozenset({"big"})), sock)
    try:
        silent = RpcClient(sock)
        for i in range(3 * MAX_PARALLEL_CALLS):
            silent._w.write(f'{{"method": "big", "id": {i}}}\n')
        silent._w.write('{"method": "after", "id": 99, "params": {"n": 1}}\n')
        silent._w.flush()
        other = RpcClient(sock)
        assert other.call("fast", {"n": 5}) == 5
        done.clear()
        time.sleep(3)
        assert not done.is_set()  # the silent client's later call was never run
        assert other.call("fast", {"n": 6}) == 6
        other.close()
        silent.close()
    finally:
        stop_server(server)


def test_client_that_stops_reading_holds_no_worker_thread(tmp_path, monkeypatch):
    monkeypatch.setattr(json_rpc, "SEND_TIMEOUT_S", 5)
    monkeypatch.setattr(json_rpc._ParallelCalls, "_workers", ThreadPoolExecutor(max_workers=2))
    sock = str(tmp_path / "rpc.sock")
    server = start_server(lambda r, w: answer(r, w, lambda *_: "x" * (1 << 20), frozenset({"big"})), sock)
    try:
        silent = [RpcClient(sock) for _ in range(2)]
        for client in silent:
            for i in range(MAX_PARALLEL_CALLS):
                client._w.write(f'{{"method": "big", "id": {i}}}\n')
            client._w.flush()
        time.sleep(1)
        other = RpcClient(sock)
        started = time.monotonic()
        assert len(other.call("big")) == 1 << 20
        assert time.monotonic() - started < 2
        other.close()
        for client in silent:
            client.close()
    finally:
        stop_server(server)


def test_error_answer_repeats_little_of_a_long_request(tmp_path):
    def dispatch(method, params, received):
        raise ValueError(f"Method {method} not found")

    sock = str(tmp_path / "rpc.sock")
    server = start_server(lambda r, w: answer(r, w, dispatch), sock)
    try:
        client = RpcClient(sock)
        with pytest.raises(RuntimeError) as error:
            client.call("m" * (1 << 20))
        assert len(str(error.value)) == json_rpc.MAX_ERROR_CHARS
        client.close()
    finally:
        stop_server(server)
