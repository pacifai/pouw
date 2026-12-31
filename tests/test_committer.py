"""The GPU's prover, from what a pass leaves in a layer's buffers to a transcript that earns credit.

The CPU computes what a GPU would leave, and ordinary memory stands in for the GPU's.
"""

import json
import queue
import threading
import time
from collections import Counter
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from helpers import GATE_UP, O_PROJ, PICKS, W_INTERVAL_S, K, M, N, random_weights
from safetensors.torch import save_file

from pouw.beacon.issuer import KeyIssuer
from pouw.beacon.service import BeaconService
from pouw.beacon.signatures import BeaconKey
from pouw.committer import Committer, GpuMemory, HostMemory, KeyWatcher, Launch, Layout, Pass, Ring
from pouw.gpu_feed import GpuFeed
from pouw.json_rpc import start_server, stop_server
from pouw.prover import FILTERED_HASH, random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.setup.settings import Settings
from pouw.transcript import records
from pouw.upstream import GPU_FORMAT, KeptProduct, Keys, NoisyProduct
from pouw.verifier.check import Verifier
from pouw.verifier.key_source import SignedKeys

MAX_KEY_AGE_S = 300
UNDECLARED = "model.layers.9.self_attn.o_proj.weight"


@pytest.fixture(scope="module")
def tensors():
    return {O_PROJ: random_weights(), GATE_UP: random_weights((128, K), seed=2)}


@pytest.fixture(scope="module")
def declared(tensors):
    return DeclaredWeights.quantize(tensors)


def _multiplied(keys, declared, matrix, m=M, seed=7, key_age=0, leaf=1024):
    """What the plugin hands over after the GPU has computed one multiplication."""
    A, B = random_activations(m, K, seed), declared.matrices[matrix]
    product = NoisyProduct(keys, A, B, replace(GPU_FORMAT, activations_leaf=leaf), key_age)
    corners = [(row, col) for row in range(0, m, 4) for col in range(0, B.shape[0], 64)]
    hashes = [product.open(*corner).recompute_hashes(keys.activations_key)[0] or FILTERED_HASH for corner in corners]
    codes, scales = A.planes()
    root_codes, root_scales, digests = (
        torch.frombuffer(bytearray(raw), dtype=torch.uint8) for raw in (*product.a_roots, b"".join(hashes))
    )
    return SimpleNamespace(
        layer_name=matrix.removesuffix(".weight"),
        m=m,
        n=B.shape[0],
        k=K,
        commit_leaf=leaf,
        incomplete_header=keys.activations_key.raw,
        ancestor_header=keys.weights_keys[key_age].raw,
        kept=SimpleNamespace(
            codes=codes, scales=scales, root_codes=root_codes, root_scales=root_scales, digests=digests
        ),
    )


@pytest.mark.parametrize("key_age, leaf", [(0, 1024), (1, 128)])
def test_opening_without_the_weights_is_the_one_made_with_them(declared, key_age, leaf):
    issuer = KeyIssuer(1, W_INTERVAL_S)
    issuer.issue(1000)
    keys, format = issuer.issue(1000 + W_INTERVAL_S), replace(GPU_FORMAT, activations_leaf=leaf)
    A = random_activations(M, K, seed=7)
    whole = NoisyProduct(keys, A, declared.matrices[O_PROJ], format, key_age)
    kept = KeptProduct(keys, A, N, whole.a_roots, whole.b_roots, format, key_age)
    for corner in ((0, 0), (M - 4, N - 64)):
        assert kept.open(*corner).encode() == whole.open(*corner).encode()
        kept.forget_tree()


def test_ring_frees_the_oldest_pieces_first():
    ring = Ring(100)
    assert [ring.take(40), ring.take(40), ring.take(40)] == [0, 40, None]
    ring.give_back(40)
    assert ring.take(40) is None
    ring.give_back(0)
    assert [ring.take(60), ring.take(40), ring.take(1)] == [0, 60, None]
    ring.give_back(0)
    assert [ring.take(50), ring.take(11), ring.take(10)] == [0, None, 50]
    assert ring.take(1) is None and Ring(10).take(11) is None
    later = Ring(10, first=100)
    assert [later.take(6), later.take(4)] == [100, 106]
    later.give_back(100)
    assert later.take(5) == 100 and later.used == 9


@pytest.fixture
def gpu_or_stand_in(monkeypatch):
    """On a machine with a GPU, the feed and the committer share its memory, as beside a server."""
    if not torch.cuda.is_available():
        event = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
        monkeypatch.setattr(torch.cuda, "Event", lambda blocking: event)


@pytest.mark.parametrize("more", [[], ["--copy-all"]])
def test_passes_become_a_transcript_that_earns_credit(tensors, declared, gpu_or_stand_in, tmp_path, more):
    settings, weights = tmp_path / "settings.toml", tmp_path / "weights.safetensors"
    settings.write_text(f"proven_share = 0.1\nmax_key_age_s = {MAX_KEY_AGE_S}\n")
    save_file({name: torch.from_numpy(tensor).to(torch.bfloat16) for name, tensor in tensors.items()}, str(weights))
    sock, transcript, log = str(tmp_path / "beacon.sock"), tmp_path / "transcript.jsonl", tmp_path / "log.jsonl"
    key = BeaconKey.load(tmp_path / "beacon.key")
    issuer = KeyIssuer(MAX_KEY_AGE_S, W_INTERVAL_S)
    server = start_server(BeaconService(issuer, key).dispatch, sock)
    try:
        keys = issuer.issue()
        options = ["--weights", weights, "--settings", settings, "--socket", sock]
        options += ["--host-memory-gb", 0.01, "--openers", 2, *more]
        # Room for the first two passes, and not for the third.
        feed = GpuFeed([str(each) for each in [*options, "--transcript", transcript, "--log", log]], 400_000)
        first = [_multiplied(keys, declared, O_PROJ), _multiplied(keys, declared, GATE_UP, m=32, leaf=256)]
        feed(first)
        feed([first[0], _multiplied(keys, declared, O_PROJ, m=8, seed=8)])
        feed([_multiplied(keys, declared, GATE_UP, m=2 * M, seed=9)] * 3)
        feed.close()
        assert feed.committer.wait(timeout=120) == 0
    finally:
        stop_server(server)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    (commitment,), (opened,) = ([line for line in lines if name in line] for name in ("commitments", "commitment"))
    # The second pass repeats a multiplication of the first.
    assert (commitment["launches"], commitment["claims"]) == (4, 3)
    assert commitment["commitments"][0]["commitment"] == "stamped"
    assert opened["opened"] == opened["picks"] > 0 and "error" not in opened and feed._left_out == 3

    verifier = Verifier(SignedKeys(key.public), declared, PICKS, MAX_KEY_AGE_S)
    (_, committed), *openings = records(transcript)
    verdict = verifier.commit(committed)
    assert verdict.accepted and Counter(verdict.matrices) == {O_PROJ: 2, GATE_UP: 1}
    verdicts = [verifier.open(opening) for _, opening in openings]
    assert all(v.accepted for v in verdicts) and verdicts[-1].credit > 0


def test_feed_says_that_its_committer_died(gpu_or_stand_in, capfd):
    feed = GpuFeed(["--no-such-option"], 400_000)
    feed.committer.wait(timeout=60)
    feed.reclaiming.join(timeout=60)
    assert "The committer stopped (exit code 2)" in capfd.readouterr().err


def test_memory_that_cuda_refuses_to_pin_is_used_unpinned(monkeypatch):
    kernels = []

    def first_kernel_after_the_refusal(*_, **__):
        kernels.append(1)
        raise RuntimeError("CUDA error: operation not supported")

    host = HostMemory(4096)
    assert host.pin_error is None  # No GPU was asked.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: SimpleNamespace(cudaHostRegister=lambda *_: 801))
    monkeypatch.setattr(torch, "zeros", first_kernel_after_the_refusal)
    assert host._pin() == 801 and kernels


class _Commitments:
    """Takes a prover's commitments, and keeps what they claim."""

    def __init__(self):
        self.claims = []

    def commit(self, prover):
        prover.commit()
        self.claims.append([(claim.m, claim.n) for claim in prover.commitment.claims])
        return {}

    def open(self, digest, openings):
        return len(openings)


def _opened(message, gpu_type, commitment, picked):
    """Stands for the openers, which take a tile's activations as they find them."""
    done = Future()
    done.set_result([tile for one in picked for tile in one.tiles])
    return done


@pytest.fixture
def committer(declared, monkeypatch):
    """A committer on a clock that the test moves, the memory with one pass in it, and what it committed to."""
    now, told = [10_000.0], []
    clock = SimpleNamespace(time=lambda: now[0], sleep=lambda _: None, perf_counter=lambda: now[0])
    monkeypatch.setattr("pouw.committer.time", clock)
    issuer = KeyIssuer(5, W_INTERVAL_S)
    watcher = KeyWatcher(lambda: issuer.issue(now[0]).message())
    memory, taken, settings = np.zeros(1 << 20, np.uint8), _Commitments(), Settings(proven_share=0.1)
    gpu, host, openers = GpuMemory(torch.from_numpy(memory)), HostMemory(1 << 20), SimpleNamespace(open=_opened)
    released = []
    committer = Committer(gpu, host, openers, declared, watcher, taken, settings, released.append, told.append)

    def one_pass(*matrices, m=4, seed=0, activations_key=None):
        """A pass of made-up hashes, which only the verifier would refuse."""
        keys = Keys.read(watcher._get_keys())
        launches = [
            Launch(name, m, *declared.matrices.get(name, declared.matrices[O_PROJ]).shape, 1024, key.raw.hex())
            for name, key in matrices
        ]
        layout = Layout(launches)
        memory[: layout.size] = np.random.default_rng(seed).integers(0, 256, layout.size, dtype=np.uint8)
        return Pass(activations_key or keys.activations_key.raw.hex(), 0, 0), layout

    return SimpleNamespace(
        it=committer,
        issuer=issuer,
        watcher=watcher,
        now=now,
        one_pass=one_pass,
        claims=taken.claims,
        told=told,
        released=released,
        host=host,
    )


def _lines(*passes):
    """What the feed writes of passes that share a layout."""
    return [passes[0][1].encode(), *(one.encode() for one, _ in passes)]


def test_key_is_committed_once_the_next_one_has_been_out_for_a_while(committer):
    keys = committer.issuer.issue(10_000)
    committer.watcher.ask()
    committed_by = {}

    def passes():
        """One pass, and then only moments in which none comes."""
        yield from committer.it._take_in([committer.one_pass((O_PROJ, keys.weights_keys[0]))])
        for committer.now[0] in (10_005.0, 10_007.0, 10_007.5):
            yield queue.Empty
            committed_by[committer.now[0]] = len(committer.claims)
        yield None

    told = passes()

    def get(timeout):
        if (one := next(told)) is queue.Empty:
            raise queue.Empty
        return one

    committer.it._commit_all(SimpleNamespace(get=get, qsize=lambda: 0), lambda: 0)
    # The next key comes at 5 seconds, and the deadline at 15.
    assert committed_by == {10_005.0: 0, 10_007.0: 0, 10_007.5: 1} and committer.claims == [[(4, N)]]


def test_what_cannot_be_claimed_is_left_out(committer):
    old = committer.issuer.issue(10_000 - 5 * W_INTERVAL_S).weights_keys[0]
    keys = committer.issuer.issue(10_000)
    committer.watcher.ask()
    new = keys.weights_keys[0]
    committer.it.run(_lines(committer.one_pass((UNDECLARED, new), (O_PROJ, old), (GATE_UP, new))))
    assert committer.claims == [[(4, 128)]]
    # A key that the beacon was never seen to issue, and one whose time has passed.
    raw = keys.activations_key.raw
    unknown = raw[:40] + bytes([raw[40] ^ 1]) + raw[41:]
    committer.it.run(_lines(committer.one_pass((O_PROJ, new), activations_key=unknown.hex())))
    committer.now[0] = 10_005
    committer.watcher.ask()
    late = committer.one_pass((O_PROJ, new), seed=1)
    committer.now[0] += 100
    committer.it.run(_lines(late))
    told = [(line["claims"], line["launches"], line["left_out"]) for line in committer.told if "claims" in line]
    assert len(committer.claims) == 1 and told == [(1, 3, 0), (0, 0, 1), (0, 0, 1)]


@pytest.mark.parametrize("copy_all", [False, True])
def test_a_key_is_committed_once_and_later_passes_give_their_room_back(committer, copy_all):
    keys = committer.issuer.issue(10_000)
    committer.watcher.ask()
    if copy_all:
        committer.it._copy_everything, committer.it._activations = True, GpuMemory(committer.host.tensor)
    committer.it.run(_lines(committer.one_pass((O_PROJ, keys.weights_keys[0]))))
    committer.it.run(_lines(committer.one_pass((O_PROJ, keys.weights_keys[0]), seed=1)))
    told = [(line["claims"], line["left_out"], line["late"]) for line in committer.told if "claims" in line]
    assert len(committer.claims) == 1 and told == [(1, 0, 0), (0, 1, 1)]
    assert committer.released == [0, 0] and committer.host.used == 0


def test_a_commitment_that_took_too_long_is_not_opened(committer):
    keys = committer.issuer.issue(10_000)
    committer.watcher.ask()
    commit = committer.it._recipient.commit

    def slowly(prover):
        committer.now[0] += 100
        return commit(prover)

    committer.it._recipient.commit = slowly
    committer.it.run(_lines(committer.one_pass((O_PROJ, keys.weights_keys[0]))))
    (told,) = (line for line in committer.told if "claims" in line)
    assert (told["claims"], told["left_out"]) == (0, 1) and told["commitments"][0]["error"] == "committed too late"
    assert not any("picks" in line for line in committer.told) and committer.host.used == 0


def test_openings_that_take_long_keep_no_room_from_passes(committer):
    keys, slow, tasks = committer.issuer.issue(10_000), Future(), []
    committer.watcher.ask()
    committer.it._openers = SimpleNamespace(open=lambda *task: tasks.append(task) or slow)

    def lines():
        yield from _lines(committer.one_pass((O_PROJ, keys.weights_keys[0])))

    running = threading.Thread(target=committer.it.run, args=[lines()])
    running.start()
    for _ in range(1000):
        if committer.released and not committer.host.passes.used:
            break
        time.sleep(0.01)
    # The opener has the picked activations, and hasn't answered yet.
    assert committer.released == [0] and committer.host.passes.used == 0 < committer.host.picks.used
    slow.set_result(["{}"])
    running.join(timeout=60)
    assert tasks and not running.is_alive() and committer.host.used == 0


def test_an_error_while_passes_are_copied_ends_the_committer(committer, monkeypatch):
    keys = committer.issuer.issue(10_000)
    committer.watcher.ask()

    def broken(*_):
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(committer.it._gpu, "copy", broken)
    with pytest.raises(RuntimeError, match="out of memory"):
        committer.it.run(_lines(committer.one_pass((O_PROJ, keys.weights_keys[0]))))


def test_many_multiplications_take_several_commitments_and_none_counts_twice(committer, monkeypatch):
    monkeypatch.setattr("pouw.committer.MAX_CLAIMS", 2)
    keys = committer.issuer.issue(10_000)
    committer.watcher.ask()
    new = keys.weights_keys[0]
    one = committer.one_pass(*[(O_PROJ, new), (GATE_UP, new)] * 2, (O_PROJ, new))
    committer.it.run(_lines(one, one))
    assert [len(claims) for claims in committer.claims] == [2, 2, 1]
    committer.it.run(_lines(one))
    assert len(committer.claims) == 3
    # The room that every pass took, on the GPU and on the host, is free again.
    assert len(committer.released) == 3 and committer.host.used == 0


def test_openings_that_fail_are_counted_and_stop_nothing(committer):
    keys = committer.issuer.issue(10_000)
    committer.watcher.ask()
    refused = Future()
    refused.set_exception(ValueError("the activations don't have their Merkle roots"))
    committer.it._openers = SimpleNamespace(open=lambda *_: refused)
    committer.it.run(_lines(committer.one_pass((O_PROJ, keys.weights_keys[0]))))
    (opened,) = (line for line in committer.told if "picks" in line)
    assert opened["opened"] == 0 < opened["picks"] and "Merkle roots" in opened["error"]
    assert committer.released == [0] and committer.host.used == 0


def test_copies_of_many_pieces_arrive_in_order(monkeypatch):
    monkeypatch.setattr("pouw.committer.COPY_BYTES", 100)
    memory, to = torch.arange(1000).to(torch.uint8), torch.zeros(400, dtype=torch.uint8)
    pieces = [(900, 30), (0, 250), (500, 70), (10, 50)]
    GpuMemory(memory).copy(pieces, to)
    assert torch.equal(to, torch.cat([memory[start : start + size] for start, size in pieces]))
