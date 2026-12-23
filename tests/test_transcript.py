"""A transcript: the prover writes its commitments and openings to a file, and a verifier checks them later."""

import json
import os
import time

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from pouw.beacon.service import BeaconService
from pouw.beacon.signatures import BEACON, BeaconKey
from pouw.cli import main
from pouw.json_rpc import stop_server
from pouw.prover.cpu_prover import TileCommitter, random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.setup.protocol_settings import ProtocolSettings
from pouw.transcript import TIMESTAMP, append, records
from pouw.upstream import GPU_TILE, PluginCall, Target
from pouw.verifier.commitments import Commitment, CommitmentCall, ProductClaim, picks_for
from pouw.verifier.jobs import JobIssuer
from pouw.verifier.service import VerifierService
from pouw.verifier.summary import CommittedWork
from pouw.verifier.transcript import TranscriptVerifier, check

K, M, WIN = 1024, 64, 1 / 4
TILES = (M // GPU_TILE.rows) * (256 // GPU_TILE.cols)
NAME = "model.layers.0.self_attn.o_proj.weight"
PICKS = 20
MAX_AGE_S = 60
# Long before the tests run, as a transcript is when a verifier reads it.
ISSUED = 1000.0
TARGET = Target.for_win_probability(WIN, K)


def _issuer():
    return JobIssuer(TARGET, interval_s=60, max_age_s=MAX_AGE_S, weights_key_interval_s=300)


@pytest.fixture(scope="module")
def weights():
    return np.random.default_rng(1).standard_normal((256, K), dtype=np.float32) * 0.02


@pytest.fixture(scope="module")
def declared(weights):
    return DeclaredWeights.encode({NAME: weights})


@pytest.fixture
def key():
    return BeaconKey(bytes(32))


@pytest.fixture
def verifier(declared, key):
    return TranscriptVerifier(_issuer(), declared, key.public, PICKS)


class Beacon:
    """Calls a beacon in process, at a time the test sets."""

    def __init__(self, key, now=ISSUED):
        self.service, self.now = BeaconService(_issuer(), key), now

    def call(self, method, params=None):
        return self.service.dispatch(method, params, self.now)


def _written(path, declared, beacon, stamped_at=ISSUED + MAX_AGE_S, seed=7):
    """One multiplication committed and opened in the transcript, its commitment stamped at the given time."""
    job = beacon.call(PluginCall.GET_JOB)
    beacon.now = stamped_at
    A, B = random_activations(M, K, seed=seed), declared.matrices[NAME]
    result = TileCommitter(beacon, job, PICKS).record(A, B, path)
    beacon.now = ISSUED
    return result


def test_transcript_holds_the_signed_job_the_stamped_commitment_and_each_pick_s_opening(declared, key, tmp_path):
    path, beacon = tmp_path / "transcript.jsonl", Beacon(key)
    result = _written(path, declared, beacon)
    (method, commit), *openings = records(path)
    assert method == CommitmentCall.COMMIT and result["tiles"] == TILES
    job = key.public.job(commit["mining_job"], TARGET)
    assert job == beacon.service.issuer.current(now=ISSUED)
    products = tuple(ProductClaim.from_dict(claim) for claim in commit["products"])
    commitment = Commitment(job.header, bytes.fromhex(commit["root"]), products)
    assert key.public.stamped_time(commitment.digest(), commit[TIMESTAMP]) == ISSUED + MAX_AGE_S
    assert [method for method, _ in openings] == [CommitmentCall.OPEN] * result["picked"]
    assert [opening["index"] for _, opening in openings] == sorted(set(commitment.picks(PICKS)))
    assert {opening["commitment"] for _, opening in openings} == {commitment.digest().hex()}


def test_lines_that_are_no_calls_read_as_nothing(tmp_path):
    path = tmp_path / "transcript.jsonl"
    with path.open("w") as file:
        file.write('not json\n[1, 2]\n"text"\n' + "[" * 100_000 + "\n\n")
        append(file, CommitmentCall.OPEN, {"index": 3})
        file.write('{"params": {}}\n')
    with path.open("ab") as file:
        file.write(b'{"method": "\xff"}\n')
    assert list(records(path)) == [(None, None)] * 5 + [(CommitmentCall.OPEN, {"index": 3}), (None, {}), (None, None)]


def _checked(path, verifier, tmp_path):
    """The verdicts on a transcript's lines, as the service logs them."""
    log = tmp_path / f"log-{os.urandom(4).hex()}.jsonl"
    check(path, VerifierService(verifier, log))
    return [json.loads(line) for line in log.read_text().splitlines()]


def _rewritten(path, change):
    """The transcript with change(params) in place of its commitment's params."""
    (method, commit), *openings = records(path)
    changed = path.with_name(f"changed-{os.urandom(4).hex()}.jsonl")
    with changed.open("w") as file:
        for method, params in [(method, change(commit)), *openings]:
            append(file, method, params)
    return changed


def _refused(path, verifier, tmp_path, check_name):
    """Whether the commitment fails the named check, every opening is refused, and nothing is credited."""
    commit, *openings = _checked(path, verifier, tmp_path)
    assert not commit["accepted"] and commit["check"] == check_name, commit
    assert openings and {opening["reason"] for opening in openings} == {"unknown commitment"}
    return CommittedWork([commit, *openings]).credited() == 0


def test_honest_transcript_earns_its_credit_long_after_it_was_written(verifier, declared, key, tmp_path):
    path = tmp_path / "transcript.jsonl"
    _written(path, declared, Beacon(key))
    assert time.time() - ISSUED > verifier.issuer.keep_s
    commit, *openings = _checked(path, verifier, tmp_path)
    assert commit["accepted"] and commit["work"] == TILES * GPU_TILE.outputs * K
    assert all(opening["accepted"] for opening in openings) and openings[-1]["completes"]
    work = CommittedWork([commit, *openings])
    without_hash = work.bad_draws[commit["commitment"]]
    assert work.credited() == pytest.approx(commit["work"] * (1 - CommittedWork.bad_share(without_hash, PICKS)))
    assert 0 < work.credited() < commit["work"]

    # Read again by the same verifier, the transcript earns nothing more.
    again = _checked(path, verifier, tmp_path)
    assert again[0]["check"] == "new_tile" and not any(opening["accepted"] for opening in again[1:])


def test_commitment_stamped_after_the_maximum_job_age_is_refused(verifier, declared, key, tmp_path):
    late, early = tmp_path / "late.jsonl", tmp_path / "early.jsonl"
    _written(late, declared, Beacon(key), stamped_at=ISSUED + MAX_AGE_S + 1)
    _written(early, declared, Beacon(key), stamped_at=ISSUED - 1)
    assert _refused(late, verifier, tmp_path, "on_time") and _refused(early, verifier, tmp_path, "on_time")


def test_forged_or_missing_timestamp_is_refused(verifier, declared, key, tmp_path):
    path, other, beacon = tmp_path / "late.jsonl", tmp_path / "other.jsonl", Beacon(key)
    _written(path, declared, beacon, stamped_at=ISSUED + MAX_AGE_S + 1)
    _written(other, declared, beacon, seed=8)
    on_time = {"time": ISSUED + 1}
    of_another_commitment = next(records(other))[1][TIMESTAMP]
    by_another_key = BeaconKey(os.urandom(32)).timestamp(bytes(32), ISSUED + 1)
    forgeries = [
        lambda commit: {**commit, TIMESTAMP: {**commit[TIMESTAMP], **on_time}},
        lambda commit: {**commit, TIMESTAMP: of_another_commitment},
        lambda commit: {**commit, TIMESTAMP: by_another_key},
        lambda commit: {**commit, TIMESTAMP: on_time},
        lambda commit: {**commit, TIMESTAMP: {"time": "soon"}},
        lambda commit: {**commit, TIMESTAMP: {**commit[TIMESTAMP], "time": 10**400}},
        lambda commit: {**commit, TIMESTAMP: {**commit[TIMESTAMP], "time": float("nan")}},
        lambda commit: {name: value for name, value in commit.items() if name != TIMESTAMP},
    ]
    for forge in forgeries:
        assert _refused(_rewritten(path, forge), verifier, tmp_path, "on_time")


def test_job_the_beacon_did_not_sign_is_refused(verifier, declared, key, tmp_path):
    path, own = tmp_path / "late.jsonl", tmp_path / "own.jsonl"
    _written(path, declared, Beacon(key), stamped_at=ISSUED + MAX_AGE_S + 1)

    def with_job(change):
        return lambda commit: {**commit, "mining_job": change(commit["mining_job"])}

    forgeries = [
        # Issued a second later, the job would be young enough at the commitment's timestamp.
        with_job(lambda job: {**job, BEACON: {**job[BEACON], "issued_at": ISSUED + 1}}),
        with_job(lambda job: {**job, BEACON: {**job[BEACON], "issued_at": 10**400}}),
        with_job(lambda job: {name: value for name, value in job.items() if name != BEACON}),
        with_job(lambda job: {**job, BEACON: {**job[BEACON], "signature": "00" * 64}}),
        lambda commit: {**commit, "mining_job": None},
    ]
    for forge in forgeries:
        assert _refused(_rewritten(path, forge), verifier, tmp_path, "issued_job")
    _written(own, declared, Beacon(BeaconKey(os.urandom(32))))
    assert _refused(own, verifier, tmp_path, "issued_job")


def test_beacon_with_another_target_is_refused(declared, key, tmp_path):
    path = tmp_path / "transcript.jsonl"
    _written(path, declared, Beacon(key))
    issuer = JobIssuer(TARGET.easier(2), interval_s=60, max_age_s=MAX_AGE_S, weights_key_interval_s=300)
    assert _refused(path, TranscriptVerifier(issuer, declared, key.public, PICKS), tmp_path, "issued_job")


def test_only_commitments_and_openings_of_a_transcript_are_judged(verifier, declared, key, tmp_path):
    path, mixed, beacon = tmp_path / "transcript.jsonl", tmp_path / "mixed.jsonl", Beacon(key)
    _written(path, declared, beacon)
    commit, *openings = records(path)
    with mixed.open("w") as file:
        file.write("not json\n")
        append(file, CommitmentCall.COMMIT, None)
        append(file, *commit)
        append(file, PluginCall.GET_JOB, {})
        append(file, PluginCall.SUBMIT_PROOF, {"plain_proof": "", "mining_job": beacon.call(PluginCall.GET_JOB)})
        append(file, CommitmentCall.OPEN, {"commitment": [], "index": 0})
        for opening in openings:
            append(file, *opening)
    verdicts = _checked(mixed, verifier, tmp_path)
    assert [verdict["accepted"] for verdict in verdicts[:3]] == [False, True, False]
    assert len(verdicts) == 3 + len(openings) and all(verdict["accepted"] for verdict in verdicts[3:])
    assert "fully opened: 1" in CommittedWork(verdicts).summary()


def test_cpu_prover_writes_a_transcript_that_checks_without_the_beacon(weights, key, tmp_path, capsys):
    file, settings, key_file = tmp_path / "w.safetensors", tmp_path / "settings.toml", tmp_path / "beacon.key"
    save_file({NAME: torch.from_numpy(weights).to(torch.bfloat16)}, str(file))
    settings.write_text(f"max_hidden_share = 0.9\nmax_job_age_s = {MAX_AGE_S}\n")
    assert picks_for(0.9) == PICKS
    key = BeaconKey.load(key_file)
    sock, transcript, log = str(tmp_path / "beacon.sock"), tmp_path / "transcript.jsonl", tmp_path / "log.jsonl"
    prove = ["prove", "--weights", str(file), "--matrix", NAME, "--socket", sock, "--proofs", "1", "--m", str(M)]
    server = BeaconService(JobIssuer(ProtocolSettings.load(settings).target(), 5, MAX_AGE_S, 300), key).start(sock)
    try:
        main([*prove, "--commit-tiles", "--transcript", str(transcript), "--settings", str(settings)])
    finally:
        stop_server(server)
    with pytest.raises(SystemExit):
        main([*prove, "--transcript", str(transcript)])
    check_transcript = ["check-transcript", str(transcript), "--weights", str(file), "--settings", str(settings)]
    main([*check_transcript, "--beacon-key", key.public.raw.hex(), "--log", str(log)])
    main(["summarize", str(log)])
    assert "fully opened: 1" in capsys.readouterr().out
