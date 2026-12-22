"""A transcript: the prover writes its commitments and openings to a file, and a verifier checks them later."""

import numpy as np
import pytest

from pouw.beacon.service import BeaconService
from pouw.beacon.signatures import BeaconKey
from pouw.prover.cpu_prover import TileCommitter, random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.transcript import TIMESTAMP, append, records
from pouw.upstream import GPU_TILE, PluginCall, Target
from pouw.verifier.commitments import Commitment, CommitmentCall, ProductClaim
from pouw.verifier.jobs import JobIssuer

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
    assert list(records(path)) == [(None, None)] * 5 + [(CommitmentCall.OPEN, {"index": 3}), (None, {})]
