"""A transcript: the prover writes its commitments and openings to a file, and a verifier checks them later."""

import os

import pytest
from helpers import MAX_KEY_AGE_S, O_PROJ, PICKS, TILES, W_INTERVAL_S, multiplied, random_weights

from pouw.beacon.issuer import KeyIssuer
from pouw.beacon.service import TIMESTAMP_CALL, BeaconService
from pouw.beacon.signatures import SIGNATURE, BeaconKey
from pouw.setup.declared_weights import DeclaredWeights
from pouw.transcript import COMMIT, OPEN, TIMESTAMP, append, records
from pouw.upstream import GET_KEYS
from pouw.verifier.check import Check, Verifier
from pouw.verifier.key_source import SignedKeys
from pouw.verifier.service import VerifierService

# Long before the tests run, as a transcript is when a verifier reads it.
ISSUED = 1000


@pytest.fixture(scope="module")
def declared():
    return DeclaredWeights.quantize({O_PROJ: random_weights()})


@pytest.fixture
def key():
    return BeaconKey(bytes(32))


@pytest.fixture
def verifier(declared, key):
    return Verifier(SignedKeys(key.public), declared, PICKS, MAX_KEY_AGE_S)


@pytest.fixture
def beacon(key):
    return BeaconService(KeyIssuer(60, W_INTERVAL_S), key)


def _written(path, declared, beacon, stamped_at=ISSUED + MAX_KEY_AGE_S, seed=7, multiplications=1):
    """A commitment and its openings in the transcript, with the commitment stamped at the given time."""
    matrices = [declared.matrices[O_PROJ]] * multiplications
    prover = multiplied(beacon.dispatch(GET_KEYS, None, ISSUED), *matrices, seed=seed)
    commitment = prover.commit()
    digest = {"commitment": prover.commitment.digest.hex()}
    commitment[TIMESTAMP] = beacon.dispatch(TIMESTAMP_CALL, digest, stamped_at)
    with path.open("a") as file:
        append(file, COMMIT, commitment)
        for opening in prover.openings():
            append(file, OPEN, opening)
    return path


def _checked(path, verifier):
    """The verdicts on a transcript's lines: the commitments', and the openings'."""
    verdicts = [
        (verifier.commit if method == COMMIT else verifier.open)(params)
        for method, params in records(path)
        if method in (COMMIT, OPEN)
    ]
    return [v for v in verdicts if hasattr(v, "work")], [v for v in verdicts if hasattr(v, "credit")]


def _refused(path, verifier):
    """The check that the transcript's one commitment fails, once every opening is refused with it."""
    (commitment,), openings = _checked(path, verifier)
    assert not commitment.accepted
    assert openings and {opening.reason for opening in openings} == {"unknown commitment"}
    return commitment.check


def _rewritten(path, change):
    """The transcript with change(params) in place of its commitment's params."""
    (method, commitment), *openings = records(path)
    changed = path.with_name(f"changed-{os.urandom(4).hex()}.jsonl")
    with changed.open("w") as file:
        for method, params in [(method, change(commitment)), *openings]:
            append(file, method, params)
    return changed


def test_honest_transcript_is_credited_long_after_it_was_written(verifier, declared, beacon, tmp_path):
    path = _written(tmp_path / "transcript.jsonl", declared, beacon)
    (commitment,), openings = _checked(path, verifier)
    assert commitment.accepted and commitment.tiles == TILES and commitment.key_age_s == MAX_KEY_AGE_S
    assert all(opening.accepted for opening in openings) and openings[-1].credit > 0


def test_multiplication_in_two_transcripts_is_credited_once(verifier, declared, beacon, tmp_path):
    first = _written(tmp_path / "first.jsonl", declared, beacon)
    # The same multiplication, committed beside a new one and stamped again.
    second = _written(tmp_path / "second.jsonl", declared, beacon, stamped_at=ISSUED + 1, multiplications=2)
    assert _checked(first, verifier)[1][-1].credit > 0
    assert _refused(second, verifier) == Check.NEW_WORK
    assert _refused(first, verifier) == Check.NEW_WORK


def test_commitment_stamped_when_its_key_was_not_fresh_is_refused(verifier, declared, beacon, tmp_path):
    late = _written(tmp_path / "late.jsonl", declared, beacon, stamped_at=ISSUED + MAX_KEY_AGE_S + 1)
    early = _written(tmp_path / "early.jsonl", declared, beacon, stamped_at=ISSUED - 1)
    assert _refused(late, verifier) == _refused(early, verifier) == Check.FRESH_KEY


def test_forged_or_missing_timestamp_is_refused(verifier, declared, beacon, tmp_path):
    path = _written(tmp_path / "late.jsonl", declared, beacon, stamped_at=ISSUED + MAX_KEY_AGE_S + 1)
    other = _written(tmp_path / "other.jsonl", declared, beacon, seed=8)
    of_another_commitment = next(records(other))[1][TIMESTAMP]
    by_another_beacon = BeaconKey(os.urandom(32)).timestamp(bytes(32), ISSUED + 1)
    forgeries = [
        lambda c: {**c, TIMESTAMP: {**c[TIMESTAMP], "time": ISSUED + 1}},
        lambda c: {**c, TIMESTAMP: of_another_commitment},
        lambda c: {**c, TIMESTAMP: by_another_beacon},
        lambda c: {name: value for name, value in c.items() if name != TIMESTAMP},
    ]
    assert {_refused(_rewritten(path, forge), verifier) for forge in forgeries} == {Check.FRESH_KEY}


def test_keys_that_the_beacon_did_not_sign_are_refused(verifier, declared, beacon, tmp_path):
    path = _written(tmp_path / "transcript.jsonl", declared, beacon)
    unsigned = _rewritten(path, lambda c: {**c, "keys": {**c["keys"], SIGNATURE: "00" * 64}})
    own = _written(tmp_path / "own.jsonl", declared, BeaconService(beacon.issuer, BeaconKey(os.urandom(32))))
    assert _refused(unsigned, verifier) == _refused(own, verifier) == Check.FRESH_KEY


def test_service_judges_only_a_transcript_s_commitments_and_openings(verifier, declared, beacon, tmp_path, capsys):
    path, mixed = _written(tmp_path / "transcript.jsonl", declared, beacon), tmp_path / "mixed.jsonl"
    with mixed.open("w") as file:
        file.write("not json\n")
        append(file, COMMIT, None)
        append(file, GET_KEYS, {})
        file.write(path.read_text())
        append(file, [], {})
    VerifierService(verifier).check_transcript(mixed)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 + len(path.read_text().splitlines())
    assert ['"accepted": true' in line for line in lines] == [False] + [True] * (len(lines) - 1)


def test_lines_that_are_no_calls_read_as_nothing(tmp_path):
    path = tmp_path / "transcript.jsonl"
    with path.open("w") as file:
        file.write('not json\n[1, 2]\n"text"\n' + "[" * 100_000 + "\n\n")
        append(file, OPEN, {"tile": 3})
        file.write('{"params": {}}\n')
    with path.open("ab") as file:
        file.write(b'{"method": "\xff"}\n')
    assert list(records(path)) == [(None, None)] * 5 + [(OPEN, {"tile": 3}), (None, {}), (None, None)]
