"""Checks a transcript: committed tiles read from a file, with the beacon's signatures in place of a clock."""

from __future__ import annotations

from pathlib import Path

from ..beacon.signatures import BeaconPublicKey
from ..setup.declared_weights import DeclaredWeights
from ..transcript import TIMESTAMP, records
from .checks import Rejection, Submission, Verdict
from .commitments import Commitment, CommitmentCall, CommittedTilesVerifier, CommitVerdict
from .jobs import Job, JobIssuer
from .service import VerifierService


class TranscriptVerifier(CommittedTilesVerifier):
    """Takes commitments and openings however long after the prover wrote them.

    A job is an issued one if the beacon signed it. A commitment is as old as
    the beacon's timestamp of its digest says, and that timestamp has to be
    within the maximum job age of the job's issue time. An opening has no
    deadline. The issuer issues nothing here: it keeps the jobs the transcript
    shows.
    """

    def __init__(self, issuer: JobIssuer, weights: DeclaredWeights, beacon: BeaconPublicKey, picks: int = 1):
        super().__init__(issuer, weights, picks=picks)
        self.beacon = beacon
        # When the beacon saw each accepted commitment.
        self._stamped: dict[str, float] = {}

    def commit(self, params: object, now: float | None = None) -> CommitVerdict:
        stamp = params.get(TIMESTAMP) if isinstance(params, dict) else None
        claimed = stamp.get("time") if isinstance(stamp, dict) else None
        if type(claimed) not in (int, float):
            return CommitVerdict(False, "no timestamp of the commitment", "on_time")
        verdict = super().commit(params, claimed)
        if verdict.accepted:
            self._stamped[verdict.commitment] = claimed
        return verdict

    def open(self, params: object, now: float | None = None) -> Verdict:
        """Ages the opening as its commitment was, so that it is never late."""
        name = params.get("commitment") if isinstance(params, dict) else None
        return super().open(params, self._stamped.get(name) if isinstance(name, str) else None)

    def _check_issued_job(self, s: Submission, job_message: object) -> None:
        job = self.beacon.job(job_message, self.issuer.target)
        if job is None:
            raise Rejection("issued_job", "unknown job: not signed by the beacon")
        if self.issuer.lookup(job.header) is None:
            self.issuer.remember(job)
        super()._check_issued_job(s, job_message)

    def _claims(self, job: Job, params: dict) -> Commitment:
        """The commitment is aged at the time its timestamp claims, so the beacon has to have signed that time."""
        commitment = super()._claims(job, params)
        if self.beacon.stamped_time(commitment.digest(), params[TIMESTAMP]) is None:
            raise Rejection("on_time", "the commitment's timestamp is not signed by the beacon")
        return commitment


def check(transcript: Path, service: VerifierService) -> None:
    """Has the service's verifier judge each commitment and opening of the transcript, and logs the verdicts."""
    for method, params in records(transcript):
        if method in tuple(CommitmentCall):
            service.dispatch(method, params)
