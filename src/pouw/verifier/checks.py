"""The checks that a commitment and the proof of a picked tile share."""

from __future__ import annotations

from dataclasses import dataclass

from ..beacon.issuer import KeyIssuer, Keys
from ..setup.declared_weights import DeclaredWeights
from ..upstream import GPU_FORMAT, KeysMessage, OpenedTile

CHECKS = {
    "issued_job": "The job was issued by this verifier, and came back unchanged",
    "on_time": "The job is no older than the maximum age",
    "declared_weights": "The weight matrix's shape and Merkle roots match one of the declared model's matrices",
    "new_tile": "The multiplication was not committed before under the job, nor the tile opened before",
    "valid_proof": "The proof has the GPU prover's format, and upstream's library recomputes its tile",
    "committed_tiles": "The tile is one the commitment picks, and its hash is the committed one",
}
# Upstream's library can quote a proof's own contents in its message.
MAX_REASON_CHARS = 300


@dataclass
class Verdict:
    accepted: bool
    reason: str
    check: str | None = None
    job_id: str | None = None
    weight: str | None = None
    m: int | None = None
    n: int | None = None
    k: int | None = None
    # The first row of A and of B that the proof opens.
    row: int | None = None
    col: int | None = None
    job_age_s: float | None = None
    # The commitment a picked tile's opening answers, and whether the tile has a hash.
    commitment: str | None = None
    tile: int | None = None
    hashed: bool | None = None
    # How many of the commitment's draws picked the tile, and whether it was the last one left to open.
    draws: int | None = None
    completes: bool | None = None

    def reject(self, check: str, reason: str) -> Verdict:
        self.check, self.reason = check, reason[:MAX_REASON_CHARS]
        return self


class Rejection(Exception):
    def __init__(self, check: str, reason: str):
        super().__init__(reason)
        self.check, self.reason = check, reason


@dataclass
class Submission:
    """A commitment or an opening as the checks take it apart: its verdict so far, and what they parsed."""

    verdict: Verdict
    now: float
    job: Keys | None = None
    proof: OpenedTile | None = None


class Verifier:
    def __init__(self, issuer: KeyIssuer, weights: DeclaredWeights):
        self.issuer = issuer
        self.weights = weights

    def _check_issued_job(self, s: Submission, job_message: object) -> None:
        message = KeysMessage.from_dict(job_message)
        if message is None:
            raise Rejection("issued_job", "malformed job: no base64 incomplete_header_bytes")
        s.job = self.issuer.lookup(message.header)
        if s.job is None:
            raise Rejection("issued_job", "unknown job: not issued by this verifier")
        v = s.verdict
        v.job_id, v.job_age_s = s.job.job_id, s.now - s.job.issued_at
        if message != s.job.message():
            raise Rejection("issued_job", "job fields differ from what was issued")

    def _check_on_time(self, s: Submission) -> None:
        if not 0 <= s.verdict.job_age_s <= self.issuer.max_age_s:
            raise Rejection("on_time", f"stale job: issued {s.verdict.job_age_s:.1f}s ago")

    def _check_proof_decodes(self, s: Submission, encoded_proof: object) -> None:
        if not isinstance(encoded_proof, str):
            raise Rejection("valid_proof", "malformed proof: plain_proof is not a string")
        try:
            s.proof = OpenedTile.decode(encoded_proof)
        except ValueError as e:
            raise Rejection("valid_proof", f"malformed proof: {e}") from e
        if s.proof.is_moe:
            raise Rejection("valid_proof", "MoE proofs are not supported")
        v = s.verdict
        v.m, v.n, v.k = s.proof.shape
        v.row, v.col = s.proof.corner

    def _check_gpu_format(self, s: Submission) -> None:
        """The prover writes the format, and upstream's library would follow it, so the verifier fixes it."""
        differences = s.proof.format.differences(GPU_FORMAT)
        if differences:
            raise Rejection("valid_proof", f"format differs from the GPU prover's: {', '.join(differences)}")
