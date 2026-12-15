"""The checks every proof must pass, and the work an accepted proof stands for.

Each check is one method, run in order. Two checks take two steps, so that
upstream's verify, the costly step, runs only on a proof in the GPU prover's
format whose weight matrix has a declared shape.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass

from ..setup.declared_weights import DeclaredWeights
from ..upstream import GPU_FORMAT, GPU_TILE, JobMessage, Proof
from ..upstream.known_weights import PREFIX as KNOWN_WEIGHTS_PREFIX
from ..upstream.known_weights import KnownWeightsProof
from .jobs import MAX_GPU_ID_LEN, Job, JobIssuer

CHECKS = {
    "issued_job": "The proof's job was issued by this verifier, and came back unchanged",
    "on_time": "The job is no older than the maximum age",
    "valid_proof": "The proof has the GPU prover's format, and upstream's verify finds the tile wins",
    "declared_weights": "The weight matrix's shape and Merkle roots match one of the declared model's matrices",
    "new_tile": "Nobody submitted this tile before",
    "committed_tiles": "With committed tiles: the tile is one the commitment picks, and its hash is the committed one",
}
# Upstream's verify can quote a proof's own contents in its message.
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
    win_probability: float | None = None
    # Multiply-adds the proof stands for: the tile's work divided by its chance to win.
    work: float = 0.0
    job_age_s: float | None = None
    gpu_id: str | None = None
    # With committed tiles: the commitment a picked tile's opening answers, and whether the tile has a hash.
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
    """One proof submission as the checks take it apart: its verdict so far, and what they parsed."""

    verdict: Verdict
    now: float
    job: Job | None = None
    proof: Proof | None = None
    proof_digest: bytes | None = None


class Verifier:
    def __init__(self, issuer: JobIssuer, weights: DeclaredWeights, attribute_gpus: bool = False):
        self.issuer = issuer
        self.weights = weights
        self.attribute_gpus = attribute_gpus
        # A digest of each tile's accepted proof, by the tile's ID, under each job the issuer still knows.
        self._seen_tiles: dict[bytes, dict[bytes, bytes]] = {}
        self._lock = threading.Lock()
        issuer.on_forget = self._forget_tiles

    def issue(self, params: object = None, now: float | None = None) -> Job:
        """The job for a job request: the requesting GPU's own, or the shared one."""
        return self.issuer.current(now, self._gpu_id(params))

    def _gpu_id(self, params: object) -> str | None:
        if not self.attribute_gpus or not isinstance(params, dict):
            return None
        gpu_id = params.get("gpu_id")
        if gpu_id is not None and not (isinstance(gpu_id, str) and 0 < len(gpu_id) <= MAX_GPU_ID_LEN):
            raise ValueError(f"gpu_id must be a string of 1 to {MAX_GPU_ID_LEN} characters")
        return gpu_id

    def check_submission(self, params: object, now: float | None = None) -> Verdict:
        """The verdict on a proof submission's params, whatever their shape."""
        if not isinstance(params, dict):
            return Verdict(False, "").reject("issued_job", "malformed request: params is not an object")
        return self.check(params.get("plain_proof"), params.get("mining_job"), now)

    def check(self, encoded_proof: object, job_message: object, now: float | None = None) -> Verdict:
        s = Submission(Verdict(False, ""), time.time() if now is None else now)
        try:
            self._check_issued_job(s, job_message)
            self._check_on_time(s)
            self._check_proof_decodes(s, encoded_proof)
            self._check_gpu_format(s)
            self._check_listed_weights_key(s)
            self._check_declared_shape(s)
            self._check_new_tile(s)
            self._check_tile_wins(s)
            self._check_declared_matrix(s)
            self._claim_tile(s)
        except Rejection as r:
            return s.verdict.reject(r.check, r.reason)
        s.verdict.win_probability = s.job.target.win_probability(s.verdict.k)
        s.verdict.work = GPU_TILE.outputs * s.verdict.k / s.verdict.win_probability
        s.verdict.accepted, s.verdict.reason = True, "ok"
        return s.verdict

    def _check_issued_job(self, s: Submission, job_message: object) -> None:
        message = JobMessage.from_dict(job_message)
        if message is None:
            raise Rejection("issued_job", "malformed job: no base64 incomplete_header_bytes")
        s.job = self.issuer.lookup(message.header)
        if s.job is None:
            raise Rejection("issued_job", "unknown job: not issued by this verifier")
        v = s.verdict
        v.job_id, v.job_age_s, v.gpu_id = s.job.job_id, s.now - s.job.issued_at, s.job.gpu_id
        if message != s.job.message():
            raise Rejection("issued_job", "job fields differ from what was issued")

    def _check_on_time(self, s: Submission) -> None:
        if not 0 <= s.verdict.job_age_s <= self.issuer.max_age_s:
            raise Rejection("on_time", f"stale job: issued {s.verdict.job_age_s:.1f}s ago")

    def _check_proof_decodes(self, s: Submission, encoded_proof: object) -> None:
        if not isinstance(encoded_proof, str):
            raise Rejection("valid_proof", "malformed proof: plain_proof is not a string")
        try:
            compact = (
                KnownWeightsProof.decode(encoded_proof) if encoded_proof.startswith(KNOWN_WEIGHTS_PREFIX) else None
            )
            s.proof = compact.proof if compact is not None else Proof.decode(encoded_proof)
        except ValueError as e:
            raise Rejection("valid_proof", f"malformed proof: {e}") from e
        if s.proof.is_moe:
            raise Rejection("valid_proof", "MoE proofs are not supported")
        v = s.verdict
        v.m, v.n, v.k = s.proof.shape
        v.row, v.col = s.proof.corner
        if compact is not None:
            self._check_gpu_format(s)
            self._check_listed_weights_key(s)
            self._check_declared_shape(s)
            self._check_declared_matrix(s)
            try:
                s.proof = compact.hydrate(self.weights.matrices[v.weight])
            except ValueError as e:
                raise Rejection("valid_proof", f"malformed compact proof: {e}") from e
            encoded_proof = s.proof.encode()
        s.proof_digest = hashlib.blake2b(encoded_proof.encode()).digest()

    def _check_gpu_format(self, s: Submission) -> None:
        """The prover writes the format, and upstream's verify would follow it, so the verifier fixes it."""
        differences = s.proof.format.differences(GPU_FORMAT)
        if differences:
            raise Rejection("valid_proof", f"format differs from the GPU prover's: {', '.join(differences)}")

    def _check_listed_weights_key(self, s: Submission) -> None:
        """Upstream's verify accepts any key the job's header leads back to, which a key can outlast its listing by."""
        if s.proof.weights_key not in s.job.weights_keys:
            raise Rejection("valid_proof", "weights key is not one the job lists")

    def _check_declared_shape(self, s: Submission) -> None:
        if not self.weights.has_shape(s.verdict.n, s.verdict.k):
            raise Rejection("declared_weights", f"no declared matrix has shape {s.verdict.n} x {s.verdict.k}")

    def _check_tile_wins(self, s: Submission) -> None:
        ok, message = s.proof.wins(s.job.header)
        if not ok:
            raise Rejection("valid_proof", f"proof verification failed: {message}")

    def _check_declared_matrix(self, s: Submission) -> None:
        v = s.verdict
        v.weight = self.weights.match(s.proof.weights_key, v.n, v.k, s.proof.weight_roots)
        if v.weight is None:
            raise Rejection("declared_weights", "weight matrix is not one of the declared model's matrices")

    def _check_new_tile(self, s: Submission) -> None:
        """Turns an accepted proof sent again away before upstream's verify, the costly step."""
        with self._lock:
            if self._seen_tiles.get(s.job.header.raw, {}).get(s.proof.tile_id()) == s.proof_digest:
                raise Rejection("new_tile", "duplicate: this tile was already submitted")

    def _claim_tile(self, s: Submission) -> None:
        """Records the tile of a proof that passed every check, so that of two copies arriving together one passes."""
        tile = s.proof.tile_id()
        with self._lock:
            if self.issuer.lookup(s.job.header) is None:
                raise Rejection("issued_job", "unknown job: forgotten while its proof was checked")
            seen = self._seen_tiles.setdefault(s.job.header.raw, {})
            if tile in seen:
                raise Rejection("new_tile", "duplicate: this tile was already submitted")
            seen[tile] = s.proof_digest

    def _forget_tiles(self, headers: list[bytes]) -> None:
        with self._lock:
            for header in headers:
                self._seen_tiles.pop(header, None)
