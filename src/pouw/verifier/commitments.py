"""Committed tiles: the sampling mode in which the verifier picks the tiles to prove.

In the dynamic mode a tile is proven when its own hash meets the target, so
the pick rests on the hash being out of the prover's hands. Here the prover
first commits to every tile's hash under a job, with one Merkle root, and
the verifier then picks tiles with its own random bits. The prover proves each
picked tile, and the verifier accepts it only if the hash it recomputes is the
committed one. Every pick has to pass: the picks are a sample of all the
committed tiles, and one failure says some of the rest are false too.
"""

from __future__ import annotations

import base64
import os
import random
import time
from dataclasses import dataclass, field
from enum import StrEnum

from ..hash_tree import HashTree
from ..setup.declared_weights import DeclaredWeights
from ..upstream import GPU_TILE, WeightsKey
from .checks import Rejection, Submission, Verdict, Verifier
from .jobs import Job, JobIssuer

HASH_BYTES = 32
# The leaf of a tile that upstream's acceptance rule rejects, which has no hash and earns no credit.
NO_HASH = bytes(HASH_BYTES)
MAX_PRODUCTS = 1024
MAX_ROWS = 1 << 24
# About what one H100 computes in a minute, so a claim costs the verifier little whatever it says.
MAX_TILES = 1 << 34
COMMITMENT_ID_BYTES = 8


class CommitmentCall(StrEnum):
    # The prover commits to every tile of the multiplications it ran under a job, and gets the picks back.
    COMMIT = "commitTiles"
    # The prover proves one picked tile.
    REVEAL = "revealTile"


@dataclass(frozen=True)
class ProductClaim:
    """One multiplication a commitment covers: its shape, and the Merkle roots that fix both matrices."""

    m: int
    n: int
    k: int
    a_roots: tuple[bytes, bytes]
    b_roots: tuple[bytes, bytes]
    weights_key: WeightsKey

    @classmethod
    def from_dict(cls, claim: object) -> ProductClaim:
        """Raises ValueError, KeyError, or TypeError for a malformed claim."""
        m, n, k = (claim[name] for name in ("m", "n", "k"))
        if not all(type(size) is int and 0 < size <= MAX_ROWS for size in (m, n, k)):
            raise ValueError("sizes out of range")
        a_roots, b_roots = (tuple(bytes.fromhex(root) for root in claim[name]) for name in ("a_roots", "b_roots"))
        if [len(root) for root in (*a_roots, *b_roots)] != [HASH_BYTES] * 4:
            raise ValueError("each matrix has two 32-byte roots")
        return cls(m, n, k, a_roots, b_roots, WeightsKey(base64.b64decode(claim["weights_key"], validate=True)))

    def to_dict(self) -> dict:
        return {
            "m": self.m,
            "n": self.n,
            "k": self.k,
            "a_roots": [root.hex() for root in self.a_roots],
            "b_roots": [root.hex() for root in self.b_roots],
            "weights_key": base64.b64encode(self.weights_key.raw).decode("ascii"),
        }

    @property
    def tiles(self) -> int:
        return (self.m // GPU_TILE.rows) * (self.n // GPU_TILE.cols)

    def corner(self, tile: int) -> tuple[int, int]:
        """The first row of A and of B of this multiplication's tile, counted row by row."""
        row, col = divmod(tile, self.n // GPU_TILE.cols)
        return row * GPU_TILE.rows, col * GPU_TILE.cols


@dataclass
class Commitment:
    job: Job
    root: bytes
    products: list[ProductClaim]
    # When the verifier returned the picks, which starts the time the prover has to prove them.
    picked_at: float = 0.0
    # Tile indexes the verifier picked that the prover hasn't proven yet.
    unproven: set[int] = field(default_factory=set)

    @property
    def tiles(self) -> int:
        return sum(p.tiles for p in self.products)

    def tile(self, index: int) -> tuple[ProductClaim, int, int]:
        """The multiplication and corner of the tile at index. Tiles run through the products in order."""
        for product in self.products:
            if index < product.tiles:
                return product, *product.corner(index)
            index -= product.tiles
        raise IndexError(index)


@dataclass
class CommitVerdict:
    accepted: bool
    reason: str
    check: str | None = None
    job_id: str | None = None
    commitment: str | None = None
    tiles: int = 0
    # Multiply-adds of every committed tile.
    work: float = 0.0
    picks: list[int] = field(default_factory=list)
    weights: list[str] = field(default_factory=list)
    gpu_id: str | None = None


class CommittedTilesVerifier(Verifier):
    """Takes commitments and proofs of picked tiles in place of proofs of winning tiles."""

    def __init__(self, issuer: JobIssuer, weights: DeclaredWeights, attribute_gpus: bool = False):
        super().__init__(issuer, weights, attribute_gpus)
        self._commitments: dict[str, Commitment] = {}
        # The multiplications already committed under each job, so none is counted twice.
        self._committed: dict[bytes, set[ProductClaim]] = {}
        self._random = random.SystemRandom()

    def check(self, encoded_proof: object, job_message: object, now: float | None = None) -> Verdict:
        return Verdict(False, "").reject("issued_job", "this verifier picks the tiles: commit them first")

    def commit(self, params: object, now: float | None = None) -> CommitVerdict:
        v = CommitVerdict(False, "")
        s = Submission(Verdict(False, ""), time.time() if now is None else now)
        try:
            if not isinstance(params, dict):
                raise Rejection("issued_job", "malformed request: params is not an object")
            self._check_issued_job(s, params.get("mining_job"))
            v.job_id, v.gpu_id = s.verdict.job_id, s.verdict.gpu_id
            self._check_on_time(s)
            products, root = self._claims(params)
            v.weights = [self._declared_matrix(s.job, product) for product in products]
            commitment = Commitment(s.job, root, products)
            v.tiles = commitment.tiles
            if v.tiles > MAX_TILES:
                raise Rejection("committed_tiles", f"more than {MAX_TILES} tiles in one commitment")
            v.work = float(sum(p.tiles * GPU_TILE.outputs * p.k for p in products))
            self._claim_products(s.job, products)
        except Rejection as r:
            v.check, v.reason = r.check, r.reason
            return v
        v.picks = self._pick(commitment)
        commitment.unproven = set(v.picks)
        commitment.picked_at = s.now if now is not None else time.time()
        v.commitment = os.urandom(COMMITMENT_ID_BYTES).hex()
        with self._lock:
            self._commitments[v.commitment] = commitment
        v.accepted, v.reason = True, "ok"
        return v

    def reveal(self, params: object, now: float | None = None) -> Verdict:
        s = Submission(Verdict(False, ""), time.time() if now is None else now)
        try:
            commitment, index = self._picked_tile(s, params)
            self._check_proof_decodes(s, params.get("plain_proof"))
            self._check_gpu_format(s)
            self._check_committed_tile(s, commitment, index, params.get("path"))
            self._claim_pick(commitment, index)
        except Rejection as r:
            return s.verdict.reject(r.check, r.reason)
        s.verdict.accepted, s.verdict.reason = True, "ok"
        return s.verdict

    def _claims(self, params: dict) -> tuple[list[ProductClaim], bytes]:
        try:
            root = bytes.fromhex(params["root"])
            products = [ProductClaim.from_dict(claim) for claim in params["products"]]
        except (ValueError, KeyError, TypeError) as e:
            raise Rejection("committed_tiles", f"malformed commitment: {e}") from e
        if len(root) != HASH_BYTES or not 0 < len(products) <= MAX_PRODUCTS or len(set(products)) != len(products):
            raise Rejection(
                "committed_tiles", f"malformed commitment: one root and 1 to {MAX_PRODUCTS} distinct products"
            )
        return products, root

    def _declared_matrix(self, job: Job, product: ProductClaim) -> str:
        if product.weights_key not in job.weights_keys:
            raise Rejection("valid_proof", "weights key is not one the job lists")
        if not self.weights.has_shape(product.n, product.k):
            raise Rejection("declared_weights", f"no declared matrix has shape {product.n} x {product.k}")
        if product.m < GPU_TILE.rows:
            raise Rejection("committed_tiles", "a multiplication with no whole tile")
        name = self.weights.match(product.weights_key, product.n, product.k, product.b_roots)
        if name is None:
            raise Rejection("declared_weights", "weight matrix is not one of the declared model's matrices")
        return name

    def _claim_products(self, job: Job, products: list[ProductClaim]) -> None:
        with self._lock:
            if self.issuer.lookup(job.header) is None:
                raise Rejection("issued_job", "unknown job: forgotten while its commitment was checked")
            committed = self._committed.setdefault(job.header.raw, set())
            if committed & set(products):
                raise Rejection("new_tile", "duplicate: a multiplication was already committed under this job")
            committed.update(products)

    def _pick(self, commitment: Commitment) -> list[int]:
        """Each tile with the chance the target gives it, drawn only now that the root fixes every hash."""
        picks, first = [], 0
        for product in commitment.products:
            count = self._random.binomialvariate(product.tiles, commitment.job.target.win_probability(product.k))
            picks += [first + i for i in self._random.sample(range(product.tiles), count)]
            first += product.tiles
        return sorted(picks)

    def _picked_tile(self, s: Submission, params: object) -> tuple[Commitment, int]:
        if not isinstance(params, dict):
            raise Rejection("committed_tiles", "malformed request: params is not an object")
        s.verdict.commitment, index = params.get("commitment"), params.get("index")
        s.verdict.tile = index if type(index) is int else None
        with self._lock:
            commitment = self._commitments.get(s.verdict.commitment) if isinstance(s.verdict.commitment, str) else None
        if commitment is None:
            raise Rejection("committed_tiles", "unknown commitment")
        s.job = commitment.job
        s.verdict.job_id, s.verdict.gpu_id = s.job.job_id, s.job.gpu_id
        s.verdict.job_age_s = s.now - commitment.picked_at
        if type(index) is not int or index not in commitment.unproven:
            raise Rejection("committed_tiles", "not a tile the verifier picked and still waits for")
        self._check_on_time(s)
        return commitment, index

    def _check_committed_tile(self, s: Submission, commitment: Commitment, index: int, path: object) -> None:
        product, row, col = commitment.tile(index)
        proof, v = s.proof, s.verdict
        opened = (proof.shape, proof.corner, proof.activation_roots, proof.weight_roots, proof.weights_key)
        if opened != (
            (product.m, product.n, product.k),
            (row, col),
            product.a_roots,
            product.b_roots,
            product.weights_key,
        ):
            raise Rejection("committed_tiles", "proof is of another tile than the one picked")
        tile_hash, problem = proof.tile_hash(s.job.header)
        if problem:
            raise Rejection("valid_proof", f"proof verification failed: {problem}")
        try:
            siblings = [bytes.fromhex(sibling) for sibling in path]
        except (ValueError, TypeError) as e:
            raise Rejection("committed_tiles", "malformed path") from e
        if HashTree.root_of(tile_hash or NO_HASH, index, commitment.tiles, siblings) != commitment.root:
            raise Rejection("committed_tiles", "the tile's hash is not the committed one")
        v.weight = self.weights.match(product.weights_key, product.n, product.k, product.b_roots)
        v.hashed = tile_hash is not None

    def _claim_pick(self, commitment: Commitment, index: int) -> None:
        with self._lock:
            if index not in commitment.unproven:
                raise Rejection("new_tile", "duplicate: this tile was already proven")
            commitment.unproven.discard(index)

    def _forget_tiles(self, headers: list[bytes]) -> None:
        super()._forget_tiles(headers)
        forgotten = set(headers)
        with self._lock:
            for header in headers:
                self._committed.pop(header, None)
            self._commitments = {i: c for i, c in self._commitments.items() if c.job.header.raw not in forgotten}
