"""Committed tiles: the sampling mode in which a commitment's own hash picks the tiles to prove.

In the dynamic mode a tile is proven when its own hash meets the target, so
the pick rests on the hash being out of the prover's hands. Here the prover
commits to every tile's hash under a job, with one Merkle root, and a hash of
the job, the root, and the multiplications it covers picks tiles. The prover
opens each picked tile with its proof, and the verifier accepts it only if
the hash it recomputes is the committed one. Neither side waits for the
other: the prover computes the picks as the verifier does.

A prover can change a false leaf and commit again until the picks miss its
false tiles, at the cost of a few hashes a try. With enough picks, a
commitment with more than a small share of false work needs more tries than
a prover can make: the summary takes that to be 2^GRINDING_BITS.
"""

from __future__ import annotations

import base64
import time
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from itertools import accumulate

from blake3 import blake3

from ..hash_tree import HashTree
from ..setup.declared_weights import DeclaredWeights
from ..upstream import GPU_TILE, JobHeader, Proof, WeightsKey
from ..upstream.known_weights import PREFIX as KNOWN_WEIGHTS_PREFIX
from .checks import MAX_REASON_CHARS, Rejection, Submission, Verdict, Verifier
from .jobs import Job, JobIssuer
from .packed_qk import CAUSAL_QK

HASH_BYTES = 32
# The leaf of a tile that upstream's acceptance rule rejects, which has no hash and earns no credit.
NO_HASH = bytes(HASH_BYTES)
MAX_PRODUCTS = 1024
MAX_ROWS = 1 << 24
# About what one H100 computes in five minutes, so a claim costs the verifier little whatever it says.
MAX_TILES = 1 << 34
# Bound what a flood of commitments, which cost their sender nothing, can make the verifier keep.
MAX_COMMITMENTS_PER_JOB = 256
MAX_PRODUCTS_PER_JOB = 1 << 16
# Commitments a prover is taken to be able to try under one job, as a power of two. A try costs it
# a few hashes, and it has the job's maximum age to make them.
GRINDING_BITS = 64
SIZE_BYTES = 8
PICK_BYTES = 16
COMMITMENT, PICK = b"pouw tile commitment", b"pouw tile pick"
# The openTile field for a proof encoded with the weight matrix's rows left out.
WITHOUT_WEIGHT_ROWS = "proof_without_weight_rows"


class CommitmentCall(StrEnum):
    # The prover commits to every tile of the multiplications it ran under a job.
    COMMIT = "commitTiles"
    # The prover opens one picked tile: its proof, with or without the weight matrix's rows, and the
    # path of its hash to the committed root.
    OPEN = "openTile"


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

    def packed(self) -> bytes:
        sizes = b"".join(size.to_bytes(SIZE_BYTES, "little") for size in (self.m, self.n, self.k))
        return sizes + b"".join(self.a_roots + self.b_roots) + self.weights_key.raw

    @property
    def tiles(self) -> int:
        return (self.m // GPU_TILE.rows) * (self.n // GPU_TILE.cols)

    @property
    def work(self) -> int:
        """Multiply-adds of every tile."""
        return self.tiles * GPU_TILE.outputs * self.k

    def corner(self, tile: int) -> tuple[int, int]:
        """The first row of A and of B of this multiplication's tile, counted row by row."""
        row, col = divmod(tile, self.n // GPU_TILE.cols)
        return row * GPU_TILE.rows, col * GPU_TILE.cols


@dataclass(frozen=True)
class Commitment:
    """Every tile's hash of the listed multiplications under a job, as one Merkle root."""

    header: JobHeader
    root: bytes
    products: tuple[ProductClaim, ...]
    layout: str | None = None

    def __post_init__(self) -> None:
        if self.layout is None:
            return
        if self.layout != CAUSAL_QK.layout or (GPU_TILE.rows, GPU_TILE.cols) != (4, 64):
            raise ValueError("unsupported tile layout")
        if not self.products or any((p.m, p.n, p.k) != CAUSAL_QK.shape for p in self.products):
            raise ValueError("unexpected packed QK product")

    @cached_property
    def _tiles_through(self) -> list[int]:
        return list(accumulate(CAUSAL_QK.tiles if self.layout else p.tiles for p in self.products))

    @cached_property
    def _work_through(self) -> list[int]:
        return list(accumulate(CAUSAL_QK.work if self.layout else p.work for p in self.products))

    @property
    def tiles(self) -> int:
        return self._tiles_through[-1]

    def tile(self, index: int) -> tuple[ProductClaim, int, int]:
        """The multiplication and corner of the tile at index. Tiles run through the products in order."""
        if not 0 <= index < self.tiles:
            raise IndexError(index)
        at = bisect_right(self._tiles_through, index)
        product = self.products[at]
        local = index - (self._tiles_through[at - 1] if at else 0)
        corner = CAUSAL_QK.corners[local] if self.layout else product.corner(local)
        return product, *corner

    def digest(self) -> bytes:
        """A hash of everything the prover fixes by committing, which names the commitment and picks its tiles."""
        domain = COMMITMENT if self.layout is None else b"pouw " + self.layout.encode("ascii") + b"\x00"
        return blake3(domain + self.header.raw + self.root + b"".join(p.packed() for p in self.products)).digest()

    @property
    def work(self) -> int:
        return self._work_through[-1]

    def picks(self, count: int) -> list[int]:
        """The tiles to open: count draws from the digest, each tile as likely as its share of the work.

        A draw is a multiply-add, counted through the products in order, and
        picks the tile it belongs to. A tile can be drawn twice.
        """
        digest, work = self.digest(), self.work
        draws = (blake3(PICK + digest + i.to_bytes(SIZE_BYTES, "little")).digest()[:PICK_BYTES] for i in range(count))
        return [self._tile_of(int.from_bytes(draw, "little") % work) for draw in draws]

    def _tile_of(self, multiply_add: int) -> int:
        at = bisect_right(self._work_through, multiply_add)
        product = self.products[at]
        within = multiply_add - (self._work_through[at - 1] if at else 0)
        before = self._tiles_through[at - 1] if at else 0
        return before + within // (GPU_TILE.outputs * product.k)


@dataclass
class OpenCommitment:
    commitment: Commitment
    job: Job
    # The declared matrix each multiplication used.
    weights: dict[ProductClaim, str]
    # How many draws picked each tile the prover hasn't opened yet. Drawn at the first opening.
    unopened: Counter[int] | None = None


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
    # Draws that pick the tiles to open.
    picks: int = 0
    weights: list[str] = field(default_factory=list)
    gpu_id: str | None = None
    layout: str | None = None
    useful_qk_macs: int = 0
    causal_overcompute_macs: int = 0
    omitted_tiles: int = 0
    omitted_macs: int = 0


class CommittedTilesVerifier(Verifier):
    """Takes commitments and openings of picked tiles in place of proofs of winning tiles."""

    def __init__(self, issuer: JobIssuer, weights: DeclaredWeights, attribute_gpus: bool = False, picks: int = 1):
        super().__init__(issuer, weights, attribute_gpus)
        if picks < 1:
            raise ValueError("picks_per_commitment must be at least 1")
        self.picks = picks
        self._open: dict[str, OpenCommitment] = {}
        # The multiplications already committed under each job, so none is counted twice.
        self._committed: dict[bytes, set[ProductClaim]] = {}
        self._expected_qk: dict[bytes, tuple[ProductClaim, ...]] = {}

    def expect_qk(self, job: Job, products: tuple[ProductClaim, ...]) -> None:
        """Bind an ordered prefill to independently trusted Q and K roots. Never an RPC."""
        if not isinstance(products, tuple) or not 0 < len(products) <= MAX_PRODUCTS:
            raise ValueError("expected a fixed list of packed QK products")
        for p in products:
            if not isinstance(p, ProductClaim) or (p.m, p.n, p.k) != CAUSAL_QK.shape:
                raise ValueError("expected 512 by 128 packed QK with inner dimension 1024")
            if p.weights_key not in job.weights_keys or any(
                not isinstance(roots, tuple)
                or len(roots) != 2
                or any(type(r) is not bytes or len(r) != HASH_BYTES for r in roots)
                for roots in (p.a_roots, p.b_roots)
            ):
                raise ValueError("invalid packed QK roots or job key")
        if len(set(products)) != len(products):
            raise ValueError("duplicate packed QK product")
        with self._lock:
            if self.issuer.lookup(job.header) is not job:
                raise ValueError("unrecognized QK job")
            if job.header.raw in self._expected_qk:
                raise ValueError("QK schedule already fixed")
            if self._committed.get(job.header.raw, set()).intersection(products):
                raise ValueError("product already committed")
            self._expected_qk[job.header.raw] = products

    def check(self, encoded_proof: object, job_message: object, now: float | None = None) -> Verdict:
        return Verdict(False, "").reject("issued_job", "this verifier takes committed tiles: commit them first")

    def commit(self, params: object, now: float | None = None) -> CommitVerdict:
        v = CommitVerdict(False, "")
        s = Submission(Verdict(False, ""), time.time() if now is None else now)
        try:
            if not isinstance(params, dict):
                raise Rejection("issued_job", "malformed request: params is not an object")
            self._check_issued_job(s, params.get("mining_job"))
            v.job_id, v.gpu_id = s.verdict.job_id, s.verdict.gpu_id
            self._check_on_time(s)
            commitment = self._claims(s.job, params)
            if commitment.layout is None:
                v.weights = [self._declared_matrix(s.job, product) for product in commitment.products]
            else:
                size = len(commitment.products)
                v.layout = commitment.layout
                v.useful_qk_macs = size * CAUSAL_QK.useful
                v.causal_overcompute_macs = size * (CAUSAL_QK.work - CAUSAL_QK.useful)
                v.omitted_tiles = size * CAUSAL_QK.omitted_tiles
                v.omitted_macs = size * (CAUSAL_QK.rectangle - CAUSAL_QK.work)
            v.tiles = commitment.tiles
            if v.tiles > MAX_TILES:
                raise Rejection("committed_tiles", f"more than {MAX_TILES} tiles in one commitment")
            v.work = float(commitment.work)
            v.commitment = commitment.digest().hex()
            self._claim_products(s.job, commitment, v)
        except Rejection as r:
            v.check, v.reason = r.check, r.reason[:MAX_REASON_CHARS]
            return v
        v.accepted, v.reason, v.picks = True, "ok", self.picks
        return v

    def open(self, params: object, now: float | None = None) -> Verdict:
        s = Submission(Verdict(False, ""), time.time() if now is None else now)
        try:
            opened, index = self._picked_tile(s, params)
            self._check_proof_decodes(s, self._whole_proof(opened, index, params))
            self._check_gpu_format(s)
            self._check_committed_tile(s, opened, index, params.get("path"))
            self._claim_pick(s, opened, index)
        except Rejection as r:
            return s.verdict.reject(r.check, r.reason)
        s.verdict.accepted, s.verdict.reason = True, "ok"
        return s.verdict

    def _claims(self, job: Job, params: dict) -> Commitment:
        try:
            root = bytes.fromhex(params["root"])
            products = [ProductClaim.from_dict(claim) for claim in params["products"]]
        except (ValueError, KeyError, TypeError) as e:
            raise Rejection("committed_tiles", f"malformed commitment: {e}") from e
        if len(root) != HASH_BYTES or not 0 < len(products) <= MAX_PRODUCTS or len(set(products)) != len(products):
            raise Rejection(
                "committed_tiles", f"malformed commitment: one root and 1 to {MAX_PRODUCTS} distinct products"
            )
        if "layout" not in params:
            return Commitment(job.header, root, tuple(products))
        if params["layout"] != CAUSAL_QK.layout:
            raise Rejection("committed_tiles", "unknown commitment layout")
        with self._lock:
            expected = self._expected_qk.get(job.header.raw)
        if expected is None or tuple(products) != expected:
            raise Rejection("committed_tiles", "packed QK products differ from the verifier's schedule")
        return Commitment(job.header, root, expected, layout=CAUSAL_QK.layout)

    def _declared_matrix(self, job: Job, product: ProductClaim) -> str:
        if product.weights_key not in job.weights_keys:
            raise Rejection("valid_proof", "weights key is not one the job lists")
        if not self.weights.has_shape(product.n, product.k):
            raise Rejection("declared_weights", f"no declared matrix has shape {product.n} x {product.k}")
        if not product.tiles:
            raise Rejection("committed_tiles", "a multiplication with no whole tile")
        name = self.weights.match(product.weights_key, product.n, product.k, product.b_roots)
        if name is None:
            raise Rejection("declared_weights", "weight matrix is not one of the declared model's matrices")
        return name

    def _claim_products(self, job: Job, commitment: Commitment, v: CommitVerdict) -> None:
        with self._lock:
            if self.issuer.lookup(job.header) is None:
                raise Rejection("issued_job", "unknown job: forgotten while its commitment was checked")
            committed = self._committed.setdefault(job.header.raw, set())
            if commitment.layout is None and set(commitment.products).intersection(
                self._expected_qk.get(job.header.raw, ())
            ):
                raise Rejection("committed_tiles", "scheduled QK work requires its causal layout")
            if committed & set(commitment.products):
                raise Rejection("new_tile", "duplicate: a multiplication was already committed under this job")
            if sum(o.job is job for o in self._open.values()) >= MAX_COMMITMENTS_PER_JOB:
                raise Rejection("committed_tiles", f"more than {MAX_COMMITMENTS_PER_JOB} commitments under one job")
            if len(committed) + len(commitment.products) > MAX_PRODUCTS_PER_JOB:
                raise Rejection("committed_tiles", f"more than {MAX_PRODUCTS_PER_JOB} multiplications under one job")
            committed.update(commitment.products)
            self._open[v.commitment] = OpenCommitment(commitment, job, dict(zip(commitment.products, v.weights)))

    def _picked_tile(self, s: Submission, params: object) -> tuple[OpenCommitment, int]:
        if not isinstance(params, dict):
            raise Rejection("committed_tiles", "malformed request: params is not an object")
        name, index = params.get("commitment"), params.get("index")
        with self._lock:
            opened = self._open.get(name) if isinstance(name, str) else None
        if opened is None:
            raise Rejection("committed_tiles", "unknown commitment")
        s.verdict.commitment, s.verdict.tile = name, index if type(index) is int else None
        s.job = opened.job
        s.verdict.job_id, s.verdict.gpu_id = s.job.job_id, s.job.gpu_id
        s.verdict.job_age_s = s.now - s.job.issued_at
        if s.verdict.job_age_s > self.issuer.keep_s:
            raise Rejection("on_time", f"late: the job was issued {s.verdict.job_age_s:.1f}s ago")
        if opened.unopened is None:
            picks = Counter(opened.commitment.picks(self.picks))
        with self._lock:
            if opened.unopened is None:
                opened.unopened = picks
            if type(index) is not int or index not in opened.unopened:
                raise Rejection("committed_tiles", "not a tile the commitment picks and still waits for")
        return opened, index

    def _whole_proof(self, opened: OpenCommitment, index: int, params: dict) -> object:
        """The opening's proof as upstream decodes it. One sent without its weight rows gets them from the
        declared matrix, so the prover need not send what the verifier holds."""
        encoded = params.get(WITHOUT_WEIGHT_ROWS)
        plain = params.get("plain_proof")
        if opened.commitment.layout and (
            encoded is not None or (isinstance(plain, str) and plain.startswith(KNOWN_WEIGHTS_PREFIX))
        ):
            raise Rejection("valid_proof", "packed QK requires the complete opening for both operands")
        if encoded is None:
            return plain
        product, _, col = opened.commitment.tile(index)
        tree = self.weights.tree(product.weights_key, opened.weights[product])
        try:
            return Proof.decode_with_weight_rows(encoded, tree, range(col, col + GPU_TILE.cols)).encode()
        except (ValueError, TypeError) as e:
            raise Rejection("valid_proof", f"malformed proof: {e}") from e

    def _check_committed_tile(self, s: Submission, opened: OpenCommitment, index: int, path: object) -> None:
        commitment = opened.commitment
        product, row, col = commitment.tile(index)
        proof, v = s.proof, s.verdict
        if commitment.layout and (
            proof.rows != list(range(row, row + GPU_TILE.rows)) or proof.cols != list(range(col, col + GPU_TILE.cols))
        ):
            raise Rejection("committed_tiles", "opening does not cover the exact packed QK tile")
        proven = (proof.shape, proof.corner, proof.activation_roots, proof.weight_roots, proof.weights_key)
        if proven != (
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
        if commitment.layout and tile_hash is None:
            raise Rejection("valid_proof", "inadmissible retained QK tile")
        try:
            siblings = [bytes.fromhex(sibling) for sibling in path]
        except (ValueError, TypeError) as e:
            raise Rejection("committed_tiles", "malformed path") from e
        if HashTree.root_of(tile_hash or NO_HASH, index, commitment.tiles, siblings) != commitment.root:
            raise Rejection("committed_tiles", "the tile's hash is not the committed one")
        v.weight = opened.weights.get(product)
        v.hashed = tile_hash is not None

    def _claim_pick(self, s: Submission, opened: OpenCommitment, index: int) -> None:
        with self._lock:
            if self.issuer.lookup(opened.job.header) is None:
                raise Rejection("issued_job", "unknown job: forgotten while its opening was checked")
            if index not in opened.unopened:
                raise Rejection("new_tile", "duplicate: this tile was already opened")
            s.verdict.draws = opened.unopened.pop(index)
            s.verdict.completes = not opened.unopened

    def _forget_tiles(self, headers: list[bytes]) -> None:
        super()._forget_tiles(headers)
        forgotten = set(headers)
        with self._lock:
            for header in headers:
                self._committed.pop(header, None)
                self._expected_qk.pop(header, None)
            self._open = {i: o for i, o in self._open.items() if o.job.header.raw not in forgotten}
