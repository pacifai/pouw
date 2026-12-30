"""CHECK, the protocol's Algorithm 7, one method per line. Lines 1 to 4 check a commitment, and 5 to 8 an opening."""

from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial

from ..commitment import Claim, Commitment, unproven_share
from ..merkle_tree import MerkleTree
from ..setup.declared_weights import DeclaredWeights
from ..upstream import EXPERT_FORMAT, GPU_FORMAT, GPU_TILE, ActivationsKey, Keys, OpenedTile
from .key_source import KeySource

# Bound what a flood of commitments, which cost their sender nothing, can make the verifier keep.
MAX_COMMITMENTS_PER_KEY = 256
# About what 64 busy GPUs multiply in the five seconds of a key.
MAX_CLAIMS_PER_KEY = 1 << 20
# Upstream's library can quote an opening's own contents in its message.
MAX_REASON_CHARS = 300


class Check(StrEnum):
    MALFORMED = "malformed"
    TOO_MANY = "too_many"
    # Line 1: the activations key came from the beacon, and was fresh when the commitment arrived.
    FRESH_KEY = "fresh_key"
    # Line 2: every claim's B is a declared weight matrix, under a weights key the beacon listed.
    DECLARED_WEIGHTS = "declared_weights"
    # Line 3: no multiplication was already committed under this activations key.
    NEW_WORK = "new_work"
    # Lines 5 and 6: the commitment picked the tile, and the recomputed hash is the committed one.
    PICKED_TILE = "picked_tile"
    TILE_HASH = "tile_hash"
    # For an expert's tile alone: the declared router sends the tile's rows to that expert.
    ROUTER = "router"


class Rejection(Exception):
    def __init__(self, check: Check, reason: str):
        super().__init__(reason)
        self.check, self.reason = check, reason[:MAX_REASON_CHARS]


@dataclass
class Verdict:
    accepted: bool = False
    reason: str = "ok"
    check: Check | None = None
    # The commitment's digest, in hex.
    commitment: str | None = None

    def refuse(self, rejection: Rejection) -> None:
        self.check, self.reason = rejection.check, rejection.reason


@dataclass
class CommitmentVerdict(Verdict):
    activations_key: str | None = None
    key_age_s: float | None = None
    # The declared matrix that each claim used.
    matrices: list[str] = field(default_factory=list)
    tiles: int = 0
    # Multiply-adds of every committed tile.
    work: int = 0


@dataclass
class OpeningVerdict(Verdict):
    tile: int | None = None
    matrix: str | None = None
    # Whether the filter ignored the tile, and how many draws picked it.
    filtered: bool | None = None
    times_picked: int | None = None
    # Multiply-adds credited to the commitment, once its last pick is opened.
    credit: float | None = None


@dataclass
class AcceptedCommitment:
    commitment: Commitment
    matrices: dict[Claim, str]
    # The tiles that the prover still has to open, and how many draws picked each.
    unopened: Counter[int]
    # Draws that picked a tile the filter ignored.
    filtered: int = 0


class Verifier:
    def __init__(self, keys: KeySource, weights: DeclaredWeights, picks: int, max_key_age_s: float):
        self.keys = keys
        self.weights = weights
        self.picks = picks
        self.max_key_age_s = max_key_age_s
        self._lock = threading.Lock()
        self._accepted: dict[str, AcceptedCommitment] = {}
        # The digests of the claims already committed under each key.
        self._committed: dict[ActivationsKey, set[bytes]] = {}

    def commit(self, params: object, now: float | None = None) -> CommitmentVerdict:
        """Checks a commitment that arrived at now."""
        verdict = CommitmentVerdict()
        try:
            self._check_commitment(verdict, params, time.time() if now is None else now)
            verdict.accepted = True
        except Rejection as rejection:
            verdict.refuse(rejection)
        return verdict

    def open(self, params: object) -> OpeningVerdict:
        """Checks the opening of one picked tile, and credits the commitment when it is the last."""
        verdict = OpeningVerdict()
        try:
            self._check_opening(verdict, params)
            verdict.accepted = True
        except Rejection as rejection:
            verdict.refuse(rejection)
        return verdict

    def _check_commitment(self, v: CommitmentVerdict, params: object, now: float) -> None:
        if not isinstance(params, dict):
            raise Rejection(Check.MALFORMED, "malformed request: params is not an object")
        keys = self._beacon_keys(params.get("keys"))
        try:
            commitment = Commitment.read(keys.activations_key, params)
        except ValueError as e:
            raise Rejection(Check.MALFORMED, str(e)) from e
        v.activations_key, v.commitment = keys.activations_key.name, commitment.digest.hex()
        v.tiles, v.work = commitment.tiles, commitment.work
        v.key_age_s = self._check_fresh(keys, commitment, params, now)
        v.matrices = [self._declared_matrix(keys, claim) for claim in commitment.claims]
        matrices = dict(zip(commitment.claims, v.matrices))
        self._accept_new_work(v.commitment, AcceptedCommitment(commitment, matrices, commitment.picks(self.picks)))

    def _beacon_keys(self, message: object) -> Keys:
        """Line 1, where the keys came from."""
        keys = self.keys.issued(message)
        if keys is None:
            raise Rejection(Check.FRESH_KEY, "unknown activations key: the beacon didn't issue it")
        return keys

    def _check_fresh(self, keys: Keys, commitment: Commitment, params: dict, now: float) -> float:
        """Line 1, how old the activations key was when the commitment arrived."""
        arrived = self.keys.arrival(commitment.digest, params, now)
        if arrived is None:
            raise Rejection(Check.FRESH_KEY, "the beacon didn't sign when it saw the commitment")
        age_s = arrived - keys.issued_at
        if not 0 <= age_s <= self.max_key_age_s:
            raise Rejection(Check.FRESH_KEY, f"stale activations key: issued {age_s:.1f}s before the commitment")
        return age_s

    def _declared_matrix(self, keys: Keys, claim: Claim) -> str:
        """Line 2: the name of the declared matrix whose Merkle roots the claim gives."""
        if claim.weights_key not in keys.weights_keys:
            raise Rejection(Check.DECLARED_WEIGHTS, "weights key is not one that the beacon listed")
        name = self.weights.match(claim.weights_key, (claim.n, claim.k), claim.b_roots)
        if name is None:
            raise Rejection(Check.DECLARED_WEIGHTS, f"no declared {claim.n} x {claim.k} matrix has these Merkle roots")
        if (stacked := self.weights.matrices[name].experts) != claim.experts:
            raise Rejection(Check.DECLARED_WEIGHTS, f"{name} stacks {stacked} experts, not {claim.experts}")
        return name

    def _accept_new_work(self, name: str, accepted: AcceptedCommitment) -> None:
        """Line 3, and keeps the commitment for its openings."""
        key, claims = accepted.commitment.activations_key, accepted.commitment.claims
        digests = {claim.digest for claim in claims}
        with self._lock:
            self._forget_old_keys()
            if not self.keys.remembers(key):
                raise Rejection(Check.FRESH_KEY, "the activations key was forgotten while its commitment was checked")
            committed = self._committed.setdefault(key, set())
            if len(digests) < len(claims) or committed & digests:
                raise Rejection(Check.NEW_WORK, "a multiplication was already committed under this activations key")
            if sum(a.commitment.activations_key == key for a in self._accepted.values()) >= MAX_COMMITMENTS_PER_KEY:
                raise Rejection(Check.TOO_MANY, f"more than {MAX_COMMITMENTS_PER_KEY} commitments under one key")
            if len(committed) + len(digests) > MAX_CLAIMS_PER_KEY:
                raise Rejection(Check.TOO_MANY, f"more than {MAX_CLAIMS_PER_KEY} multiplications under one key")
            committed.update(digests)
            self._accepted[name] = accepted

    def _forget_old_keys(self) -> None:
        self._committed = {key: c for key, c in self._committed.items() if self.keys.remembers(key)}
        self._accepted = {n: a for n, a in self._accepted.items() if a.commitment.activations_key in self._committed}

    def _check_opening(self, v: OpeningVerdict, params: object) -> None:
        if not isinstance(params, dict):
            raise Rejection(Check.MALFORMED, "malformed request: params is not an object")
        accepted, v.tile = self._picked_tile(params.get("commitment"), params.get("tile"))
        v.commitment = params["commitment"]
        claim, row, col = accepted.commitment.tile(v.tile)
        v.matrix = accepted.matrices[claim]
        opened = self._read_opened_tile(params.get("opened_tile"), claim, v.matrix, row, col)
        tile_hash = self._recompute_hash(opened, accepted.commitment.activations_key)
        self._check_committed_hash(accepted.commitment, v.tile, tile_hash, params)
        if claim.routing is not None:
            self._check_router(opened, claim, v.matrix, col)
        # Line 7: the filter ignores tiles that were easy to compute, which have no hash, and tiles of padding.
        v.filtered = tile_hash is None or opened.is_padding
        v.times_picked, v.credit = self._take(accepted, v.tile, v.filtered)

    def _picked_tile(self, name: object, tile: object) -> tuple[AcceptedCommitment, int]:
        """Line 6: a tile that an accepted commitment picked, and still waits for."""
        with self._lock:
            accepted = self._accepted.get(name) if isinstance(name, str) else None
            if accepted is None or not self.keys.remembers(accepted.commitment.activations_key):
                raise Rejection(Check.PICKED_TILE, "unknown commitment")
            if type(tile) is not int or tile not in accepted.unopened:
                raise Rejection(Check.PICKED_TILE, "not a tile that the commitment picks and still waits for")
        return accepted, tile

    def _read_opened_tile(self, encoded: object, claim: Claim, matrix: str, row: int, col: int) -> OpenedTile:
        """The opened tile, with the declared matrix's rows of B, once it is the claim's tile in the GPU's format."""
        cols = range(col, col + GPU_TILE.cols)
        try:
            opened = OpenedTile.decode(encoded, partial(self.weights.tree, claim.weights_key, matrix), cols)
            rows = opened.rows_of_a(row, GPU_TILE.rows)
        except ValueError as e:
            raise Rejection(Check.MALFORMED, f"malformed opened tile: {e}") from e
        # Upstream's library follows the format that the prover wrote, so the verifier fixes it.
        if differences := opened.format.differences(EXPERT_FORMAT if claim.routing else GPU_FORMAT):
            raise Rejection(Check.TILE_HASH, f"format differs from the GPU's: {', '.join(differences)}")
        shown = opened.shape, opened.rows, opened.a_roots, opened.b_roots, opened.weights_key, opened.routing
        if shown != (
            (claim.m, claim.n, claim.k),
            (rows, list(cols)),
            claim.a_roots,
            claim.b_roots,
            claim.weights_key,
            claim.routing,
        ):
            raise Rejection(Check.PICKED_TILE, "the opening shows another tile than the one picked")
        return opened

    def _recompute_hash(self, opened: OpenedTile, key: ActivationsKey) -> bytes | None:
        """Line 5: rebuilds the noise and recomputes the tile's hash. None is a tile that the filter ignores."""
        try:
            return opened.recompute_hash(key)
        except ValueError as e:
            raise Rejection(Check.TILE_HASH, f"the tile doesn't recompute: {e}") from e

    def _check_committed_hash(self, commitment: Commitment, tile: int, recomputed: bytes | None, params: dict) -> None:
        """Line 6: the tile's hash is the recomputed one, and its Merkle path leads to the committed root."""
        try:
            tile_hash, path = bytes.fromhex(params["tile_hash"]), [bytes.fromhex(node) for node in params["path"]]
        except (KeyError, ValueError, TypeError) as e:
            raise Rejection(Check.MALFORMED, "malformed tile hash or path") from e
        if recomputed not in (None, tile_hash):
            raise Rejection(Check.TILE_HASH, "the tile's hash is not the recomputed one")
        if MerkleTree.root_of(tile_hash, tile, commitment.tiles, path) != commitment.root:
            raise Rejection(Check.TILE_HASH, "the tile's hash is not the committed one")

    def _check_router(self, opened: OpenedTile, claim: Claim, matrix: str, col: int) -> None:
        """The layer's router chooses the tile's expert for each of its rows, as far as their 8 bits can tell."""
        expert = col // (claim.n // claim.experts)
        if not self.weights.routers[matrix].chooses(opened.activations, expert):
            raise Rejection(Check.ROUTER, f"the declared router sends a row of the tile to other experts than {expert}")

    def _take(self, accepted: AcceptedCommitment, tile: int, filtered: bool) -> tuple[int, float | None]:
        """How many draws picked the tile, and line 8, the commitment's credit once every pick is opened."""
        with self._lock:
            if tile not in accepted.unopened:
                raise Rejection(Check.PICKED_TILE, "this tile was already opened")
            times_picked = accepted.unopened.pop(tile)
            accepted.filtered += times_picked if filtered else 0
            if accepted.unopened:
                return times_picked, None
            self._accepted.pop(accepted.commitment.digest.hex(), None)
        return times_picked, accepted.commitment.work * (1 - unproven_share(accepted.filtered, self.picks))
