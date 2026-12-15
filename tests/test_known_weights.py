"""Compact proofs restore only known weight bytes and retain every verification check."""

import base64
from dataclasses import asdict

import numpy as np
import pytest
from pearl_mining import CommonParams, Device, OperandParams, PlainProofV4

from pouw.hash_tree import HashTree
from pouw.prover.cpu_prover import prove, random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import CommittedProduct, EncodedMatrix, Proof, Target
from pouw.upstream.known_weights import PREFIX, KnownWeightsProof
from pouw.verifier.checks import Verifier
from pouw.verifier.commitments import NO_HASH, WITHOUT_WEIGHT_ROWS, Commitment, CommittedTilesVerifier, ProductClaim
from pouw.verifier.jobs import JobIssuer
from pouw.verifier.summary import CommittedWork

K, M, N, KEY_S = 1024, 64, 256, 300
NAME = "model.layers.0.self_attn.o_proj.weight"


def _matrix(n=N, k=K, seed=1):
    values = np.random.default_rng(seed).standard_normal((n, k), dtype=np.float32) * 0.02
    return EncodedMatrix.encode(values)


def _verifier(weights, kind=Verifier, **kwargs):
    issuer = JobIssuer(Target.for_win_probability(1 / 4, K), interval_s=60, max_age_s=60, weights_key_interval_s=KEY_S)
    return kind(issuer, DeclaredWeights({NAME: weights}), **kwargs)


def _proof(job, weights, **kwargs):
    proof, _ = prove(
        job.header, job.weights_keys, random_activations(M, weights.shape[1], seed=7), weights, seed=11, **kwargs
    )
    assert proof is not None
    return proof


def _rebuild(proof, **changed):
    names = ("ancestor_header", "common", "a", "b", "ancestor_chain", "values_a", "values_b", "scales_a", "scales_b")
    return Proof(PlainProofV4(**{**{name: getattr(proof.plain, name) for name in names}, **changed}))


def _wire(encoded):
    return bytearray(base64.b64decode(encoded.removeprefix(PREFIX)))


def _encode_wire(raw):
    return PREFIX + base64.b64encode(raw).decode("ascii")


def _integer(raw, offset):
    return int.from_bytes(raw[offset : offset + 8], "little")


def _planes(raw):
    """Locate retained fields in the upstream wire format, independently of the transport parser."""
    offset = 0
    for _ in range(2):
        offset += 8 + _integer(raw, offset)
    planes = []
    for _ in range(4):
        count = _integer(raw, offset)
        offset += 8
        leaves = []
        for _ in range(count):
            size = _integer(raw, offset)
            leaves.append(offset + 8)
            offset += 8 + size
        indices = offset
        offset += 8 + 8 * _integer(raw, offset)
        total, root = offset, offset + 8
        offset += 40
        siblings = offset
        offset += 8 + 32 * _integer(raw, offset)
        rows = offset
        offset += 8 + 8 * _integer(raw, offset)
        planes.append(dict(leaves=leaves, indices=indices, total=total, root=root, siblings=siblings, rows=rows))
    return planes


def _set_indices(raw, side, indices, total=None):
    fields = _planes(raw)[side]
    start = fields["indices"]
    replacement = len(indices).to_bytes(8, "little") + b"".join(i.to_bytes(8, "little") for i in indices)
    raw[start : fields["total"]] = replacement
    if total is not None:
        at = start + len(replacement)
        raw[at : at + 8] = total.to_bytes(8, "little")


@pytest.fixture(scope="module")
def weights():
    return _matrix()


@pytest.fixture
def honest(weights):
    verifier = _verifier(weights)
    job = verifier.issuer.current(now=0)
    return verifier, job, _proof(job, weights)


@pytest.fixture
def forbid_hydration(monkeypatch):
    def unexpected(*args):
        pytest.fail("untrusted metadata reached weight hydration")

    monkeypatch.setattr(KnownWeightsProof, "hydrate", unexpected)


@pytest.mark.parametrize("k", [1024, 4096, 14336])
def test_hydration_restores_the_exact_full_proof(k):
    weights = _matrix(k=k)
    job = _verifier(weights).issuer.current(now=0)
    product = CommittedProduct(job.header, job.weights_keys, random_activations(8, k, seed=7), weights)
    full = product.proof(4, 64)
    compact = KnownWeightsProof.encode(full)
    decoded = KnownWeightsProof.decode(compact)
    assert compact.startswith(PREFIX)
    assert decoded.proof.weight_roots == full.weight_roots
    assert decoded.proof.activation_roots == full.activation_roots
    assert decoded.proof.rows == full.rows and decoded.proof.cols == full.cols
    skeleton = _wire(decoded.proof.encode())
    for side in (1, 3):
        assert all(skeleton[start : start + 1024] == bytes(1024) for start in _planes(skeleton)[side]["leaves"])
    assert decoded.hydrate(weights).encode() == full.encode()
    original, shortened = _wire(full.encode()), _wire(compact)
    omitted = sum(len(_planes(original)[side]["leaves"]) for side in (1, 3))
    assert len(original) - len(shortened) == omitted * (1024 + 8)
    assert len(compact) < len(full.encode())


@pytest.mark.parametrize("compact_first", [False, True])
def test_full_and_compact_proofs_share_one_work_credit(honest, compact_first):
    verifier, job, proof = honest
    encoded = [proof.encode(), KnownWeightsProof.encode(proof)]
    if compact_first:
        encoded.reverse()
    first = verifier.check(encoded[0], job.message().to_dict(), now=1)
    replay = verifier.check(encoded[1], job.message().to_dict(), now=1)
    assert first.accepted, first.reason
    assert first.weight == NAME and first.work > 0
    assert not replay.accepted and replay.check == "new_tile" and replay.work == 0
    assert len(verifier._seen_tiles[job.header.raw]) == 1


@pytest.mark.parametrize("plane", ["codes", "scales"])
def test_changed_weights_are_rejected_before_hydration(weights, forbid_hydration, plane):
    verifier = _verifier(weights)
    job = verifier.issuer.current(now=0)
    values = {"codes": weights.codes.copy(), "scales": weights.scales.copy()}
    values[plane][100, 20] ^= 1
    product = CommittedProduct(job.header, job.weights_keys, random_activations(M, K, seed=7), EncodedMatrix(**values))
    verdict = verifier.check(KnownWeightsProof.encode(product.proof(0, 64)), job.message().to_dict(), now=1)
    assert not verdict.accepted and verdict.check == "declared_weights"
    assert verdict.work == 0


@pytest.mark.parametrize("side", [1, 3])
def test_changed_weight_root_is_rejected_before_hydration(honest, forbid_hydration, side):
    verifier, job, proof = honest
    raw = _wire(KnownWeightsProof.encode(proof))
    raw[_planes(raw)[side]["root"]] ^= 1
    verdict = verifier.check(_encode_wire(raw), job.message().to_dict(), now=1)
    assert not verdict.accepted and verdict.check == "declared_weights"


@pytest.mark.parametrize("field", ["gpu_type", "shape"])
def test_unapproved_format_and_shape_are_rejected_before_hydration(honest, forbid_hydration, field):
    verifier, job, proof = honest
    if field == "gpu_type":
        c = proof.plain.common
        forged = _rebuild(proof, common=CommonParams(c.k, c.r, c.quant, Device.B200))
    else:
        b = proof.plain.b
        forged = _rebuild(proof, b=OperandParams(b.num_rows + 64, b.hash_id, b.tile_size))
    verdict = verifier.check(KnownWeightsProof.encode(forged), job.message().to_dict(), now=1)
    assert not verdict.accepted
    assert verdict.check == ("valid_proof" if field == "gpu_type" else "declared_weights")


@pytest.mark.parametrize("part", ["activation", "weight_sibling", "weight_rows"])
def test_retained_payload_paths_and_rows_remain_authenticated(honest, part):
    verifier, job, proof = honest
    raw = _wire(KnownWeightsProof.encode(proof))
    a, b, _, _ = _planes(raw)
    if part == "activation":
        raw[a["leaves"][0]] ^= 1
    elif part == "weight_sibling":
        assert _integer(raw, b["siblings"]) > 0
        raw[b["siblings"] + 8] ^= 1
    else:
        start = b["rows"] + 8
        shift = -1 if proof.cols[0] else 1
        for i, row in enumerate(proof.cols):
            raw[start + i * 8 : start + (i + 1) * 8] = (row + shift).to_bytes(8, "little")
    verdict = verifier.check(_encode_wire(raw), job.message().to_dict(), now=1)
    assert not verdict.accepted and verdict.check == "valid_proof" and verdict.work == 0


def test_omitted_weight_payload_is_restored_instead_of_authenticated(honest, weights):
    verifier, job, proof = honest
    raw = _wire(proof.encode())
    raw[_planes(raw)[1]["leaves"][0]] ^= 1
    malformed = Proof.decode(base64.b64encode(raw).decode("ascii"))
    compact = KnownWeightsProof.encode(malformed)
    assert compact == KnownWeightsProof.encode(proof)
    assert KnownWeightsProof.decode(compact).hydrate(weights).encode() == proof.encode()
    verdict = verifier.check(compact, job.message().to_dict(), now=1)
    assert verdict.accepted, verdict.reason


def test_older_listed_key_round_trips_and_is_accepted(weights):
    verifier = _verifier(weights)
    verifier.issuer.current(now=0)
    job = verifier.issuer.current(now=KEY_S)
    proof = _proof(job, weights, key_age=1)
    compact = KnownWeightsProof.encode(proof)
    assert KnownWeightsProof.decode(compact).hydrate(weights).encode() == proof.encode()
    assert proof.weights_key == job.weights_keys[1]
    verdict = verifier.check(compact, job.message().to_dict(), now=KEY_S)
    assert verdict.accepted, verdict.reason


def test_unlisted_key_is_rejected_before_hydration(weights, forbid_hydration):
    verifier = _verifier(weights)
    expired = verifier.issuer.current(now=0).weights_keys[0]
    verifier.issuer.current(now=KEY_S)
    job = verifier.issuer.current(now=4 * KEY_S)
    assert expired not in job.weights_keys
    product = CommittedProduct(
        job.header,
        (*job.weights_keys, expired),
        random_activations(M, K, seed=7),
        weights,
        key_age=len(job.weights_keys),
    )
    verdict = verifier.check(KnownWeightsProof.encode(product.proof(0, 0)), job.message().to_dict(), now=4 * KEY_S)
    assert not verdict.accepted and verdict.check == "valid_proof"
    assert verdict.reason == "weights key is not one the job lists"


def test_tensor_parallel_weight_shard_is_reconstructed():
    checkpoint = {NAME: np.random.default_rng(2).standard_normal((N, 2 * K), dtype=np.float32) * 0.02}
    declared = DeclaredWeights.encode(checkpoint, tensor_parallel=2)
    name = f"{NAME}, shard 2 of 2"
    verifier = _verifier(declared.matrices[name])
    verifier.weights = declared
    job = verifier.issuer.current(now=0)
    proof = _proof(job, declared.matrices[name])
    verdict = verifier.check(KnownWeightsProof.encode(proof), job.message().to_dict(), now=1)
    assert verdict.accepted, verdict.reason
    assert verdict.weight == name


@pytest.mark.parametrize("encoded", ["known-weights-v2:AAAA", PREFIX, PREFIX + "!!", PREFIX + "AAAA", None, 42])
def test_unknown_version_and_malformed_strings_are_rejected(weights, encoded):
    verifier = _verifier(weights)
    job = verifier.issuer.current(now=0)
    verdict = verifier.check(encoded, job.message().to_dict(), now=1)
    assert not verdict.accepted and verdict.check == "valid_proof" and verdict.work == 0


@pytest.mark.parametrize("kind", ["unissued", "stale"])
def test_unissued_and_stale_jobs_are_rejected_before_hydration(honest, weights, forbid_hydration, kind):
    verifier, job, proof = honest
    message = (_verifier(weights).issuer.current(now=0) if kind == "unissued" else job).message().to_dict()
    verdict = verifier.check(KnownWeightsProof.encode(proof), message, now=61 if kind == "stale" else 1)
    assert not verdict.accepted and verdict.check == ("issued_job" if kind == "unissued" else "on_time")


@pytest.mark.parametrize("kind", ["duplicate", "reordered", "out_of_range", "trailing", "option"])
def test_malformed_compact_wire_is_rejected(honest, kind):
    verifier, job, proof = honest
    raw = _wire(KnownWeightsProof.encode(proof))
    b = _planes(raw)[1]
    if kind == "trailing":
        raw += b"\0"
    elif kind == "option":
        raw[-1] = 1
    else:
        start = b["indices"] + 8
        indices = [_integer(raw, start + i * 8) for i in range(_integer(raw, b["indices"]))]
        if kind == "duplicate":
            indices[1] = indices[0]
        elif kind == "reordered":
            indices[0], indices[1] = indices[1], indices[0]
        else:
            indices[-1] = _integer(raw, b["total"])
        _set_indices(raw, 1, indices)
    verdict = verifier.check(_encode_wire(raw), job.message().to_dict(), now=1)
    assert not verdict.accepted and verdict.check == "valid_proof"


def test_small_wire_cannot_expand_past_the_reconstruction_limit(honest):
    _, _, proof = honest
    raw = _wire(KnownWeightsProof.encode(proof))
    for side in (1, 3):
        _set_indices(raw, side, list(range(10_000)), total=10_000)
    assert len(raw) < 200_000
    with pytest.raises(ValueError, match="reconstructed.*size limit"):
        KnownWeightsProof.decode(_encode_wire(raw))


def test_hydration_rejects_a_different_tree_size(honest, weights):
    _, _, proof = honest
    raw = _wire(KnownWeightsProof.encode(proof))
    at = _planes(raw)[1]["total"]
    raw[at : at + 8] = (_integer(raw, at) + 1).to_bytes(8, "little")
    compact = KnownWeightsProof.decode(_encode_wire(raw))
    with pytest.raises(ValueError, match="tree size"):
        compact.hydrate(weights)


def test_committed_tiles_use_their_own_weight_opening_and_count_each_pick_once(weights, forbid_hydration):
    verifier = _verifier(weights, CommittedTilesVerifier, picks=20)
    job = verifier.issuer.current(now=0)
    product = CommittedProduct(job.header, job.weights_keys, random_activations(8, K, seed=7), weights)
    proofs = [product.proof(row, col) for row, col in product.tile_corners()]
    tree = HashTree([proof.tile_hash(job.header)[0] or NO_HASH for proof in proofs])
    sample = proofs[0]
    claim = ProductClaim(*sample.shape, sample.activation_roots, sample.weight_roots, sample.weights_key)
    commit = verifier.commit(
        {"mining_job": job.message().to_dict(), "root": tree.root.hex(), "products": [claim.to_dict()]}, now=1
    )
    assert commit.accepted, commit.reason
    log = [asdict(commit)]
    commitment = Commitment(job.header, tree.root, (claim,))
    assert commit.commitment == commitment.digest().hex()
    picks = commitment.picks(commit.picks)
    for index in sorted(set(picks)):
        params = {
            "commitment": commit.commitment,
            "index": index,
            "path": [sibling.hex() for sibling in tree.path(index)],
        }
        proof = proofs[index]
        wrong_codec = verifier.open({**params, WITHOUT_WEIGHT_ROWS: KnownWeightsProof.encode(proof)}, now=2)
        assert not wrong_codec.accepted and wrong_codec.check == "valid_proof"
        # The verifier supplies B's rows, so choose a proof with different A rows.
        other = next(p for p in proofs if p.rows != proof.rows)
        wrong_tile = verifier.open({**params, WITHOUT_WEIGHT_ROWS: other.encode_without_weight_rows()}, now=2)
        assert not wrong_tile.accepted and wrong_tile.check == "committed_tiles"
        verdict = verifier.open({**params, WITHOUT_WEIGHT_ROWS: proof.encode_without_weight_rows()}, now=2)
        assert verdict.accepted, verdict.reason
        assert verdict.draws == picks.count(index)
        log.append(asdict(verdict))
        credit = CommittedWork(log).credited()
        replay = verifier.open({**params, "plain_proof": proof.encode()}, now=2)
        assert not replay.accepted and replay.check == "committed_tiles"
        log.append(asdict(replay))
        assert CommittedWork(log).credited() == credit
    assert CommittedWork(log).credited() > 0
    assert CommittedWork(log).complete == {commit.commitment}
