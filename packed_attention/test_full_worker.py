"""CPU interoperability checks for the full-workload verifier workers."""

import time
from unittest.mock import patch

import numpy as np
import pytest
from miner_base.protocol import commitment_keys

from pouw.upstream import CommittedProduct, EncodedMatrix, JobHeader, Target, WeightsKey
from pouw.verifier.commitments import NO_HASH

from .full_worker import Workers, _encode, _make_trees


def fixture(m, n, k, row, col):
    target = Target.for_win_probability(0.02, k)
    key = WeightsKey.new(None, target.bits, 1)
    header = JobHeader.new(key, target.bits, 2)
    rng = np.random.default_rng(33)
    a = EncodedMatrix.encode(rng.standard_normal((m, k), dtype=np.float32))
    b = EncodedMatrix.encode(rng.standard_normal((n, k), dtype=np.float32))
    proof = CommittedProduct(header, (key,), a, b).proof(row, col)
    return key, header, a, b, proof


@pytest.mark.parametrize(
    "m,n,k,row,col",
    [(4, 128, 1024, 0, 64), (512, 128, 1024, 508, 0), (128, 192, 4096, 68, 128), (4, 192, 14336, 0, 128)],
)
def test_wire_bytes(m, n, k, row, col):
    key, header, a, b, proof = fixture(m, n, k, row, col)
    ka, kb = commitment_keys(header.raw, key.raw)
    assert _encode(key.raw, (m, n, k), _make_trees(a, ka), _make_trees(b, kb), row, col) == proof.encode()


def test_both_sources_and_failures():
    key, h, a, b, proof = fixture(4, 128, 1024, 0, 64)
    roots = b"".join(proof.activation_roots + proof.weight_roots)
    digest, err = proof.tile_hash(h)
    assert not err and digest
    label = (3, "o")
    workers = Workers({label: b}, workers=2)
    try:
        workers.prepare(key.raw)
        assert workers.roots == {label: roots[64:]}
        static = h.raw, label, a, None, roots, 0, 64, digest
        dy = h.raw, (0, "qk"), a, b, roots, 0, 64, digest
        t0 = time.time()
        out = workers.check(key.raw, [static, dy] * 25)
        assert len(out) == 50
        assert all(
            s == "match" and not err and t0 <= t <= time.time() and n == len(proof.encode()) for s, err, t, n in out
        )
        assert not workers.check(key.raw, [])
        bad = [
            (h.raw, label, a, None, bytes(128), 0, 64, digest),
            (h.raw, label, a, b, roots, 0, 64, digest),
            (h.raw, (0, "pv"), a, None, roots, 0, 64, digest),
            (h.raw, label, a, None, roots, 0, 64, bytes(32)),
            (h.raw, label, a, None, roots, 0, 63, digest),
            (h.raw, label, a, None, roots, 4, 64, digest),
        ]
        assert [v[0] for v in workers.check(key.raw, bad)] == [
            "roots",
            "invalid",
            "invalid",
            "mismatch",
            "invalid",
            "invalid",
        ]
    finally:
        workers.close()


def test_policy_rejection_requires_disclosed_zero_on_dense_only():
    with patch("pouw.upstream.job_header.os.urandom", np.random.default_rng(42).bytes):
        target = Target.for_win_probability(1e-9, 1024)
        key = WeightsKey.new(None, target.bits, 1)
        h = JobHeader.new(key, target.bits, 2)
    a = EncodedMatrix.encode(np.ones((4, 1024), dtype=np.float32))
    b = EncodedMatrix.encode(np.ones((128, 1024), dtype=np.float32))
    proof = CommittedProduct(h, (key,), a, b).proof(0, 0)
    assert proof.tile_hash(h) == (None, "")
    roots = b"".join(proof.activation_roots + proof.weight_roots)
    label = (3, "o")
    workers = Workers({label: b}, workers=1)
    try:
        tasks = [
            (h.raw, label, a, None, roots, 0, 0, NO_HASH),
            (h.raw, label, a, None, roots, 0, 0, bytes([1]) * 32),
            (h.raw, (0, "qk"), a, b, roots, 0, 0, NO_HASH),
            (h.raw, (0, "pv"), a, b, roots, 0, 0, NO_HASH),
        ]
        assert [v[0] for v in workers.check(key.raw, tasks)] == ["zero", "policy", "policy", "policy"]
    finally:
        workers.close()
