"""CPU interoperability checks for the full-workload verifier workers."""

import json
import time
from unittest.mock import patch

import numpy as np
import pytest
from miner_base.protocol import commitment_keys

from pouw.upstream import CommittedProduct, EncodedMatrix, JobHeader, Target, WeightsKey
from pouw.upstream.policy import _failures, policy_rejection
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
        # A root mismatch is a separate result, independent of numerical eligibility.
        changed = bytearray(roots)
        changed[32] ^= 1
        changed[64] ^= 1
        wrong_root = h.raw, (0, "pv"), a, b, bytes(changed), 0, 64, digest
        got = workers.check(key.raw, [static, dy, wrong_root] + bad, diagnose=True)
        assert [v[0] for v in got] == [
            "match",
            "match",
            "roots",
            "roots",
            "invalid",
            "invalid",
            "mismatch",
            "invalid",
            "invalid",
        ]
        assert got[2][1] == "mismatched plane roots: A scales, B codes"
        with patch("pouw.upstream.policy.diagnose_jackpot_policy_v4", None):
            with pytest.raises(RuntimeError, match="missing V4"):
                workers.check(key.raw, [static], diagnose=True)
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
        original = workers.check(key.raw, tasks)
        assert [v[0] for v in original] == ["zero", "policy", "policy", "policy"]
        assert all(isinstance(v[1], str) for v in original)
        explained = workers.check(key.raw, tasks, diagnose=True)
        assert [(v[0], v[3]) for v in explained] == [(v[0], v[3]) for v in original]
        detail = policy_rejection(proof, h)
        assert all(v[1] == detail for v in explained)
        assert json.loads(json.dumps(detail)) == detail
        report = detail["report"]
        assert detail["checks"] and detail["checks"] == [
            line.strip().split(": ")[0] for line in report.splitlines() if ": fail " in line
        ]
        lines = report.splitlines()
        lines[0] = "jackpot policy rejected (liveness (A))"
        lines[1:] = [line.replace(": pass ", ": fail ") for line in lines[1:]]
        assert len(_failures("\n".join(lines))) == 7
        with pytest.raises(RuntimeError, match="incomplete"):
            _failures(report.splitlines()[0])
        with pytest.raises(RuntimeError, match="disagrees"):
            _failures(report.replace(": fail ", ": pass "))
        with pytest.raises(RuntimeError, match="unexpected"):
            _failures(report.replace("liveness (A)", "different check"))
        with patch("pouw.upstream.policy.diagnose_jackpot_policy_v4", side_effect=ValueError("broken API")):
            with pytest.raises(RuntimeError, match="diagnostic failed"):
                policy_rejection(proof, h)
    finally:
        workers.close()
