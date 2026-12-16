"""The verifier alone chooses which QK tiles can count as work."""

from dataclasses import asdict, replace

import pytest

from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import Target
from pouw.verifier.commitments import Commitment, CommittedTilesVerifier, ProductClaim
from pouw.verifier.jobs import JobIssuer
from pouw.verifier.packed_qk import CAUSAL_QK
from pouw.verifier.summary import CommittedWork


def setup_job():
    issuer = JobIssuer(Target.for_win_probability(0.25, 1024), interval_s=60, max_age_s=60, weights_key_interval_s=300)
    verifier = CommittedTilesVerifier(issuer, DeclaredWeights({}), picks=4414)
    job = verifier.issue()
    a, b = (b"a" * 32, b"s" * 32), (b"b" * 32, b"t" * 32)
    claim = ProductClaim(512, 128, 1024, a, b, job.weights_keys[0])
    return verifier, job, claim


def request(job, products):
    return dict(
        mining_job=job.message().to_dict(),
        layout=CAUSAL_QK.layout,
        products=[p.to_dict() for p in products],
        root=bytes(32).hex(),
    )


def test_all_indices_and_draw_boundaries():
    _, job, claim = setup_job()
    other = replace(claim, a_roots=claim.a_roots[::-1])
    dense = Commitment(job.header, bytes(32), (claim, other))
    causal = replace(dense, layout=CAUSAL_QK.layout)
    assert causal.digest() != dense.digest()
    assert dense.tiles == 512 and causal.tiles == 384
    assert dense.work == 2 * 67108864 and causal.work == 2 * 50331648
    expected = [(p, 4 * q, k) for p in (claim, other) for q in range(128) for k in (0, 64) if k <= q]
    assert [causal.tile(i) for i in range(causal.tiles)] == expected
    assert dense.tile(1) == (claim, 0, 64)
    for i in range(causal.tiles):
        assert causal._tile_of(i * 262144) == i
        assert causal._tile_of((i + 1) * 262144 - 1) == i
    for index in (-1, 384):
        with pytest.raises(IndexError):
            causal.tile(index)
    with pytest.raises(ValueError):
        replace(causal, layout="unknown")
    with pytest.raises(ValueError):
        replace(causal, products=(replace(claim, k=512),))


def test_bound_schedule_cannot_change_or_cross_jobs():
    v, job, claim = setup_job()
    other = replace(claim, a_roots=claim.a_roots[::-1])
    for products in ((), (claim, claim), (replace(claim, n=64),), (replace(claim, b_roots=(b"", b"")),)):
        with pytest.raises(ValueError):
            v.expect_qk(job, products)
    v.expect_qk(job, (claim, other))
    with pytest.raises(ValueError):
        v.expect_qk(job, (claim,))
    params = request(job, (claim, other))
    for products in ((claim,), (other, claim), (claim, claim), (replace(claim, b_roots=claim.b_roots[::-1]), other)):
        assert not v.commit(request(job, products)).accepted
    assert not v.commit(dict(params, layout="all")).accepted
    assert not v.commit(dict(params, layout=None)).accepted
    assert not v.commit({k: x for k, x in params.items() if k != "layout"}).accepted
    later = v.issue(now=job.issued_at + 61)
    assert not v.commit(request(later, (claim, other)), now=later.issued_at).accepted
    assert v.commit(params, now=job.issued_at).accepted
    assert not v.commit(params, now=job.issued_at).accepted
    v.issue(now=job.issued_at + v.issuer.keep_s + 100)
    assert job.header.raw not in v._expected_qk
    with pytest.raises(ValueError):
        v.expect_qk(job, (claim,))


def test_b16_layer_schedule_and_credit():
    v, job, claim = setup_job()
    products = tuple(replace(claim, a_roots=(i.to_bytes(32, "little"), claim.a_roots[1])) for i in range(16 * 32))
    v.expect_qk(job, products)
    c = v.commit(request(job, products))
    assert c.accepted and c.tiles == 98304 and c.omitted_tiles == 32768
    assert c.useful_qk_macs == 17314086912 and c.causal_overcompute_macs == 8455716864
    assert c.work == 25769803776 and c.omitted_macs == 8589934592
    incomplete = CommittedWork([asdict(c)])
    assert incomplete.credited() == 0 and incomplete.qk_work()["credited_useful_macs"] == 0
    # A synthetic complete log tests the statistical discount independently
    # of the end-to-end proof submission tests.
    complete = CommittedWork(
        [asdict(c), dict(commitment=c.commitment, accepted=True, hashed=True, draws=v.picks, completes=True)]
    )
    lower = complete.credited()
    assert 0 < lower < c.work
    assert complete.qk_work()["credited_useful_macs"] == lower - c.causal_overcompute_macs
    assert "omitted: 8589934592" in complete.summary()
    assert CommittedWork([]).qk_work() == {}
