"""The verifier alone chooses which QK tiles can count as work."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Barrier

import pytest

from pouw.prover.cpu_prover import random_activations
from pouw.setup.declared_weights import DeclaredWeights
from pouw.setup.protocol_settings import ProtocolSettings
from pouw.upstream import Target
from pouw.verifier.commitments import Commitment, CommittedTilesVerifier, ProductClaim
from pouw.verifier.jobs import JobIssuer
from pouw.verifier.packed_qk import CAUSAL_QK
from pouw.verifier.summary import CommittedWork


def setup_job(**kwargs):
    issuer = JobIssuer(Target.for_win_probability(0.25, 1024), interval_s=60, max_age_s=60, weights_key_interval_s=300)
    verifier = CommittedTilesVerifier(issuer, DeclaredWeights({}), picks=4414, **kwargs)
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


def test_default_off_and_local_settings(tmp_path):
    v, job, claim = setup_job(qk_products_per_batch=1)
    assert "no packed QK" in v.commit(request(job, (claim,))).reason
    assert ProtocolSettings().qk_batches == 0
    settings = tmp_path / "settings.toml"
    settings.write_text("qk_batches = 1\n")
    with pytest.raises(ValueError, match="committed_tiles"):
        ProtocolSettings.load(settings)
    settings.write_text("committed_tiles = true\nqk_batches = 1\nqk_products_per_batch = 32\n")
    loaded = ProtocolSettings.load(settings)
    assert (loaded.qk_batches, loaded.qk_products_per_batch) == (1, 32)
    for batches in (-1, True, 1.5):
        with pytest.raises(ValueError, match="qk_batches"):
            setup_job(qk_batches=batches)
    for size in (0, True, 1025, 3.0):
        with pytest.raises(ValueError, match="qk_products_per_batch"):
            setup_job(qk_products_per_batch=size)


def test_only_complete_well_formed_batches_spend_the_allowance():
    v, job, claim = setup_job(qk_batches=1, qk_products_per_batch=2)
    other = replace(claim, a_roots=claim.a_roots[::-1])
    third = replace(claim, b_roots=claim.b_roots[::-1])
    params = request(job, (claim, other))
    _, foreign, _ = setup_job()
    for products in (
        (),
        (claim,),
        (claim, other, third),
        (claim, claim),
        (claim, replace(other, m=128)),
        (claim, replace(other, n=64)),
        (claim, replace(other, k=512)),
        (claim, replace(other, b_roots=(b"", b""))),
        (claim, replace(other, a_roots=other.a_roots[:1], b_roots=other.a_roots[1:] + other.b_roots)),
        (claim, replace(other, weights_key=foreign.weights_keys[0])),
    ):
        assert not v.commit(request(job, products)).accepted
    assert not v.commit(dict(params, layout="all")).accepted
    assert not v.commit(dict(params, layout=None)).accepted
    dense = {k: x for k, x in params.items() if k != "layout"}
    assert v.commit(dense).check == "declared_weights"
    assert v.commit(params, now=job.issued_at + 61).check == "on_time"
    assert v.commit(request(job, (other, third))).accepted
    assert v.commit(request(job, (third, other))).check == "new_tile"


def test_abandoned_batch_is_not_reissued_to_new_gpu_or_job():
    v, job, claim = setup_job(attribute_gpus=True, qk_batches=1, qk_products_per_batch=1)
    first = v.commit(request(job, (claim,)))
    assert first.accepted and CommittedWork([asdict(first)]).credited() == 0
    start = job.issued_at
    for age in (1, v.issuer.keep_s + 100):
        later = v.issue({"gpu_id": str(age)}, now=start + age)
        product = replace(claim, weights_key=later.weights_keys[0])
        denied = v.commit(request(later, (product,)), now=later.issued_at)
        assert not denied.accepted and "no packed QK" in denied.reason
    assert v.issuer.lookup(job.header) is None


def test_racing_batches_share_one_allowance():
    v, job, claim = setup_job(qk_batches=1, qk_products_per_batch=1)
    wait = Barrier(2, timeout=10)

    def submit(p):
        wait.wait()
        return v.commit(request(job, (p,))).accepted

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(submit, [claim, replace(claim, b_roots=claim.b_roots[::-1])])) == 1


@pytest.mark.parametrize("qk_first", [True, False])
def test_same_product_cannot_count_as_both_qk_and_declared_work(qk_first):
    v, job, claim = setup_job(qk_batches=2, qk_products_per_batch=1)
    matrix = random_activations(128, 1024, 17)
    v.weights = DeclaredWeights({"model.layers.0.self_attn.o_proj.weight": matrix})
    declared = replace(claim, b_roots=matrix.roots(claim.weights_key))
    causal = request(job, (declared,))
    dense = {k: x for k, x in causal.items() if k != "layout"}
    first, second = (causal, dense) if qk_first else (dense, causal)
    assert v.commit(first).accepted
    assert v.commit(second).check == "new_tile"
    # Rejected attempts and dense work spend no QK allowance.
    assert v.commit(request(job, (claim,))).accepted
    other = replace(claim, a_roots=claim.a_roots[::-1])
    assert v.commit(request(job, (other,))).accepted is not qk_first


def test_b16_layer_schedule_and_credit():
    v, job, claim = setup_job(qk_batches=1)
    products = tuple(replace(claim, a_roots=(i.to_bytes(32, "little"), claim.a_roots[1])) for i in range(16 * 32))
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
