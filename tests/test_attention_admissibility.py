"""Characterize unchanged V4 policy on padded small/attention inputs; not a GPU or hardness test."""

import numpy as np
import pytest

from pouw.upstream import CommittedProduct, EncodedMatrix
from pouw.upstream.job_header import JobHeader, WeightsKey


@pytest.mark.parametrize("case", ["one_row", "qk_padded", "pv_causal"])
def test_existing_policy_can_accept_zero_padded_attention_and_partial_tiles(case, monkeypatch):
    rng = np.random.default_rng(20261206)
    k = 2048 if case == "pv_causal" else 1024
    a = rng.standard_normal((64, k), dtype=np.float32)
    b = rng.standard_normal((64, k), dtype=np.float32) * 0.02
    if case == "one_row":
        a[1:] = 0
    elif case == "qk_padded":
        a[:, 128:] = 0
        b[:, 128:] = 0
    else:
        a[:] = 0
        for row in range(64):
            values = rng.random(row + 1, dtype=np.float32)
            a[row, : row + 1] = values / values.sum()
    monkeypatch.setattr("pouw.upstream.job_header.os.urandom", rng.bytes)
    key = WeightsKey.new(None, 0x207FFFFF, 1_800_000_000)
    header = JobHeader.new(key, 0x207FFFFF, 1_800_000_001)
    product = CommittedProduct(header, (key,), EncodedMatrix.encode(a), EncodedMatrix.encode(b))
    proof = product.proof(0, 0)
    tile_hash, reason = proof.tile_hash(header)
    assert not reason
    assert tile_hash is not None
    ok, reason = proof.wins(header)
    assert ok, reason
