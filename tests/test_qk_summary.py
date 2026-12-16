"""Packed QK counts toward total work independently of declared weights."""

import pytest

from pouw.verifier.packed_qk import CAUSAL_QK
from pouw.verifier.summary import CommittedWork


@pytest.mark.parametrize("complete", [False, True])
def test_mixed_log_separates_declared_weights_from_qk_credit(complete):
    # Older dense commitments omitted the layout field.
    dense = dict(commitment="dense", accepted=True, picks=4414, tiles=256, work=CAUSAL_QK.rectangle)
    qk = dict(
        commitment="qk",
        accepted=True,
        picks=4414,
        tiles=CAUSAL_QK.tiles,
        layout=CAUSAL_QK.layout,
        work=CAUSAL_QK.work,
        useful_qk_macs=CAUSAL_QK.useful,
        causal_overcompute_macs=CAUSAL_QK.work - CAUSAL_QK.useful,
        omitted_tiles=CAUSAL_QK.omitted_tiles,
        omitted_macs=CAUSAL_QK.rectangle - CAUSAL_QK.work,
    )
    opened = dict(commitment="dense", accepted=True, completes=True, hashed=True, draws=4414)
    qk_opening = dict(opened, commitment="qk", completes=complete, draws=4414 if complete else 1)
    work = CommittedWork([dense, opened, qk, qk_opening])
    declared = CommittedWork([dense, opened]).credited()
    credit = CAUSAL_QK.work * (1 - CommittedWork.bad_share(0, 4414)) if complete else 0
    assert work.declared_credit() == declared > 0
    assert work.credited() == declared + credit
    assert work.qk_work()["credited_macs"] == credit
    assert work.qk_work()["credited_useful_macs"] == max(0, credit - qk["causal_overcompute_macs"])
    summary = work.summary()
    assert f"declared-weight credited multiply-adds: {declared:.3g}" in summary
    assert f"packed QK credited multiply-adds (compute only): {credit:.3g}" in summary
    assert f"unmasked: {CAUSAL_QK.useful}" in summary
    assert "useful" not in summary
