"""Late opening diagnostics preserve the live verifier's accounting."""

import pytest

from .full_layout import PICKS
from .full_ledger import verdict


def compare_verdicts(work, metadata, checks, outcomes, draws):
    args = (100, 115, work, metadata, checks)
    plain = verdict(*args)
    recorded = verdict(*args, record_late=True)
    assert "late_outcomes" not in plain and "late_draws" not in plain
    assert recorded == {**plain, "late_outcomes": outcomes, "late_draws": draws}
    return recorded


def test_opening_at_sixty_seconds_still_earns_credit():
    tag = "decode/qk"
    metadata = [(0, (0, 0, 0), {tag: PICKS})]
    result = compare_verdicts({tag: 4096}, metadata, [("match", "", 160, 100)], {}, {})
    assert result["complete"] and result["credited"] > 0


@pytest.mark.parametrize("state", ["match", "zero", "policy", "roots", "mismatch", "invalid"])
def test_late_openings_keep_distinct_outcomes_and_draw_multiplicities(state):
    qkv, head = "decode/qkv", "decode/head"
    metadata = [
        (0, (0, 0, 0), {qkv: PICKS - 12}),
        (0, (0, 4, 0), {qkv: 2}),
        (0, (0, 8, 0), {qkv: 3}),
        (1, (0, 0, 0), {head: 7}),
    ]
    checks = [("match", "", 160, 100), (state, "", 160.001, 100), (state, "", 161, 100), (state, "", 162, 100)]
    result = compare_verdicts(
        {qkv: 8192, head: 4096}, metadata, checks, {state: 3}, {qkv: {state: 5}, head: {state: 7}}
    )
    assert result["statuses"] == {"match": 1, "late": 3}
    assert result["draws"] == {qkv: {"match": PICKS - 12, "late": 5}, head: {"late": 7}}
    assert result["unresolved"] == 3 and result["bad_draws"] == 0
    assert result["accepted"] and not result["complete"] and result["credited"] == 0
