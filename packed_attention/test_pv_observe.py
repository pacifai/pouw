"""Exercise the handoff between attention, the ledger and the CPU diagnostic."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from .full_attention import PVSnapshot
from .full_layout import Batch
from .pv_observe import describe, observe


def test_sampled_bank(tmp_path):
    batch = Batch(2, 3, "pv", ((0, 125, 3, 0, 1), (1, 128, 2, 0, 2)), 8192)
    data = torch.ones((3, 128, 32, 2))
    data[2, 1, :, 0] = 0.125
    sample = PVSnapshot(batch.coords, data)
    submission = NS(layout=batch, source=NS(pv_metrics=sample.metrics))
    tag = {"prefill/pv": 2}
    key = (2, 4, 64)
    obs = describe(submission, key, tag)
    assert obs["request"] == 1 and obs["position"] == 129 and obs["draws"] == 2
    assert obs["bank"] == 1 and obs["mass"] == 0.125 and obs["live_keys"] == 2
    with pytest.raises(ValueError):
        describe(submission, (2, 8, 64), tag)
    with pytest.raises(ValueError):
        describe(submission, key, {"decode/pv": 2})
    a = NS(codes=np.ones((512, 1024), np.int8), scales=np.full((512, 128), 0x3F80, np.uint16))
    path = tmp_path / "obs.ndjson"
    diag = {"report": "upstream detail", "checks": ["noise floor (A)"]}
    for i, (state, reason) in enumerate([("match", ""), ("policy", diag), ("roots", "activation codes")]):
        observe(path, i, bytes(32), 1, [obs], [(0, key, tag)], [(state, reason, 5, 10)], [(None, None, a)])
    rows = [json.loads(line)["observations"][0] for line in path.read_text().splitlines()]
    assert [r["status"] for r in rows] == ["match", "policy", "roots"]
    assert rows[1]["reason"] == diag
    assert rows[0]["packed_min_rms"] == rows[0]["packed_max_rms"] == 1
    with pytest.raises(ValueError):
        observe(path, 4, bytes(32), 1, [obs], [(0, key, tag)], [("policy", "", 5, 10)], [(None, None, a)])
