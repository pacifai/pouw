"""CPU checks for all-logit comparisons in the native-output experiment."""

import pytest
import torch

from .full_control import VOCAB, Logits, Reference, measure
from .full_layout import Manifest


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_shadow_all_logits(dtype):
    reference = Reference({"steps": {"mixed": 1}}, torch.tensor([[1], [2]]), Logits())
    native = torch.zeros(3, VOCAB, dtype=dtype)
    native[0, 1] = native[2, 2] = 10
    reference.logits.capture(0, [(0, 0), (2, -1), (1, 0)], native)
    req, t = torch.arange(2), torch.zeros(2, dtype=torch.long)
    actual = native[[0, 2]]
    native.fill_(1)
    with pytest.raises(ValueError, match="incomplete"):
        reference.logit_report()
    with pytest.raises(ValueError, match="step"):
        reference.check_logits(1, req, t, actual)
    with pytest.raises(ValueError, match="coordinates"):
        reference.check_logits(0, req.flip(0), t, actual)
    for bad in (actual.double(), actual[:, :-1], actual[:1]):
        with pytest.raises(ValueError, match="layout"):
            reference.check_logits(0, req, t, bad)
    for x in (-0.0, 1.0):
        changed = actual.clone()
        changed[-1, -1] = x
        assert torch.equal(changed.argmax(1), actual.argmax(1))
        with pytest.raises(ValueError, match="bytes differ"):
            reference.check_logits(0, req, t, changed)
    reference.check_logits(0, req, t, actual)
    with pytest.raises(ValueError, match="step"):
        reference.check_logits(0, req, t, actual)
    report = reference.logit_report()
    assert report.pop("check_seconds") >= 0
    assert report == dict(
        steps=1, rows=2, values=2 * VOCAB, dtype=str(dtype), bytes=actual.nbytes, matched=True, method="sha256"
    )


def test_shadow_native_capture_separate_from_timed_trials(monkeypatch):
    from .request_long import Run

    plan = Manifest(4, 256, 5)
    tokens = torch.arange(4 * 261).view(4, 261)
    capture = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def generate(self, tokens, outputs, *, reference_length):
        capture.append(self.capture_logits is not None)
        self.nsteps = len(plan.plan)
        self.top = torch.zeros(4, outputs, dtype=torch.long)
        if self.capture_logits is not None:
            self.tokens = tokens
            self.logits_orig = lambda x: x
            for self.nsteps, entries in enumerate(plan.plan, 1):
                req = torch.tensor([r for r, *_ in entries])
                pos = torch.tensor([s + n for _, s, n, _ in entries])
                self.index = (req, pos)
                self.coords.extend((r, s + n - reference_length) for r, s, n, _ in entries)
                self.logits(torch.zeros(len(entries), VOCAB))
        return dict(steps={"all": self.nsteps}, seconds=float(len(capture)), projection_calls=0)

    monkeypatch.setattr(Run, "generate", generate)
    reference = measure(None, tokens, plan, 5, check_logits=True)
    assert capture == [False] * 5 + [True]
    assert reference.metrics["trials_s"] == [2.0, 3.0, 4.0] and reference.metrics["profile_seconds"] == 5.0
    for step, entries in enumerate(plan.plan):
        coords = [(r, s + n - plan.length) for r, s, n, _ in entries if s + n >= plan.length]
        req, t = torch.tensor(coords).T
        reference.check_logits(step, req, t, torch.zeros(len(coords), VOCAB))
    assert reference.logit_report()["rows"] == 20
