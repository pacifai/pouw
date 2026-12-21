from types import SimpleNamespace

import noise_serving
import pytest
import torch
from noise_report import report
from noise_serving import PROMPT, STEPS, _batch, _Dispatch, _metrics, _tokens
from rank32 import BenchmarkKernel
from torch.nn import functional as F


def test_prose_slots():
    class Tokenizer:
        bos_token_id = 2

        def __call__(self, text, **kwargs):
            return {"input_ids": list(range(len(text.split())))}

    tokens = _tokens(Tokenizer(), 31)
    assert tokens.shape == (31, PROMPT + STEPS)
    assert (tokens[:, 0] == 2).all()
    assert tokens[:, PROMPT:].unique().numel() == 31 * STEPS
    assert torch.equal(tokens, _tokens(Tokenizer(), 31))


def test_paired_logit_metrics():
    x = torch.tensor([[[9.0, 8, 7, 6, 5, 0], [0, 1, 2, 3, 4, 5]]])
    y = x.clone()
    y[0, 0] = x[0, 0].flip(0)
    y[0, 1, 0] = -0.0
    target = torch.tensor([[0, 5]])
    stats = _metrics(x, y, target)
    assert stats["predictions"] == 2 and stats["logit_values"] == 12
    assert stats["bit_mismatches"] == 7
    assert stats["top1_changes"] == 1 and stats["top5_overlap"] == 9
    assert stats["clean_correct"] == 2 and stats["noisy_correct"] == 1
    assert stats["max_abs_error"] == 9
    assert stats["squared_error"] == float((x - y).square().sum())
    assert stats["reference_energy"] == float(x.square().sum())
    assert stats["clean_ce_sum"] == pytest.approx(float(F.cross_entropy(x[0], target[0], reduction="sum")))
    assert stats["noisy_ce_sum"] == pytest.approx(float(F.cross_entropy(y[0], target[0], reduction="sum")))
    kl = F.kl_div(y.double().log_softmax(-1), x.double().softmax(-1), reduction="sum")
    assert stats["kl_sum"] == pytest.approx(float(kl))
    assert _metrics(x, x.clone(), target)["kl_sum"] == 0
    with pytest.raises(RuntimeError, match="misaligned targets"):
        _metrics(x, y, target[:, :1])


def test_dispatch_requires_planned_projection(monkeypatch):
    monkeypatch.setattr(noise_serving, "ORDER", ((0, "qkv"), (0, "attention"), (32, "head")))
    w = torch.eye(32, dtype=torch.bfloat16)
    qkv = SimpleNamespace(weight=w)
    head = SimpleNamespace(weight=w.clone())
    kernel = BenchmarkKernel(lambda a, b: a.float() @ b.float().T, "cpu")
    dispatch = _Dispatch(kernel)
    modules = {(0, "qkv"): qkv, (0, "attention"): SimpleNamespace()}
    with pytest.raises(RuntimeError, match="incomplete weights"):
        dispatch.prepare({}, head)
    dispatch.prepare(modules, head)
    assert set(kernel.plans) == {"0.qkv", "32.head"}
    x = torch.ones(1, 32, dtype=torch.bfloat16)

    def generate(tokens, interval, audit):
        assert interval == 0 and not audit
        with pytest.raises(RuntimeError, match="unplanned"):
            dispatch(x, w.clone(), 0)
        with pytest.raises(RuntimeError, match="unplanned"):
            dispatch(x, w, 16)
        result, digest = dispatch(x, w, 0)
        assert digest is None
        return result

    mock = SimpleNamespace(generate=generate)
    assert torch.equal(x, dispatch.run(mock, None, 2, False))
    noisy = dispatch.run(mock, None, 3, True)
    assert torch.equal(noisy, dispatch.run(mock, None, 3, True))
    assert not torch.equal(noisy, dispatch.run(mock, None, 4, True))
    with pytest.raises(RuntimeError, match="unplanned"):
        dispatch(x, w, 0)


def test_interleaved_pairs_and_phase_split():
    calls = []

    def run(serving, tokens, seed, noisy):
        calls.append((seed, noisy))
        logits = torch.zeros((STEPS, len(tokens), 6))
        logits[1:, :, 2] = noisy
        return SimpleNamespace(
            timings=lambda: dict.fromkeys(("prefill_ms", "decode_ms", "generate_ms"), 1 + noisy)
        ), logits

    model = SimpleNamespace(kernel=SimpleNamespace(run=run))
    tokens = torch.zeros(2, PROMPT + STEPS, dtype=torch.long)
    records = []
    _batch(model, tokens, records.append, 3)
    assert len(calls) == 8
    assert [noisy for seed, noisy in calls] == [False, True, False, True, True, False, False, True]
    assert len({seed for seed, noisy in calls if noisy}) == 4
    assert len(records) == 4
    for r in records[:3]:
        assert r["event"] == "noise_serving_trial"
        assert r["prefill"]["predictions"] == 2 and r["prefill"]["top1_changes"] == 0
        assert r["decode"]["predictions"] == r["decode"]["top1_changes"] == 16
    assert records[3]["generate_ms"] == {"clean": 1, "noisy": 2, "ratio": 2}


def test_report_keeps_repeated_positions_separate_from_comparison_count():
    def run(serving, tokens, seed, noisy):
        logits = torch.zeros((STEPS, len(tokens), 6))
        logits[..., 0] = 1
        logits[1:, :, 1] = 2 * noisy
        timing = dict.fromkeys(("prefill_ms", "decode_ms", "generate_ms"), 1 + noisy)
        return SimpleNamespace(timings=lambda: timing), logits

    records = []
    model = SimpleNamespace(kernel=SimpleNamespace(run=run))
    for size in (1, 2, 4, 8, 16):
        _batch(model, torch.zeros(size, PROMPT + STEPS, dtype=torch.long), records.append, 3)
    with pytest.raises(ValueError, match="incomplete run"):
        report(records)
    records.append(dict(event="complete"))
    summary = report(records)
    assert summary["positions"] == 279
    assert summary["accuracy"]["combined"]["comparisons"] == 837
    assert summary["accuracy"]["combined"]["changed"] == 744
    assert summary["timing"][0]["generate_ms"]["overhead_pct"] == 100
    with pytest.raises(ValueError, match="batch or repeat"):
        report(records[1:])
    records[0]["seed"] = records[1]["seed"]
    with pytest.raises(ValueError, match="duplicate"):
        report(records)
