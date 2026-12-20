"""CPU checks for the paired native vLLM control, including mixed and tail decode."""

import sys
from types import SimpleNamespace as NS

import pytest
import torch

from .full_control import Schedule, measure
from .full_layout import Manifest


def test_native_schedule_guard():
    expected = [(0, 0, 2, 0)]
    g = Schedule([tuple(expected)])
    g.prepare(0, expected, False)
    with pytest.raises(ValueError, match="routing"):
        g.prepare(0, expected, True)
    with pytest.raises(ValueError, match="schedule"):
        g.prepare(0, [(0, 1, 2, 0)], False)


def test_native_measurement_and_agreement(monkeypatch):
    # Exercise the actual hooks against a CPU-only vLLM stand-in.
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda x: x)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    plan = Manifest(4, 256, 5)
    tokens = torch.arange(4 * 261).view(4, 261)
    runner = NS(prepare_attn=lambda b: b, sample=lambda n: (NS(sampled_token_ids=torch.zeros(n, 1, dtype=torch.long)),))
    model = NS(compute_logits=lambda x: x)

    def step(entries):
        ids = torch.cat([tokens[i, s : s + n] for i, s, n, _ in entries])
        runner.prepare_attn(
            NS(
                req_ids=[str(i) for i, *_ in entries],
                num_reqs=len(entries),
                num_draft_tokens=0,
                num_scheduled_tokens=[e[2] for e in entries],
                num_tokens=len(ids),
                num_tokens_after_padding=len(ids),
                input_ids=ids,
            )
        )
        labels = [tokens[i, s + n] for i, s, n, _ in entries]
        logits = torch.zeros(len(entries), 128256)
        logits[torch.arange(len(entries)), labels] = 20.0
        model.compute_logits(logits)
        assert runner.sample(len(entries))[0].sampled_token_ids[:, 0].tolist() == [int(t) for t in labels]

    def generate(prompts, params, use_tqdm):
        for entries in plan.plan:
            engine.step(entries)
        return [
            NS(prompt_token_ids=p["prompt_token_ids"], outputs=[NS(token_ids=tokens[i, 256:].tolist())])
            for i, p in enumerate(prompts)
        ]

    engine = NS(step=step)
    ref = measure(NS(runner=runner, engine=engine, llm=NS(generate=generate), model=model), tokens, plan, 5)
    m = ref.metrics
    assert m["seconds"] == sorted(m["trials_s"])[1] and m["top_changes"] == [0, 0, 0]
    assert m["prefill"]["correct"] == 4 and m["decode"]["correct"] == 16
    assert "mixed" in m["steps"] and "decode_tail" in m["steps"]
    req, t = torch.arange(4).repeat_interleave(5), torch.arange(5).repeat(4)
    info = dict(
        batch=4, outputs=5, prefill={"n": 4}, decode={"n": 16}, schedule=plan.schedule, steps=m["steps"], rows=m["rows"]
    )
    prediction = tokens[:, 256:].flatten().clone()
    prediction[-1] += 1
    ref.attach(info, req.flip(0), t.flip(0), prediction.flip(0))
    assert info["prefill"]["agree_bf16"] == 4 and info["decode"]["agree_bf16"] == 15
    with pytest.raises(ValueError, match="schedules differ"):
        ref.attach(dict(info, schedule="wrong"), req, t, prediction)


def test_matched_verifier_uses_final_verdict_and_median():
    from scripts.long_verification.verify import compare_native

    def score(n, hits):
        return dict(n=n, correct=hits, nll=0.5)

    schedule = dict(schedule="test", steps={"mixed": 3}, rows={"mixed_decode": 3})
    control = dict(
        **schedule, trials_s=[4.0, 2.0, 3.0], seconds=3.0, projection_calls=0, prefill=score(2, 2), decode=score(6, 4)
    )
    data = dict(
        **schedule,
        bf16=control,
        generation_seconds=6.0,
        prefill=dict(score(2, 2), agree_bf16=2),
        decode=dict(score(6, 3), agree_bf16=5),
    )
    result = compare_native(data, 12.0)
    assert result["end_to_end_multiple"] == 4 and result["overhead_percent"] == 300
    assert result["accuracy"]["decode"]["agreement"] == 5 / 6
    with pytest.raises(ValueError, match="agreement"):
        compare_native(dict(data, decode=dict(score(6, 3), agree_bf16=6)), 12.0)
    with pytest.raises(ValueError, match="matched runtime"):
        compare_native(dict(data, bf16=dict(control, seconds=2.0)), 12.0)
