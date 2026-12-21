from types import SimpleNamespace

import pytest
import serving
import torch


def test_local_revision(tmp_path):
    files = ("config.json", "model.safetensors")
    records = tmp_path / ".cache/huggingface/download"
    records.mkdir(parents=True)
    for name in files:
        (tmp_path / name).touch()
        (records / f"{name}.metadata").write_text(serving.REVISION + "\netag\n")
    serving._snapshot(tmp_path)
    (records / "model.safetensors.metadata").write_text("other\n")
    with pytest.raises(RuntimeError, match="wrong revision"):
        serving._snapshot(tmp_path)


def test_signed_zero_and_digest_layout():
    x = torch.zeros(9, 1, 64, dtype=torch.bfloat16)
    y = x.clone()
    y[1, 0, 2] = -0.0
    assert serving._logits(x, y)["mismatches"] == [0, 1, 0, 0, 0, 0, 0, 0, 0]
    with pytest.raises(RuntimeError, match="missing checkpoint"):
        serving.Trial(16, True, step=0).record((0, "qkv"), x[0], torch.ones(31, dtype=torch.uint8))
    with pytest.raises(RuntimeError, match="wrong call order"):
        serving.Trial(0, False, step=0).record((0, "down"), y[0])


def test_matched_generation(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(serving, "ORDER", ((0, "qkv"), (0, "attention"), (32, "head")))
    monkeypatch.setattr(serving, "VOCAB", 64)
    monkeypatch.setattr(serving, "INTERVALS", (None, 0, 16, 32))
    tokens = torch.arange(serving.PROMPT + serving.STEPS)[None]
    weight = torch.eye(64, dtype=torch.bfloat16)
    qkv = SimpleNamespace(weight=weight, forward=lambda x: (x, None))
    attention = SimpleNamespace(forward=lambda x: x)
    head = SimpleNamespace(weight=weight)
    model = SimpleNamespace(
        lm_head=head, logits_processor=SimpleNamespace(_apply_head=lambda lm_head, hidden_states: hidden_states)
    )
    model.compute_logits = lambda x: model.logits_processor._apply_head(head, x)
    runner = SimpleNamespace(
        prepare_attn=lambda b: None, sample=lambda: [SimpleNamespace(sampled_token_ids=torch.zeros(1, 1).long())]
    )
    sample_ids = []

    def step():
        t = len(sample_ids)
        end = serving.PROMPT + t
        start = end - 1 if t else 0
        data = SimpleNamespace(
            num_reqs=1,
            req_ids=[0],
            num_draft_tokens=0,
            num_tokens=end - start,
            num_tokens_after_padding=end - start,
            num_scheduled_tokens=[end - start],
            input_ids=tokens[0, start:end],
            positions=torch.arange(start, end),
            logits_indices=torch.tensor([end - start - 1]),
        )
        runner.prepare_attn(data)
        x = torch.ones(end - start, 64, dtype=torch.bfloat16)
        model.compute_logits(attention.forward(qkv.forward(x)[0])[-1:])
        sample_ids.append(runner.sample()[0].sampled_token_ids.item())

    engine = SimpleNamespace(step=step)

    def generate(prompts, params, **kwargs):
        sample_ids.clear()
        for _ in range(serving.STEPS):
            engine.step()
        return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=sample_ids)])]

    def kernel(x, w, interval):
        digest = torch.ones((len(x) + 3) // 4, 32, dtype=torch.uint8) if interval else None
        return x + int(interval == 16), digest

    s = object.__new__(serving.Serving)
    s.model, s.runner, s.engine, s.params, s.kernel = model, runner, engine, None, kernel
    s.llm = SimpleNamespace(generate=generate)
    s.modules = {(0, "qkv"): qkv, (0, "attention"): attention}
    records = []
    serving._batch(s, tokens, records.append, 2)
    audits = {r["interval"]: r for r in records if r["event"] == "serving_audit"}
    assert audits[16]["against"]["B"]["layers"][1]["first_difference"] == (0, "qkv")
    assert audits[32]["against"]["B"]["layers"][1]["mismatches"] == 0
    assert audits[32]["digests"] == 2 * serving.STEPS
    trials = [r for r in records if r["event"] == "serving_trial"]
    assert len(trials) == 8 and trials[0]["interval"] != trials[4]["interval"]
    assert [r["interval"] for r in records if r["event"] == "serving_summary"] == [None, 0, 16, 32]
