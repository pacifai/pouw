from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file
from study import (
    Record,
    ReferenceCheck,
    Slot,
    compare,
    differences,
    fingerprint,
    projections,
    roundoff_control,
    run,
    tile_counts,
)

SLOT = Slot("test", 1, "layer0.o", "cpu")


def test_tags_scope_every_field_and_consume_the_check():
    record = Record(SLOT, "a", "b", "c")
    for changed in [
        replace(record, x="other"),
        replace(record, w="other"),
        replace(record, y="other"),
        replace(record, slot=replace(SLOT, session="new")),
        replace(record, slot=replace(SLOT, index=2)),
        replace(record, slot=replace(SLOT, operation="other")),
        replace(record, slot=replace(SLOT, profile="gpu")),
    ]:
        check = ReferenceCheck(record)
        assert not check.matches(changed.tag(check.nonce))
        with pytest.raises(RuntimeError):
            check.matches(record.tag(check.nonce))


def test_fresh_tag_can_describe_the_same_record():
    record = Record(SLOT, "a", "b", "c")
    first, second = ReferenceCheck(record), ReferenceCheck(record)
    old = record.tag(first.nonce)
    assert first.matches(old)
    with pytest.raises(RuntimeError):
        first.matches(old)
    assert not second.matches(old)
    third = ReferenceCheck(record)
    assert third.matches(record.tag(third.nonce))
    with pytest.raises(ValueError):
        record.tag(b"")


def test_bits_shape_and_partial_tiles():
    x = torch.zeros(5, 65, dtype=torch.bfloat16)
    y = x.clone()
    y[0, 0] = y[0, 1] = y[-1, -1] = -0.0
    assert torch.equal(x, y)
    assert differences(x, y) == 3
    assert tile_counts(x, y) == (4, 2)
    assert fingerprint(x) != fingerprint(y)
    assert fingerprint(x) != fingerprint(x.T)
    assert fingerprint(y.T) == fingerprint(y.T.contiguous())
    for invalid in (x.float(), x[0], x[:0]):
        with pytest.raises(ValueError):
            fingerprint(invalid)


@pytest.mark.parametrize("rows", [1, 5, 16])
@pytest.mark.parametrize("value", [0, 1])
def test_repeated_inputs_have_no_fresh_work_credit(rows, value):
    x = torch.full((rows, 8), value, dtype=torch.bfloat16)
    w = torch.ones(65, 8, dtype=torch.bfloat16)
    result = compare(SLOT, x, w)
    assert result["reference_match"]
    assert result["native_mismatches"] == result["tile_mismatches"] == result["single_row_mismatches"] == 0
    assert result["tiles"] == 2 * ((rows + 3) // 4)
    assert result["dense_macs"] == rows * 65 * 8
    assert result["fresh_work_credit_macs"] == 0


def test_correcting_an_offset_after_bf16_rounding_can_change_the_output():
    one = torch.ones(1, 1, dtype=torch.bfloat16)
    result = roundoff_control(one, one, one)
    assert result["fp32_vs_native"] == 0
    assert result["bf16_corrected_vs_native"] == result["fp32_corrected_vs_native"] == 1


def test_reject_wrong_checkpoint(tmp_path):
    path = tmp_path / "sample.safetensors"
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(2, 2)}, path)
    with pytest.raises(ValueError, match="BF16"):
        list(projections(path))


def test_no_cpu_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA BF16 unavailable"):
        run(tmp_path / "unused", "cuda")
