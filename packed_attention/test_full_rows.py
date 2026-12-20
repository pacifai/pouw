"""Checks for the shared dense row transforms and the short final mixed step."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from .full_engine import layout
from .full_rows import join_rows, rotate_rows


def test_prompt_only_reuses_prompt_buffer():
    ext = Mock()
    top, restore = object(), object()
    assert join_rows(SimpleNamespace(ext=ext), top, None, restore, True) is ext.join_rows.return_value
    ext.join_rows.assert_called_once_with(top, top, restore, True)


def test_mixed_join_supplies_separate_decode_buffer():
    ext = Mock()
    top, decode, restore = object(), object(), object()
    join_rows(SimpleNamespace(ext=ext), top, decode, restore, False)
    ext.join_rows.assert_called_once_with(top, decode, restore, False)


def test_invalid_rotation_layout():
    import torch

    x = torch.empty(7, 4096, dtype=torch.bfloat16, device="meta")
    index = torch.empty(2048, dtype=torch.long, device="meta")
    for a, rows in ((x.T, index), (x, index[:-1]), (x.float(), index), (x, index.int()), (x, index[:, None])):
        with pytest.raises(ValueError, match="rotation layout"):
            rotate_rows(a, rows)


@pytest.mark.skipif(os.environ.get("PACKED_FULL_ROWS_GPU_TEST") != "1", reason="explicit GPU opt-in")
def test_full_rows_hopper():
    import torch

    from .dense_basis import rotate
    from .full_layout import schedule
    from .request_cuda import extension
    from .request_ops import spread_channels

    p = SimpleNamespace(ext=extension())
    _, unpermute = spread_channels(6144, "cuda")
    for cfg, steps in (((4, 256, 5), (0, 4)), ((24, 8192, 96), (0, 18, 24))):
        plan = list(schedule(*cfg))
        for step in steps:
            rows = layout(plan[step], cfg[1])
            pre = torch.tensor(rows.gather_prompt, device="cuda")
            restore = torch.tensor(rows.restore, device="cuda")
            for k in (4096, 14336):
                x = torch.randn(rows.rows, k, dtype=torch.bfloat16, device="cuda")
                expected = rotate(x.index_select(0, pre), weight=False)
                assert torch.equal(rotate_rows(x, pre).view(torch.uint8), expected.view(torch.uint8))
            for width in (4096, 6144, 28672):
                qkv = width == 6144
                top = torch.randn(len(pre), width, device="cuda", dtype=torch.bfloat16)
                expected = top.index_select(1, unpermute) if qkv else top
                decode = None
                if rows.decode:
                    decode = torch.randn(len(rows.gather_decode), width, device="cuda", dtype=torch.bfloat16)
                    expected = torch.cat((expected, decode))
                got = join_rows(p, top, decode, restore, qkv)
                assert torch.equal(got.view(torch.uint8), expected.index_select(0, restore).view(torch.uint8))
