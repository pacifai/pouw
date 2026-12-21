import struct

import pytest
import torch
from hopper import PERIODS, layout, messages


def _fold(state, word):
    v = (state * 0x9E3779B1 + word) & 0xFFFFFFFF
    return ((v << 13) | (v >> 19)) & 0xFFFFFFFF


@pytest.mark.parametrize("period", PERIODS)
def test_checkpoint_messages_include_partial_period_and_live_rows(period):
    x = torch.arange(1, 6).bfloat16()[:, None].repeat(1, 576)
    w = torch.arange(1, 129).bfloat16()[:, None].repeat(1, 576)
    total, words = messages(x, w, period)
    assert torch.equal(total, (x[:, :1].float() * w[:, 0].float() * 576).bfloat16())
    assert words.shape == (4, 16)
    for tile in range(4):
        for lane in range(16):
            row = tile // 2 * 4 + lane // 4
            expected = 0
            for j in range(16):
                col = tile % 2 * 64 + lane % 4 * 16 + j
                state = 0
                if row < 5:
                    for end in [*range(period, 576, period), 576]:
                        value = (row + 1) * (col + 1) * end
                        (bits,) = struct.unpack("<I", struct.pack("<f", value))
                        state = _fold(state, bits)
                expected = _fold(expected, state)
            assert words[tile, lane] == expected


def test_equal_outputs_distinct_checkpoints():
    x = torch.ones(1, 64, dtype=torch.bfloat16)
    w = torch.ones(64, 64, dtype=torch.bfloat16)
    w[:, :32] = 2
    y1, h1 = messages(x, w, 32)
    y2, h2 = messages(x, w.flip(1), 32)
    assert torch.equal(y1, y2)
    assert (h1 != h2).any()


def test_no_implicit_padding_of_k_or_n():
    x = torch.ones(1, 64, dtype=torch.bfloat16)
    w = torch.ones(64, 64, dtype=torch.bfloat16)
    assert layout(x, w, 0) == (1, 64, 64)
    for a, b, p in [(x, w[:63], 16), (x, w.T, 16), (x, w, 80), (x[:, :32], w[:, :32], 16), (x.float(), w, 16)]:
        with pytest.raises(ValueError):
            layout(a, b, p)
