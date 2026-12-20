"""KV pages must retain every row needed by an outstanding proof."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from .full_engine import Generation


@pytest.fixture
def generation():
    cache = torch.zeros((8, 8, 16, 256), device="meta")
    model = NS(model=NS(layers=[NS(self_attn=NS(attn=NS(kv_cache=cache)))]))
    sink = NS(seq=1, window=[True], flush=Mock())
    g = Generation(NS(model=model), None, sink, Mock(), 16, 2)
    g.slots = torch.tensor([32])
    g.tables = torch.tensor([[1, 2]])
    g.pages = {0: [0, 2], 1: [1]}
    g.written.update(range(33))
    g.entries = [(1, 16, 1, 1)]
    g.pos.update({0: 17, 1: 17})
    return g


def test_flush_before_recycling(generation):
    generation.check_slots()
    generation.sink.flush.assert_called_once_with()
    generation.log.assert_called_once()


def test_recycle_an_earlier_prefix_after_a_flush(generation):
    # Request 1 completes on a page from retired request 0. Then request 2
    # reuses a prefix page that request 1 read after the first flush.
    g = generation
    g.pages[2] = [3]
    g.pos[2] = 16
    g.written.update(range(48, 63))
    g.slots = torch.tensor([32, 63])
    g.tables = torch.tensor([[1, 2], [3, 0]])
    g.entries.append((2, 15, 1, 1))
    g.check_slots()
    g.sink.flush.assert_called_once_with()
    g.sink.flush.reset_mock()
    g.sink.window = [True]
    g.slots = torch.tensor([16])
    g.tables = torch.tensor([[3, 1]])
    g.entries = [(2, 16, 1, 2)]
    g.pos[2] = 17
    g.check_slots()
    g.sink.flush.assert_called_once_with()


@pytest.mark.parametrize(
    "pos, pages, slot, error",
    [
        (16, [1, 2], 32, "live request disappeared"),
        (17, [1, 1], 16, "overlapping active KV pages"),
        (17, [1, 2], 48, "invalid cache slot assignment"),
        (17, [3, 2], 32, "previously written cache pages changed"),
    ],
)
def test_invalid_page_assignment_stops_before_flushing(generation, pos, pages, slot, error):
    generation.pos[0] = pos
    generation.tables = torch.tensor([pages])
    generation.slots = torch.tensor([slot])
    with pytest.raises(RuntimeError, match=error):
        generation.check_slots()
    generation.sink.flush.assert_not_called()
