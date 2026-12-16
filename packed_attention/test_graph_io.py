"""CPU contracts for graph input writers and replay ordering."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from .fold_ab import apply_maps
from .graph_io import DirectFold, project_value, require_slot


class GraphIO(unittest.TestCase):
    def test_input_slots(self):
        for batch in (1, 2):
            t, h, d = 7, 4, 8
            table = torch.randn(t, d, d, dtype=torch.bfloat16)
            x = torch.randn(batch, t, h, d, dtype=table.dtype).transpose(1, 2)
            ref = apply_maps(x, table)
            slot = torch.empty_like(ref.transpose(1, 2))
            actual = apply_maps(x, table, slot=slot)
            require_slot(slot, actual.transpose(1, 2))
            self.assertTrue(torch.equal(ref, actual))
            hidden = torch.randn(batch, t, 32, dtype=table.dtype)
            weight = torch.randn(h * d, 32, dtype=table.dtype)
            v = torch.empty_like(x.transpose(1, 2))
            actual = project_value(hidden, weight, v)
            require_slot(v, actual.view_as(v))
            self.assertTrue(torch.equal(actual, torch.nn.functional.linear(hidden, weight)))
            with self.assertRaises(RuntimeError):
                require_slot(v, v.clone())
            with self.assertRaises(RuntimeError):
                require_slot(v, v.view(batch, t, d, h).transpose(2, 3))
            with self.assertRaises(ValueError):
                project_value(hidden, weight, v.transpose(1, 2))

    @patch("torch.cuda.current_stream", return_value="owner")
    @torch.no_grad()
    def test_stale_missing_foreign_writes(self, _stream):
        slots = tuple(torch.empty(2, 4) for _ in range(3))
        graph = SimpleNamespace(owner="owner", graph=Mock(), inputs=slots, outputs=("proof", "output"))
        fold = object.__new__(DirectFold)
        fold.bind(graph)
        with self.assertRaises(RuntimeError):
            fold.replay(0, graph, slots)
        fold.written_v = fold.written_qk = 1
        with self.assertRaises(RuntimeError):
            fold.replay(0, graph, (*slots[:2], slots[-1].clone()))
        self.assertEqual(fold.replay(0, graph, slots), graph.outputs)
        with self.assertRaises(RuntimeError):
            fold.replay(0, graph, slots)
        graph.graph.replay.assert_called_once_with()
