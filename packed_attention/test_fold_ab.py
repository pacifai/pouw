"""Position-sensitive tests for the folded Llama prefill experiment."""

import math
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .fold_ab import (
    Fold,
    FoldStudy,
    ScaleStudy,
    apply_maps,
    folded_weight,
    position_maps,
)
from .hopper import hadamard_pair


def native(x, c, s):
    a, b = x.chunk(2, -1)
    return c[:, None] * x + s[:, None] * torch.cat((-b, a), -1)


def fixtures():
    freq = 500000.0 ** (-torch.arange(64, dtype=torch.float64) / 64.0)
    angle = torch.arange(128)[:, None] * freq.repeat(2)
    return angle.cos()[None], angle.sin()[None]


class Folding(unittest.TestCase):
    def test_scale(self):
        from unittest.mock import patch

        from .cache_ab import Experiment

        self.assertEqual(ScaleStudy.arms(False, 1), ("sdpa", "fold", "fold_sdpa"))
        self.assertEqual(ScaleStudy.batches, (16, 32, 8))
        with self.assertRaises(ValueError):
            ScaleStudy.arms(True, 1)
        run = object.__new__(ScaleStudy)
        with patch.object(Experiment, "checked") as checked, patch.object(Experiment, "launch") as launch:
            run.checked("fold", 31, "q", "k", "v")
            checked.assert_called_once_with("fused", 31, "q", "k", "v")
            run.launch("fold", 31, "q", "k", "v")
            launch.assert_called_once_with("fused", 31, "q", "k", "v", False)
            with self.assertRaises(ValueError):
                run.checked("center", 31, "q", "k", "v")

    def test_distinct_positions(self):
        g = torch.Generator().manual_seed(8)
        r = hadamard_pair().double()
        c, s = fixtures()
        table = position_maps(c, s, r)

        def random(*dims):
            return torch.randn(*dims, generator=g, dtype=torch.float64)

        x = random(2, 128, 32)

        def variants(w):
            y = F.linear(x, w).view(2, 128, -1, 128).transpose(1, 2)
            z = F.linear(x, folded_weight(w, r)).view(2, 128, -1, 128).transpose(1, 2)
            orig = native(y, c, s)
            real = apply_maps(z, table)
            torch.testing.assert_close(real, orig @ r, rtol=1e-11, atol=1e-11)
            return orig, real, native(z, c, s)

        query = variants(random(4 * 128, 32))
        key = variants(random(128, 32))
        base, fold, naive = [q @ k.transpose(-2, -1) for q, k in zip(query, key, strict=True)]
        torch.testing.assert_close(fold, base, atol=1e-10, rtol=1e-11)
        torch.testing.assert_close(base.diagonal(dim1=-2, dim2=-1), naive.diagonal(dim1=-2, dim2=-1))
        self.assertGreater(torch.linalg.norm(torch.tril(naive - base)) / torch.linalg.norm(torch.tril(base)), 0.3)
        self.assertEqual(table.bfloat16().nbytes, 4194304)

    def test_scope(self):
        with self.assertRaises(ValueError):
            FoldStudy.arms(True, 1)
        with self.assertRaises(ValueError):
            FoldStudy.arms(False, 4)
        self.assertEqual(FoldStudy.arms(False, 1)[1:4], ("center", "fold", "fused"))
        c, s = fixtures()
        with self.assertRaises(ValueError):
            position_maps(c.expand(2, -1, -1), s, hadamard_pair())
        with self.assertRaises(ValueError):
            apply_maps(torch.empty(1, 2, 1, 128), torch.empty(128, 128, 128))

    def test_hook(self):
        r = hadamard_pair()
        layer = torch.nn.Linear(8, 128, bias=False)
        proj = folded_weight(layer.weight, r)
        machine = object.__new__(Fold)
        machine.calls = []
        machine.projections = {layer: proj}
        machine.cos, machine.sin = [x.float() for x in fixtures()]
        machine.table = position_maps(machine.cos, machine.sin, r)
        x = torch.randn(3, 8)
        original = layer(x)

        def untouched(q, k, c, s, unsqueeze_dim=1):
            return q, k

        llama = SimpleNamespace(apply_rotary_pos_emb=untouched)
        with machine.install(llama):
            machine.start("center", True)
            torch.testing.assert_close(layer(x), original)
            machine.start("fold", True)
            torch.testing.assert_close(layer(x), original @ r, atol=1e-5, rtol=1e-5)
            q = torch.randn(1, 32, 128, 128)
            k = q[:, :8]
            with self.assertRaises(RuntimeError):
                llama.apply_rotary_pos_emb(q, k, machine.sin, machine.cos)
            aq, ak = llama.apply_rotary_pos_emb(q, k, machine.cos, machine.sin)
            torch.testing.assert_close(ak, aq[:, :8])
            with self.assertRaises(RuntimeError):
                machine.finish()
        self.assertIs(llama.apply_rotary_pos_emb, untouched)
        torch.testing.assert_close(layer(x), original)

    def test_commuting_alternative_only_mixes_pairs(self):
        identity = torch.eye(128, dtype=torch.float64)
        a, b = identity.chunk(2, -1)
        pair = torch.cat((a - b, b + a), -1) / math.sqrt(2)
        c, s = fixtures()
        torch.testing.assert_close(position_maps(c, s, pair), position_maps(c, s, identity))
        self.assertTrue(bool(((pair != 0).sum(-1) == 2).all()))
