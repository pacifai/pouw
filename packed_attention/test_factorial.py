"""Validate the balanced comparison and the optional diagnostic stores."""

import copy
import unittest
from collections import Counter
from itertools import pairwise, permutations

import torch

from .factorial import balanced_orders, check_products, variants
from .test_hopper import simulate


class Factorial(unittest.TestCase):
    def test_balance(self):
        for n in (16, 18):
            names = list(range(n))
            orders = balanced_orders(names)
            self.assertEqual(len(orders), 3 * n)
            neighbors = Counter(pair for order in orders for pair in pairwise(order))
            self.assertEqual(neighbors, Counter({p: 3 for p in permutations(names, 2)}))
            for slot in zip(*orders, strict=True):
                self.assertEqual(Counter(slot), Counter({name: 3 for name in names}))

    def test_lean_keeps_proof_planes(self):
        q = torch.ones(1, 128, 32, 128, dtype=torch.bfloat16)
        k = torch.randn(1, 128, 8, 128, dtype=torch.bfloat16)
        _, p, _, totals, hashes = simulate(q, k, True)
        ref = ((p, None, totals, hashes),)
        lean = next(v for v in variants() if v.name == "lean")
        with self.assertRaises(RuntimeError):
            check_products(ref, ref, lean)
        got = copy.deepcopy(ref)
        got[0][0].a = got[0][0].b = None
        self.assertEqual(check_products(ref, got, lean), 256)
        got[0][0].proofs[0][0].view(torch.uint8).view(-1)[0] ^= 1
        with self.assertRaises(RuntimeError):
            check_products(ref, got, lean)
