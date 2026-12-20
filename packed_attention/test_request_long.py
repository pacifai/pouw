import unittest
from collections import Counter

from .request_long import BATCH, DENSE, GEN, GROUPS, LENGTH, coverage, split_jobs
from .request_sm90 import shape


class Long(unittest.TestCase):
    def test_shapes(self):
        for m in (128, 8192, 8320):
            self.assertEqual(shape(m, 6144, 4096), (128, 128))

    def test_ragged(self):
        for entries in (
            [(0, 0, LENGTH, 0)],
            [(r, LENGTH, 1, 65) for r in range(BATCH)],
            [(5, LENGTH, 1, 65), (9, 0, 8190, 0), (1, LENGTH + 5, 1, 70)],
            [(1, 8190, 2, 64), (2, LENGTH, 1, 65), (3, 0, 8189, 0)],
            [(0, LENGTH, 1, 64), (1, 8185, 7, 64)],
        ):
            p, k, d, dk, r = split_jobs(entries)
            self.assertEqual(len(p), len(k) * 128)
            self.assertEqual(len(d), len(dk))
            self.assertEqual(len(set(k + dk)), len(k + dk))
            rows = p + d
            self.assertEqual([rows[i] for i in r], list(range(sum(e[2] for e in entries))))
            for key in k:
                if key < BATCH * 1100:
                    req = key // 1100
                    mapping = [i for i, _, n, _ in entries for _ in range(n)]
                    self.assertEqual({mapping[i] for i in p[128 * k.index(key) : 128 * (k.index(key) + 1)]}, {req})

    def test_refuse(self):
        for e in [[], [(0, LENGTH, 2, 64)], [(1, 8191, 2, 63)], [(1, LENGTH, 1, 1100)], [(BATCH, 0, 4, 1)]]:
            self.assertRaises(ValueError, split_jobs, e)

    def test_coverage(self):
        def work(n):
            return Counter({op: 32 * BATCH * n for op in GROUPS})

        result = coverage(BATCH, GEN, work(LENGTH), work(GEN - 1))
        self.assertEqual(result["decode"]["covered"], BATCH * (GEN - 1) * DENSE)
        self.assertLess(result["decode"]["fraction"], result["prefill"]["fraction"])
        self.assertEqual(result["total"]["total"], sum(result[k]["total"] for k in ("prefill", "decode")))
        matched = coverage(BATCH, GEN, work(LENGTH), Counter())
        self.assertAlmostEqual(matched["total"]["fraction"], 0.752458, places=5)
