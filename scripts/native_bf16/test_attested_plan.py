from unittest import TestCase

from attested_plan import LONG, SHORT_BATCHES, Plan


class PlanTest(TestCase):
    def test_synchronous_short(self):
        for batch in SHORT_BATCHES:
            plan = Plan(batch, 128, 9)
            plan.complete(0, [[r, 0, 128, 0] for r in range(batch)])
            for t in range(1, 9):
                plan.complete(t, [(r, 127 + t, 1, t) for r in range(batch)])
            self.assertEqual(plan.completed, 9)
            self.assertEqual(sum(plan.finish().values()), batch * 956_357_935_104)

    def test_long(self):
        plan = Plan(*LONG)
        self.assertEqual(plan.schedule_sha256, "3ad6de5d57fad61d71741f3ce129a939fec9c7721c2fe0815dd83142d6a47c5f")
        self.assertEqual(plan.steps[1], ((0, 8192, 1, 64), (1, 0, 8191, 0)))
        self.assertEqual(plan.steps[-1], ((23, 9214, 1, 1087),))
        pairs = {"prefill": 0, "decode": 0}
        for index, entries in enumerate(plan.steps):
            for _, start, rows, _ in entries:
                phase = "prefill" if start < 8192 else "decode"
                pairs[phase] += sum(range(start + 1, start + rows + 1))
            plan.complete(index, entries)
        work = plan.finish()
        self.assertEqual(plan.completed, 1048)
        self.assertEqual(sum(work.values()), 1_823_609_827_885_056)
        self.assertEqual(len(work), 14)
        for phase, rows in (("prefill", 8192), ("decode", 1023)):
            for op, size in (("qkv", 6144), ("o", 4096), ("gate_up", 28672), ("down", 14336)):
                self.assertEqual(work[f"{phase}/{op}"], 24 * 32 * rows * 4096 * size)
            for op in ("qk", "pv"):
                self.assertEqual(work[f"{phase}/{op}"], 32 * 4096 * pairs[phase])
            self.assertEqual(work[f"{phase}/head"], 24 * (1 if phase == "prefill" else 1023) * 4096 * 128256)

    def test_wrong_or_missing_entry_aborts_step(self):
        for entries in ([], [(0, 0, 128, 0)], [(0, 0, 128, 0), (1, 0, 128, 1)], [(False, 0, 128, 0), (1, 0, 128, 0)]):
            plan = Plan(2, 128, 9)
            with self.assertRaises(ValueError):
                plan.complete(0, entries)
            self.assertEqual(plan.completed, 0)
            with self.assertRaises(ValueError):
                plan.complete(0, plan.steps[0])

    def test_missing_duplicate_or_excess_step(self):
        for index in (0, 2):
            plan = Plan(1, 128, 9)
            plan.complete(0, plan.steps[0])
            with self.assertRaises(ValueError):
                plan.complete(index, plan.steps[index])
        plan = Plan(1, 128, 9)
        for index, entries in enumerate(plan.steps):
            plan.complete(index, entries)
        with self.assertRaises(ValueError):
            plan.complete(9, plan.steps[-1])
        with self.assertRaises(ValueError):
            plan.finish()

    def test_missing_long_tail(self):
        plan = Plan(*LONG)
        for index, entries in enumerate(plan.steps[:-1]):
            plan.complete(index, entries)
        self.assertEqual(plan.completed, 1047)
        with self.assertRaises(ValueError):
            plan.finish()

    def test_unplanned_fixture(self):
        for shape in ((True, 128, 9), (3, 128, 9), (24, 8192, 1023)):
            with self.assertRaises(ValueError):
                Plan(*shape)
