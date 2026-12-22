from unittest import TestCase

from attested_plan import LONG, SHORT_BATCHES
from capacity_reference import LONG_MS, SHORT_MS, reference


class ReferenceTest(TestCase):
    def test_long_rate(self):
        record = reference(LONG, LONG_MS)
        self.assertAlmostEqual(record["logical_tflops"], 153.39276005)
        self.assertAlmostEqual(record["fraction_of_dense_sxm_peak"], 0.15503614)
        self.assertEqual(record["steps"], 1048)

    def test_short_rate(self):
        for batch, ms in zip(SHORT_BATCHES, SHORT_MS, strict=True):
            record = reference((batch, 128, 9), ms)
            self.assertEqual(record["total_logical_macs"], batch * 956_357_935_104)
            self.assertEqual(record["steps"], 9)
            self.assertAlmostEqual(record["logical_tflops"] * ms / 1000, batch * 1.912715870208)
