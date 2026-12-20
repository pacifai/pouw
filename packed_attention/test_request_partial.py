import unittest

from .request_partial import fraction


class Coverage(unittest.TestCase):
    def test_prefill_only(self):
        for name, out, width in (
            ("qkv", 6144, 4096),
            ("o", 4096, 4096),
            ("gate_up", 28672, 4096),
            ("down", 4096, 14336),
        ):
            for n in (1, 2, 32):
                work = fraction(n, name)
                macs = 16 * 128 * n * out * width
                self.assertEqual(work["macs"], macs)
                self.assertEqual(work["decode"], 0)
                self.assertEqual(work["prefill"], macs / 14336684720128)
                self.assertEqual(work["total"], macs / 15301726961664)

    def test_invalid(self):
        for bad in (-1, 0, 33):
            self.assertRaises(ValueError, fraction, bad)
        for name in ("head", "qk", "pv"):
            self.assertRaises(ValueError, fraction, 1, name)
