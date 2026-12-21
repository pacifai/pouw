from unittest import TestCase

from product_classes import S, check, product_map


class ProductClassesTest(TestCase):
    def test_classification(self):
        result = check()
        self.assertEqual(result["refinement_classes"], [74, 76])
        self.assertEqual(result["generators_checked"], 39)
        self.assertEqual(len(result["fixed"]), 61)
        self.assertEqual(len(result["nonsingletons"]), 15)
        self.assertEqual(sorted(result["fixed"] + [x for row in result["nonsingletons"] for x in row]), list(S))

    def test_three_cycle_round_trip(self):
        perm = {x: x for x in S}
        for c in (3, 4):
            perm[53 * c], perm[59 * c], perm[61 * c] = 59 * c, 61 * c, 53 * c
        image = product_map(perm, perm)
        decode = {code: value for value, code in image.items()}
        self.assertEqual(len(decode), 7102)
        for x in S:
            for y in S:
                self.assertEqual(decode[perm[x] * perm[y]], x * y)

    def test_operands_must_agree(self):
        left = {x: x for x in S}
        right = {**left, 131: 137, 137: 131}
        with self.assertRaisesRegex(ValueError, "two codes"):
            product_map(left, right)

    def test_cofactor_rows_must_agree(self):
        perm = {x: x for x in S}
        perm[2 * 67], perm[2 * 71] = 2 * 71, 2 * 67
        with self.assertRaisesRegex(ValueError, "two codes"):
            product_map(perm, perm)
