from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path
import json
import struct
import unittest

import audit


class InterventionTests(unittest.TestCase):
    def test_grid_and_receipt(self):
        result = audit.audit()
        stored = json.loads(Path(__file__).with_name('exact.json').read_bytes())
        self.assertEqual(result, stored)
        self.assertEqual(result["nonzero_ordered_rows"], comb(20, 16) - 1)
        self.assertEqual(result["positive_rank_16_rows"], comb(19, 16))
        self.assertEqual(result["interventions"], comb(19, 16) * 2 * 17 * 25)
        # Independent count by last mass q, fixing the sixteenth entry.
        counts = {q: comb(19 - q, 15) for q in range(1, 5)}
        self.assertEqual(result["strict_certificates"],
                         50 * sum(n * (17 - 4 * q) for q, n in counts.items()))
        self.assertEqual(result["ties"], 20 * sum(counts.values()))
        self.assertEqual(result["reversals"],
                         2 * sum(n * (20 * q - 10) for q, n in counts.items()))

    def test_invalid_inputs(self):
        for w in [(0,) * 16, (1, 2) + (1,) * 14, (1,) * 15 + (-1,), (1,) * 15]:
            with self.subTest(weights=w), self.assertRaises(ValueError):
                audit.gap(w, (1,) * 16, 0, 8, 16)

    def test_distinct_cases_and_multiplicities(self):
        # A positive denominator cannot change a sign. Do not count its
        # two labels or the first fifteen masses as new perturbations.
        counts = [0] * 5
        weighted = [0] * 5
        for q, g, x, y in product(range(1, 5), range(1, 18), range(-2, 3), range(-2, 3)):
            full = g + q * (x - y)
            safe = g > 4 * q
            self.assertFalse(safe and full <= 0)
            for i, hit in enumerate((True, safe, full == 0, full < 0, not safe and full > 0)):
                counts[i] += hit
                weighted[i] += hit * comb(19 - q, 15)
        self.assertEqual(counts, [1700, 700, 40, 160, 800])
        self.assertEqual(weighted, [411825, 297825, 9690, 13110, 91200])

    def test_normalizing_after_muting_changes_the_intervention(self):
        same = (1,) * 16
        self.assertEqual(audit.gap(same, same, 0, 16, 16), audit.gap(same, same, 0, 15, 15))
        self.assertEqual(audit.gap(same, same, 0, 16, 15), Fraction(15, 16))
        zero = (1,) * 15 + (0,)
        self.assertEqual(audit.gap(zero, same, 0, 8, 16), Fraction(15, 8))
        self.assertEqual(audit.gap(zero, same, 0, 15, 15), 1)

    def test_exact_arithmetic_only(self):
        weights = (2, 2) + (1,) * 14
        contrib = (0, 0, -1) + (0,) * 13
        self.assertEqual(audit.gap(weights, contrib, Fraction(1, 10), 8, 8), 0)
        self.assertGreater(audit.gap(weights, contrib, Fraction(0.1), 8, 8), 0)
        for rounded in (0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                audit.gap(weights, contrib, rounded, 8, 8)
            with self.assertRaises(ValueError):
                audit.gap(weights, (rounded,) + contrib[1:], 0, 8, 8)

    def test_zero_rank_and_tie(self):
        contributions = (0,) * 15 + (-4,)
        for d in (8, 16):
            for k in (15, 16):
                self.assertEqual(audit.gap((1,) * 15 + (0,), contributions, 1, d, k), 1)
            shared = Fraction(4, d)
            self.assertGreater(audit.gap((1,) * 16, contributions, shared, d, 15), 0)
            self.assertEqual(audit.gap((1,) * 16, contributions, shared, d, 16), 0)

    def test_rounding_counterexample(self):
        def f32(x):
            return struct.unpack(">f", struct.pack(">f", x))[0]

        for w, direct, rescaled in (
            ((5,) * 8 + (1,) * 8, "3ccccccd", "3cccccce"),
            ((4,) * 3 + (1,) * 13, "3d70f0f1", "3d70f0f0"),
        ):
            a, b, p = sum(w[:8]), sum(w), w[-1]
            self.assertEqual(Fraction(p, b) * Fraction(b, a), Fraction(p, a))
            self.assertEqual(struct.pack(">f", f32(p / a)).hex(), direct)
            self.assertEqual(struct.pack(">f", f32(f32(p / b) * f32(b / a))).hex(), rescaled)

    def test_absorption_depends_on_direction_and_binade(self):
        def bits(x):
            return struct.pack(">f", x).hex()

        # Both increments are smaller than half the upward spacing at 1.
        delta = 3 * 2.0**-26
        self.assertEqual(bits(1 + delta), "3f800000")
        self.assertEqual(bits(1 - delta), "3f7fffff")
        self.assertEqual(bits(1 - 2.0**-25), "3f800000")  # tie, even
        # The smallest normal borders the subnormal grid on the left.
        boundary = 2.0**-126
        self.assertEqual(bits(boundary - 2.0**-149), "007fffff")
        self.assertEqual(bits(boundary + 2.0**-149), "00800001")
        self.assertEqual(bits(boundary - 3 * 2.0**-152), "00800000")


if __name__ == '__main__':
    unittest.main()
