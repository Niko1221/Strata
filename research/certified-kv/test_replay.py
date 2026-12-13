from io import BytesIO
from unittest import TestCase

from replay import Reads, contribution, preview, sign_test, stale_gap_control


class FileTests(TestCase):
    def test_short_and_repeated(self):
        reads = Reads(BytesIO(bytes(69)))
        self.assertEqual(reads.page(0), bytes(68))
        with self.assertRaises(ValueError):
            reads.page(0)
        with self.assertRaises(EOFError):
            reads.page(1)

    def test_bound_in_score_units(self):
        page = (bytes([7]) + bytes([63]) * 16) * 4
        self.assertEqual(contribution(page, 1), (4*128*6*63, 4*128*5*63, 4*128*5*63))
        cheap, bounds = preview(page)
        self.assertEqual(len(bounds), 3)
        self.assertEqual(contribution(cheap, 1), (4*64*6*60, 4*64*5*60, 4*64*5*60))
        self.assertEqual(bounds[1], 4*6*(128*63 - 64*60))
        with self.assertRaises(ValueError):
            contribution(page, 3)

    def test_negative_control(self):
        self.assertTrue(stale_gap_control())

    def test_signs(self):
        self.assertEqual(sign_test(3, 0), "1/4")
        self.assertEqual(sign_test(2, 2), "1")
        self.assertEqual(sign_test(0, 0), "1")
