"""CPU-only conformance tests. No model, GPU, third-party package or files needed."""

from itertools import product
import random
import struct
import unittest

import ple_codec as codec


def all_depths(count, limit=11):
    """Enumerate sorted full binary code lengths independently by Kraft equality."""

    def walk(left, room, start):
        if not left:
            if not room:
                yield ()
            return
        for depth in range(start, min(count - 1, limit) + 1):
            cost = 1 << (limit - depth)
            if left - 1 <= room - cost <= cost * (left - 1):
                for tail in walk(left - 1, room - cost, depth):
                    yield (depth,) + tail

    return tuple(walk(count, 1 << limit, 1))


def row_of(exponents):
    # Vary both sign and mantissa without ever converting a word to float.
    return struct.pack("<128H", *((i & 1) << 15 | e << 7 | i for i, e in enumerate(exponents)))


class Lengths(unittest.TestCase):
    def check_optimal(self, weights, feasible):
        n = len(weights)
        hist = list(weights) + [0] * (256 - n)
        result = codec.lengths(hist)
        self.assertEqual(len(result), 256)
        self.assertEqual(result[n:], [0] * (256 - n))
        self.assertTrue(tuple(sorted(result[:n])) in feasible, result[:n])
        ordered = sorted(weights, reverse=True)
        optimum = min(sum(w * d for w, d in zip(ordered, depths)) for depths in feasible)
        self.assertEqual(sum(w * d for w, d in zip(weights, result)), optimum)

    def test_exhaustive_small_histograms(self):
        for count in range(2, 7):
            feasible = all_depths(count)
            for weights in product((1, 2, 3), repeat=count):
                self.check_optimal(weights, feasible)

    def test_bound_is_active_and_optimal(self):
        weights = [1 << i for i in range(16)]
        self.check_optimal(weights, all_depths(len(weights)))
        self.assertEqual(max(codec.lengths(weights + [0] * 240)), 11)

    def test_empty_single_and_ties(self):
        hist = [0] * 256
        self.assertEqual(codec.codes(codec.lengths(hist)), {})
        hist[255] = 1
        self.assertEqual(codec.codes(codec.lengths(hist)), {255: (0, 1)})
        hist[1] = hist[17] = 1
        self.assertEqual(codec.codes(codec.lengths(hist)), {255: (0, 1), 1: (2, 2), 17: (3, 2)})
        self.assertEqual(codec.lengths([1] * 256), [8] * 256)

    def test_nonuniform_full_alphabet(self):
        hist = [1 << i for i in range(256)]
        widths = codec.lengths(hist)
        self.assertEqual(widths, codec.lengths(hist))
        self.assertEqual(max(widths), 11)
        self.assertGreater(min(widths), 0)
        self.assertEqual(sum(1 << (11 - w) for w in widths), 2048)
        self.assertEqual(sorted(widths, reverse=True), widths)
        self.assertTrue(all(codec.decode_lut(codec.codes(widths))))

    def test_invalid_tables(self):
        for bad in ([], [1] * 255, [0] * 257, [-1] + [0] * 255, [1.0] + [0] * 255):
            for f in (codec.lengths, codec.codes):
                with self.assertRaises(ValueError):
                    f(bad)
        for bad in ([12] + [0] * 255, [1, 1, 1] + [0] * 253):
            with self.assertRaises(ValueError):
                codec.codes(bad)
        for book in ({0: (0, 1), 1: (0, 2)}, {256: (0, 1)}, {1: (2, 1)}, {1: (0, 0)}):
            with self.assertRaises(ValueError):
                codec.decode_lut(book)

    def test_lut_packing_and_invalid_entries(self):
        book = {127: (0, 1)}
        lut = codec.decode_lut(book)
        self.assertEqual(len(lut), 2048)
        self.assertEqual(lut.itemsize, 2)
        self.assertEqual(list(lut), [0x017F] * 1024 + [0] * 1024)
        self.assertEqual(codec.lut_bytes(book), b"\x7f\x01" * 1024 + bytes(2048))


class Rows(unittest.TestCase):
    def test_wire_vector_unaligned_and_reversed(self):
        book = {0: (0, 1), 1: (2, 2), 2: (6, 3), 3: (7, 3)}
        exps = [0] * 128
        exps[0], exps[32], exps[95], exps[96], exps[127] = 1, 2, 1, 3, 1
        row = row_of(exps)
        signs_mantissas = bytes(i | ((i & 1) << 7) for i in range(128))
        header = bytes.fromhex("2100 2200 2100 2300")
        payload = bytes.fromhex("80000000 00000000 60000000 24000000 0e")
        expected = signs_mantissas + header + payload
        self.assertEqual(codec.encode_row(row, book), expected)
        self.assertEqual(codec.decode_row(expected, book), row)

    def test_single_symbol(self):
        book = {255: (0, 1)}
        row = row_of([255] * 128)
        data = codec.encode_row(row, book)
        self.assertEqual(data[128:], b"\x20\x00" * 4 + bytes(16))
        self.assertEqual(codec.decode_row(data, book), row)

    def test_nan_payloads_infinities_subnormals_and_signed_zeros(self):
        values = [0, 0x8000, 1, 0x807F, 0x7F80, 0xFF80, 0x7F81, 0xFFC1, 0x7FC0, 0xFFFF, 0x3F80, 0xBF80, 0x0080, 0x8080, 0x7F7F, 0xFF7F]
        row = struct.pack("<128H", *(values * 8))
        hist = [0] * 256
        for word in values:
            hist[(word >> 7) & 255] += 1
        book = codec.codes(codec.lengths(hist))
        data = codec.encode_row(row, book)
        self.assertLess(len(data), 256)
        self.assertEqual(codec.decode_row(data, book), row)

    def test_escape_threshold_and_unseen_symbols(self):
        book = {0: (0, 7), 1: (2, 8)}
        for count, expected_size in ((56, 255), (57, 256), (128, 256)):
            row = row_of([1] * count + [0] * (128 - count))
            data = codec.encode_row(row, book)
            self.assertEqual(len(data), expected_size)
            if expected_size == 256:
                self.assertEqual(data, row)
            self.assertEqual(codec.decode_row(data, book), row)
        row = row_of([0] * 127 + [254])
        for missing in (book, {}):
            self.assertEqual(codec.encode_row(row, missing), row)
            self.assertEqual(codec.decode_row(row, missing), row)

    def test_random_roundtrips(self):
        rng = random.Random(72)
        for size in (2, 3, 9, 17, 79, 129, 256):
            hist = [1 << min(i, 20) for i in range(size)] + [0] * (256 - size)
            book = codec.codes(codec.lengths(hist))
            for _ in range(25):
                exps = rng.choices(range(256), weights=hist, k=128)
                words = [e << 7 | rng.getrandbits(16) & 0x807F for e in exps]
                row = struct.pack("<128H", *words)
                encoded = codec.encode_row(row, book)
                self.assertLessEqual(len(encoded), 256)
                if size <= 9:
                    self.assertLess(len(encoded), 256)
                self.assertEqual(codec.decode_row(encoded, book), row)

    def test_invalid_rows_and_stream_boundaries(self):
        for bad in (bytes(255), bytes(257)):
            with self.assertRaises(ValueError):
                codec.encode_row(bad, {})
        book = {0: (0, 1)}
        valid = bytes(128) + b"\x20\x00" * 4 + bytes(16)
        for bad in (b"", valid[:-1], valid + b"\0", bytes(257), valid[:128] + struct.pack("<4H", 31, 33, 32, 32) + bytes(16), valid[:128] + struct.pack("<4H", 33, 32, 32, 32) + bytes(17), valid[:136] + b"\x80" + bytes(15)):
            with self.assertRaises(ValueError):
                codec.decode_row(bad, book)
        # Valid two-bit codes, but the declared first stream ends mid-symbol.
        short = bytes(128) + struct.pack("<4H", 63, 64, 64, 64) + bytes(32)
        with self.assertRaises(ValueError):
            codec.decode_row(short, {0: (0, 2)})
        # All 128 symbols decode, yet the last unused bit must remain zero.
        padded = bytes(128) + struct.pack("<4H", 33, 32, 32, 32) + b"\x80" + bytes(15) + b"\x01"
        with self.assertRaises(ValueError):
            codec.decode_row(padded, {0: (0, 1), 1: (2, 2)})


if __name__ == "__main__":
    unittest.main()
