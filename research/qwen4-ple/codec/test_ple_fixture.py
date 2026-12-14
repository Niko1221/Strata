"""Check fixture offsets, embedded expected data and deterministic generation."""

import struct
import unittest

import make_ple_fixture
import ple_codec


class Fixture(unittest.TestCase):
    def test_fixture(self):
        data = make_ple_fixture.build()
        self.assertEqual(data, make_ple_fixture.build())
        self.assertTrue(0 < len(data) <= 1 << 20 and len(data) % 4096 == 0)
        magic, n, count, byte_count, start = struct.unpack_from("<8s4I", data)
        self.assertEqual(magic, b"PLETST1\0")
        self.assertEqual(start % 4096, 0)
        self.assertEqual(data[start + byte_count :], bytes(len(data) - start - byte_count))
        book = ple_codec.codes(list(data[24:280]))
        self.assertEqual(data[280:4376], ple_codec.lut_bytes(book))
        offsets = struct.unpack_from(f"<{n + 1}Q", data, 4376)
        self.assertEqual((offsets[0], offsets[-1]), (0, byte_count))
        p = 4376 + len(offsets) * 8
        status = struct.unpack_from(f"<{n}I", data, p)
        self.assertEqual(set(status), {0, 4, 8, 16, 32, 64})
        p += n * 4
        raw = packed = 0
        for i in range(n):
            wanted = data[p + i * 256 : p + i * 256 + 256]
            row = data[start + offsets[i] : start + offsets[i + 1]]
            if status[i]:
                self.assertEqual(wanted, bytes(256))
                with self.assertRaises(ValueError):
                    ple_codec.decode_row(row, book)
            else:
                self.assertEqual(ple_codec.decode_row(row, book), wanted)
                self.assertEqual(ple_codec.encode_row(wanted, book), row)
                raw += len(row) == 256
                packed += len(row) < 256
        self.assertGreaterEqual(raw, 2)
        self.assertGreater(packed, 32)
        p += n * 256
        a = struct.unpack_from(f"<{count}I", data, p)
        b = struct.unpack_from(f"<{count}I", data, p + 4 * count)
        self.assertGreater(count, 32)
        self.assertNotEqual(a[0], b[0])
        for ids in (a, b):
            self.assertIn(0xFFFFFFFF, ids)
            self.assertIn(n, ids)
            self.assertLess(len(set(ids)), len(ids))


if __name__ == "__main__":
    unittest.main()
