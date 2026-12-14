"""Synthetic CPU checks. No model files, GPU or internet required."""

from io import BytesIO
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

import ple_sample as sample


def row(exponent, sign=0):
    return struct.pack("<128H", *([sign | (exponent << 7)] * 128))


class SampleTest(unittest.TestCase):
    def test_ranges(self):
        m = sample.manifest()
        self.assertEqual((m["bytes"], len(m["intervals"])), (40_960_917_696, 12))
        for i, part in enumerate(m["intervals"]):
            self.assertEqual(part["first"], 160_003_584 * (2 * i + 1) // 24 - 512)
            self.assertEqual(len(bytes.fromhex(part["sha256"])), 32)
            self.assertEqual(part["rows"], 1024)

    def test_offline_inputs_fail_closed(self):
        with patch.object(sample, "urlopen") as net:
            with self.assertRaises(ValueError):
                sample.read_rows()
            with self.assertRaises(ValueError):
                sample.read_rows(gguf=Path(__file__))
            with patch.object(Path, "open", return_value=BytesIO(bytes(192))):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    sample.read_rows(samples=Path("."))
            net.assert_not_called()

    def test_range_response(self):
        for status, span, message in [(200, "0-191", "HTTP range"), (206, "1-192", "HTTP range"), (206, "0-191", "SHA-256")]:
            with self.subTest(status=status, span=span):
                response = BytesIO(bytes(192))
                response.status = status
                response.headers = {"Content-Range": f"bytes {span}/{sample.TOTAL_BYTES}"}
                with patch.object(sample, "urlopen", return_value=response) as net:
                    with self.assertRaisesRegex(ValueError, message):
                        sample.read_rows(fetch=True)
                    request = net.call_args.args[0]
                    self.assertIn("/resolve/" + sample.REVISION + "/", request.full_url)
                    self.assertEqual(request.get_header("Range"), "bytes=0-191")

    def test_natural_fallbacks_and_index_costs(self):
        s, _, _ = sample.measure([row(127)], [row(127), row(128)])
        self.assertEqual((s["raw"], s["raw_unseen_exponent"], s["raw_no_saving"]), (1, 1, 0))
        self.assertIsNone(s["mean_bits"])
        self.assertEqual(s["packed_rows"], 152 + 256)
        self.assertEqual(s["packed_with_offsets"], 408 + 24 + 4096)
        self.assertEqual(s["projected_with_landmarks"], 408 + 2 + 8 + 4096)
        uniform = [row(e) for e in range(256)]
        s, _, _ = sample.measure(uniform, [row(0)])
        self.assertEqual((s["raw"], s["raw_unseen_exponent"], s["raw_no_saving"]), (1, 0, 1))
        self.assertEqual(s["mean_bits"], 8)

    def test_fixture_raw_row_does_not_change_stats(self):
        a, b = row(127), row(127, 0x8000)
        s, widths, packed = sample.measure([a], [a, b])
        natural = packed[:1] * 1023 + packed[-1:]
        blob = sample.fixture([a] * 1023 + [b], natural, widths)
        magic, n, k, size, start = struct.unpack_from("<8s4I", blob)
        self.assertEqual((magic, n, k), (b"PLETST1\0", 1024, 64))
        offsets = struct.unpack_from("<1025Q", blob, 24 + 256 + 4096)
        self.assertEqual((offsets[0], offsets[-1]), (0, size))
        self.assertEqual(blob[start + offsets[-2] : start + size], b)
        self.assertEqual(len(blob) % 4096, 0)
        self.assertEqual((s["raw"], s["packed_rows"], len(natural[-1])), (0, 304, 152))


if __name__ == "__main__":
    unittest.main()
