"""#10225, #10226: the GGUF import check refused NemoChonk (532,391 `tokenizer.ggml.merges`) and Gemma 4 (514,906) with "metadata array exceeds
the inspection limit" because the array cap was 500,000. The cap is now 2,000,000 entries, and the real bound is the 64 MiB header byte budget:
these tests check that the two real sizes pass, that a hostile file is still refused fast, and that the memory held stays a few MiB."""

import struct
import time
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

from strata_control import gguf_preflight
from strata_control.profiles import ProfileError

NEMOCHONK_MERGES = 532_391
GEMMA4_MERGES = 514_906
GEMMA4_TOKENS = 262_144


def _string(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _string_array(count: int, element: str = "a b") -> bytes:
    return struct.pack("<IQ", 8, count) + _string(element) * count


def gguf(pairs: list[tuple[str, int, bytes]]) -> bytes:
    """A GGUF v3 shard: the given metadata, one Q2_0 expert tensor (64 elements, 18 bytes) and its payload."""
    header = (b"GGUF" + struct.pack("<IQQ", 3, 1, len(pairs)) +
              b"".join(_string(key) + struct.pack("<I", kind) + value for key, kind, value in pairs))
    header += _string("blk.0.ffn_gate_exps.weight") + struct.pack("<IQIQ", 1, 64, 42, 0)
    return header + b"\x00" * (-len(header) % 32) + b"\x00" * 18


def model(*, tokens: int = 1, merges: int = 1) -> bytes:
    return gguf([("general.architecture", 8, _string("nemochonk")),
                 ("tokenizer.ggml.model", 8, _string("gpt2")),
                 ("tokenizer.ggml.tokens", 9, _string_array(tokens, "t")),
                 ("tokenizer.ggml.merges", 9, _string_array(merges))])


class BigArrayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "shard.gguf"

    def inspect(self, data: bytes) -> dict:
        self.path.write_bytes(data)
        return gguf_preflight.inspect_metadata(self.path)

    def refused(self, data: bytes) -> str:
        self.path.write_bytes(data)
        started = time.monotonic()
        with self.assertRaises(ProfileError) as caught:
            gguf_preflight.inspect_metadata(self.path)
        self.assertLess(time.monotonic() - started, 5.0, "a refused file must be refused fast")
        return str(caught.exception)

    def test_limits_keep_a_byte_budget_and_clear_the_real_models(self):
        self.assertGreater(gguf_preflight.MAX_ARRAY_ITEMS, NEMOCHONK_MERGES)
        self.assertGreater(gguf_preflight.MAX_ARRAY_ITEMS, GEMMA4_MERGES)
        self.assertEqual(gguf_preflight.MAX_HEADER_BYTES, 64 * 1024 * 1024)

    def test_nemochonk_merges_pass(self):
        report = self.inspect(model(tokens=131_072, merges=NEMOCHONK_MERGES))
        self.assertEqual(report["architecture"], "nemochonk")
        self.assertTrue(report["tokenizer_merges_present"])
        self.assertTrue(report["tokenizer_tokens_present"])
        self.assertEqual(report["tensor_count_scanned"], 1)

    def test_gemma4_merges_and_262144_tokens_pass(self):
        report = self.inspect(model(tokens=GEMMA4_TOKENS, merges=GEMMA4_MERGES))
        self.assertTrue(report["tokenizer_merges_present"])
        self.assertTrue(report["payload_extent_valid"])

    def test_array_at_the_cap_passes_and_one_over_is_refused(self):
        self.assertTrue(self.inspect(model(merges=gguf_preflight.MAX_ARRAY_ITEMS))["tokenizer_merges_present"])
        self.assertIn("inspection limit", self.refused(model(merges=gguf_preflight.MAX_ARRAY_ITEMS + 1)))

    def test_memory_stays_small_while_a_big_array_is_read(self):
        data = model(tokens=GEMMA4_TOKENS, merges=NEMOCHONK_MERGES)
        self.path.write_bytes(data)
        del data
        tracemalloc.start()
        try:
            gguf_preflight.inspect_metadata(self.path)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 4 * 1024 * 1024, f"constant-memory read held {peak} bytes")

    def test_hostile_counts_are_refused_without_reading_on(self):
        key = "tokenizer.ggml.merges"
        for count in (2 ** 64 - 1, 2 ** 40, gguf_preflight.MAX_ARRAY_ITEMS + 1):
            for element_type in (8, 4, 7):
                with self.subTest(count=count, element_type=element_type):
                    value = struct.pack("<IQ", element_type, count)
                    self.assertTrue(self.refused(gguf([(key, 9, value)])))

    def test_a_count_the_file_cannot_hold_is_refused_before_the_loop(self):
        # 1,900,000 string entries are under the count cap but need 15 MB at least; the file has a few bytes of them
        value = struct.pack("<IQ", 8, 1_900_000) + _string("a b") * 3
        self.assertIn("bounded inspection limit", self.refused(gguf([("tokenizer.ggml.merges", 9, value)])))

    def test_a_scalar_array_over_the_byte_budget_is_refused(self):
        # 1,900,000 u64 values are 15 MB: under the count cap, but a header cap of 1 MiB must refuse them (they are not in the file either)
        value = struct.pack("<IQ", 10, 1_900_000)
        with mock.patch.object(gguf_preflight, "MAX_HEADER_BYTES", 1024 * 1024):
            self.assertIn("bounded inspection limit", self.refused(gguf([("tokenizer.ggml.merges", 9, value)])))

    def test_strings_past_the_byte_budget_are_refused(self):
        # an array inside the count cap whose strings together pass the header byte budget (lowered here to 64 KiB, so the file stays small)
        with mock.patch.object(gguf_preflight, "MAX_HEADER_BYTES", 64 * 1024):
            data = gguf([("tokenizer.ggml.merges", 9, _string_array(1_000, "x" * 100))])
            self.assertIn("bounded inspection limit", self.refused(data))

    def test_a_nested_array_type_is_still_unsupported(self):
        value = struct.pack("<IQ", 9, 1)
        self.assertIn("unsupported array type", self.refused(gguf([("tokenizer.ggml.merges", 9, value)])))


if __name__ == "__main__":
    unittest.main()
