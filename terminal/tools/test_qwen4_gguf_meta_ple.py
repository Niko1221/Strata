"""Exercise Qwen4 PLE metadata extraction with small GGUF files."""
from pathlib import Path
import tempfile
import unittest

from _paths import gguf_lib
from qwen4_gguf_meta import ple_keys


gguf = gguf_lib()
TABLES = {
    "head_offsets": [0, 3_000_000_001, 6_000_000_003],
    "head_vocab_sizes": [151_936, 262_144, 151_936],
    "layer_multipliers": [1, 2, 4],
}


def write_ple(path, tables):
    writer = gguf.GGUFWriter(str(path), arch="qwen4exp")
    for key, values in tables.items():
        writer.add_key_value("qwen4exp.ple." + key, values, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class PleKeys(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.ple = Path(folder.name) / "test-PLE-Q4.gguf"

    def test_reads_all_tables(self):
        write_ple(self.ple, TABLES)
        self.assertEqual(ple_keys(str(self.ple), gguf), TABLES)

    def test_reports_only_the_missing_table(self):
        write_ple(self.ple, {key: values for key, values in TABLES.items() if key != "layer_multipliers"})
        with self.assertRaises(SystemExit) as result:
            ple_keys(str(self.ple), gguf)
        message = str(result.exception)
        self.assertIn(self.ple.name, message)
        self.assertIn("qwen4exp.ple.layer_multipliers", message)
        self.assertNotIn("qwen4exp.ple.head_offsets", message)
        self.assertIn("for this model and tensor layout", message)

    def test_reports_all_missing_tables(self):
        write_ple(self.ple, {})
        with self.assertRaises(SystemExit) as result:
            ple_keys(str(self.ple), gguf)
        for key in TABLES:
            self.assertIn("qwen4exp.ple." + key, str(result.exception))

    def test_preserves_reader_errors(self):
        self.ple.write_bytes(b"not a GGUF")
        with self.assertRaises(ValueError):
            ple_keys(str(self.ple), gguf)


if __name__ == "__main__":
    unittest.main()
