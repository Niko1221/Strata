"""tools/qwen4_tok_intake.py against a local copy of the HF repo's small files (tiktoken.model, tokenizer-compat/tokenizer.json, ...).
Set STRATA_QWEN4_HF_DIR to that folder; without it the tests skip (the files are 18 MB and not vendored).  The vendored-only checks are in serve/test_qwen4_dialect.py."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import qwen4_tok_intake as T  # noqa: E402

HF = os.environ.get("STRATA_QWEN4_HF_DIR")


@unittest.skipUnless(HF and Path(HF, "tiktoken.model").is_file(), "STRATA_QWEN4_HF_DIR is not set")
class Intake(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rep, cls.golden = T.run(Path(HF))

    def test_vocabulary_is_strata_qwen35(self):
        v = self.rep["vocabulary"]
        self.assertTrue(v["vocab_ok"])
        self.assertTrue(v["pattern_equal_to_strata_qwen35"])
        self.assertEqual(v["id_bytes_mismatch"], 0)
        self.assertEqual(v["corpus_id_differences"], 0)
        self.assertTrue(v["control_ids_agree"])

    def test_template_equals_the_reference_encoder(self):
        t = self.rep["template"]
        self.assertTrue(t["all_equal"], [r for r in t["cases"] if not r["equal"]])
        self.assertTrue(t["token_route_all_equal"])

    def test_golden_is_current(self):
        import json
        have = json.loads((HERE.parent / "tests" / "data" / "qwen4" / "golden.json").read_text(encoding="utf-8"))
        self.assertEqual(have, self.golden)

    def test_parse_agrees_except_for_schema_typed_digits(self):
        bad = [r["case"] for r in self.rep["parse"]["cases"] if not r.get("equal")]
        self.assertEqual(bad, ["call_two_text"])          # the reference json-decodes `75001` to an int, Strata keeps the schema's string


if __name__ == "__main__":
    unittest.main()
