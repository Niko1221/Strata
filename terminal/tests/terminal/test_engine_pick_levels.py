"""QA0234 (owner decision 2026-12-17): the "built for it, not run with this model yet" line of setup step 2 was stale on cards this release ran Qwen4 on. A row is "tested" where QA0234 has direct
Qwen4 evidence (the lane and file are in the comment above each row of qwen4_fit.ENGINE_PICK): RTX 30 (3090), RTX 40 (4090), RTX 50 (5070 / 5070 Ti), RDNA 2 (RX 6700 XT), RDNA 3 (RX 7900 XT), RDNA 4 (R9700), Metal (M5 Max), plus the
rows that were already tested (Strix Halo, Strix Point, Intel). Turing and Hopper stay "compiled"; Pascal and Volta stay "experimental". One assertion per row pins the words.

    python -m pytest tests/terminal/test_engine_pick_levels.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from strata_control import qwen4_fit  # noqa: E402

STALE = "not run with this model yet"

TESTED = (
    ("cuda", 120, "rtx50"), ("cuda", 100, "rtx50"), ("cuda", 121, "spark"), ("cuda", 110, "thor"), ("cuda", 86, "rtx30"), ("cuda", 80, "rtx30"), ("cuda", 89, "rtx40"), ("cuda", 75, "rtx16_20"),
    ("hip", "gfx1031", "rdna2"), ("hip", "gfx1030", "rdna2"),
    ("hip", "gfx1100", "rdna3"),
    ("hip", "gfx1201:sramecc-:xnack-", "rdna4"), ("hip", "gfx1200", "rdna4"),
    ("hip", "gfx1151", "strix"), ("hip", "gfx1150", "strix_point"),
    ("metal", "apple-gpu", "metal"),
    ("sycl", "", "intel"),
)
STILL_COMPILED = (("cuda", 90, "hopper"),)
EXPERIMENTAL = (("cuda", 61, "gtx10"), ("cuda", 70, "v100"))


class Words(unittest.TestCase):
    def test_a_row_with_evidence_says_tested_and_never_the_stale_sentence(self):
        for backend, arch, key in TESTED:
            with self.subTest(backend=backend, arch=arch):
                row = qwen4_fit.engine_pick(backend, arch)
                self.assertEqual(row["key"], key)
                self.assertEqual(row["level"], "tested")
                self.assertTrue(row["supported"])
                self.assertIn("tested with this model", row["words"])
                self.assertNotIn(STALE, row["words"])

    def test_rows_nobody_ran_keep_their_honest_words(self):
        for backend, arch, key in STILL_COMPILED:
            with self.subTest(arch=arch):
                row = qwen4_fit.engine_pick(backend, arch)
                self.assertEqual((row["key"], row["level"]), (key, "compiled"))
                self.assertIn(STALE, row["words"])
        for backend, arch, key in EXPERIMENTAL:
            with self.subTest(arch=arch):
                row = qwen4_fit.engine_pick(backend, arch)
                self.assertEqual((row["key"], row["level"]), (key, "experimental"))

    def test_only_a_card_older_than_pascal_is_called_one(self):
        self.assertIn("older than Pascal", qwen4_fit.engine_pick("cuda", 52)["words"])
        newer = qwen4_fit.engine_pick("cuda", 130)
        self.assertFalse(newer["supported"])
        self.assertNotIn("Pascal", newer["words"])

    def test_every_row_that_is_tested_says_where_the_evidence_is(self):
        text = (Path(qwen4_fit.__file__)).read_text(encoding="utf-8")
        for key in ("rtx30", "rtx40", "rtx50", "rdna2", "rdna3", "rdna4", "metal"):
            at = text.index(f'{{"key": "{key}"')
            above = text[max(0, at - 700):at]
            self.assertIn("#: tested (QA0234, 0.2.34):", above, key)
            self.assertRegex(above, r"phaseA-tests/", key)


if __name__ == "__main__":
    unittest.main()
