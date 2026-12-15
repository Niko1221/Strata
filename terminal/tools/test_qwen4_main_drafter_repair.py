"""0.2.32: a .strata tier on the main route whose draft layer file is missing (a fresh 0.2.31 install never got it: the main_here check ran after the
downloads, 75ec4d5ac7) fetches it on the next Load / Prepare when Drafting Auto means the MTP on this card; never for the person's own folder, Off or a small card."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
from strata_control import qwen4_fit  # noqa: E402


class Repair(unittest.TestCase):
    def test_auto_on_a_card_where_auto_means_the_mtp_repairs(self):
        big = qwen4_fit.MTP_AUTO_MIN_VRAM_GIB + 4
        self.assertTrue(qwen4_fit.mtp_auto_on(big, False, "Compact", None, "cuda"))
        self.assertTrue(setup.qwen4_main_repairs_drafter("auto", False, big, False, "Compact", "cuda"))
        self.assertTrue(setup.qwen4_main_repairs_drafter("auto", False, None, True, "Balanced", "hip"))           # a unified pool: Auto means the MTP

    def test_never_for_own_files_off_an_explicit_choice_or_a_card_where_auto_is_off(self):
        big = qwen4_fit.MTP_AUTO_MIN_VRAM_GIB + 4
        self.assertFalse(setup.qwen4_main_repairs_drafter("auto", True, big, False, "Compact", "cuda"))          # Use my files: nothing is downloaded there
        self.assertFalse(setup.qwen4_main_repairs_drafter("off", False, big, False, "Compact", "cuda"))
        self.assertFalse(setup.qwen4_main_repairs_drafter("on", False, big, False, "Compact", "cuda"))           # explicit: qwen4_defer_drafter already fetches
        small = qwen4_fit.MTP_AUTO_MIN_VRAM_GIB - 1
        self.assertFalse(qwen4_fit.mtp_auto_on(small, False, "Compact", None, "cuda"))
        self.assertFalse(setup.qwen4_main_repairs_drafter("auto", False, small, False, "Compact", "cuda"))

    def test_the_main_install_asks_it_only_when_the_file_is_missing(self):
        src = (HERE.parent / "setup.py").read_text(encoding="utf-8")
        body = src[src.index("def install_qwen4_main("):]
        body = body[:body.index("\ndef ", 10)]
        self.assertIn("qwen4_defer_drafter(a, mtp_mode, main_here) and not (", body)
        self.assertIn("qwen4_family.find_file(qwen4_family.MTP_FILE, strata, [folder, *extra]) is None", body)
        self.assertIn("qwen4_main_repairs_drafter(mtp_mode, own, vram_gib, unified, model, backend", body)
        self.assertIn("say(QWEN4_MTP_REPAIR_LINE.format(", body)                                  # the repair says itself (QA's update test looks for this line)

    def test_the_repair_line_and_the_owner_rule(self):
        line = setup.QWEN4_MTP_REPAIR_LINE.format(gb=0.38)
        self.assertEqual(line, "  The draft layer (MTP) is missing; downloading it once (0.38 GB): Drafting Auto uses it on this card.")
        self.assertIn("Auto still never downloads, EXCEPT to repair a missing MTP file", setup.qwen4_defer_drafter.__doc__)


if __name__ == "__main__":
    unittest.main()
