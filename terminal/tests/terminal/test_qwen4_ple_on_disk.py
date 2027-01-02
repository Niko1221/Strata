"""#8196: a Qwen4 .strata install does not replace a PLE table that is on the disk with a download of the other one.

A working Compact install (PLE Q4 complete beside the model) stopped loading after the app updated the Control: the install plan was made again, chose the Q8_0 table (the PC has the RAM for it), and the 21.8 GB
download failed ("huggingface.co did not answer"), so setup stopped with exit 1 and the model was unusable although the Q4 table was there.  The two tables are interchangeable; a table the person named
(`--ple`) is theirs.

    python -m pytest tests/terminal/test_qwen4_ple_on_disk.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import qwen4_family as F  # noqa: E402

Q4, Q8 = F.PLE_FILES["Q4"], F.PLE_FILES["Q8"]


class PleOnDisk(unittest.TestCase):
    def test_the_issue_q8_wanted_q4_on_disk(self):
        got, note = F.ple_on_disk("Q8", None, lambda n: n == Q4)
        self.assertEqual(got, "Q4")
        self.assertIn("already on this computer", note)
        self.assertIn("Q8", note)

    def test_the_other_way_round(self):
        self.assertEqual(F.ple_on_disk("Q4", None, lambda n: n == Q8)[0], "Q8")

    def test_the_wanted_table_on_disk_stays(self):
        for wanted in ("Q4", "Q8"):
            self.assertEqual(F.ple_on_disk(wanted, None, lambda n: True), (wanted, None))
            self.assertEqual(F.ple_on_disk(wanted, None, lambda n: n == F.PLE_FILES[wanted]), (wanted, None))

    def test_neither_on_disk_is_the_recommendation(self):
        self.assertEqual(F.ple_on_disk("Q8", None, lambda n: False), ("Q8", None))
        self.assertEqual(F.ple_on_disk("Q4", None, lambda n: False), ("Q4", None))

    def test_the_persons_own_choice_is_theirs(self):
        self.assertEqual(F.ple_on_disk("Q4", "Q8", lambda n: n == Q4), ("Q8", None))
        self.assertEqual(F.ple_on_disk("Q8", "Q4", lambda n: n == Q8), ("Q4", None))

    def test_an_unknown_word_changes_nothing(self):
        self.assertEqual(F.ple_on_disk("Q5", None, lambda n: True), ("Q5", None))

    def test_setup_asks_it_and_uses_the_answer(self):
        src = (TERMINAL / "setup.py").read_text(encoding="utf-8")
        self.assertIn('ple, ple_note = qwen4_family.ple_on_disk(adv["ple"], ple_asked, lambda n: qwen4_have(a, folder / n))', src)
        i = src.index("ple_on_disk(adv")
        self.assertIn("files = qwen4_family.files_of(model, vision=False, mtp=False, ple=ple, loop=False)", src[i:i + 900])


if __name__ == "__main__":
    unittest.main()
