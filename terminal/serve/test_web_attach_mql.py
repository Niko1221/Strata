"""The chat's attach button takes MetaTrader sources as text: .mq4, .mq5 and .mqh are in the name rule that app.js
(TEXT_EXT) applies, and the names that must stay refused are still refused. Without this rule the page answers
"Not a text file" for every MQL source."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

APP = Path(__file__).parent / "web" / "app.js"


class MqlAttach(unittest.TestCase):
    def text_ext(self):
        line = next((l for l in APP.read_text(encoding="utf-8").splitlines() if l.startswith("const TEXT_EXT = ")), "")
        found = re.fullmatch(r"const TEXT_EXT = /(.*)/i;", line)
        self.assertIsNotNone(found, "app.js has no TEXT_EXT regex literal with the i flag")
        return re.compile(found.group(1), re.I)

    def test_metaeditor_sources_are_text(self):
        pattern = self.text_ext()
        for name in ("EA.mq4", "Script.MQ5", "Lib.mqh"):
            self.assertIsNotNone(pattern.search(name), f"{name} is refused as not a text file")

    def test_other_names_keep_their_answer(self):
        pattern = self.text_ext()
        self.assertIsNotNone(pattern.search("notes.md"))
        for name in ("strata.exe", "a.mq6"):
            self.assertIsNone(pattern.search(name), f"{name} is accepted as text")


if __name__ == "__main__":
    unittest.main()
