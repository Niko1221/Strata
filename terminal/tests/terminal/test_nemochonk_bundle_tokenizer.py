"""The NemoChonk tokenizer module is in the Control bundle (0.2.35 test-feed finding: serve/server.py loads it by name with __import__, so no import
line names it and the packager left it out; on a clean machine a NemoChonk model then failed with "Some model files are missing: the tokenizer")."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools" / "packaging"))

import package_terminal as pt  # noqa: E402


class NemochonkTokenizerInBundle(unittest.TestCase):
    def test_the_installer_tools_list_names_it(self):
        self.assertIn("nemochonk_tokenizer", pt.INSTALLER_TOOLS)

    def test_the_module_exists_where_the_packager_reads_it(self):
        self.assertTrue((REPO / "terminal" / "tools" / "nemochonk_tokenizer.py").is_file())

    def test_serve_still_loads_it_by_name(self):
        text = (REPO / "terminal" / "serve" / "server.py").read_text(encoding="utf-8", errors="replace")
        self.assertIn('"nemochonk_tokenizer"', text)


if __name__ == "__main__":
    unittest.main()
