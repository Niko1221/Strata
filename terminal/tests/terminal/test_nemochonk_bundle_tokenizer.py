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

    def test_the_doctor_asks_a_nemochonk_config_for_the_files_setup_fetches(self):
        # 0.2.35 clean-Mac test: vocab.json / merges.txt / token_type.json are written by serve at its start, so a machine that never ran serve was refused
        # with "Some model files are missing: the tokenizer". The doctor checks tekken.json / tokenizer.json / chat_template.jinja for arch nemochonk.
        text = (REPO / "terminal" / "strata_control" / "doctor.py").read_text(encoding="utf-8", errors="replace")
        self.assertIn('str(cfg.get("arch") or "") == "nemochonk"', text)
        self.assertIn('("tekken.json", "tokenizer.json", "chat_template.jinja")', text)
        self.assertIn('("vocab.json", "merges.txt", "token_type.json")', text)

    def test_serve_still_loads_it_by_name(self):
        text = (REPO / "terminal" / "serve" / "server.py").read_text(encoding="utf-8", errors="replace")
        self.assertIn('"nemochonk_tokenizer"', text)


if __name__ == "__main__":
    unittest.main()
