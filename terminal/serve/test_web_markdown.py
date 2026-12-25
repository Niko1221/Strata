"""The served page's Markdown: code blocks on a list line and list numbering (serve/web/app.js), run in Node (serve/test_web_markdown.js)."""
from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class MarkdownInNode(unittest.TestCase):
    def test_code_blocks_on_a_list_line_and_list_numbers(self):
        r = subprocess.run([shutil.which("node"), str(Path(__file__).with_name("test_web_markdown.js"))],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
