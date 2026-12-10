"""The tester README and fetch-node tests read their inputs as UTF-8, not the locale's code page.

On Windows a text file read without an encoding is decoded with the locale's code page (cp936 on a
Chinese PC, cp949 on a Korean one).  app/desktop/src-tauri/Cargo.toml and app/desktop/scripts/fetch-node.sh
are UTF-8 and carry non-ASCII text, so those reads stopped with UnicodeDecodeError before a single test
ran.  Same class as #2792 (tools/strata_bench.py, PR #4011): Path.read_text here defaults to each of the
two code pages in turn, and each test module is loaded from its own source under that default.
"""

from __future__ import annotations

import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
READ_AS = ("cp936", "cp949")  # Chinese and Korean Windows: both stop on the 0x94 byte in these files


def under(code_page):
    """Path.read_text with its signature unchanged and the locale default replaced by `code_page`."""
    original = Path.read_text

    def locale_default(self, encoding=None, errors=None, **kw):
        return original(self, encoding=encoding or code_page, errors=errors, **kw)

    return mock.patch.object(Path, "read_text", locale_default)


def load(name):
    path = HERE / name
    module = types.ModuleType(name.removesuffix(".py"))
    module.__file__ = str(path)  # the module reads its own location to find the app tree
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    return module


class LocaleTests(unittest.TestCase):
    def test_the_tester_readme_test_still_reads_cargo_toml(self):
        for code_page in READ_AS:
            with self.subTest(code_page=code_page), under(code_page):
                module = load("test_tester_readme.py")  # its APP_VERSION is read from Cargo.toml on import
                self.assertRegex(module.APP_VERSION, r"^\d+\.\d+")

    def test_the_fetch_node_test_still_reads_both_scripts(self):
        for code_page in READ_AS:
            with self.subTest(code_page=code_page), under(code_page):
                module = load("test_fetch_node.py")
                result = unittest.TestResult()
                module.PinTests("test_both_scripts_pin_the_same_windows_digest_and_version").run(result)
                self.assertEqual((result.errors, result.failures), ([], []))


if __name__ == "__main__":
    unittest.main()
