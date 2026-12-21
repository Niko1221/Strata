"""The launch catalog shares setup.py code, never a module or its model tables."""
from __future__ import annotations

import contextlib
import importlib.machinery
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

with mock.patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
    import strata_mcp as M


SOURCE = """\
MODELS = {"tag": "A"}
FAMILIES = {}
CONTEXTS = []
def feed_models_setup(*, fetch):
    CONTEXTS.append(fetch)
"""


class SetupCode(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.path = self.root / "setup.py"
        self.path.write_text(SOURCE, encoding="utf-8")
        stack.enter_context(mock.patch.object(M, "DEFAULT_ROOT", self.root))
        stack.enter_context(mock.patch.object(M, "_SETUP_CODE", None))
        stack.enter_context(mock.patch.object(sys, "path", list(sys.path)))
        self.compiled = []
        loader = importlib.machinery.SourceFileLoader
        original = loader.source_to_code

        def record(instance, data, path, **kw):
            if path == str(self.path):
                self.compiled.append(path)
            return original(instance, data, path, **kw)

        stack.enter_context(mock.patch.object(loader, "source_to_code", record))

    def load(self, src=None):
        return M.Strata(self.root, src or self.root).setup_module()

    def test_compiles_once_but_repeats_setup_with_fresh_globals(self):
        first = self.load()
        self.assertIsNotNone(first)
        first.MODELS["extra"] = True
        first.CONTEXTS.append("private")
        second = self.load()
        self.assertIsNot(first, second)
        self.assertEqual(second.MODELS, {"tag": "A"})
        self.assertEqual(second.CONTEXTS, [False])
        self.assertIs(second.feed_models_setup.__globals__, second.__dict__)
        self.assertEqual(len(self.compiled), 1)

    def test_same_length_edit_with_original_timestamp_is_not_stale(self):
        self.assertEqual(self.load().MODELS["tag"], "A")
        original = self.path.stat()
        self.path.write_text(SOURCE.replace('"A"', '"B"'), encoding="utf-8")
        os.utime(self.path, ns=(original.st_atime_ns, original.st_mtime_ns))
        self.assertEqual(self.path.stat().st_size, original.st_size)
        self.assertEqual(self.load().MODELS["tag"], "B")
        self.assertEqual(len(self.compiled), 2)

    def test_other_tree_cannot_borrow_or_replace_the_cached_code(self):
        here = self.load()
        other = self.root / "other"
        other.mkdir()
        path = other / "setup.py"
        path.write_text(SOURCE, encoding="utf-8")
        there = self.load(other)
        self.assertEqual(there.feed_models_setup.__code__.co_filename, str(path))
        self.assertEqual(here.feed_models_setup.__code__.co_filename, str(self.path))
        self.assertIsNotNone(self.load())
        self.assertEqual(len(self.compiled), 1)

    def test_failures_keep_the_existing_fallback_and_do_not_poison_the_next_import(self):
        self.assertIsNotNone(self.load())
        stdout = sys.stdout
        with contextlib.redirect_stderr(io.StringIO()) as log:
            for bad in ("bad syntax !", "raise RuntimeError('broken')", "raise SystemExit(3)"):
                self.path.write_text(bad, encoding="utf-8")
                self.assertIsNone(self.load())
                self.assertIs(sys.stdout, stdout)
            self.path.unlink()
            self.assertIsNone(self.load())
        self.assertEqual(log.getvalue().count("setup.py could not be imported"), 4)
        self.path.write_text(SOURCE, encoding="utf-8")
        self.assertEqual(self.load().MODELS, {"tag": "A"})


if __name__ == "__main__":
    unittest.main()
