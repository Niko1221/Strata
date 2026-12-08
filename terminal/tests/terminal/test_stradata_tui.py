"""Stradata's in-terminal app, headless (Textual's test driver): it opens on a models folder with a renamed Qwen4 pack, lists it with its
picture-reader mark, shows the plan, saves a setting from the Settings page, cycles the theme and keeps it in the settings file.

    python -m pytest tests/terminal/test_stradata_tui.py
"""
from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
for p in (TERMINAL, TERMINAL / "tools", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    import textual  # noqa: F401
    HAVE_TEXTUAL = True
except ImportError:
    HAVE_TEXTUAL = False


@unittest.skipUnless(HAVE_TEXTUAL, "textual is not installed")
class App(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.env = mock.patch.dict(os.environ, {"STRADATA_HOME": str(self.tmp / "home"), "STRADATA_MODELS": str(self.tmp / "models"),
                                                "STRATA_DATA_DIR": str(self.tmp / "strata")})
        self.env.start()
        from test_stradata_core import rx6800_pair, write_gguf, write_strata
        d = self.tmp / "models" / "Qwen4-35B-A3B-Ultra-abliterated"
        d.mkdir(parents=True)
        write_strata(d / "Qwen4-35B-A3B-Ultra-abliterated.strata", 28_078_309_376)
        write_gguf(d / "Qwen4-35B-A3B-PLE-Q8_0.gguf", "qwen4exp", {"per_layer_token_embd.weight": (8, 8)})
        write_strata(d / "Qwen4-35B-A3B-Vision.strata")
        (d / "tokenizer").mkdir()
        (d / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
        from stradata import discovery, engine as E, hardware as H
        discovery._CACHE.clear()
        self.patches = [mock.patch.object(H, "detect", side_effect=lambda: rx6800_pair()), mock.patch.object(H, "sample", side_effect=lambda hw: hw),
                        mock.patch.object(E, "find", return_value=E.EngineInfo(found=True, version="0.1.76", backend="hip", features={"vision": "1"}))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_the_app(self):
        from textual.widgets import DataTable, Input, Static
        from stradata import settings as S
        from stradata.tui.app import StradataApp

        async def drive():
            app = StradataApp()
            async with app.run_test(size=(170, 48)) as pilot:
                for _ in range(20):
                    await pilot.pause(0.2)
                    if app.scan is not None and app.hw is not None:
                        break
                table = app.query_one("#models", DataTable)
                self.assertEqual(table.row_count, 1)
                row = [str(c) for c in table.get_row_at(0)]
                self.assertIn("Qwen4-35B-A3B-Ultra-abliterated", row)
                self.assertIn("👁 yes", row)
                self.assertIsNotNone(app.plan)
                self.assertEqual(app.plan.mode, "replicas")
                await pilot.press("f2")
                await pilot.pause(0.3)
                port = app.query_one("#set-port", Input)
                port.value = "8181"
                self.assertTrue(app.action_save_settings())
                self.assertEqual(S.load().get("port"), 8181)
                port.value = "99999"
                self.assertFalse(app.action_save_settings())
                for tab in ("tab-chat", "tab-logs", "tab-system", "tab-themes", "tab-models"):
                    app.action_show_tab(tab)
                    await pilot.pause(0.1)
                before = app.theme
                app.action_next_theme()
                await pilot.pause(0.1)
                self.assertNotEqual(app.theme, before)
                self.assertEqual(S.load().get("theme"), app.theme)
                app._tick()
                await pilot.pause(0.5)
                self.assertIsInstance(app.query_one("#status", Static), Static)
                await pilot.press("q")
        asyncio.run(drive())


if __name__ == "__main__":
    unittest.main()
