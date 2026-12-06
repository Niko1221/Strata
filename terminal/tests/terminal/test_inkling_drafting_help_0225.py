"""0.2.25 (PLAN-0224 item 30, LIVE-TEST-0171): the Drafting step's help names the DFlash 2 file's real size.

It said "a 1 GB file"; dflash2.safetensors is 0.55 GB (551,600,700 bytes). The size now comes from inkling_fit.DFLASH2_GB, the number the plans and the download lines use.
"""
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

from strata_cli.launch import screens
from strata_control import inkling_fit


class DraftingHelp(unittest.TestCase):
    def text(self) -> str:
        fake = SimpleNamespace(ctx=SimpleNamespace(settings=SimpleNamespace(family="inkling-2-mini")))
        return screens.DraftingScreen.explain(fake).plain

    def test_the_size_is_the_files_size(self):
        text = self.text()
        self.assertIn("a 0.55 GB file (dflash2.safetensors)", text)
        self.assertNotIn("1 GB file", text)
        self.assertAlmostEqual(inkling_fit.DFLASH2_GB, 0.552, places=3)

    def test_the_app_says_the_same(self):
        source = (Path(__file__).resolve().parents[3] / "app" / "host" / "server" / "native-control.mjs").read_text(encoding="utf-8")
        self.assertIn("a 0.55 GB file (dflash2.safetensors)", source)
        self.assertIsNone(re.search(r"a 1 GB file \(dflash2", source))


if __name__ == "__main__":
    unittest.main()
