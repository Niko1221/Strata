"""The launch screens' "This computer" line names each kind of card on a box with unlike cards (QA0234, boxia: an RX 7900 XT beside an RX 6700 XT read
"RX 7900 series (gfx1100) 20 GB x2"). Alike cards keep the short "<card> <GB> x2" form.

    python -m unittest terminal.tests.terminal.test_mixed_cards_header -v     (or pytest)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_cli.launch import catalog as C  # noqa: E402


def amd(i, name, gb):
    return {"index": i, "vendor": "amd", "name": name, "vram_gb": gb, "usable": True}


XT = "AMD Radeon RX 7900 series (gfx1100)"
SIX = "AMD Radeon RX 6700 XT series (gfx1031)"


class Header(unittest.TestCase):
    def line(self, gpus):
        return C.Computer(ram_gb=60, gpus=gpus, disk_free_gb=50, os="Linux", engine_vendor="amd").line()

    def test_two_unlike_cards_are_each_named(self):
        line = self.line([amd(0, XT, 20.0), amd(1, SIX, 12.0)])
        self.assertIn("RX 7900 series (gfx1100) 20 GB", line)
        self.assertIn("RX 6700 XT series (gfx1031) 12 GB", line)
        self.assertNotIn("x2", line)

    def test_two_alike_cards_keep_the_short_form(self):
        line = self.line([amd(0, XT, 20.0), amd(1, XT, 20.0)])
        self.assertIn("RX 7900 series (gfx1100) 20 GB x2", line)

    def test_one_card(self):
        line = self.line([amd(0, XT, 20.0)])
        self.assertIn("RX 7900 series (gfx1100) 20 GB", line)
        self.assertNotIn(" x1", line)


class DiskNoticeWhenNothingToDownload(unittest.TestCase):
    """`launch --plan` on an installed model said "Nothing to download" and "The download is 38 GB and the disk has N GB free" (QA0234 boxia)."""

    def notes(self):
        from strata_cli.launch import settings as S
        return [S.Notice("warn", "The download is 38.0 GB and the disk has 12.0 GB free; free some space first.", ""), S.Notice("warn", "something else", "")]

    def test_dropped_when_nothing_is_left_to_fetch(self):
        from strata_cli.launch import cmd
        out = cmd.drop_disk_notice_when_nothing_to_download(self.notes(), 0.0)
        self.assertEqual([n.text for n in out], ["something else"])

    def test_kept_when_something_is_left_or_unknown(self):
        from strata_cli.launch import cmd
        self.assertEqual(len(cmd.drop_disk_notice_when_nothing_to_download(self.notes(), 3.5)), 2)
        self.assertEqual(len(cmd.drop_disk_notice_when_nothing_to_download(self.notes(), None)), 2)


if __name__ == "__main__":
    unittest.main()
