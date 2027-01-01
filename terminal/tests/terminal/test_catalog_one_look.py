"""One model list reads the settings and the family tables once, not several times per model (Catalog.one_look), and the next list reads them again.

Every read parses the settings files and each family's data/*-sources.json; about 1,400 reads per list made the config snapshot (tools/check --only snapshot)
run into its time limit, and every `strata launch` makes the list three times."""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_cli.launch.catalog import Catalog  # noqa: E402

HW = {"ram_gb": 64.0, "disk_free_gb": 10.0, "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "vram_gb": 24.0, "usable": True}]}


class OneLook(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.cat = Catalog(root=self.dir / "install", hardware=HW)
        self.reads = 0
        self.folder = self.dir / "a"

        def settings_folder():
            self.reads += 1
            return self.folder
        self.cat._mcp_data_dir = settings_folder
        patch = mock.patch("strata_control.discovery.data_dir", lambda default, **_kw: (default, "settings"))
        patch.start()
        self.addCleanup(patch.stop)

    def test_a_list_reads_the_data_folder_once(self):
        rows = self.cat.rows(HW)
        self.assertGreater(len(rows), 20)
        self.assertEqual(self.reads, 1)
        self.cat.apply_disk(rows, HW)
        self.assertEqual(self.reads, 2, "a call of its own reads again, once")

    def test_the_next_list_sees_a_changed_folder(self):
        size = next(r for r in self.cat.rows(HW) if r.family == "qwen")
        before = size.disk_need_gb
        self.assertGreater(before, 0, "the disk is too small for it")
        self.folder = self.dir / "b"
        there = self.folder / "models" / size.model
        there.mkdir(parents=True)
        with (there / "part.gguf").open("wb") as f:
            f.truncate(2_000_000_000)                        # (a sparse file: 2 GB of the download is there)
        now = next(r for r in self.cat.rows(HW) if (r.family, r.model) == (size.family, size.model))
        self.assertAlmostEqual(before - now.disk_need_gb, 2.0, places=3)

    def test_nothing_is_kept_outside_a_list_or_for_another_thread(self):
        self.cat.data_dir(), self.cat.data_dir()
        self.assertEqual(self.reads, 2)
        with self.cat.one_look():
            self.cat.data_dir(), self.cat.data_dir()
            self.assertEqual(self.reads, 3)
            t = threading.Thread(target=lambda: (self.cat.data_dir(), self.cat.data_dir()))
            t.start()
            t.join()
            self.assertEqual(self.reads, 5)
        with self.assertRaises(RuntimeError), self.cat.one_look():
            raise RuntimeError
        self.cat.data_dir()
        self.assertEqual(self.reads, 6, "a list that failed keeps nothing")

    def test_a_caller_cannot_change_the_kept_families(self):
        with self.cat.one_look():
            self.cat.tables()[1].clear()
            self.assertIn("qwen", self.cat.tables()[1])


if __name__ == "__main__":
    unittest.main()
