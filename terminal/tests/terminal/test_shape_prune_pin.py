"""#10015: installing a newer model-shape engine pruned the package a rollback had pinned (q4_lite 0.1.79 pinned, 0.1.83 installed beside
0.1.81): the pin in the shape's .updates/state.json then named a folder that was gone.  _prune keeps the pinned and the previous package.
No GPU, no network."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_control import engine_component as ec, folder_use, shape_engine  # noqa: E402

SHAPE = "q4_lite"
VERSIONS = ("0.1.79", "0.1.81", "0.1.83")


class PruneKeepsThePin(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name) / "shapes" / SHAPE
        self.items = []
        for v in VERSIONS:
            folder = ec.engine_dir(self.root) / f"{v}-windows-x86_64-cuda-cuda13"
            folder.mkdir(parents=True)
            (folder / ec.MANIFEST).write_text("{}", encoding="utf-8")
            self.items.append(SimpleNamespace(version=v, root=folder))
        for patch in (mock.patch.object(ec, "scan", return_value=(list(self.items), [])),
                      mock.patch.object(folder_use, "in_use", return_value=False)):
            patch.start()
            self.addCleanup(patch.stop)

    def state(self, **engine):
        path = self.root / ec.UPDATE_STATE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"engine": engine}), encoding="utf-8")

    def names(self):
        return sorted(p.name for p in ec.engine_dir(self.root).iterdir())

    def test_without_a_pin_the_oldest_goes(self):
        removed = shape_engine._prune(self.root, SHAPE, self.items[2].root.name)
        self.assertEqual(removed, [self.items[0].root.name])
        self.assertEqual(self.names(), sorted(i.root.name for i in self.items[1:]))

    def test_the_pinned_package_stays(self):
        pinned = self.items[0].root.name
        self.state(pinned=pinned)
        self.assertEqual(shape_engine._prune(self.root, SHAPE, self.items[2].root.name), [])
        self.assertIn(pinned, self.names())
        self.assertEqual(ec.pinned_folder(self.root), pinned)

    def test_the_previous_package_stays(self):
        self.state(previous=self.items[0].root.name)
        self.assertEqual(shape_engine._prune(self.root, SHAPE, self.items[2].root.name), [])

    def test_a_pin_naming_another_folder_changes_nothing(self):
        self.state(pinned="0.1.70-windows-x86_64-cuda-cuda13")
        self.assertEqual(shape_engine._prune(self.root, SHAPE, self.items[2].root.name), [self.items[0].root.name])


if __name__ == "__main__":
    unittest.main()
