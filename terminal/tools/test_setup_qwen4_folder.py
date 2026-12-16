"""Reloading a Qwen4 Metal tier never doubles its folder.

A Metal tier dir (<root>/metal/<build>) is the engine's run view: the run config's --native points into it, and a
load that hands it back as --gguf-dir used to make setup re-append metal/<build> on every pass, nesting the path
one level deeper each time until the .strata could not be found and a full re-download started.  setup.qwen4_folder
climbs such a dir back to the model root, so metal_paths lands in the same place however many times the model is
reloaded.

    python -m unittest tools.test_setup_qwen4_folder
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
from strata_control import qwen4_family  # noqa: E402


class MetalTierFolder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "models" / qwen4_family.FAMILY
        self.tier = self.root / "metal" / "balanced"
        self.tier.mkdir(parents=True)

    def args(self, gguf_dir):
        return SimpleNamespace(gguf_dir=str(gguf_dir), models_dir=str(self.root.parent))

    def test_a_metal_tier_dir_climbs_back_to_the_model_root(self):
        self.assertEqual(setup.qwen4_folder(self.args(self.tier)), self.root)

    def test_reloads_are_idempotent_and_never_nest(self):
        folder = setup.qwen4_folder(self.args(self.tier))
        for _ in range(3):
            mp = qwen4_family.metal_paths(folder, "Balanced")
            self.assertEqual(mp["dir"], self.tier, "every reload must land on the same tier dir, never one level deeper")
            folder = setup.qwen4_folder(self.args(mp["dir"]))

    def test_a_tier_dir_given_as_a_file_climbs_back_too(self):
        gguf = self.tier / "Balanced.gguf"
        gguf.write_bytes(b"x")
        self.assertEqual(setup.qwen4_folder(self.args(gguf)), self.root)

    def test_an_own_folder_named_like_a_tier_outside_the_family_stays(self):
        outside = Path(self.tmp.name) / "elsewhere" / "metal" / "balanced"
        outside.mkdir(parents=True)
        self.assertEqual(setup.qwen4_folder(self.args(outside)), outside)

    def test_no_gguf_dir_uses_the_models_folder(self):
        a = SimpleNamespace(gguf_dir=None, models_dir=str(self.root.parent))
        self.assertEqual(setup.qwen4_folder(a), self.root)


if __name__ == "__main__":
    unittest.main()
