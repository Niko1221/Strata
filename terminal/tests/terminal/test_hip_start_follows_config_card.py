"""RC34-X5-03 (boxia on b9: RX 7900 XT = HIP 0 gfx1100 24 GB, RX 6700 XT = HIP 1 gfx1031 12 GB): with the 0.1.84 hip-rx7900 and hip-rx6000 q4_lite
builds both installed, a start whose run config says gpu 1 ran the rx7900 build, which refuses the 6700 XT.  engine_component.resolve chose the "main"
card by HIP_VISIBLE_DEVICES, else the most memory, and never looked at the config's card.  Now the config's first card decides (a person's own
HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES still wins), the same way the install's and the launch's package step already did (QA34-AMD-d).

    python -m pytest tests/terminal/test_hip_start_follows_config_card.py
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from strata_control import engine_component as ec  # noqa: E402

LINUX = "linux-x86_64"
CARDS = [{"index": 0, "arch": "gfx1100", "vram_gb": 24.0, "cus": 84}, {"index": 1, "arch": "gfx1031", "vram_gb": 12.0, "cus": 40}]


def build(variant, archs, version="0.1.84"):
    name = f"{version}-{LINUX}-hip-{variant}"
    return SimpleNamespace(version=version, platform=LINUX, backend="hip", variant=variant, min_runtime=None, cuda_archs=(), hip_archs=tuple(archs),
                           archs=tuple(archs), min_driver={}, local=False, root=Path("/components/shapes/q4_lite/engine") / name, exe=Path("/x") / name / "strata")


RX7900 = build("rx7900", ("gfx1100", "gfx1101", "gfx1102"))
RX6000 = build("rx6000", ("gfx1030", "gfx1031", "gfx1032"))


class StartFollowsTheConfigCard(unittest.TestCase):
    def setUp(self):
        # Changing the mocked package list leaves the real directory unchanged.
        ec.clear_resolve_cache()
        self.addCleanup(ec.clear_resolve_cache)

    def pick(self, cuda_devices=None, env=None, found=(RX7900, RX6000)):
        clean = {k: v for k, v in os.environ.items() if k not in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")}
        clean.update(env or {})
        with mock.patch.dict(os.environ, clean, clear=True), \
                mock.patch.object(ec, "scan", return_value=(list(found), [])), \
                mock.patch.object(ec, "detect_backend", return_value=("hip", "test")), \
                mock.patch.object(ec, "hip_archs_present", return_value=["gfx1100", "gfx1031"]), \
                mock.patch.object(ec, "hip_cards_present", return_value=CARDS), \
                mock.patch.object(ec, "backend_supported", return_value=(True, "")), \
                mock.patch.object(ec, "verify_signature", return_value=None), \
                mock.patch.object(ec, "verify", return_value=None), \
                mock.patch.object(ec, "pinned_folder", return_value=None), \
                mock.patch.object(ec, "runtime_version", return_value="0.1.84"):
            return ec.resolve(Path("/components/shapes/q4_lite"), backend="hip", target=LINUX, cuda_devices=cuda_devices).hip_archs[0]

    def test_gpu_1_starts_the_rx6000_build(self):
        self.assertEqual(self.pick([1]), "gfx1030")

    def test_gpu_0_starts_the_rx7900_build(self):
        self.assertEqual(self.pick([0]), "gfx1100")

    def test_no_card_named_keeps_the_most_memory_rule(self):
        self.assertEqual(self.pick(None), "gfx1100")

    def test_a_persons_own_visible_devices_still_wins(self):
        self.assertEqual(self.pick([1], env={"HIP_VISIBLE_DEVICES": "0"}), "gfx1100")
        self.assertEqual(self.pick([0], env={"ROCR_VISIBLE_DEVICES": "1"}), "gfx1030")

    def test_a_layer_split_follows_its_first_card(self):
        self.assertEqual(self.pick([1, 0]), "gfx1030")

    def test_only_one_build_installed_is_unchanged(self):
        self.assertEqual(self.pick([1], found=(RX7900,)), "gfx1100")      # the arch filter counts any discrete card; the start then reports the card
        self.assertEqual(self.pick([0], found=(RX6000,)), "gfx1030")


class Helper(unittest.TestCase):
    def test_hip_environ(self):
        self.assertEqual(ec.hip_environ([1], {})["HIP_VISIBLE_DEVICES"], "1")
        self.assertEqual(ec.hip_environ(["2"], {"A": "b"}), {"A": "b", "HIP_VISIBLE_DEVICES": "2"})
        self.assertEqual(ec.hip_environ([1], {"HIP_VISIBLE_DEVICES": "0"}), {"HIP_VISIBLE_DEVICES": "0"})
        self.assertEqual(ec.hip_environ(None, {}), {})
        self.assertEqual(ec.hip_environ([], {}), {})
        self.assertEqual(ec.hip_environ(["x"], {}), {})
        self.assertEqual(ec.hip_main_arch(CARDS, ec.hip_environ([1], {})), "gfx1031")
        self.assertEqual(ec.hip_main_arch(CARDS, ec.hip_environ(None, {})), "gfx1100")


if __name__ == "__main__":
    unittest.main()
