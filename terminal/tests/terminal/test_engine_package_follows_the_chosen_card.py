"""QA0234 QA34-AMD-d (boxia: RX 7900 XT = GPU 0 gfx1100, RX 6700 XT = GPU 1 gfx1031): `strata install ... --gpu 1` wrote the right gpu key into the config but fetched the RX 7000 engine package.
The package choice follows the card the model runs on (updater.detect_hardware reads HIP_VISIBLE_DEVICES for gfx_main); the install's and the launch's engine steps did not tell it which card
`--gpu N` names. Now both pass the chosen card, so the package fits it.

    python -m pytest tests/terminal/test_engine_package_follows_the_chosen_card.py
"""
from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import setup  # noqa: E402
from strata_control import engine_component as ec, shape_engine, updater  # noqa: E402


def cards():
    return [{"index": 0, "gfx": "gfx1100"}, {"index": 1, "gfx": "gfx1031"}]


class Selection(unittest.TestCase):
    """The proof of the selection logic: the main card follows HIP_VISIBLE_DEVICES."""

    def main_arch(self, visible):
        env = {} if visible is None else {"HIP_VISIBLE_DEVICES": visible}
        with mock.patch.object(ec, "hip_cards_present", return_value=["gfx1100", "gfx1031"]), \
                mock.patch.object(ec, "hip_main_arch", wraps=ec.hip_main_arch):
            return ec.hip_main_arch(["gfx1100", "gfx1031"], env)

    def test_the_main_card_follows_the_visible_device(self):
        self.assertEqual(self.main_arch("1").split(":")[0], "gfx1031")
        self.assertEqual(self.main_arch("0").split(":")[0], "gfx1100")


class InstallStep(unittest.TestCase):
    def run_fetch(self, **ns):
        seen = {}

        def fake_detect(environ=None):
            seen["environ"] = dict(environ or {})
            return {"platform": "linux-x86_64", "backend": "hip", "gfx": ["gfx1100", "gfx1031"], "gfx_main": "gfx1031"}

        def fake_ensure(shape, source, **kw):
            seen["hardware"] = kw.get("hardware")
            return Path("/engine/strata")
        setup.SHAPE_ENGINE.clear()
        setup.SHAPE_ENGINE.update({"shape": "q4_lite", "title": "Qwen4-35B-A3B"})
        found = SimpleNamespace(version="0.1.84", root=Path("/engine"), backend="hip")
        with mock.patch.object(updater, "detect_hardware", side_effect=fake_detect), mock.patch.object(shape_engine, "ensure", side_effect=fake_ensure), \
                mock.patch.object(shape_engine, "find", return_value=found), mock.patch("strata_cli.update_cmd._feed_source", return_value="http://feed"), \
                mock.patch.object(setup, "say"), mock.patch.object(setup, "ok"):
            try:
                setup.shape_engine_fetch(argparse.Namespace(feed=None, **ns))
            finally:
                setup.SHAPE_ENGINE.clear()
        return seen

    def test_gpu_1_tells_the_package_choice_which_card(self):
        seen = self.run_fetch(gpu="1")
        self.assertEqual(seen["environ"].get("HIP_VISIBLE_DEVICES"), "1")
        self.assertEqual(seen["hardware"]["gfx_main"], "gfx1031")

    def test_gpu_0_names_card_0(self):
        seen = self.run_fetch(gpu=0)
        self.assertEqual(seen["environ"].get("HIP_VISIBLE_DEVICES"), "0")

    def test_no_gpu_choice_leaves_the_whole_pc_to_decide(self):
        seen = self.run_fetch(gpu=None)
        self.assertIsNone(seen["hardware"])


if __name__ == "__main__":
    unittest.main()
