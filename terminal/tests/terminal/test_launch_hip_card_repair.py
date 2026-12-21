"""QA0234 (boxia G2): an old AMD run config with no "gpu" key, started with `strata launch` and no --gpu, on a PC with an RX 7900 XT (GPU 0, gfx1100) and an RX 6700 XT (GPU 1, gfx1031) and the rx6000
package: the launch saved "card 0" and started an engine that stopped ("GPU 0 ... is not an architecture this engine was compiled for"). f-gpukey's start-time repair (serve/hip_card_repair.py) never
ran on the launch's path. Now the launch applies the same rule before it saves anything:
- exactly one other card the package was built for: that card, said in one line, kept in the model's settings ("gpu", "gpus_asked", "gpus_by": "start");
- none or several: one plain sentence, the launch stops, nothing is written;
- --gpu / roles named, a config with a card, one card, a non-AMD model: untouched.

    python -m pytest tests/terminal/test_launch_hip_card_repair.py
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import hip_card_repair as H
from strata_cli.launch import settings as S
from strata_cli.launch.runner import LaunchError, Runner
from tests.terminal.launch_support import HW_12, Home, catalog

CARDS = {0: "gfx1100", 1: "gfx1031"}


def runner(**settings):
    events: list[str] = []
    return Runner(S.LaunchSettings(family="qwen4-35b-a3b", model="Compact", **settings), catalog=catalog(HW_12), emit=lambda e: events.append(e.text)), events


def config(d, **extra):
    cfg = {"backend": "hip", "arch": "qwen4exp_q4_lite", "exe": "component:strata-q4-lite", "args": ["--native", "x.gguf"], **extra}
    p = Path(d) / "strata-qwen4-35b-a3b-compact.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p, cfg


class Repair(unittest.TestCase):
    def go(self, r, p, cfg, built, cards=CARDS):
        with mock.patch.object(H, "card_archs", return_value=cards), mock.patch.object(H, "package_archs", return_value=built):
            r.repair_hip_card(p, cfg)

    def test_one_card_the_package_was_built_for_is_picked_said_and_kept(self):
        with Home(), tempfile.TemporaryDirectory() as d:
            r, events = runner()
            p, cfg = config(d)
            self.go(r, p, cfg, ["gfx1030", "gfx1031"])
            self.assertEqual((cfg["gpu"], cfg["gpus_asked"], cfg["gpus_by"]), (1, True, "start"))
            saved = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual((saved["gpu"], saved["gpus_asked"], saved["gpus_by"]), (1, True, "start"))
            self.assertEqual(len(events), 1)
            self.assertIn("GPU 0 (gfx1100) is not a card this engine package was built for", events[0])
            self.assertIn("uses GPU 1 (gfx1031)", events[0])
            self.assertFalse(events[0].startswith("[strata]"))

    def test_no_card_the_package_runs_on_stops_in_one_sentence_and_writes_nothing(self):
        with Home(), tempfile.TemporaryDirectory() as d:
            r, events = runner()
            p, cfg = config(d)
            before = p.read_bytes()
            with self.assertRaises(LaunchError) as cm:
                self.go(r, p, cfg, ["gfx1201"])
            self.assertIn("no other card here is either", cm.exception.text)
            self.assertIn("--gpu N", cm.exception.next)
            self.assertEqual(p.read_bytes(), before)
            self.assertNotIn("gpu", cfg)

    def test_several_cards_stop(self):
        with Home(), tempfile.TemporaryDirectory() as d:
            r, _ = runner()
            p, cfg = config(d)
            with self.assertRaises(LaunchError) as cm:
                self.go(r, p, cfg, ["gfx1031", "gfx1032"], cards={0: "gfx1100", 1: "gfx1031", 2: "gfx1032"})
            self.assertIn("several cards here are", cm.exception.text)

    def test_gpu_0_is_built_for_so_nothing_changes(self):
        with Home(), tempfile.TemporaryDirectory() as d:
            r, events = runner()
            p, cfg = config(d)
            before = p.read_bytes()
            self.go(r, p, cfg, ["gfx1100", "gfx1101"])
            self.assertNotIn("gpu", cfg)
            self.assertEqual(p.read_bytes(), before)
            self.assertEqual(events, [])

    def test_a_named_card_a_saved_card_one_card_and_other_backends_are_untouched(self):
        with Home(), tempfile.TemporaryDirectory() as d:
            p, cfg = config(d)
            cases = {
                "--gpu named": (runner(gpus=[0])[0], dict(cfg), CARDS),
                "roles named": (runner(gpu_roles={0: "main", 1: "off"})[0], dict(cfg), CARDS),
                "saved gpu key": (runner()[0], {**cfg, "gpu": 0}, CARDS),
                "one card": (runner()[0], dict(cfg), {0: "gfx1100"}),
                "not hip": (runner()[0], {**cfg, "backend": "cuda"}, CARDS),
            }
            for how, (r, c, cards) in cases.items():
                with self.subTest(how):
                    before = dict(c)
                    self.go(r, p, c, ["gfx1031"], cards=cards)
                    self.assertEqual(c, before)

    def test_what_is_unreadable_leaves_the_launch_as_it_was(self):
        with Home(), tempfile.TemporaryDirectory() as d:
            r, _ = runner()
            p, cfg = config(d)
            self.go(r, p, cfg, None)                                     # the package's archs cannot be read
            self.go(r, p, cfg, ["gfx1031"], cards=None)                  # the cards cannot be read in HIP's order
            self.assertNotIn("gpu", cfg)


class RememberedCardsLine(unittest.TestCase):
    def test_the_card_the_start_picked_is_not_said_to_be_chosen_earlier(self):
        with Home():
            r, events = runner()
            r.say_remembered_cards({"gpu": 1, "gpus_asked": True, "gpus_by": "start"})
        self.assertEqual(events, [])

    def test_one_usable_card_is_not_cards(self):
        text = (Path(__file__).resolve().parents[2] / "strata_cli" / "launch" / "runner.py").read_text(encoding="utf-8")
        self.assertIn("usable {'card' if len(usable) == 1 else 'cards'}", text)


if __name__ == "__main__":
    unittest.main()
