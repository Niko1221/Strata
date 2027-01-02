"""serve/hip_card_repair.py: an AMD config that lost "gpu" (0.2.33's main-route Qwen4 tier install) is repaired at the start by what the engine package was built for."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import hip_card_repair as R  # noqa: E402

RX6000 = ["gfx1030", "gfx1031", "gfx1032"]
CFG = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "hip",
       "args": ["--native", "/m/main/compact/trunk.gguf"]}


class Decide(unittest.TestCase):
    def test_one_match_is_picked(self):
        what, index, line = R.decide(dict(CFG), {0: "gfx1100", 1: "gfx1031"}, RX6000, environ={})
        self.assertEqual((what, index), ("pick", 1))
        self.assertIn("GPU 0 (gfx1100)", line)
        self.assertIn("uses GPU 1 (gfx1031)", line)

    def test_none_matches_stops(self):
        what, index, line = R.decide(dict(CFG), {0: "gfx1100", 1: "gfx1201"}, RX6000, environ={})
        self.assertEqual((what, index), ("stop", None))
        self.assertIn("no other card here is either", line)
        self.assertIn("--gpu N", line)

    def test_several_match_stops(self):
        what, index, line = R.decide(dict(CFG), {0: "gfx1100", 1: "gfx1031", 2: "gfx1030"}, RX6000, environ={})
        self.assertEqual((what, index), ("stop", None))
        self.assertIn("GPU 1 gfx1031, GPU 2 gfx1030", line)

    def test_gpu0_already_matching_is_unchanged(self):
        self.assertEqual(R.decide(dict(CFG), {0: "gfx1031", 1: "gfx1100"}, RX6000, environ={}), ("keep", None, None))
        self.assertEqual(R.decide(dict(CFG), {0: "gfx1031", 1: "gfx1030"}, RX6000, environ={}), ("keep", None, None))

    def test_what_is_never_touched(self):
        cards = {0: "gfx1100", 1: "gfx1031"}
        for cfg, env in (({**CFG, "gpu": 0}, {}), ({**CFG, "gpu": [0, 1]}, {}), ({**CFG, "gpu_roles": {"1": "main"}}, {}), ({**CFG, "hip_ordinal": 1}, {}),
                         (dict(CFG), {"HIP_VISIBLE_DEVICES": "0"}), (dict(CFG), {"ROCR_VISIBLE_DEVICES": "0"}), ({**CFG, "backend": "cuda"}, {})):
            with self.subTest(cfg=cfg, env=env):
                self.assertEqual(R.decide(cfg, cards, RX6000, environ=env), ("keep", None, None))
        self.assertEqual(R.decide(dict(CFG), {0: "gfx1100"}, RX6000, environ={}), ("keep", None, None))          # one card: the engine's own line
        self.assertEqual(R.decide(dict(CFG), None, RX6000, environ={}), ("keep", None, None))                  # cards not readable
        self.assertEqual(R.decide(dict(CFG), cards, None, environ={}), ("keep", None, None))                   # package not readable


class CardOrder(unittest.TestCase):
    def test_linux_reads_the_kfd_order(self):
        self.assertEqual(R.card_archs(platform="linux", kfd={0: "gfx1100", 1: "gfx1031"}), {0: "gfx1100", 1: "gfx1031"})

    def test_windows_only_with_discrete_cards_the_tables_know(self):
        from strata_control import engine_component as ec
        d7900 = next(k for k, v in ec.WIN_AMD_DEVICE_ARCH.items() if v == "gfx1100")
        d6700 = next(k for k, v in ec.WIN_AMD_DEVICE_ARCH.items() if v == "gfx1031")
        nvidia = {"vendor": "10de", "device": 0x2684, "name": "RTX 4090"}
        two = [{"vendor": "1002", "device": d7900, "name": "RX 7900 XT"}, nvidia, {"vendor": "1002", "device": d6700, "name": "RX 6700 XT"}]
        self.assertEqual(R.card_archs(platform="win32", adapters=two), {0: "gfx1100", 1: "gfx1031"})
        igpu = [{"vendor": "1002", "device": next(iter(ec.WIN_AMD_IGPU_IDS)), "name": "Radeon Graphics"}, *two]
        self.assertIsNone(R.card_archs(platform="win32", adapters=igpu))                 # an integrated Radeon can be HIP's 0 (#325): not certain
        unknown = [{"vendor": "1002", "device": 0x0001, "name": "?"}, *two]
        self.assertIsNone(R.card_archs(platform="win32", adapters=unknown))
        self.assertIsNone(R.card_archs(platform="darwin"))


class PackageArchs(unittest.TestCase):
    def test_the_manifest_beside_the_program(self):
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "strata"
            exe.write_bytes(b"x")
            (Path(td) / "engine-component.json").write_text(json.dumps({"archs": RX6000}), encoding="utf-8")
            self.assertEqual(R.package_archs(str(exe)), RX6000)
            self.assertIsNone(R.package_archs(str(Path(td) / "nothere" / "strata")))


class AtTheStart(unittest.TestCase):
    def write(self, td, cfg):
        p = Path(td) / "strata-qwen4-35b-a3b-compact.json"
        p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return p

    def test_one_match_writes_the_card_back(self):
        with tempfile.TemporaryDirectory() as td:
            p = self.write(td, dict(CFG))
            said = []
            changed = R.repair_at_start(p, dict(CFG), cards={0: "gfx1100", 1: "gfx1031"}, built=RX6000, environ={}, say=said.append)
            self.assertTrue(changed)
            got = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual((got["gpu"], got["gpus_asked"], got["gpus_by"]), (1, True, "start"))
            self.assertEqual(len(said), 1)
            self.assertTrue(Path(str(p) + ".bak").is_file())
            from strata_cli.launch import runner
            self.assertEqual(runner.installed_cards(got), [1])                              # the launch keeps it from now on

    def test_none_or_several_stop_and_leave_the_file(self):
        for cards in ({0: "gfx1100", 1: "gfx1201"}, {0: "gfx1100", 1: "gfx1031", 2: "gfx1032"}):
            with tempfile.TemporaryDirectory() as td:
                p = self.write(td, dict(CFG))
                before = p.read_bytes()
                with self.assertRaises(SystemExit) as stop:
                    R.repair_at_start(p, dict(CFG), cards=cards, built=RX6000, environ={})
                self.assertIn("Pick the card for this model", str(stop.exception.code))
                self.assertEqual(p.read_bytes(), before)

    def test_gpu0_matching_leaves_the_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = self.write(td, dict(CFG))
            before = p.read_bytes()
            self.assertFalse(R.repair_at_start(p, dict(CFG), cards={0: "gfx1031", 1: "gfx1100"}, built=RX6000, environ={}))
            self.assertEqual(p.read_bytes(), before)

    def test_the_server_calls_it_before_the_config_is_used(self):
        src = (TERMINAL / "serve" / "server.py").read_text(encoding="utf-8")
        body = src[src.index("\ndef main("):]
        hook = body.index("hip_card_repair.repair_at_start(a.config, cfg)")
        self.assertLess(body.index("qwen4_kind.move_before_start(a.config, cfg)"), hook)       # after the move (a moved config keeps its card)
        self.assertLess(hook, body.index("split_joined_args(cfg)"))


if __name__ == "__main__":
    unittest.main()
