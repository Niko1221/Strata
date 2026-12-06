"""Ling-3.2-Air expert skip, "Medium" (0.2.25, owner decision 2026-12-03): the engine's `--skip-tau 0.05` (f-ling32-int c966eccc17: at decode and speculative-verify rows, a token's experts with a routing-weight
share below 0.05 are dropped, the top expert kept; NOT exact; +9 to 10 % on a 3090, about 1 word in 60 different).  An optional setting, off by default.  0.2.25 offered it only where it was measured (NVIDIA CUDA on
Linux, the 24 GB class, tier B or C); 0.2.26 (owner 2026-12-04, the desktop app offers the same choice) offers it on every Ling engine except the Mac's (Metal), on any card, tier and platform.  What these tests pin:
  * the rule (ling32_fit.expert_skip_applies / skip_tau_args) for every backend, card, tier and platform;
  * the Terminal: `--expert-skip medium` reaches the saved run config as `--skip-tau 0.05` only where it is offered; off, unset or not offered write nothing; "off" removes an earlier pair; the default rows are unchanged;
  * setup writes the same pair for the same rows; the notice says what it costs, or that it changes nothing here;
  * the saved representation is the one the app reads: the two entries in the engine args, no other key.
Offline: nothing runs but Python."""

from __future__ import annotations

import argparse
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from strata_cli.launch import cmd as C  # noqa: E402
from strata_cli.launch import runner as R  # noqa: E402
from strata_cli.launch import settings as S  # noqa: E402
from strata_control import ling32_fit, tune_knobs  # noqa: E402

BASE = {"exe": "component:strata-ling32", "arch": "ling32", "model_name": "ling-3.2-air-sq-96", "port": 8095, "drafting": "off", "thinking": "off",
        "args": ["--model", "C:/m/Ling-3.2-Air-SQ-96.strata", "--ctx", "32768", "--chunk", "2048", "--tc", "16", "--tc-moe", "128", "--graph", "--mla-kernel", "simt"]}


def derive(base=BASE, ok=True, **kw):
    return R.derive_config(base, S.LaunchSettings(family="ling-3.2-air", port=8123, **kw), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log", expert_skip_ok=ok)


def computer(vendor="nvidia", vram=23.5, ram=64.0):
    return types.SimpleNamespace(engine_vendor=vendor, main_vram_gb=vram, ram_gb=ram)


class Rule(unittest.TestCase):
    def test_where_it_is_offered(self):
        F = ling32_fit
        for backend in ("cuda", "hip", "sycl", None, "CUDA"):                  # every Ling engine but the Mac's
            for card in (8.0, 11.95, 23.5, 47.5, 96.0, None, 0):
                for tier in ("A", "B", "C", None):
                    for platform in ("linux", "win32", None):
                        self.assertTrue(F.expert_skip_applies(backend, card, tier, platform), (backend, card, tier, platform))
        self.assertTrue(F.expert_skip_applies("cuda"))                          # the card, tier and platform no longer matter
        for platform in ("linux", "win32", "darwin", None):
            self.assertFalse(F.expert_skip_applies("metal", 96.0, None, platform), platform)    # the Mac's engine has no skip kernel (it is never offered, nor written)

    def test_the_flag_and_its_level(self):
        F = ling32_fit
        self.assertEqual(F.SKIP_TAU_MEDIUM, 0.05)
        self.assertEqual(F.EXPERT_SKIP_WORDS, ("off", "medium"))                 # one level: no light, no strong
        self.assertEqual(F.skip_tau_args("medium", "cuda", 23.5, "B", "linux"), ["--skip-tau", "0.05"])
        for word in (None, "", "off", "light", "strong"):
            self.assertEqual(F.skip_tau_args(word, "cuda", 23.5, "B", "linux"), [], word)
        for backend, card, tier, platform in (("cuda", 11.9, "C", "win32"), ("hip", 32.0, "A", "linux"), ("sycl", 16.0, "B", "win32"), ("cuda", None, None, None)):
            self.assertEqual(F.skip_tau_args("medium", backend, card, tier, platform), ["--skip-tau", "0.05"], (backend, card, tier, platform))
        self.assertEqual(F.skip_tau_args("medium", "metal", 96.0, None, "darwin"), [])
        self.assertIn("1 word in 60", F.EXPERT_SKIP_NOTE)                        # the same words about the accuracy cost as 0.2.25

    def test_the_helper_the_launcher_uses(self):
        s = S.LaunchSettings(family="ling-3.2-air")
        for vendor, vram, ram in (("nvidia", 23.5, 64.0), ("nvidia", 15.9, 64.0), ("nvidia", 11.9, 64.0), ("nvidia", 47.5, 128.0), ("amd", 23.5, 64.0), ("intel", 16.0, 64.0), (None, 23.5, 64.0)):
            self.assertTrue(S.expert_skip_applies(s, computer(vendor, vram, ram)), (vendor, vram))
        self.assertFalse(S.expert_skip_applies(s, computer("apple", 96.0, 128.0)))          # the Mac
        self.assertFalse(S.expert_skip_applies(S.LaunchSettings(family="qwen"), computer()))
        self.assertTrue(S.expert_skip_applies(s, object()))                                  # a computer record without the fields: no crash (the CUDA default)
        with mock.patch.object(sys, "platform", "win32"):
            self.assertTrue(S.expert_skip_applies(s, computer()))                            # Windows too


class Terminal(unittest.TestCase):
    def test_default_rows_are_unchanged(self):
        for kw in ({}, {"expert_skip": None}):
            self.assertNotIn("--skip-tau", derive(**kw)["args"])
        self.assertEqual(derive()["args"][:len(BASE["args"])], BASE["args"])
        self.assertIsNone(S.LaunchSettings().expert_skip)

    def test_medium_writes_the_pair_only_where_it_is_offered(self):
        a = derive(expert_skip="medium")["args"]
        self.assertEqual(a[a.index("--skip-tau"):a.index("--skip-tau") + 2], ["--skip-tau", "0.05"])
        self.assertEqual(a.count("--skip-tau"), 1)
        self.assertNotIn("--skip-tau", derive(ok=False, expert_skip="medium")["args"])       # not the 24 GB class / not tier B or C / not Linux CUDA: nothing
        self.assertNotIn("--skip-tau", derive(expert_skip="off")["args"])

    def test_off_removes_an_earlier_pair_and_unset_leaves_it(self):
        base = {**BASE, "args": [*BASE["args"], "--skip-tau", "0.05"]}
        self.assertNotIn("--skip-tau", derive(base, expert_skip="off")["args"])
        self.assertNotIn("0.05", derive(base, expert_skip="off")["args"])
        self.assertIn("--skip-tau", derive(base)["args"])                                 # as installed: kept (the app writes the same pair)

    def test_other_families_never_get_it(self):
        cfg = R.derive_config({"exe": "component:strata-engine", "args": []}, S.LaunchSettings(family="qwen", port=8123, expert_skip="medium"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log", expert_skip_ok=True)
        self.assertNotIn("--skip-tau", cfg["args"])

    def test_the_command_line_flag_and_the_summary(self):
        ap = argparse.ArgumentParser()
        C.add_parsers(ap.add_subparsers(dest="cmd"))
        a = ap.parse_args(["launch", "--family", "ling-3.2-air", "--expert-skip", "medium"])
        self.assertEqual(a.expert_skip, "medium")
        self.assertIsNone(ap.parse_args(["launch", "--family", "ling-3.2-air"]).expert_skip)
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            ap.parse_args(["launch", "--family", "ling-3.2-air", "--expert-skip", "strong"])
        self.assertIn("--expert-skip medium", S.flags_text(S.LaunchSettings(family="ling-3.2-air", expert_skip="medium")))
        self.assertNotIn("--expert-skip", S.flags_text(S.LaunchSettings(family="ling-3.2-air")))

    def test_the_notice(self):
        s = S.LaunchSettings(family="ling-3.2-air", expert_skip="medium")
        on = S.check_ling32(s, vram_gb=23.5, ram_gb=64.0, vendor="nvidia")
        small = S.check_ling32(s, vram_gb=11.9, ram_gb=64.0, vendor="nvidia")         # a 12 GB card: offered too
        amd = S.check_ling32(s, vram_gb=24.0, ram_gb=64.0, vendor="amd")
        mac = S.check_ling32(s, vram_gb=None, ram_gb=128.0, vendor="apple", unified=True)
        for notes in (on, small, amd):
            self.assertTrue(any("1 word in 60" in n.line() for n in notes))
            self.assertFalse(any("--expert-skip changes nothing here" in n.line() for n in notes))
        self.assertTrue(any("--expert-skip changes nothing here: the Mac's engine has no expert skip" in n.line() for n in mac), [n.line() for n in mac])
        self.assertFalse(any("expert-skip" in n.line() for n in S.check_ling32(S.LaunchSettings(family="ling-3.2-air"), vram_gb=23.5, ram_gb=64.0, vendor="nvidia")))


class Setup(unittest.TestCase):
    def test_setup_writes_the_same_pair(self):
        import setup
        a = argparse.Namespace(tier=None, vram_budget_gib=None, ram_budget_gib=None, turbo_ssd=False, cpu_coexec=None, expert_skip="medium")
        args, adv = setup.ling32_engine_args(a, 23.0, 64.0, False, 32768, backend="cuda", card_gib=23.5)
        self.assertEqual(args[args.index("--skip-tau") + 1], "0.05")
        self.assertIn(adv["tier"], ("B", "C"))
        a.expert_skip = None
        self.assertNotIn("--skip-tau", setup.ling32_engine_args(a, 23.0, 64.0, False, 32768, backend="cuda", card_gib=23.5)[0])
        a.expert_skip = "off"
        self.assertNotIn("--skip-tau", setup.ling32_engine_args(a, 23.0, 64.0, False, 32768, backend="cuda", card_gib=23.5)[0])
        a.expert_skip = "medium"
        for vram, backend in ((15.0, "cuda"), (11.0, "cuda"), (23.0, "hip"), (16.0, "sycl")):            # any card and any engine but the Mac's
            args = setup.ling32_engine_args(a, vram, 64.0, False, 32768, backend=backend, card_gib=vram + 0.5)[0]
            self.assertEqual(args[args.index("--skip-tau") + 1], "0.05", (vram, backend))
        self.assertNotIn("--skip-tau", setup.ling32_engine_args(a, 96.0, 128.0, True, 32768, backend="metal", card_gib=96.0)[0])         # the Mac: no tiers, no skip


if __name__ == "__main__":
    unittest.main()
