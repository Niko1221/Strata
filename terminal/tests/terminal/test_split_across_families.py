"""QA0234 GHV-N-9290b: a two-card AMD split across engine families (gfx1201 + gfx1030) was saved and started with no arch check, then died at the engine's start.
No single engine package has code for both families, so `strata launch --gpu 0,1` is refused before anything is saved, in one plain sentence, with the larger card offered.

    python -m unittest terminal.tests.terminal.test_split_across_families -v     (or pytest)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_cli.launch import catalog as C  # noqa: E402
from strata_cli.launch import cmd  # noqa: E402
from strata_cli.launch import settings as S  # noqa: E402
from strata_control import qwen4_fit  # noqa: E402


def amd(i, name, gb, arch):
    return {"index": i, "vendor": "amd", "name": name, "vram_gb": gb, "usable": True, "arch": arch}


R9700 = amd(0, "AMD Radeon AI PRO R9700", 32.0, "gfx1201:sramecc-:xnack-")
RX6800 = amd(1, "AMD Radeon RX 6800", 16.0, "gfx1030")
XT = amd(1, "AMD Radeon RX 7900 XT", 20.0, "gfx1100")
XT2 = amd(2, "AMD Radeon RX 7900 XTX", 24.0, "gfx1100")
HALO = amd(3, "AMD Radeon 8060S", 96.0, "gfx1151")


def computer(*cards):
    return C.Computer(ram_gb=64, gpus=[dict(c) for c in cards], disk_free_gb=500, os="Linux", engine_vendor="amd")


class Families(unittest.TestCase):
    def test_families(self):
        self.assertEqual(qwen4_fit.hip_family("gfx1201:sramecc-:xnack-"), "RDNA 4 (RX 9000)")
        self.assertEqual(qwen4_fit.hip_family("gfx1030"), "RDNA 2 (RX 6000)")
        self.assertEqual(qwen4_fit.hip_family("gfx1100"), qwen4_fit.hip_family("gfx1151"))
        self.assertIsNone(qwen4_fit.hip_family("gfx1103"))
        self.assertIsNone(qwen4_fit.hip_family(None))

    def test_alike_and_same_family_cards_split(self):
        self.assertIsNone(qwen4_fit.split_across_families([XT, XT2]))
        self.assertIsNone(qwen4_fit.split_across_families([XT, HALO]))

    def test_unlike_cards_are_refused_with_the_larger_offered(self):
        what, todo = qwen4_fit.split_refusal_words([R9700, RX6800])
        self.assertIn("no single engine package covers both", what)
        self.assertIn("RDNA 4", what)
        self.assertIn("RDNA 2", what)
        self.assertIn("--gpu 0", todo)
        self.assertIn("32 GB", todo)
        self.assertNotIn("Traceback", what + todo)


class Launch(unittest.TestCase):
    def test_two_named_cards_of_different_families_are_an_error_notice(self):
        s = S.LaunchSettings()
        s.gpus = [0, 1]
        n = cmd.split_across_card_families(s, computer(R9700, RX6800))
        self.assertIsNotNone(n)
        self.assertEqual(n.level, "error")
        self.assertIn("--gpu 0", n.next)

    def test_roles_that_are_on_count_too(self):
        s = S.LaunchSettings()
        s.gpu_roles = {0: "main", 1: "helper"}
        self.assertIsNotNone(cmd.split_across_card_families(s, computer(R9700, RX6800)))
        s.gpu_roles = {0: "main", 1: "off"}
        self.assertIsNone(cmd.split_across_card_families(s, computer(R9700, RX6800)))

    def test_one_card_two_alike_and_nothing_named_are_fine(self):
        s = S.LaunchSettings()
        s.gpus = [0]
        self.assertIsNone(cmd.split_across_card_families(s, computer(R9700, RX6800)))
        s.gpus = [1, 2]
        self.assertIsNone(cmd.split_across_card_families(s, computer(R9700, XT, XT2)))
        self.assertIsNone(cmd.split_across_card_families(S.LaunchSettings(), computer(R9700, RX6800)))

    def test_the_refusal_comes_with_gpu_notices(self):
        s = S.LaunchSettings()
        s.gpus = [0, 1]
        notes = cmd.gpu_notices(s, computer(R9700, RX6800))
        self.assertTrue(any(n.level == "error" and "no single engine package" in n.text for n in notes))

    def test_windows_and_multi_arch_package_unblock_mixed_rdna(self):
        self.assertIsNone(qwen4_fit.split_refusal_words([R9700, RX6800], windows=True))
        self.assertIsNone(qwen4_fit.split_refusal_words([R9700, XT], built_archs=("gfx1100", "gfx1201")))
        self.assertIsNotNone(qwen4_fit.split_refusal_words([R9700, XT], built_archs=("gfx1201",)))
        s = S.LaunchSettings()
        s.gpus = [0, 1]
        win_comp = C.Computer(ram_gb=64, gpus=[dict(R9700), dict(RX6800)], disk_free_gb=500, os="Windows", engine_vendor="amd")
        self.assertIsNone(cmd.split_across_card_families(s, win_comp))

    def test_nvidia_is_never_judged(self):
        s = S.LaunchSettings()
        s.gpus = [0, 1]
        comp = C.Computer(ram_gb=64, gpus=[{"index": 0, "vendor": "nvidia", "name": "RTX 3090", "vram_gb": 24.0, "usable": True, "arch": "86"},
                                           {"index": 1, "vendor": "nvidia", "name": "RTX 4090", "vram_gb": 24.0, "usable": True, "arch": "89"}], engine_vendor="nvidia")
        self.assertIsNone(cmd.split_across_card_families(s, comp))


if __name__ == "__main__":
    unittest.main()
