"""QA0234 QA34-AMD-e (boxia G2 re-test): setup's qwen4_card_keys wrote "gpu": 0 (the main card) whenever the PC had two cards and none was named, so on a 7900 XT (GPU 0) + 6700 XT (GPU 1) PC with the
rx6000 package every re-run of setup baked in a card the package was not built for, and the start-time repair (which only fills a MISSING key) never ran. Now setup applies the repair's rule when it
writes the key: GPU 0 covered -> the usual key; exactly one other card covered -> that card ("gpus_by": "start"); none or several -> no key (the start stops with its sentence).

    python -m pytest tests/terminal/test_setup_card_key_follows_the_package.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import setup  # noqa: E402
from serve import hip_card_repair as H  # noqa: E402
from strata_control import shape_engine  # noqa: E402

GPU0 = {"index": 0, "count": 2, "arch": "gfx1100"}


def keys(cards, built, named=None, **a):
    found = SimpleNamespace(archs=tuple(built))
    ns = SimpleNamespace(gpu=a.get("gpu"))
    if named is not None:
        ns._card_named = named                           # what setup.main records BEFORE its card step fills a.gpu
    with mock.patch.object(H, "card_archs", return_value=cards), mock.patch.object(shape_engine, "find", return_value=found), mock.patch.object(setup, "say"):
        return setup.qwen4_card_keys(ns, a.get("main", GPU0))


class CardKey(unittest.TestCase):
    def test_gpu_0_covered_keeps_the_usual_key(self):
        self.assertEqual(keys({0: "gfx1100", 1: "gfx1031"}, ["gfx1100"]), {"gpu": 0, "gpus_asked": True})

    def test_one_other_card_covered_is_picked_and_marked_as_the_start_s_choice(self):
        self.assertEqual(keys({0: "gfx1100", 1: "gfx1031"}, ["gfx1030", "gfx1031"]), {"gpu": 1, "gpus_asked": True, "gpus_by": "start"})

    def test_no_card_or_several_cards_covered_write_no_key(self):
        self.assertEqual(keys({0: "gfx1100", 1: "gfx1031"}, ["gfx1201"]), {})
        self.assertEqual(keys({0: "gfx1100", 1: "gfx1031", 2: "gfx1032"}, ["gfx1031", "gfx1032"]), {})

    def test_the_real_flow_the_card_step_has_filled_a_gpu_but_nobody_named_one(self):
        """LITE-OUT's review: setup.main's AMD card step sets a.gpu = the main card before install_qwen4; the rule must still run (_card_named is False)."""
        self.assertEqual(keys({0: "gfx1100", 1: "gfx1031"}, ["gfx1030", "gfx1031"], named=False, gpu=0), {"gpu": 1, "gpus_asked": True, "gpus_by": "start"})

    def test_a_card_named_before_the_card_step_is_kept(self):
        self.assertEqual(keys({0: "gfx1100", 1: "gfx1031"}, ["gfx1030", "gfx1031"], named=True, gpu=0), {"gpu": 0, "gpus_asked": True})

    def test_setup_main_records_the_choice_before_the_card_step(self):
        text = (Path(__file__).resolve().parents[2] / "setup.py").read_text(encoding="utf-8")
        at = text.index("a._card_named = a.gpu is not None or bool(a.gpus)")
        self.assertLess(at, text.index("a.gpu = gpu[\"index\"] if len(amd) > 1 else a.gpu"), "recorded before the AMD card step fills a.gpu")
        self.assertLess(at, text.index("a.gpu = sel[-1] if getattr(a, \"_roles\", None) else sel[0]"))

    def test_a_named_card_is_never_second_guessed(self):
        self.assertEqual(keys({0: "gfx1100", 1: "gfx1031"}, ["gfx1030", "gfx1031"], gpu=0, main={"index": 0, "count": 2}), {"gpu": 0, "gpus_asked": True})

    def test_unreadable_cards_or_package_keep_the_usual_key(self):
        self.assertEqual(keys(None, ["gfx1030"]), {"gpu": 0, "gpus_asked": True})
        self.assertEqual(keys({0: "gfx1100", 1: "gfx1031"}, []), {"gpu": 0, "gpus_asked": True})
        self.assertEqual(keys({0: "gfx1100"}, ["gfx1031"], main={"index": 0, "count": 1}), {})

    def test_an_nvidia_card_beside_amd_cards_is_never_judged(self):
        """LITE-OUT's review: a CUDA install on a PC that also has AMD cards (KFD lists them) writes the usual key, never none."""
        nvidia = {"index": 0, "count": 2, "arch": "sm_86"}
        self.assertEqual(keys({0: "gfx1100", 1: "gfx1031"}, ["sm_86"], named=False, gpu=0, main=nvidia), {"gpu": 0, "gpus_asked": True})

    def test_one_card_pc_writes_no_key(self):
        self.assertEqual(setup.qwen4_card_keys(SimpleNamespace(gpu=None), {"index": 0, "count": 1}), {})


if __name__ == "__main__":
    unittest.main()
