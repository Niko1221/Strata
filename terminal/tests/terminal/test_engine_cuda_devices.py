"""#8520: the engine a start uses is chosen by the NVIDIA cards the model runs on, not by every card of the PC.

A PC with a Tesla V100 (sm_70) and a Blackwell card (sm_120) can hold two CUDA builds of the same engine version: CUDA 12 (code for both) and CUDA 13 (no sm_70).  The run config says which card
runs the model (`"gpu"` or its saved card roles).  Blackwell alone: CUDA 13 (the newer driver's build, much faster there).  The V100, or a layer split that includes it: CUDA 12.  No card
named: every card counts, and the build with code for all of them goes first.

    python -m pytest tests/terminal/test_engine_cuda_devices.py
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import engine_component as ec
from tests.terminal.test_engine_component import PC, make_package, rewrite, speak_about_pc

CARDS = ["sm_70", "sm_120"]                       # card 0: Tesla V100, card 1: a Blackwell card


class Devices(unittest.TestCase):
    @mock.patch.object(ec, "_smi_query", return_value=["0, 7.0", "1, 12.0"])
    def test_narrow_archs(self, query):
        self.assertEqual(ec.narrow_archs(CARDS, [1]), ["sm_120"])
        self.assertEqual(ec.narrow_archs(CARDS, [0, 1]), CARDS)
        self.assertEqual(ec.narrow_archs(CARDS, [1, 0]), ["sm_120", "sm_70"])
        query.reset_mock()
        self.assertEqual(ec.narrow_archs(CARDS, None), CARDS)
        self.assertEqual(ec.narrow_archs(CARDS, []), CARDS)
        self.assertEqual(ec.narrow_archs([], [0]), [])
        self.assertEqual(ec.narrow_archs(["sm_86"], [0]), ["sm_86"])
        query.assert_not_called()
        self.assertEqual(ec.narrow_archs(CARDS, [7]), CARDS)
        query.return_value = []
        self.assertEqual(ec.narrow_archs(CARDS, [1]), CARDS)

    def test_the_cards_a_run_config_names(self):
        self.assertEqual(ec.cuda_devices_of_config({"gpu": 1}), [1])
        self.assertEqual(ec.cuda_devices_of_config({"gpu": [0, 2]}), [0, 2])
        self.assertEqual(ec.cuda_devices_of_config({"gpu": "0,1"}), [0, 1])
        self.assertEqual(ec.cuda_devices_of_config({"gpu_roles": {"0": "off", "1": "main"}}), [1])
        self.assertEqual(ec.cuda_devices_of_config({"gpu_roles": {"0": "helper", "1": "main"}, "gpu": [0, 1]}), [0, 1])
        for none in ({}, {"gpu": ""}, {"gpu": None}, {"gpu": "x"}, None, "not a dict"):
            self.assertIsNone(ec.cuda_devices_of_config(none), none)

    def test_a_build_covering_every_card(self):
        cuda13 = ("sm_75", "sm_86", "sm_120")
        self.assertFalse(ec.arch_covers_every(cuda13, CARDS))
        self.assertTrue(ec.arch_covers_every(cuda13, ["sm_120"]))
        self.assertTrue(ec.arch_covers_every(("sm_70", "sm_120"), CARDS))
        self.assertTrue(ec.arch_covers_every(cuda13, []))                      # the cards are not known


class Resolve(unittest.TestCase):
    """Two builds of ONE version, as the feed ships them: CUDA 12 (code for the V100 too) and CUDA 13 (the newer driver, no sm_70)."""

    def setUp(self):
        speak_about_pc(self)
        smi = mock.patch.object(ec, "_smi_query", return_value=["0, 7.0", "1, 12.0"])
        self.smi = smi.start()
        self.addCleanup(smi.stop)
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.addCleanup(self.dir.cleanup)
        twelve = make_package(self.root, archs=("sm_60", "sm_70", "sm_86", "sm_120"))
        rewrite(twelve, min_driver={"nvidia": "575.51"})
        self.twelve = twelve.rename(twelve.with_name(twelve.name + "-cuda12"))
        thirteen = make_package(self.root, archs=("sm_75", "sm_86", "sm_120"))
        rewrite(thirteen, min_driver={"nvidia": "580.65"})
        self.thirteen = thirteen.rename(thirteen.with_name(thirteen.name + "-cuda13"))

    def chosen(self, devices=None, cards=CARDS, driver="590.10"):
        with mock.patch.object(ec, "cuda_archs_present", return_value=list(cards)), mock.patch.object(ec, "nvidia_driver_version", return_value=driver):
            return ec.resolve(self.root, backend="cuda", runtime="1", target=PC, cuda_devices=devices).root.name

    def test_the_card_that_runs_the_model_decides(self):
        self.assertTrue(self.chosen([1]).endswith("cuda13"))                  # Blackwell alone, the V100 sits idle
        self.assertTrue(self.chosen([0]).endswith("cuda12"))                  # the V100 alone
        self.assertTrue(self.chosen([0, 1]).endswith("cuda12"))               # a layer split that includes the V100

    def test_an_unreadable_card_does_not_shift_the_selected_card(self):
        self.smi.return_value = ["0, [N/A]", "1, 7.0", "2, 12.0"]
        self.assertTrue(self.chosen([1]).endswith("cuda12"))
        self.assertTrue(self.chosen([2]).endswith("cuda13"))
        self.assertTrue(self.chosen([1, 2]).endswith("cuda12"))
        self.assertTrue(self.chosen([0, 2]).endswith("cuda12"))

    def test_no_card_named_every_card_counts(self):
        self.assertTrue(self.chosen(None).endswith("cuda12"))
        self.assertTrue(self.chosen([]).endswith("cuda12"))

    def test_one_card_is_as_before(self):
        self.assertTrue(self.chosen(None, cards=["sm_120"]).endswith("cuda13"))        # the newer driver's build when both cover the card
        self.assertTrue(self.chosen(None, cards=["sm_70"]).endswith("cuda12"))         # CUDA 13 has no code for it: not a candidate at all
        self.assertTrue(self.chosen(None, cards=[]).endswith("cuda13"))                # the cards cannot be read: as before

    def test_the_start_passes_the_run_configs_cards(self):
        for cfg, want in (({"gpu": [1]}, "cuda13"), ({"gpu": 0}, "cuda12"), ({"gpu": [0, 1]}, "cuda12"), ({}, "cuda12")):
            with mock.patch.object(ec, "cuda_archs_present", return_value=list(CARDS)), mock.patch.object(ec, "nvidia_driver_version", return_value="590.10"):
                exe = ec.expand("component:strata-engine", {**cfg, "backend": "cuda"}, root=self.root, full=False)
            self.assertIn(want, Path(exe).parent.name, (cfg, exe))


if __name__ == "__main__":
    unittest.main()
