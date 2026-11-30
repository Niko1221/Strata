"""Explicit physical card selection must survive CUDA's per-process renumbering."""
from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from serve import inkling_kind, server
from strata_cli.launch.inkling_pq2 import _gpu_config
from strata_control import doctor


class ForegroundGpuTests(unittest.TestCase):
    def setUp(self):
        self.cards = [
            {"index": i, "uuid": f"GPU-card{i}", "name": f"Card {i}", "memory_mib": 16384}
            for i in range(5)
        ]
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.dict(os.environ, {}, clear=True))
        self.probe = patches.enter_context(patch.object(doctor, "nvidia_cards", return_value=(self.cards, None)))

    def test_default_does_not_probe(self):
        self.assertEqual(_gpu_config(None, None), {})
        self.probe.assert_not_called()

    def test_single_native_ordinal_still_works_without_nvidia_smi(self):
        self.probe.return_value = (None, "nvidia-smi unavailable")
        self.assertEqual(_gpu_config("1", None), {})
        with self.assertRaisesRegex(ValueError, "Cannot identify"):
            _gpu_config(None, "0=off,1=main")

    def test_game_card_hidden_and_work_card_is_local_zero(self):
        for cfg in (_gpu_config("1", None), _gpu_config(None, "0=off,1=main")):
            cfg.update(args=[], backend="nvidia", arch="inkling2_loop", drafting="off")
            self.assertEqual(server.child_env(cfg)["CUDA_VISIBLE_DEVICES"], "GPU-card1")
            args = inkling_kind.engine_args(cfg, announce=False)
            self.assertNotIn("--gpu", args)
            self.assertNotIn("--gpus", args)

    def test_two_cards_main_first_in_engine_coordinates(self):
        for cfg in (_gpu_config("1,0", None), _gpu_config(None, "0=main,1=helper")):
            cfg.update(args=[], backend="nvidia", arch="inkling2_loop", drafting="off")
            env = server.child_env(cfg)
            self.assertEqual(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-card1,GPU-card0")
            self.assertIn("CUDA0 = GPU-card1, CUDA1 = GPU-card0", server.card_note(cfg, env))
            self.assertEqual(inkling_kind.engine_args(cfg, announce=False),
                             ["--gpus", "1,0", "--layer-split", "auto"])

    def test_refuses_invalid_or_contradictory_selection(self):
        for gpu, roles in (("0,0", None), ("5", None), ("0,1,2,3,4", None),
                           (None, "0=off,1=off"), ("1", "1=main"), (None, "0=main,1=main")):
            with self.subTest(gpu=gpu, roles=roles), self.assertRaises(ValueError):
                _gpu_config(gpu, roles)

    def test_inherited_visibility_is_respected(self):
        for mask, order, allowed in (("1", "PCI_BUS_ID", True), ("1", "", False),
                                     ("GPU-card1", "", True), ("GPU-card", "", False),
                                     ("", "", False), ("-1", "PCI_BUS_ID", False)):
            with self.subTest(mask=mask, order=order), patch.dict(os.environ, {
                "CUDA_VISIBLE_DEVICES": mask, "CUDA_DEVICE_ORDER": order
            }):
                if allowed:
                    self.assertEqual(_gpu_config("1", None)["gpu"], 1)
                else:
                    with self.assertRaises(ValueError):
                        _gpu_config("1", None)
                with self.assertRaises(ValueError):
                    _gpu_config(None, "0=main,1=helper")
