"""A Turing or newer card selected with --gpu 1 beside an older NVIDIA card that nvidia-smi lists first (a Quadro P620, sm_61, for the display;
the model on a Quadro RTX 8000, sm_75): the Qwen4 DFlash2 gate read the first card and answered "DFlash2 isn't available on this graphics card".
The drafting decision takes the architectures of the cards the config runs on.  No GPU needed."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_control import drafting  # noqa: E402

OLD_FIRST = ("cuda", ["sm_61", "sm_75"])


class SelectedCard(unittest.TestCase):
    def test_the_named_card_decides(self):
        with mock.patch.object(drafting, "detect_hardware", return_value=OLD_FIRST):
            self.assertEqual(drafting.hardware_for("cuda", [1]), ("cuda", ["sm_75"]))
            self.assertEqual(drafting.hardware_for("cuda", [0]), ("cuda", ["sm_61"]))
            self.assertEqual(drafting.hardware_of_config({"backend": "cuda", "gpu": 1}), ("cuda", ["sm_75"]))
            self.assertEqual(drafting.hardware_of_config({"backend": "cuda", "gpu": "1"}), ("cuda", ["sm_75"]))
            self.assertEqual(drafting.hardware_of_config({"backend": "cuda", "gpu": 0}, [1]), ("cuda", ["sm_75"]))

    def test_a_config_without_a_backend_key(self):
        """The Terminal's run config carries "gpu": 1 and no "backend" (seen on Control 0.1.79): the detected family is narrowed too."""
        with mock.patch.object(drafting, "detect_hardware", return_value=OLD_FIRST):
            self.assertEqual(drafting.hardware_of_config({"gpu": 1, "drafting": "dflash2"}), ("cuda", ["sm_75"]))
            self.assertEqual(drafting.hardware_of_config({}, [1]), ("cuda", ["sm_75"]))
            self.assertEqual(drafting.hardware_for(None, [1]), ("cuda", ["sm_75"]))
        with mock.patch.object(drafting, "detect_hardware", return_value=("cuda", ["sm_61", "sm_75", "gfx1100"])):
            self.assertEqual(drafting.hardware_for(None, [1]), ("cuda", ["sm_75", "gfx1100"]))
        with mock.patch.object(drafting, "detect_hardware", return_value=("hip", ["gfx1100", "gfx1201"])):
            self.assertEqual(drafting.hardware_for(None, [1]), ("hip", ["gfx1100", "gfx1201"]))

    def test_no_card_named_is_unchanged(self):
        with mock.patch.object(drafting, "detect_hardware", return_value=OLD_FIRST):
            self.assertEqual(drafting.hardware_for("cuda"), OLD_FIRST)
            self.assertEqual(drafting.hardware_for("cuda", None), OLD_FIRST)
            self.assertEqual(drafting.hardware_for("cuda", [7]), OLD_FIRST)
            self.assertEqual(drafting.hardware_of_config({"backend": "cuda"}), OLD_FIRST)
            self.assertEqual(drafting.hardware_of_config(None), OLD_FIRST)

    def test_the_gate_follows_the_named_card(self):
        with mock.patch.object(drafting, "detect_hardware", return_value=OLD_FIRST):
            backend, archs = drafting.hardware_of_config({"backend": "cuda", "gpu": 1})
            self.assertTrue(drafting.qwen4_arch_ok(backend, archs))
            backend, archs = drafting.hardware_of_config({"backend": "cuda", "gpu": 0})
            self.assertFalse(drafting.qwen4_arch_ok(backend, archs))

    def test_another_vendor_is_not_narrowed(self):
        with mock.patch.object(drafting, "detect_hardware", return_value=("cuda", ["sm_86", "gfx1100"])):
            self.assertEqual(drafting.hardware_of_config({"backend": "hip", "gpu": 1}), ("hip", ["gfx1100"]))


if __name__ == "__main__":
    unittest.main()
