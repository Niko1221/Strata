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

from strata_control import drafting, engine_component  # noqa: E402

OLD_FIRST = ("cuda", ["sm_61", "sm_75"])
SMI_ROWS = ["0, 6.1", "1, 7.5"]                          # nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader


def _smi(rows):
    return mock.patch.object(engine_component, "_smi_query", return_value=list(rows))


class SelectedCard(unittest.TestCase):
    def setUp(self):
        patch = _smi(SMI_ROWS)
        patch.start()
        self.addCleanup(patch.stop)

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
        # Pascal (sm_61) passes the Qwen4 DFlash2 gate since 0.2.33 (QWEN4_OLD_NVIDIA_SM), so the card that must not decide is a Maxwell one here
        with mock.patch.object(drafting, "detect_hardware", return_value=("cuda", ["sm_52", "sm_75"])), _smi(["0, 5.2", "1, 7.5"]):
            backend, archs = drafting.hardware_of_config({"backend": "cuda", "gpu": 1})
            self.assertTrue(drafting.qwen4_arch_ok(backend, archs))
            backend, archs = drafting.hardware_of_config({"backend": "cuda", "gpu": 0})
            self.assertFalse(drafting.qwen4_arch_ok(backend, archs))

    def test_another_vendor_is_not_narrowed(self):
        with mock.patch.object(drafting, "detect_hardware", return_value=("cuda", ["sm_86", "gfx1100"])):
            self.assertEqual(drafting.hardware_of_config({"backend": "hip", "gpu": 1}), ("hip", ["gfx1100"]))

    def test_a_card_without_a_capability_does_not_shift_the_others(self):
        """#9718 review: nvidia-smi gives ``[N/A]`` for a field it cannot read.  cuda_archs_present() leaves that card out, so the second card sat
        at position 0 of its list and ``--gpu 1`` was judged as the third card.  Each card is read with its own index."""
        with mock.patch.object(drafting, "detect_hardware", return_value=OLD_FIRST), _smi(["0, [N/A]", "1, 5.2", "2, 7.5"]):
            self.assertEqual(drafting.hardware_for("cuda", [1]), ("cuda", ["sm_52"]))
            self.assertFalse(drafting.qwen4_arch_ok(*drafting.hardware_of_config({"gpu": 1})))
            self.assertEqual(drafting.hardware_for("cuda", [2]), ("cuda", ["sm_75"]))
            self.assertTrue(drafting.qwen4_arch_ok(*drafting.hardware_of_config({"gpu": 2})))
            self.assertEqual(drafting.hardware_for("cuda", [0]), OLD_FIRST)          # its capability is not given: every card, as before
            self.assertEqual(drafting.hardware_for("cuda", [0, 2]), OLD_FIRST)
            self.assertEqual(drafting.hardware_for(None, [2]), ("cuda", ["sm_75"]))

    def test_nvidia_smi_does_not_answer(self):
        with mock.patch.object(drafting, "detect_hardware", return_value=OLD_FIRST), _smi([]):
            self.assertEqual(drafting.hardware_for("cuda", [1]), OLD_FIRST)
            self.assertEqual(drafting.hardware_of_config({"gpu": 1}), OLD_FIRST)
        self.assertIsNone(engine_component.cuda_archs_of([True]))
        with _smi(["garbage", "1, 7.5"]):
            self.assertEqual(engine_component.cuda_archs_of([1]), ["sm_75"])
            self.assertIsNone(engine_component.cuda_archs_of([0]))


if __name__ == "__main__":
    unittest.main()
