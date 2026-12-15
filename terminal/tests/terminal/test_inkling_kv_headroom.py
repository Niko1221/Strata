"""#6905: the Inkling planner keeps the global K/V in a CUDA card only with room to spare."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import inkling_fit as F


class KvHeadroomOnCuda(unittest.TestCase):
    """#6905: RTX 5060 Ti 16 GB, SQ-10, 64K, vision: the plan kept the K/V in the card with 0.4 GB to spare, the browser took the next gigabyte, and growing the K/V ended the engine."""

    @staticmethod
    def _spare_gb(ctx: int, fp8_kv: bool) -> float:
        """What the plan leaves free in the 15.9 GiB card with the K/V (with its growth margin) kept there."""
        vram_gb = 15.9 * F.GIB_TO_GB - F.VRAM_SAFETY_GB
        need = F.BUILDS["SQ-10"]["dense_gb"] + F.bodies_gb_for("SQ-10", "cuda") + F.non_expert_gb(
            ctx, 1, vision=True, dspark=True, fp8_kv=fp8_kv, hybrid=False, host_offload_global_kv=False, backend="cuda")
        return vram_gb - need

    def test_the_reporters_card_puts_the_k_v_on_the_host_not_in_a_card_with_no_room(self):
        # the reporter's K/V was FP16 (`--kv auto` until 0.2.23): the same case with `--kv fp16` keeps its plan
        p = F.compute("SQ-10", 15.9, 128, 64000, vision=True, backend="cuda", fp8_kv=False)
        self.assertEqual(p["kv_offload"], "on")
        self.assertTrue(p["full_vram"])                    # the experts all stay in the card
        self.assertGreater(p["host_kv_gb"], 1.0)
        self.assertLess(self._spare_gb(64000, False), F.KV_CARD_HEADROOM_GB)       # 0.47 GB to spare: what ended the engine

    def test_with_the_fp8_default_the_reporters_card_keeps_the_k_v_with_room_to_spare(self):
        # 0.2.24: `--kv auto` is FP8 on CUDA, half the bytes: the same 64K context leaves 2.2 GB to spare in the card, far above the rule's 0.5 GB,
        # so the K/V stays there (the growth that ended the engine has room, and fails with a message if another program takes it: #6770)
        p = F.compute("SQ-10", 15.9, 128, 64000, vision=True, backend="cuda")
        self.assertEqual(p["kv_dtype"], "fp8")
        self.assertEqual(p["kv_offload"], "off")
        self.assertTrue(p["full_vram"])
        self.assertGreater(self._spare_gb(64000, True), 2.0)

    def test_with_the_fp8_default_a_longer_context_on_the_reporters_card_still_goes_to_the_host(self):
        # the rule is unchanged, it just starts later: at 128K the FP8 K/V (2.15 GB, 3.4 GB with its growth margin) leaves 0.2 GB: the K/V goes to host RAM
        self.assertLess(self._spare_gb(131072, True), F.KV_CARD_HEADROOM_GB)
        p = F.compute("SQ-10", 15.9, 128, 131072, vision=True, backend="cuda")
        self.assertEqual(p["kv_dtype"], "fp8")
        self.assertEqual(p["kv_offload"], "on")
        self.assertTrue(p["full_vram"])
        self.assertGreater(p["host_kv_gb"], 1.0)

    def test_a_card_with_room_keeps_the_k_v_in_the_card(self):
        p = F.compute("SQ-10", 24.0, 128, 64000, vision=True, backend="cuda")
        self.assertEqual(p["kv_offload"], "off")

    def test_other_backends_and_an_explicit_choice_are_not_touched(self):
        # HIP / SYCL have no host K/V; --kv-offload off is the person's choice
        self.assertEqual(F.compute("SQ-10", 15.9, 128, 64000, vision=True, backend="hip")["kv_offload"], "off")
        self.assertEqual(F.compute("SQ-10", 15.9, 128, 64000, vision=True, backend="cuda", kv_offload="off")["kv_offload"], "off")

    def test_a_small_k_v_keeps_no_headroom_rule(self):
        # 8K context: the K/V is far under 1 GB, nothing to move
        self.assertEqual(F.compute("SQ-10", 15.9, 128, 8192, vision=False, backend="cuda")["kv_offload"], "off")


if __name__ == "__main__":
    unittest.main()
