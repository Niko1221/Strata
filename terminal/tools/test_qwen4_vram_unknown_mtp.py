"""0.2.32: a discrete NVIDIA / AMD card whose memory could not be read no longer turns the draft layer (MTP) off under Drafting Auto in silence: Auto keeps it
(qwen4_fit.mtp_auto_on) and setup says so in one line (qwen4_fit.VRAM_UNKNOWN_MTP_LINE); the Load-time repair (qwen4_mtp_repair.needed) asks for it there too.
A known card under 6 GB, Intel Arc's own rule, a unified pool and the cards / builds Auto leaves plain are unchanged.

    python -m pytest tools/test_qwen4_vram_unknown_mtp.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from strata_control import qwen4_family as F, qwen4_fit, qwen4_mtp_repair as Q  # noqa: E402


class AutoRule(unittest.TestCase):
    def test_unknown_memory_on_cuda_and_hip_keeps_the_draft_layer(self):
        for be in ("cuda", "hip"):
            for vram in (None, 0, 0.0):
                self.assertTrue(qwen4_fit.mtp_auto_on(vram, False, "Compact", None, be), (be, vram))
            self.assertFalse(qwen4_fit.mtp_auto_on(4.0, False, "Compact", None, be), be)          # a card known to be small: off, as before
            self.assertTrue(qwen4_fit.mtp_auto_on(24.0, False, "Compact", None, be), be)               # (12 GB on hip: Compact spills, plain under Auto: test_qwen4_hip_spill_plain.py)

    def test_the_other_rules_are_unchanged(self):
        self.assertFalse(qwen4_fit.mtp_auto_on(None))                                      # no backend named: as before
        self.assertFalse(qwen4_fit.mtp_auto_on(None, False, "Compact", None, "sycl"))      # Intel Arc's own rule
        self.assertTrue(qwen4_fit.mtp_auto_on(None, True, "Compact", None, "hip"))         # a unified pool
        self.assertFalse(qwen4_fit.mtp_auto_on(16.0, False, "Ultra", None, "cuda"))        # Ultra on a CUDA card it does not fit: plain (measured, 4d2338ae0e)

    def test_the_line(self):
        self.assertEqual(qwen4_fit.VRAM_UNKNOWN_MTP_LINE,
                         "Graphics memory could not be read; the draft layer (MTP) stays on (Drafting Auto). Choose Drafting Off if this card has under 6 GB.")
        src = (HERE.parent / "setup.py").read_text(encoding="utf-8")
        self.assertIn('elif mtp_mode == "auto" and sidecar_path is None and not unified and not vram_gib and str(backend or "").lower() in ("cuda", "hip"):', src)
        self.assertIn('say("  " + qwen4_fit.VRAM_UNKNOWN_MTP_LINE)', src)


class LoadRepair(unittest.TestCase):
    def test_the_repair_is_asked_with_unknown_memory_on_amd(self):
        with tempfile.TemporaryDirectory() as d:
            tier = Path(d) / "models" / F.FAMILY / "Qwen4-35B-A3B-Compact.strata"
            tier.parent.mkdir(parents=True)
            tier.write_bytes(b"t")
            amd = {"exe": "component:strata-q4-lite/strata-q4-lite", "backend": "hip", "model_name": F.model_key("Compact"), "args": ["--model", str(tier)]}
            self.assertTrue(Q.needed(amd, vram_gib=None))
            self.assertFalse(Q.needed(amd, vram_gib=4.0))
            self.assertFalse(Q.needed({**amd, "backend": "sycl"}, vram_gib=None))


if __name__ == "__main__":
    unittest.main()
