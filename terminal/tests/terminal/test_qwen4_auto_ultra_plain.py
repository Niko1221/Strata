"""Qwen4 Ultra with MTP: Auto starts it plain on a CUDA card that cannot hold the whole build (qwen4_fit.MTP_AUTO_OFF_BUILDS), and nowhere else.

The Control's own fit number decides (qwen4_fit.vram_need_gib of Ultra at 128K, int8 K/V, with the drafter: about 29 GiB): a 24 GB card (4090, 3090), a 16 GB, a 12 GB card are below it, a 32 GB card is not.
Drafting MTP chosen by name always starts the drafter; Compact, Balanced and the other backends are what they were.
"""

from __future__ import annotations

import unittest

from strata_control import drafting, qwen4_fit


def cfg(name, mode="auto", **extra):
    c = {"model_name": name, "backend": "cuda", "drafting": mode, "qwen4_mtp": "/m/Qwen4-35B-A3B-MTP.strata",
         "args": ["--model", f"/m/{name}.strata", "--max-ctx", "131072", "--kv", "int8", "--mtp", "/m/Qwen4-35B-A3B-MTP.strata", "--spec", "2"]}
    c.update(extra)
    return c


class FitNumber(unittest.TestCase):
    def test_the_table_names_ultra_only(self):
        self.assertEqual(list(qwen4_fit.MTP_AUTO_OFF_BUILDS), ["Ultra"])

    def test_ultra_is_off_on_the_cards_that_do_not_hold_it_on_cuda(self):
        for gib in (11.9, 15.9, 23.5, 28.9):
            self.assertFalse(qwen4_fit.mtp_auto_on(gib, False, "Ultra", "NVIDIA GeForce RTX 4090", "cuda"), gib)
            self.assertEqual(qwen4_fit.mtp_mode_resolved("auto", gib, False, "Ultra", "RTX 4090", "cuda"), "off")

    def test_ultra_stays_on_where_the_card_holds_the_build(self):
        need = qwen4_fit.vram_need_gib("Ultra", qwen4_fit.DEFAULT_CONTEXT, mtp=True, kv="int8")
        self.assertTrue(28.5 < need < 30.0, need)
        for gib in (31.8, 48.0, 96.0):
            self.assertTrue(qwen4_fit.mtp_auto_on(gib, False, "Ultra", "NVIDIA GeForce RTX 5090", "cuda"), gib)

    def test_the_other_builds_and_backends_are_unchanged(self):
        for build in ("Compact", "Balanced", "UD-Q4_K_XL"):
            for gib in (12.0, 16.0, 24.0):
                self.assertTrue(qwen4_fit.mtp_auto_on(gib, False, build, "NVIDIA GeForce RTX 4090", "cuda"), (build, gib))
        for backend in (None, "metal"):
            self.assertTrue(qwen4_fit.mtp_auto_on(24.0, False, "Ultra", "AMD Radeon", backend), backend)
        self.assertFalse(qwen4_fit.mtp_auto_on(24.0, False, "Ultra", "AMD Radeon", "hip"))      # AMD has its own rule for a spilled tier (test_qwen4_hip_spill_plain.py)
        self.assertFalse(qwen4_fit.mtp_auto_on(24.0, False, "Ultra", "Intel Arc", "sycl"))        # Intel Arc has its own rule: Ultra is plain on Auto (tools/test_qwen4_intel_auto.py)
        self.assertTrue(qwen4_fit.mtp_auto_on(None, True, "Ultra", "Apple M4", "cuda"))      # a unified pool is on, as before

    def test_the_words_of_the_person_win(self):
        self.assertEqual(qwen4_fit.mtp_mode_resolved("on", 12.0, False, "Ultra", "RTX 3060", "cuda"), "on")
        self.assertEqual(qwen4_fit.mtp_mode_resolved("off", 48.0, False, "Ultra", "RTX 6000", "cuda"), "off")

    def test_the_note_says_which_build_and_why(self):
        note = qwen4_fit.mtp_auto_note(24.0, "RTX 4090", "Ultra", "cuda")
        self.assertIn("Ultra", note)
        self.assertIn("--mtp on", note)

    def test_the_install_names_leave_the_sidecar_out_of_the_download_where_auto_is_off(self):
        small = qwen4_fit.strata_install_names("Ultra", backend="cuda", vram_gib=24.0, ram_gib=64.0, card_name="RTX 4090")
        big = qwen4_fit.strata_install_names("Ultra", backend="cuda", vram_gib=32.0, ram_gib=64.0, card_name="RTX 5090")
        self.assertFalse(any("MTP" in n for n in small), small)
        self.assertTrue(any("MTP" in n for n in big), big)
        named = qwen4_fit.strata_install_names("Ultra", backend="cuda", vram_gib=24.0, ram_gib=64.0, mtp_mode="on", card_name="RTX 4090")
        self.assertTrue(any("MTP" in n for n in named), named)


class StartDecision(unittest.TestCase):
    def test_auto_starts_ultra_plain_on_a_24_gb_card(self):
        c = cfg("Qwen4-35B-A3B-Ultra")
        d = drafting.apply(c, backend="cuda", vram_mib=24564.0)
        self.assertEqual(d.drafter, "off")
        self.assertEqual(d.note, drafting.QWEN4_PLAIN)
        self.assertIs(c["mtp"], False)
        self.assertNotIn("--mtp", c["args"])          # (--spec 2 stays: it is the engine's own default and a plain start needs no more)

    def test_the_engine_argv_of_that_start_has_no_drafter_and_the_named_one_has(self):
        import tempfile
        from pathlib import Path
        from unittest import mock
        from serve import qwen4_kind
        from strata_control import qwen4_family
        with tempfile.TemporaryDirectory() as d:
            side = Path(d) / "Qwen4-35B-A3B-MTP.strata"
            side.write_bytes(b"x")
            for mode, want in (("auto", False), ("mtp", True)):
                c = cfg("Qwen4-35B-A3B-Ultra", mode, qwen4_mtp=str(side))
                c["args"] = [a for a in c["args"] if a not in ("--mtp", "/m/Qwen4-35B-A3B-MTP.strata", "--spec", "2")]
                drafting.apply(c, backend="cuda", vram_mib=24564.0)
                with mock.patch.object(qwen4_family, "vram_reserve_args", lambda *a, **k: []):
                    argv = qwen4_kind.strata_engine_args(c, announce=False)
                self.assertEqual("--mtp" in argv, want, mode)

    def test_drafting_mtp_by_name_still_starts_the_drafter(self):
        c = cfg("Qwen4-35B-A3B-Ultra", "mtp")
        d = drafting.apply(c, backend="cuda", vram_mib=24564.0)
        self.assertEqual(d.drafter, "mtp")
        self.assertIn("--mtp", c["args"])
        self.assertIsNone(c.get("mtp"))

    def test_a_32_gb_card_keeps_the_drafter(self):
        c = cfg("Qwen4-35B-A3B-Ultra")
        d = drafting.apply(c, backend="cuda", vram_mib=32607.0)
        self.assertEqual(d.drafter, "mtp")
        self.assertIn("--mtp", c["args"])

    def test_an_unknown_card_and_another_backend_keep_the_drafter(self):
        c = cfg("Qwen4-35B-A3B-Ultra")
        self.assertEqual(drafting.apply(c, backend="cuda", vram_mib=None).drafter, "mtp")
        c = cfg("Qwen4-35B-A3B-Ultra")
        self.assertEqual(drafting.apply(c, backend="hip", vram_mib=32607.0).drafter, "mtp")       # (a spilled tier on AMD: test_qwen4_hip_spill_plain.py)

    def test_compact_and_balanced_keep_the_drafter_on_small_cards(self):
        for name in ("Qwen4-35B-A3B-Compact", "Qwen4-35B-A3B-Balanced"):
            c = cfg(name)
            self.assertEqual(drafting.apply(c, backend="cuda", vram_mib=12288.0).drafter, "mtp", name)
            self.assertIn("--mtp", c["args"])


if __name__ == "__main__":
    unittest.main()
