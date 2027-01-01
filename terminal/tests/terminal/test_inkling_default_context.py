"""Inkling-2-Mini's default context is 128K on EVERY machine, 8 GB cards included (owner, 2026-12-02: "128K always as a default they can change within the app or tui"). No smaller default per
kind of machine: where the K/V of 128K does not fit the card it goes to host RAM (as on the RTX 5070). The default steps down only when the load would truly fail (the K/V of one slot has nowhere
to go: not enough host RAM), with one honest line. Where 128K loads but part of the model streams from the SSD (a 16 GB Mac) it stays 128K and the line says what is slow.

A context the person names (--context, or saved in a preset) is never changed, and nothing that loaded and ran in 0.2.24 is refused: it is accepted when it fits, accepted with an honest line when it
loads slowly, refused with the number that would fit only when the engine could not start it at all.

The sizes come from the same planner everything else uses (strata_control/inkling_fit.py)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import inkling_family, inkling_fit as F
from tests.terminal.launch_support import HW_12, HW_24, Home, catalog

STEP_NOTE = "Context set to "


class TheDefaultIs128K(unittest.TestCase):
    def test_the_default_is_128k_everywhere_it_is_read(self):
        self.assertEqual(F.DEFAULT_CONTEXT, 131072)
        self.assertEqual(inkling_family.DEFAULT_CONTEXT, 131072)
        self.assertIn(F.DEFAULT_CONTEXT, F.CONTEXTS)

    def test_the_engine_default_is_128k_too(self):
        # `strata-inkling` with no --max-context (BackendOpts::max_ctx); the plan lowers it with a line when the card cannot hold it
        text = (TERMINAL.parent / "engine" / "src" / "inkling2" / "ink_backend.h").read_text(encoding="utf-8")
        self.assertRegex(text, r"int max_ctx = 131072;")

    def test_there_is_no_smaller_default_for_any_kind_of_machine(self):
        # the per-class table of an earlier draft is gone: one number, 128K
        self.assertFalse(hasattr(F, "DEFAULT_CONTEXT_BY_CLASS"))
        self.assertFalse(hasattr(F, "default_context_top"))


class EveryMachineThatLoads128KKeepsIt(unittest.TestCase):
    def _d(self, build, vram, ram, unified=False, backend="cuda"):
        return F.default_context(build, vram, ram, unified, backend=backend, desktop=not unified)

    def test_a_24_gb_card_with_sq20_gets_128k_and_no_line(self):
        d = self._d("SQ-20", 24.0 - 0.75, 64.0)
        self.assertEqual((d["context"], d["stepped"], d["slow"], d["note"]), (131072, False, False, None))

    def test_a_12_gb_card_with_sq15_gets_128k_and_no_line(self):
        d = self._d("SQ-15", 12.0 - 0.75, 64.0)
        self.assertEqual((d["context"], d["stepped"], d["note"]), (131072, False, None))

    def test_an_8_gb_card_gets_128k_with_16_or_32_gb_of_ram_and_the_k_v_goes_to_host_ram(self):
        for ram in (16.0, 32.0):
            d = self._d("SQ-10", 8.0 - 0.75, ram)
            self.assertEqual((d["context"], d["stepped"], d["note"]), (131072, False, None), ram)
            placed = F.place("SQ-10", 8.0 - 0.75, ram, False, 131072, False, backend="cuda", desktop=True)
            self.assertEqual(placed["ssd_gb"], 0.0)
            self.assertTrue(placed["kv_fits"])
            self.assertEqual(placed["kv_offload"], "on")           # the K/V is in host RAM (2.15 GB), not in the card

    def test_a_16_gb_mac_keeps_128k_and_says_what_is_slow(self):
        d = self._d("SQ-10", None, 16.0, True, "metal")
        self.assertEqual(d["context"], 131072)
        self.assertFalse(d["stepped"])
        self.assertTrue(d["slow"])
        self.assertIn("128K of context does not fit in this machine's memory for SQ-10", d["note"])
        self.assertIn("streams from the SSD", d["note"])
        self.assertRegex(d["note"], r"\d+K fits \(--context \d+k\)")

    def test_a_model_that_needs_the_ssd_at_every_size_is_not_blamed_on_the_context(self):
        d = self._d("SQ-20", 12.0 - 0.75, 12.0)
        self.assertEqual((d["context"], d["stepped"], d["slow"], d["note"]), (131072, False, False, None))

    def test_an_unknown_build_keeps_128k(self):
        d = F.default_context("no-such-build", 12.0, 32.0)
        self.assertEqual((d["context"], d["stepped"], d["note"]), (131072, False, None))


class AnEstimateNeverRefusesAStartThatRan(unittest.TestCase):
    def test_intel_and_amd_cards_keep_128k_and_are_never_refused(self):
        # Arc A750 8 GB started SQ-10 at 128K (K/V 4,256 MiB on the card): the plan's "does not fit" is an estimate there, not a reason to step down or refuse
        for backend in ("sycl", "hip"):
            d = F.default_context("SQ-15", 8.0 - 0.75, 62.0, False, backend=backend, desktop=True)
            self.assertEqual((d["context"], d["stepped"]), (131072, False), backend)
            c = F.context_check("SQ-15", 131072, 8.0 - 0.75, 62.0, False, backend=backend, desktop=True)
            self.assertFalse(c["refuse"], backend)


class OnlyALoadThatWouldTrulyFailStepsDown(unittest.TestCase):
    def test_an_8_gb_card_with_6_gb_of_ram_steps_down_with_one_honest_line(self):
        # the K/V of 128K fits neither the card nor RAM (the planner says kv_fits False): the engine could not start
        self.assertFalse(F.place("SQ-10", 8.0 - 0.75, 6.0, False, 131072, False, backend="cuda", desktop=True)["kv_fits"])
        d = F.default_context("SQ-10", 8.0 - 0.75, 6.0, False, backend="cuda", desktop=True)
        self.assertTrue(d["stepped"])
        self.assertLess(d["context"], 131072)
        self.assertIn(d["context"], F.CONTEXTS)
        self.assertTrue(d["note"].startswith(STEP_NOTE + f"{d['context'] // 1024}K because 128K cannot be loaded"))
        self.assertEqual(d["note"].count("\n"), 0)

    def test_the_step_is_the_largest_size_that_loads_and_the_next_one_up_does_not(self):
        d = F.default_context("SQ-10", 8.0 - 0.75, 6.0, False, backend="cuda", desktop=True)
        loads = lambda c: F.place("SQ-10", 8.0 - 0.75, 6.0, False, c, False, backend="cuda", desktop=True)["kv_fits"]
        self.assertTrue(loads(d["context"]))
        for c in [c for c in F.CONTEXTS if d["context"] < c <= 131072]:
            self.assertFalse(loads(c), c)


class ANamedOrSavedContextIsNeverChangedAndOnlyRefusedWhenItCannotLoad(unittest.TestCase):
    """Nothing that loaded and ran in 0.2.24 may be refused in 0.2.25: a named or saved context that fits is accepted, one that loads but streams from the SSD is accepted with an honest
    line, and only one the engine could not start at all (the K/V of one slot has nowhere to go) is refused, with the number that would fit."""

    def test_128k_on_a_16_gb_mac_loads_slowly_so_it_is_said_not_refused(self):
        c = F.context_check("SQ-10", 131072, None, 16.0, True, backend="metal")
        self.assertFalse(c["fits"])
        self.assertFalse(c["refuse"])
        self.assertIn("streams from the SSD", c["message"])
        self.assertIn(f"{c['fits_at'] // 1024}K fits (--context {c['fits_at'] // 1024}k)", c["message"])

    def test_the_number_that_fits_is_accepted_without_a_line(self):
        fits_at = F.context_check("SQ-10", 131072, None, 16.0, True, backend="metal")["fits_at"]
        c = F.context_check("SQ-10", fits_at, None, 16.0, True, backend="metal")
        self.assertTrue(c["fits"])
        self.assertFalse(c["refuse"])
        self.assertIsNone(c["message"])

    def test_a_context_the_engine_could_not_start_is_refused_with_the_number_that_fits(self):
        c = F.context_check("SQ-10", 131072, 8.0 - 0.75, 6.0, False, backend="cuda", desktop=True)
        self.assertTrue(c["refuse"])
        self.assertIn("128K of context", c["message"])
        if c["fits_at"]:
            self.assertIn(f"{c['fits_at'] // 1024}K", c["message"])
            self.assertTrue(F.place("SQ-10", 8.0 - 0.75, 6.0, False, c["fits_at"], False, backend="cuda", desktop=True)["kv_fits"])
        else:
            self.assertIn("cannot be loaded", c["message"])

    def test_a_model_that_needs_the_ssd_at_every_size_is_not_refused_for_its_context(self):
        c = F.context_check("SQ-20", 131072, 12.0 - 0.75, 12.0, False, backend="cuda", desktop=True)
        self.assertFalse(c["refuse"])
        self.assertIsNone(c["message"])
        self.assertIsNone(c["fits_at"])


class TheLaunchUsesTheSameRule(unittest.TestCase):
    MAC16 = {"ram_gb": 16.0, "mac": True, "os": "macOS", "disk_free_gb": 500.0, "cpu": {"avx2": True, "name": "Apple M2"},
             "gpus": [{"index": 0, "name": "Apple M2", "vram_gb": 16.0, "unified_gb": 16.0, "usable": True, "vendor": "apple"}]}
    SMALL = {"ram_gb": 6.0, "os": "Test OS", "disk_free_gb": 500.0, "cpu": {"avx2": True, "name": "test cpu"},
             "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 3070", "vram_gb": 8.0, "usable": True, "vendor": "nvidia"}]}

    def test_the_catalog_gives_a_16_gb_mac_128k_with_the_slow_line(self):
        with Home():
            cat = catalog(self.MAC16)
            dc = cat.inkling_context("SQ-10", self.MAC16)
            self.assertEqual((dc["context"], dc["stepped"], dc["slow"]), (131072, False, True))
            self.assertIn("streams from the SSD", dc["note"])
            self.assertEqual(cat.max_context("inkling-2-mini", "SQ-10", self.MAC16), 131072)

    def test_the_catalog_gives_a_24_gb_card_128k_and_no_line(self):
        with Home():
            cat = catalog(HW_24)
            self.assertEqual(cat.max_context("inkling-2-mini", "SQ-20", HW_24), 131072)
            self.assertIsNone(cat.inkling_context("SQ-20", HW_24)["note"])

    def test_launch_with_no_context_keeps_128k_on_a_mac_that_loads_it_slowly(self):
        from strata_cli.launch import cmd as C
        from strata_cli.launch import settings as S
        with Home():
            cat = catalog(self.MAC16)
            s, notes = C.apply_defaults(S.LaunchSettings(family="inkling-2-mini", model="SQ-10"), cat)
            self.assertEqual(s.context, 131072)
            self.assertEqual([n for n in notes if n.level == "error"], [])
            self.assertTrue(any(n.level == "warn" and "streams from the SSD" in n.text for n in notes))

    def test_launch_with_no_context_steps_down_only_when_the_load_would_fail(self):
        from strata_cli.launch import cmd as C
        from strata_cli.launch import settings as S
        with Home():
            cat = catalog(self.SMALL)
            s, notes = C.apply_defaults(S.LaunchSettings(family="inkling-2-mini", model="SQ-10"), cat)
            self.assertLess(s.context, 131072)
            self.assertEqual([n for n in notes if n.level == "error"], [])
            self.assertTrue(any(n.level == "warn" and n.text.startswith(STEP_NOTE) and "cannot be loaded" in n.text for n in notes))

    def test_a_named_context_that_loads_slowly_keeps_its_number_with_a_warning_and_no_error(self):
        from strata_cli.launch import cmd as C
        from strata_cli.launch import settings as S
        with Home():
            cat = catalog(self.MAC16)
            s, notes = C.apply_defaults(S.LaunchSettings(family="inkling-2-mini", model="SQ-10", context=131072), cat)
            self.assertEqual(s.context, 131072)                                   # never changed
            self.assertEqual([n for n in notes if n.level == "error"], [])        # it loads: not refused
            self.assertTrue(any(n.level == "warn" and "streams from the SSD" in n.text for n in notes))

    def test_a_saved_preset_that_loaded_in_0_2_24_still_loads(self):
        # regression: the SQ-15 preset with 128K on a 12 GB card with 64 GB of RAM (the experts' rest and the K/V in RAM) ran in 0.2.24 and must neither be changed nor refused
        from strata_cli.launch import cmd as C
        from strata_cli.launch import settings as S
        with Home():
            cat = catalog(HW_12)
            s, notes = C.apply_defaults(S.LaunchSettings(family="inkling-2-mini", model="SQ-15", context=131072, vision="on"), cat)
            self.assertEqual(s.context, 131072)
            self.assertEqual([n for n in notes if n.level == "error"], [])
            self.assertFalse(any("does not fit" in n.text for n in notes))

    def test_launch_refuses_a_named_context_the_engine_could_not_start_and_names_the_number(self):
        from strata_cli.launch import cmd as C
        from strata_cli.launch import settings as S
        with Home():
            cat = catalog(self.SMALL)
            self.assertTrue(cat.inkling_context("SQ-10", self.SMALL, 131072)["refuse"])     # 8 GB card, 6 GB of RAM: the K/V of 128K has nowhere to go
            _, notes = C.apply_defaults(S.LaunchSettings(family="inkling-2-mini", model="SQ-10", context=131072), cat)
            errors = [n for n in notes if n.level == "error"]
            self.assertEqual(len(errors), 1)
            self.assertIn("128K of context", errors[0].text)

    def test_family_only_launch_keeps_inkling_and_recommends_build(self):
        import argparse
        from strata_cli.launch import cmd as C
        hw8 = {"ram_gb": 32.0, "os": "Test OS", "disk_free_gb": 500.0, "cpu": {"avx2": True, "name": "test cpu"},
               "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4060 Laptop GPU", "vram_gb": 8.0, "usable": True, "vendor": "nvidia"}]}
        hw_mix = {"ram_gb": 64.0, "os": "Test OS", "disk_free_gb": 500.0, "cpu": {"avx2": True, "name": "test cpu"},
                  "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "vram_gb": 24.0, "usable": True, "vendor": "nvidia"},
                           {"index": 1, "name": "NVIDIA GeForce RTX 3070", "vram_gb": 8.0, "usable": True, "vendor": "nvidia"}]}
        hw_mix_low_ram = {"ram_gb": 6.0, "os": "Test OS", "disk_free_gb": 500.0, "cpu": {"avx2": True, "name": "test cpu"},
                          "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "vram_gb": 24.0, "usable": True, "vendor": "nvidia"},
                                   {"index": 1, "name": "NVIDIA GeForce RTX 3070", "vram_gb": 8.0, "usable": True, "vendor": "nvidia"}]}
        hw_uma = {"ram_gb": 24.0, "os": "Linux", "disk_free_gb": 500.0, "cpu": {"avx2": True, "name": "test cpu"},
                  "gpus": [{"index": 0, "name": "AMD Integrated UMA", "vram_gb": 24.0, "unified": True, "usable": True, "vendor": "amd"}]}
        hw_igpu = {"ram_gb": 64.0, "os": "Linux", "disk_free_gb": 500.0, "cpu": {"avx2": True, "name": "test cpu"},
                   "gpus": [{"index": 0, "name": "AMD Radeon 780M", "vram_gb": 4.0, "integrated": True, "usable": True, "vendor": "amd"}]}
        parser = argparse.ArgumentParser()
        C.add_parsers(parser.add_subparsers(dest="cmd"))
        with Home():
            for hw, argv, want in (
                (hw8, ["launch", "--family", "inkling-2-mini", "--plan"], ("inkling-2-mini", "SQ-10")),
                (HW_24, ["launch", "--family", "inkling-2-mini", "--plan"], ("inkling-2-mini", "SQ-20")),
                (self.MAC16, ["launch", "--family", "inkling-2-mini", "--plan"], ("inkling-2-mini", "SQ-10")),
                (hw_uma, ["launch", "--family", "inkling-2-mini", "--plan"], ("inkling-2-mini", "SQ-15")),
                (hw_igpu, ["launch", "--family", "inkling-2-mini", "--plan"], ("inkling-2-mini", "SQ-10")),
                (hw_mix, ["launch", "--family", "inkling-2-mini", "--gpu", "1", "--plan"], ("inkling-2-mini", "SQ-10")),
                (HW_24, ["launch", "--family", "inkling-2-mini", "--model", "SQ-10", "--plan"], ("inkling-2-mini", "SQ-10")),
            ):
                with self.subTest(argv=argv):
                    cat = catalog(hw)
                    args = parser.parse_args(argv)
                    s, _ = C.settings_from_args(args, cat)
                    s, _ = C.apply_defaults(s, cat)
                    self.assertEqual((s.family, s.model), want)

            # Selected smaller GPU on mixed setup also governs Inkling context sizing
            cat_mix = catalog(hw_mix_low_ram)
            args = parser.parse_args(["launch", "--family", "inkling-2-mini", "--gpu", "1", "--plan"])
            s, _ = C.settings_from_args(args, cat_mix)
            s, notes = C.apply_defaults(s, cat_mix)
            self.assertEqual((s.family, s.model), ("inkling-2-mini", "SQ-10"))
            self.assertLess(s.context, 131072)

            # Invalid or partially invalid --gpu selection reports an error and does not fall back to another family
            for bad_gpu in ("9", "0,9"):
                with self.subTest(bad_gpu=bad_gpu):
                    cat_bad = catalog(HW_24)
                    args = parser.parse_args(["launch", "--family", "inkling-2-mini", "--gpu", bad_gpu, "--plan"])
                    s, _ = C.settings_from_args(args, cat_bad)
                    s, notes = C.apply_defaults(s, cat_bad)
                    self.assertEqual(s.family, "inkling-2-mini")
                    self.assertIsNone(s.model)
                    self.assertTrue(any(n.level == "error" and "card 9" in n.text for n in notes))

            # unified_memory flag is honored identically by both build recommendation and inkling_context()
            hw_umem = {"ram_gb": 16.0, "os": "Linux", "disk_free_gb": 500.0, "cpu": {"avx2": True, "name": "test cpu"},
                       "gpus": [{"index": 0, "name": "UMA GPU", "vram_gb": 16.0, "unified_memory": True, "usable": True, "vendor": "amd"}]}
            cat_umem = catalog(hw_umem)
            args = parser.parse_args(["launch", "--family", "inkling-2-mini", "--plan"])
            s, _ = C.settings_from_args(args, cat_umem)
            s, notes = C.apply_defaults(s, cat_umem)
            self.assertEqual((s.family, s.model), ("inkling-2-mini", "SQ-10"))
            self.assertTrue(any(n.level == "warn" and "streams from the SSD" in n.text for n in notes))

            # Explicit --model-path is preserved without overwriting with generic recommendation
            cat_path = catalog(HW_24)
            args = parser.parse_args(["launch", "--family", "inkling-2-mini", "--model-path", "/tmp/custom-inkling.strata", "--plan"])
            s, _ = C.settings_from_args(args, cat_path)
            s, _ = C.apply_defaults(s, cat_path)
            self.assertEqual(s.family, "inkling-2-mini")
            self.assertEqual(Path(s.model_path).name, "custom-inkling.strata")

    def test_inkling_uses_main_memory_kind_and_only_dedicated_helper_vram(self):
        import argparse
        from unittest import mock
        from strata_cli.launch import cmd as C

        parser = argparse.ArgumentParser()
        C.add_parsers(parser.add_subparsers(dest="cmd"))
        with Home():
            for roles, unified, vram in (("0=helper,1=main", False, 24.0), ("0=main,1=helper", True, None)):
                for ram in (8.0, 16.0):
                    with self.subTest(roles=roles, ram=ram):
                        hw = {"ram_gb": ram, "os": "Linux", "disk_free_gb": 500.0, "cpu": {"avx2": True, "name": "test cpu"},
                              "gpus": [{"index": 0, "name": "AMD UMA", "vram_gb": 0.5, "unified_memory": True, "usable": True, "vendor": "amd"},
                                       {"index": 1, "name": "AMD discrete", "vram_gb": 24.0, "usable": True, "vendor": "amd"}]}
                        cat = catalog(hw)
                        args = parser.parse_args(["launch", "--family", "inkling-2-mini", "--gpu-roles", roles, "--plan"])
                        s, _ = C.settings_from_args(args, cat)
                        with mock.patch.object(F, "recommend", wraps=F.recommend) as rec, \
                                mock.patch.object(F, "default_context", wraps=F.default_context) as ctx:
                            s, _ = C.apply_defaults(s, cat)
                        self.assertEqual(rec.call_args_list[0].args[:3], (vram, ram, unified))
                        self.assertEqual(rec.call_args_list[0].kwargs["extra_vram_gib"], 0.0)
                        self.assertEqual(ctx.call_args_list[0].args[1:4], (None if unified else 23.25, ram, unified))
                        self.assertEqual(ctx.call_args_list[0].kwargs.get("extra_vram_gib", 0.0), 0.0)
                        if not unified:
                            self.assertEqual(s.model, "SQ-20")

    def test_family_only_inkling_honors_gpu_roles(self):
        import argparse
        from unittest import mock
        from strata_cli.launch import cmd as C
        from strata_control import inkling_fit
        hw_24_8_low = {"ram_gb": 6.0, "os": "Test OS", "disk_free_gb": 500.0, "cpu": {"avx2": True, "name": "test cpu"},
                       "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "vram_gb": 24.0, "usable": True, "vendor": "nvidia"},
                                {"index": 1, "name": "NVIDIA GeForce RTX 3070", "vram_gb": 8.0, "usable": True, "vendor": "nvidia"}]}
        hw_8_24 = {"ram_gb": 64.0, "os": "Test OS", "disk_free_gb": 500.0, "cpu": {"avx2": True, "name": "test cpu"},
                   "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 3070", "vram_gb": 8.0, "usable": True, "vendor": "nvidia"},
                            {"index": 1, "name": "NVIDIA GeForce RTX 4090", "vram_gb": 24.0, "usable": True, "vendor": "nvidia"}]}
        hw_uma_off_disc_main = {
            "ram_gb": 32.0, "os": "Linux", "disk_free_gb": 500.0, "cpu": {"avx2": True, "name": "test cpu"},
            "gpus": [{"index": 0, "name": "AMD UMA GPU", "vram_gb": 24.0, "unified_memory": True, "usable": True, "vendor": "amd"},
                     {"index": 1, "name": "AMD Radeon RX 7600", "vram_gb": 8.0, "usable": True, "vendor": "amd"}],
        }
        parser = argparse.ArgumentParser()
        C.add_parsers(parser.add_subparsers(dest="cmd"))
        with Home():
            # 1. GPU0 24 GB off, GPU1 8 GB main -> matches --gpu 1 (SQ-10 + stepped-down context on 6 GB RAM)
            cat1 = catalog(hw_24_8_low)
            args1 = parser.parse_args(["launch", "--family", "inkling-2-mini", "--gpu-roles", "0=off,1=main", "--plan"])
            s1, _ = C.settings_from_args(args1, cat1)
            s1, _ = C.apply_defaults(s1, cat1)
            self.assertEqual((s1.family, s1.model), ("inkling-2-mini", "SQ-10"))
            self.assertLess(s1.context, 131072)

            # 2. GPU0 8 GB helper, GPU1 24 GB main -> main VRAM 24.0, helper extra_vram_gib 8.0 (Main first, not helper)
            cat2 = catalog(hw_8_24)
            args2 = parser.parse_args(["launch", "--family", "inkling-2-mini", "--gpu-roles", "0=helper,1=main", "--plan"])
            s2, _ = C.settings_from_args(args2, cat2)
            with mock.patch.object(inkling_fit, "recommend", wraps=inkling_fit.recommend) as rec_spy:
                s2, _ = C.apply_defaults(s2, cat2)
            self.assertEqual((s2.family, s2.model), ("inkling-2-mini", "SQ-20"))
            self.assertEqual(rec_spy.call_args_list[0].args[0], 24.0)
            self.assertEqual(rec_spy.call_args_list[0].kwargs["extra_vram_gib"], 8.0)

            # 3. GPU0 UMA off, GPU1 discrete 8 GB main -> unified=False, main VRAM 8.0
            cat3 = catalog(hw_uma_off_disc_main)
            args3 = parser.parse_args(["launch", "--family", "inkling-2-mini", "--gpu-roles", "0=off,1=main", "--plan"])
            s3, _ = C.settings_from_args(args3, cat3)
            with mock.patch.object(inkling_fit, "recommend", wraps=inkling_fit.recommend) as rec_spy:
                s3, _ = C.apply_defaults(s3, cat3)
            self.assertEqual((s3.family, s3.model), ("inkling-2-mini", "SQ-10"))
            self.assertEqual(rec_spy.call_args_list[0].args[0], 8.0)
            self.assertFalse(rec_spy.call_args_list[0].args[2])

            # 4. Non-existent main index -> error notice, keeps inkling-2-mini without generic fallback
            cat4 = catalog(hw_8_24)
            args4 = parser.parse_args(["launch", "--family", "inkling-2-mini", "--gpu-roles", "0=off,9=main", "--plan"])
            s4, _ = C.settings_from_args(args4, cat4)
            s4, notes4 = C.apply_defaults(s4, cat4)
            self.assertEqual(s4.family, "inkling-2-mini")
            self.assertIsNone(s4.model)
            card9_errors = [n for n in notes4 if n.level == "error" and "card 9" in n.text]
            self.assertEqual(len(card9_errors), 1)

            # 5. All cards off (discrete) -> vram=0.0 (no fallback to 24 GB GPU), picks SQ-10 instead of SQ-20
            cat5 = catalog(hw_8_24)
            args5 = parser.parse_args(["launch", "--family", "inkling-2-mini", "--gpu-roles", "0=off,1=off", "--plan"])
            s5, _ = C.settings_from_args(args5, cat5)
            with mock.patch.object(inkling_fit, "recommend", wraps=inkling_fit.recommend) as rec_spy:
                s5, _ = C.apply_defaults(s5, cat5)
            self.assertEqual((s5.family, s5.model), ("inkling-2-mini", "SQ-10"))
            self.assertEqual(rec_spy.call_args_list[0].args[0], 0.0)
            self.assertEqual(rec_spy.call_args_list[0].kwargs["extra_vram_gib"], 0.0)

            # 6. Unusable card in active role -> error notice without fallback; off is allowed
            hw_unusable = {
                "ram_gb": 32,
                "gpus": [
                    {"index": 0, "name": "NVIDIA Tesla K80", "vendor": "nvidia", "vram_gb": 24, "usable": False},
                    {"index": 1, "name": "NVIDIA GeForce RTX 4060", "vendor": "nvidia", "vram_gb": 8, "usable": True},
                ],
            }
            cat6 = catalog(hw_unusable)
            args6_bad = parser.parse_args(["launch", "--family", "inkling-2-mini", "--gpu-roles", "0=helper,1=main", "--plan"])
            s6_bad, _ = C.settings_from_args(args6_bad, cat6)
            s6_bad, notes6_bad = C.apply_defaults(s6_bad, cat6)
            self.assertEqual(s6_bad.family, "inkling-2-mini")
            self.assertIsNone(s6_bad.model)
            self.assertTrue(any(n.level == "error" and "Card 0" in n.text for n in notes6_bad))
            args6_ok = parser.parse_args(["launch", "--family", "inkling-2-mini", "--gpu-roles", "0=off,1=main", "--plan"])
            s6_ok, _ = C.settings_from_args(args6_ok, cat6)
            s6_ok, notes6_ok = C.apply_defaults(s6_ok, cat6)
            self.assertEqual((s6_ok.family, s6_ok.model), ("inkling-2-mini", "SQ-10"))
            self.assertFalse(any(n.level == "error" for n in notes6_ok))

            # 7. Dual 8 GB + 6 GB RAM: 0=helper,1=main passes extra_vram_gib to inkling_context (131072 vs <131072 single card)
            hw_dual_8_low_ram = {
                "ram_gb": 6,
                "gpus": [
                    {"index": 0, "name": "NVIDIA GeForce RTX 4060", "vendor": "nvidia", "vram_gb": 8},
                    {"index": 1, "name": "NVIDIA GeForce RTX 4060", "vendor": "nvidia", "vram_gb": 8},
                ],
            }
            cat7 = catalog(hw_dual_8_low_ram)
            args7_pair = parser.parse_args(["launch", "--family", "inkling-2-mini", "--gpu-roles", "0=helper,1=main", "--plan"])
            s7_pair, _ = C.settings_from_args(args7_pair, cat7)
            s7_pair, _ = C.apply_defaults(s7_pair, cat7)
            self.assertEqual(s7_pair.context, 131072)
            args7_one = parser.parse_args(["launch", "--family", "inkling-2-mini", "--gpu-roles", "0=off,1=main", "--plan"])
            s7_one, _ = C.settings_from_args(args7_one, cat7)
            s7_one, _ = C.apply_defaults(s7_one, cat7)
            self.assertLess(s7_one.context, 131072)

            # 8. 24 GB helper + 8 GB main preserves Main order in inkling_context() instead of re-sorting by VRAM
            cat8 = catalog(hw_24_8_low)
            args8 = parser.parse_args(["launch", "--family", "inkling-2-mini", "--gpu-roles", "0=helper,1=main", "--plan"])
            s8, _ = C.settings_from_args(args8, cat8)
            with mock.patch.object(inkling_fit, "default_context", wraps=inkling_fit.default_context) as ctx_spy:
                s8, _ = C.apply_defaults(s8, cat8)
            self.assertEqual(ctx_spy.call_args_list[0].args[1], 7.25)
            self.assertEqual(ctx_spy.call_args_list[0].kwargs["extra_vram_gib"], 24.0)


if __name__ == "__main__":
    unittest.main()
