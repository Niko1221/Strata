"""Round 4 (Q4-METAL2, real Mac): `strata launch --mtp on` / `--drafting mtp` on an INSTALLED Mac UD-Q4_K_XL without the Metal draft layer said "already installed with these choices" and fetched nothing.
runner.layer_back now says yes for exactly that case (a UD GGUF build on any backend, the layer named, none for that backend), so setup runs again with --mtp on; Auto, Off, a whole layer and the tiers are untouched."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_cli.launch import runner
from strata_cli.launch import settings as S
from strata_cli.launch.runner import Runner
from strata_control import qwen4_family as F
from tests.terminal.launch_support import HW_12, Home, catalog


def make(**settings):
    return Runner(S.LaunchSettings(family="qwen4-35b-a3b", model="UD-Q4_K_XL", **settings), catalog=catalog(HW_12), emit=lambda e: None)


def cfg_of(backend="metal", model="qwen4-35b-a3b-ud-q4_k_xl", **extra):
    return {"model_name": model, "backend": backend, "arch": F.ARCH, **extra}


def layer_back(settings: dict, cfg: dict) -> bool:
    with Home():
        r = make(**settings)
        with mock.patch.object(runner, "read_config", return_value=cfg):
            return r.layer_back(Path("cfg.json"))


class NamedLayerOnAnInstalledMacUd(unittest.TestCase):
    def test_a_named_layer_with_no_key_runs_setup_again(self):
        for settings in ({"mtp": "on"}, {"drafting": "mtp"}, {"drafting": "on"}):
            with self.subTest(settings=settings):
                self.assertTrue(layer_back(settings, cfg_of()))

    def test_a_key_whose_files_are_gone_runs_setup_again_and_a_whole_layer_does_not(self):
        with tempfile.TemporaryDirectory() as d:
            rt = Path(d) / "mtp" / "rt"
            rt.mkdir(parents=True)
            cfg = cfg_of(**{F.MTP_CONFIG_KEY: str(rt), F.MTP_MODE_KEY: "auto"})
            self.assertTrue(layer_back({"mtp": "on"}, cfg))                                  # mtp-q2_0.gguf beside rt is missing
            (rt.parent / F.METAL_MTP_GGUF).write_bytes(b"g")
            self.assertFalse(layer_back({"mtp": "on"}, cfg))                                 # whole: "already installed with these choices" is true
            (rt.parent / F.METAL_MTP_SOURCE_FILE).write_text(str(Path(d) / "gone" / "MTP.strata"), encoding="utf-8")
            self.assertTrue(layer_back({"mtp": "on"}, cfg))                                  # the recorded MTP.strata is gone

    def test_auto_and_off_never_ask_for_the_layer(self):
        for settings in ({}, {"drafting": "auto"}, {"mtp": "off"}, {"drafting": "off"}):
            with self.subTest(settings=settings):
                self.assertFalse(layer_back(settings, cfg_of()))

    def test_the_tiers_are_unchanged(self):
        for backend in ("metal", "cuda", "hip"):
            for settings in ({"mtp": "on"}, {"drafting": "mtp"}):
                with self.subTest(backend=backend, settings=settings):
                    self.assertFalse(layer_back(settings, cfg_of(backend=backend, model="qwen4-35b-a3b-compact")))

    def test_setup_is_told_to_make_the_layer(self):
        for backend in ("metal", "cuda"):
            with self.subTest(backend=backend), Home():
                r = make(drafting="mtp")
                with mock.patch.object(runner, "read_config", return_value=cfg_of(backend=backend)), mock.patch.object(r.catalog, "installed_config", return_value=Path("cfg.json")):
                    args = r.setup_args()
                self.assertEqual(args[args.index("--mtp") + 1], "on")


class CudaUd(unittest.TestCase):
    """The owner's edge case on every platform: an installed UD build on CUDA / HIP, the layer named, mtp-rt missing -> setup runs with --mtp on; present -> no setup; Auto -> no fetch."""

    def test_named_with_the_layer_missing_runs_setup_with_mtp_on(self):
        for backend in ("cuda", "hip"):
            for settings in ({"mtp": "on"}, {"drafting": "mtp"}, {"drafting": "on"}):
                with self.subTest(backend=backend, settings=settings):
                    self.assertTrue(layer_back(settings, cfg_of(backend=backend)))                       # no key at all
        with tempfile.TemporaryDirectory() as d:
            rt = Path(d) / "mtp-rt"
            rt.mkdir()
            cfg = cfg_of(backend="cuda", **{F.MTP_CONFIG_KEY: str(rt), F.MTP_MODE_KEY: "auto"})
            self.assertTrue(layer_back({"mtp": "on"}, cfg))                                          # mtp-rt there, dense.bin gone

    def test_named_with_the_layer_present_runs_no_setup(self):
        with tempfile.TemporaryDirectory() as d:
            rt = Path(d) / "mtp-rt"
            rt.mkdir()
            (rt / "dense.bin").write_bytes(b"rt")
            cfg = cfg_of(backend="cuda", **{F.MTP_CONFIG_KEY: str(rt), F.MTP_MODE_KEY: "auto"})
            for settings in ({"mtp": "on"}, {"drafting": "mtp"}):
                self.assertFalse(layer_back(settings, cfg))
            with Home():
                r = make(drafting="mtp")
                with mock.patch.object(runner, "read_config", return_value=cfg), mock.patch.object(r.catalog, "installed_config", return_value=Path("cfg.json")):
                    self.assertNotIn("--mtp", r.setup_args())

    def test_auto_and_off_with_the_layer_missing_fetch_nothing(self):
        for backend in ("cuda", "hip"):
            for settings in ({}, {"drafting": "auto"}, {"mtp": "off"}, {"drafting": "off"}):
                with self.subTest(backend=backend, settings=settings):
                    self.assertFalse(layer_back(settings, cfg_of(backend=backend)))


if __name__ == "__main__":
    unittest.main()
