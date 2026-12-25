"""The app's Read pictures box off (ui_vision_enabled false) and `strata launch --vision ...` for Muse-Glimmer / DeepSeek-V4.1.

serve drops the picture reader at the start while ui_vision_enabled is false (serve/muse_kind.py, serve/dsv41_kind.py), but setup
and the launcher never changed that key and carry_over kept it. describe_config reported pictures from --mmproj, so the launcher
thought pictures were on and started a text-only engine. Now describe_config reports such a config as off, a setup run that
writes the picture reader (pictures asked for with --vision) drops the stale off, so the next launch matches instead of rerunning
setup, and a launch that does not choose pictures keeps the app's off instead of defaulting them on.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import setup as S
from strata_cli.launch import runner as R, settings as LS
from tests.terminal.launch_support import HW_24, Home, catalog

CASES = (("muse-glimmer", "strata-glimmer-ud-q4_k_xl.json", "--ctx"), ("deepseek41", "strata-dsv41-gsq-rco-iq1_s.json", "--max-context"))


class CarryOverTests(unittest.TestCase):
    def test_a_setup_run_with_the_reader_drops_the_apps_off(self) -> None:
        for arch, _, _ in CASES:
            old = {"arch": arch, "args": ["--model", "m.gguf"], "ui_vision_enabled": False, "ui_vision_chosen": True, "sampling": {"t": 1}}
            cfg = {"arch": arch, "args": ["--model", "m.gguf", "--mmproj", "mm.gguf", "--vision-mode", "cpu"]}
            kept = S.carry_over(old, cfg)
            self.assertNotIn("ui_vision_enabled", cfg, arch)
            self.assertNotIn("ui_vision_enabled", kept, arch)
            self.assertEqual((cfg["ui_vision_chosen"], cfg["sampling"]), (True, {"t": 1}))     # everything else the person had stays

    def test_without_the_reader_the_apps_off_stays(self) -> None:
        for arch, _, _ in CASES:
            cfg = {"arch": arch, "args": ["--model", "m.gguf", "--vision", "off"]}
            S.carry_over({"arch": arch, "args": [], "ui_vision_enabled": False}, cfg)
            self.assertIs(cfg["ui_vision_enabled"], False, arch)

    def test_other_families_are_unchanged(self) -> None:
        cfg = {"arch": "nemochonk", "args": ["--mmproj", "mm.gguf"]}
        S.carry_over({"arch": "nemochonk", "ui_vision_enabled": False}, cfg)
        self.assertIs(cfg["ui_vision_enabled"], False)


class DescribeConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        self.cat = catalog(HW_24)
        self.dir = Path(self.home.env["STRATA_INSTALL_DIR"])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.files = self.home.base / "m"
        self.files.mkdir(parents=True, exist_ok=True)

    def test_the_apps_off_reads_as_off_even_with_the_reader_in_args(self) -> None:
        for arch, name, ctx in CASES:
            model, mm = self.files / f"{arch}.gguf", self.files / f"mmproj-{arch}.gguf"
            for p in (model, mm):
                p.write_bytes(b"x")
            path = self.dir / name
            cfg = {"exe": "component:x", "arch": arch, "args": ["--model", str(model), ctx, "131072", "--mmproj", str(mm), "--vision-mode", "cpu"]}
            path.write_text(json.dumps({**cfg, "ui_vision_enabled": False}), encoding="utf-8")
            self.assertEqual(self.cat.strata.describe_config(path)["images"], "off", arch)


    def test_a_launch_that_does_not_choose_keeps_the_apps_off(self) -> None:
        for arch, name, ctx in CASES:
            fam, model = ("glimmer", "UD-Q4_K_XL") if arch == "muse-glimmer" else ("deepseek41", "GSQ-RCO-IQ1_S")
            path = self.dir / f"strata-{self.cat.tag_of(fam, model).lower()}.json"
            mm = self.files / f"mmproj-{arch}.gguf"
            mm.write_bytes(b"x")
            cfg = {"exe": "component:x", "arch": arch, "args": ["--model", "m.gguf", ctx, "131072", "--mmproj", str(mm), "--vision-mode", "cpu"]}
            for ui, want in ((False, True), (True, False), (None, False)):
                path.write_text(json.dumps({**cfg, **({} if ui is None else {"ui_vision_enabled": ui})}), encoding="utf-8")
                self.assertEqual(self.cat.app_pictures_off(fam, model), want, (arch, ui))
            path.write_text(json.dumps({**cfg, "ui_vision_enabled": False}), encoding="utf-8")
            r = R.Runner.__new__(R.Runner)
            r.s, r._catalog = LS.LaunchSettings(family=fam, model=model, context=131072), self.cat
            self.assertEqual(r.resolved_vision(), "off", arch)
            self.assertTrue(R.desc_matches(self.cat.strata.describe_config(path), r.s), arch)       # no setup rerun


if __name__ == "__main__":
    unittest.main()
