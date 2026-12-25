"""`strata launch` honours --kv and --vision for an installed Muse-Glimmer 1.5 run config.

Before: desc_matches skipped the memory-format check for the glimmer family and describe_config read pictures only from
--vision, while Muse-Glimmer carries its picture reader as --mmproj FILE. So `--kv fp16` or `--vision off` against an install
made with `--kv auto` and pictures on counted as "already installed with these choices", setup never ran again and the engine
started with the old arguments. Also, with pictures off, glimmer_fit.launch_plan still added the picture reader when its file
sat beside the model, so `--vision off` could not take effect even when setup did run.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from strata_cli.launch import runner as R, settings as S
from strata_control import glimmer_fit
from tests.terminal.launch_support import HW_24, Home, catalog


def glimmer(**kw) -> S.LaunchSettings:
    return S.LaunchSettings(family="glimmer", model="UD-Q4_K_XL", context=131072, **kw)


class GlimmerDescMatchesTests(unittest.TestCase):
    def test_another_kv_format_runs_setup_again(self) -> None:
        desc = {"context": 131072, "kv": "auto", "images": "off"}
        self.assertTrue(R.desc_matches(desc, glimmer()))
        self.assertTrue(R.desc_matches(desc, glimmer(kv="auto")))
        self.assertFalse(R.desc_matches(desc, glimmer(kv="fp16")))
        self.assertFalse(R.desc_matches(desc, glimmer(kv="q8_0")))
        self.assertTrue(R.desc_matches({**desc, "kv": "fp16"}, glimmer(kv="fp16")))
        self.assertTrue(R.desc_matches({**desc, "kv": "FP16"}, glimmer(kv="fp16")))

    def test_an_install_without_kv_counts_as_auto(self) -> None:
        desc = {"context": 131072, "images": "off"}
        self.assertTrue(R.desc_matches(desc, glimmer(kv="auto")))
        self.assertFalse(R.desc_matches(desc, glimmer(kv="fp16")))

    def test_a_format_setup_does_not_take_for_glimmer_is_not_compared(self) -> None:
        # setup_args passes --kv to setup for Muse-Glimmer only in its own formats; comparing another would rerun setup forever
        desc = {"context": 131072, "kv": "auto", "images": "off"}
        self.assertTrue(R.desc_matches(desc, glimmer(kv="int8")))


class GlimmerDescribeConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)

    def test_mmproj_counts_as_pictures_on(self) -> None:
        cat = catalog(HW_24)
        cfg_dir = Path(self.home.env["STRATA_INSTALL_DIR"])
        cfg_dir.mkdir(parents=True, exist_ok=True)
        m_dir = self.home.base / "m"
        m_dir.mkdir(parents=True, exist_ok=True)
        model = m_dir / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
        mmproj = m_dir / "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
        for p in (model, mmproj):
            p.write_bytes(b"x")
        cfg_path = cfg_dir / "strata-glimmer-ud-q4_k_xl.json"
        base = {"exe": "component:strata-glimmer", "arch": "muse-glimmer", "model_name": "glimmer-ud-q4_k_xl",
                "args": ["--model", str(model), "--ctx", "131072", "--parallel", "1", "--kv", "auto", "--gpus", "2"]}

        cfg_path.write_text(json.dumps(base), encoding="utf-8")
        desc = cat.strata.describe_config(cfg_path)
        self.assertEqual((desc["kv"], desc["images"]), ("auto", "off"))
        self.assertTrue(R.desc_matches(desc, glimmer(vision="off")))

        cfg_path.write_text(json.dumps({**base, "args": [*base["args"], "--mmproj", str(mmproj), "--vision-mode", "cpu"]}),
                            encoding="utf-8")
        desc = cat.strata.describe_config(cfg_path)
        self.assertEqual(desc["images"], "cpu")                    # the installed --vision-mode, so --vision gpu can tell it apart
        self.assertFalse(R.desc_matches(desc, glimmer(vision="off")))
        self.assertTrue(R.desc_matches(desc, glimmer(vision="on")))

        cfg_path.write_text(json.dumps({**base, "args": [*base["args"], "--mmproj", str(mmproj), "--vision-mode", "auto"]}),
                            encoding="utf-8")
        desc = cat.strata.describe_config(cfg_path)
        self.assertEqual(desc["images"], "on")                     # auto: on, device left to the engine
        self.assertTrue(R.desc_matches(desc, glimmer(vision="on")))
        self.assertFalse(R.desc_matches(desc, glimmer(vision="cpu")))

    def test_switching_the_picture_device_reruns_setup_and_then_matches(self) -> None:
        # an install made with --vision cpu, then `strata launch --vision gpu` (and back): the launcher must not skip setup,
        # and the run config setup then writes must match the new choice (no setup on every launch)
        cat = catalog(HW_24)
        cfg_dir = Path(self.home.env["STRATA_INSTALL_DIR"])
        cfg_dir.mkdir(parents=True, exist_ok=True)
        m_dir = self.home.base / "m"
        m_dir.mkdir(parents=True, exist_ok=True)
        model = m_dir / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
        mmproj = m_dir / "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
        for p in (model, mmproj):
            p.write_bytes(b"x")
        cfg_path = cfg_dir / "strata-glimmer-ud-q4_k_xl.json"

        def installed(device: str) -> dict:
            args = glimmer_fit.launch_plan(model, 24.0, 64.0, build="UD-Q4_K_XL", mmproj_path=mmproj, vision_mode=device)
            self.assertEqual(args[args.index("--vision-mode") + 1], device)
            cfg_path.write_text(json.dumps({"exe": "component:strata-glimmer", "arch": "muse-glimmer",
                                            "model_name": "glimmer-ud-q4_k_xl", "args": args}), encoding="utf-8")
            return cat.strata.describe_config(cfg_path)

        for have, want in (("cpu", "gpu"), ("gpu", "cpu")):
            self.assertFalse(R.desc_matches(installed(have), glimmer(vision=want)), f"{have} -> {want} must run setup")
            self.assertTrue(R.desc_matches(installed(want), glimmer(vision=want)), f"{want} after setup must match")


class GlimmerLaunchPlanVisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        m_dir = self.home.base / "m"
        m_dir.mkdir(parents=True, exist_ok=True)
        self.model = m_dir / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
        self.mmproj = m_dir / "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
        for p in (self.model, self.mmproj):
            p.write_bytes(b"x")

    def test_pictures_off_leaves_out_the_reader_beside_the_model(self) -> None:
        # setup passes mmproj_path=None for --vision no; the sidecar beside the model must not come back (else "images" stays on
        # and every `strata launch --vision off` reruns setup)
        args = glimmer_fit.launch_plan(self.model, 24.0, 64.0, build="UD-Q4_K_XL", mmproj_path=None, vision=False)
        self.assertNotIn("--mmproj", args)
        self.assertNotIn("--vision-mode", args)

    def test_pictures_on_still_finds_the_reader_beside_the_model(self) -> None:
        args = glimmer_fit.launch_plan(self.model, 24.0, 64.0, build="UD-Q4_K_XL", mmproj_path=None)
        self.assertEqual(args[args.index("--mmproj") + 1], str(self.mmproj))


if __name__ == "__main__":
    unittest.main()
