"""NemoChonk on a Mac (backend metal, macos-arm64): the Metal engine is FROZEN at nc/metal 0048114509: `strata-nemochonk-metal --serve --model PACK --ctx N` speaking serve's line protocol (no HTTP --port,
no pictures, no logprobs, no DMTP5 in --serve), one unified-memory pool.  The launcher, setup, the run config and the strata_mcp rows must say and write exactly that; the shipped-backend switch stays off
for macos-arm64 by default (rc0235 flips it) and a developer's override turns it on."""

from __future__ import annotations

from nemochonk_sparse import make_sparse      # a fake pack is a sparse file: truncate() on NTFS writes the zeros (47 GiB)
import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup as strata_setup
from strata_cli.launch import runner as R, settings as S
from strata_control import nemochonk_family as F
from strata_control import nemochonk_fit as N

#: the options nc_engine.mm main() parses (nc/metal 0048114509, lines 1842-1864); the test keeps ENGINE flags a subset of them
METAL_PARSES = {"--version", "--model", "--metallib", "--prompts", "--out", "--gen", "--ctx", "--all-logits", "--trace", "--max-blocks", "--bench", "--bench-m", "--gemm-min", "--fuse-max", "--no-mps",
                "--no-pipe", "--serve", "--eos", "--golden-in", "--golden-out", "--no-mpp", "--spec-pack", "--draft-k"}


def ns(**kw):
    base = dict(yes=True, build=False, model=None, gguf_dir=None, models_dir=None, backend=None, context=None, vision=None, kv=None, tier=None, mtp=None, effort=None, parallel=None,
                rope_scaling=None, rope_scale=None, resident_budget_gib=None, low_ram=None, vram_budget_gib=None, cpu_coexec=None, host=None, api_key=None, browser=None, gpu=None, gpus=None,
                custom_label=None, data_dir=None, port=None, family=None)
    base.update(kw)
    return argparse.Namespace(**base)


class Plan(unittest.TestCase):
    def test_a_mac_start_is_model_and_context_only(self):
        for gb in (64.0, 128.0):
            for build in ("Ultra", "Compact"):
                p = N.launch_plan(build, [], gb, backend="metal", ctx=65536, vision=True, dmtp5="on", kv="q8_0", tier="C")
                self.assertEqual(p["args"], ["--ctx", "65536"], (gb, build))
                for flag in ("--mtp", "--mtp-dir", "--mmproj", "--kv", "--elastic", "--gpus", "--gpu-ids", "--promote", "--tier", "--max-running", "--port"):
                    self.assertNotIn(flag, p["args"])
                self.assertEqual((p["dmtp5"], p["vision"], p["vision_device"], p["mtp"]), (False, False, None, False))
                self.assertEqual(p["vision_words"], F.METAL_NO_PICTURES_WORDS)
                self.assertTrue(p["unified"])
                self.assertEqual(p["mode"], "metal_unified")

    def test_unified_memory_is_one_pool(self):
        self.assertEqual(N.launch_plan("Ultra", [], 128.0, backend="metal")["tier"], "vram")          # the free memory less the reserve holds the 47 GiB pack and its cache
        small = N.launch_plan("Ultra", [], 48.0, backend="metal")                                     # 48 GB: the free memory less the reserve is under the pack: a few GiB of experts are read from the SSD
        self.assertEqual(small["tier"], "nvme")
        self.assertGreater(small["ssd_gib"], 0)
        self.assertEqual(N.launch_plan("Compact", [], 64.0, backend="metal")["tier"], "vram")
        self.assertEqual(N.plan("Compact", [], 64.0, backend="metal", vision=True, dmtp5="on")["dmtp5"], False)

    def test_the_flags_are_the_metal_programs(self):
        for flag in N.METAL_ENGINE_FLAGS.values():
            self.assertIn(flag, METAL_PARSES)
        self.assertEqual(F.METAL_EXE, "strata-nemochonk-metal")
        self.assertTrue(F.METAL_EXE.startswith("strata-nemochonk"))                 # shape_engine's `--version` check: the first word starts with strata-nemochonk

    def test_the_shipped_switch_is_on_for_the_mac_in_0_2_35(self):
        self.assertTrue(F.backend_shipped("metal", "darwin", "arm64", {}))
        self.assertTrue(F.backend_shipped("metal", "darwin", "arm64", {F.BACKENDS_ENV: "metal"}))
        self.assertTrue(F.backend_shipped("metal", "darwin", "arm64", {F.BACKENDS_ENV: "all"}))


class Adopt(unittest.TestCase):
    def test_adopting_files_on_a_mac_writes_model_and_context_only(self):
        from strata_cli.launch import adopt
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for n in (F.MODEL_FILES["Compact"], F.DMTP5_FILE, F.VISION_FILE):
                make_sparse(d / n, F.FILES[n][0])
            (d / "tokenizer").mkdir()
            for n in F.TOKENIZER_NEEDED:
                (d / "tokenizer" / n).write_text("{}", encoding="utf-8")
            cfg, problems = adopt.plan(family="nemochonk", model="Compact", model_dir=d, data_dir=d / "data", src=d, context=65536, kv=None, model_name="nemochonk-compact", family_def={},
                                       log=d / "x.log", backend="metal", vram_gb=0.0, ram_gb=64.0, drafting="on")
            self.assertEqual(problems, [])
            self.assertEqual(cfg["args"], ["--model", str(d / F.MODEL_FILES["Compact"]), "--ctx", "65536"])
            self.assertEqual(cfg["backend"], "metal")
            for key in (F.VISION_CONFIG_KEY, F.DMTP5_CONFIG_KEY, F.VISION_DEVICE_KEY, F.VISION_RAM_KEY):
                self.assertNotIn(key, cfg)


class Launcher(unittest.TestCase):
    CFG = {"exe": "component:strata-nemochonk", "arch": "nemochonk", "backend": "metal", "model_name": "nemochonk-compact",
           "args": ["--model", "/Users/x/NemoChonk-Nano-95B-A7B-Compact.strata", "--ctx", "131072"]}

    def test_choices_on_a_mac_touch_only_the_context(self):
        out = R.apply_choices({**self.CFG, F.VISION_CONFIG_KEY: "/m/V", F.DMTP5_CONFIG_KEY: "/m/D", "args": [*self.CFG["args"], "--mtp", "1", "--mmproj", "/m/V", "--kv", "q8_0"]},
                              S.LaunchSettings(family="nemochonk", context=32768, kv="q4_0", vision="on", mtp="on", tier="C"))
        self.assertEqual(out["args"], ["--model", "/Users/x/NemoChonk-Nano-95B-A7B-Compact.strata", "--ctx", "32768"])
        for key in (F.VISION_CONFIG_KEY, F.DMTP5_CONFIG_KEY, F.VISION_DEVICE_KEY, F.VISION_RAM_KEY):
            self.assertNotIn(key, out)

    def test_the_picture_choice_resolves_to_off_on_a_mac(self):
        r = object.__new__(R.Runner)
        r.s = S.LaunchSettings(family="nemochonk", vision="on")
        with mock.patch.object(R.Runner, "nemochonk_on_mac", return_value=True):
            self.assertEqual(r.resolved_vision(), "off")
            self.assertEqual(r.vision_word(), "no")

    def test_the_notices_say_what_the_mac_does_not_do_yet(self):
        s = S.LaunchSettings(family="nemochonk", model="Compact", vision="on", mtp="on")
        text = " | ".join(n.text for n in S.check_nemochonk(s, vram_gb=None, ram_gb=64.0, unified=True, vendor="apple", cards=[]))
        self.assertIn("Pictures are not on the Mac yet", text)
        self.assertIn("Drafting is not on the Mac yet", text)
        self.assertIn("no engine for a Mac", text)                                         # and the switch is off for macos-arm64 until rc0235


class Install(unittest.TestCase):
    def run_install(self, a, home_dir):
        engine_dir = home_dir / "engine-nemochonk"
        engine_dir.mkdir(exist_ok=True)
        exe = engine_dir / F.METAL_EXE
        exe.write_bytes(b"stub")
        gpu = {"index": 0, "name": "Apple M4 Max", "vendor": "apple", "vram_gb": 0.0, "unified_gb": 64.0, "uma": True, "count": 1}
        with mock.patch.object(strata_setup, "home", return_value=home_dir), mock.patch.object(strata_setup, "pip_install"), \
                mock.patch.object(strata_setup, "nemochonk_backend", return_value="metal"), \
                mock.patch.object(strata_setup, "engine_step", return_value=(None, engine_dir, {"version": "1", "component": "strata-nemochonk"}, [], gpu, "none")), \
                mock.patch.object(strata_setup, "engine_exe", return_value=str(exe)), mock.patch.object(strata_setup, "data_folder_for", return_value=(home_dir / "data", False)), \
                mock.patch.object(strata_setup, "free_gb", return_value=900.0), mock.patch.object(strata_setup, "hy4_pc", return_value=(None, 64.0, True)), \
                mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True), \
                mock.patch.object(strata_setup, "download", side_effect=AssertionError("a Mac start downloads no Vision or DMTP5 shard")), \
                mock.patch("builtins.input", side_effect=AssertionError("no input with --yes")):
            return strata_setup.install_nemochonk(a, F.FAMILY, gpu, False, [], None, [], 8080, 64.0, None)

    def prepare(self, home_dir):
        folder = home_dir / "models" / F.FAMILY
        (folder / "tokenizer").mkdir(parents=True)
        make_sparse(folder / F.MODEL_FILES["Compact"], F.FILES[F.MODEL_FILES["Compact"]][0])
        for n in F.TOKENIZER_NEEDED:
            (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
        return folder

    def test_off_by_default_until_the_switch_is_flipped(self):
        with tempfile.TemporaryDirectory(prefix="strata-nemo-mac-") as td, mock.patch.dict(os.environ, {}, clear=False) as env:
            env.pop(F.BACKENDS_ENV, None)
            home_dir = Path(td)
            self.prepare(home_dir)
            with mock.patch.object(F, "platform_key", return_value="macos-arm64"), self.assertRaises(SystemExit):
                self.run_install(ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="yes", mtp="on"), home_dir)

    def test_the_run_config_of_a_mac(self):
        with tempfile.TemporaryDirectory(prefix="strata-nemo-mac-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "metal"}):
            home_dir = Path(td)
            folder = self.prepare(home_dir)
            a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="yes", mtp="on")
            self.assertEqual(self.run_install(a, home_dir), 0)
            cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["args"], ["--model", str(folder / F.MODEL_FILES["Compact"]), "--ctx", "65536"])
            self.assertEqual((cfg["arch"], cfg["backend"], cfg["model_name"]), ("nemochonk", "metal", "nemochonk-compact"))
            self.assertTrue(cfg["exe"].endswith(F.METAL_EXE))
            for key in (F.VISION_CONFIG_KEY, F.DMTP5_CONFIG_KEY, F.VISION_DEVICE_KEY, F.VISION_RAM_KEY):
                self.assertNotIn(key, cfg)
            self.assertEqual(cfg["nemochonk_plan"]["tier_mode"], "A")
            self.assertEqual(cfg["sampling"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
            self.assertFalse((folder / F.VISION_FILE).exists())
            self.assertFalse((folder / F.DMTP5_FILE).exists())


class Rows(unittest.TestCase):
    def table(self, env):
        from tools import strata_mcp
        hw = {"ram_gb": 64.0, "mac": True, "os": "macOS", "gpus": [{"vendor": "apple", "name": "Apple M4 Max", "unified_gb": 64.0, "usable": True, "arch": "apple-gpu", "vram_gb": 0.0}]}
        with mock.patch.dict(os.environ, {F.SHOW_ENV: "1", **env}):
            engine = strata_mcp.Strata(ROOT, ROOT)
            fam = next((f for f in engine.model_table(hw) if f["family"] == "nemochonk"), None)
        return fam

    def test_the_mac_rows(self):
        fam = self.table({F.BACKENDS_ENV: "metal"})
        self.assertIsNotNone(fam)
        self.assertFalse(fam["images"])
        sizes = {s["model"]: s for s in fam["sizes"]}
        self.assertEqual(set(sizes), {"Ultra", "Compact"})
        for s in sizes.values():
            self.assertFalse(s["images"])
            self.assertNotEqual(s.get("offered"), False)
            self.assertEqual(s["nemochonk"]["vision_words"], F.METAL_NO_PICTURES_WORDS)
            self.assertFalse(s["nemochonk"]["vision"])
            self.assertEqual(s["nemochonk"]["drafting_words"], F.METAL_NO_DRAFTING_WORDS)
            self.assertTrue(s["nemochonk"]["unified"])
        self.assertEqual(sizes["Compact"]["nemochonk"]["tier"], "A")
        self.assertEqual(sizes["Ultra"]["nemochonk"]["tier"], "A")                 # 64 GB of unified memory: the free memory less the 2 GiB reserve holds Ultra (no 75 % share of ours; Metal's own limit is the engine's)

    def test_off_by_default_the_rows_are_not_offered(self):
        fam = self.table({F.BACKENDS_ENV: ""})
        self.assertTrue(fam and all(s.get("offered") is False and "Mac" in s["offered_note"] for s in fam["sizes"]))


class ServeSide(unittest.TestCase):
    def test_logprobs_and_the_engine_args_of_a_mac_config(self):
        from serve import nemochonk_kind
        cfg = {**Launcher.CFG}
        self.assertTrue(nemochonk_kind.is_nemochonk(cfg))
        self.assertEqual(nemochonk_kind.engine_args(cfg), cfg["args"])               # serve adds nothing: --serve --model PACK --ctx N
        engine = mock.Mock(nemochonk_engine=True)
        with self.assertRaises(ValueError) as caught:
            nemochonk_kind.refuse(engine, {"logprobs": True, "top_logprobs": 3, "messages": []})
        self.assertIn("logprobs", str(caught.exception))
        with self.assertRaises(ValueError):
            nemochonk_kind.refuse(engine, {"logit_bias": {"5": 1}})
        nemochonk_kind.refuse(engine, {"temperature": 1.0, "min_p": 0.005, "messages": []})      # the sampling keys the Metal GEN line takes are fine


if __name__ == "__main__":
    unittest.main()
