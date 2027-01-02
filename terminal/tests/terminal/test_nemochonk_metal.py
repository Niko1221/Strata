"""NemoChonk on a Mac (backend metal, macos-arm64): the Metal engine (nc/metal + sp/metal ac7fd26f9e): `strata-nemochonk-metal --serve --model PACK --ctx N [--spec-pack DMTP5]` speaking serve's line
protocol (no HTTP --port, no pictures, no logprobs), one unified-memory pool; DMTP5 drafting inside --serve is ON by default on a Mac (F.DEFAULT_DMTP5_METAL) when the shard is there, `--mtp off` leaves it out.
The launcher, setup, the run config and the strata_mcp rows must say and write exactly that; a developer's override of the shipped-backend switch turns it on."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import unittest
from sparse_sized import sparse_sized
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup as strata_setup
from strata_cli.launch import runner as R, settings as S
from strata_control import nemochonk_family as F
from strata_control import nemochonk_fit as N

#: the options nc_engine.mm main() parses; the test keeps METAL_ENGINE_FLAGS a subset of them
METAL_PARSES = {"--version", "--model", "--metallib", "--prompts", "--out", "--gen", "--ctx", "--all-logits", "--trace", "--max-blocks", "--bench", "--bench-m", "--gemm-min", "--fuse-max", "--no-mps",
                "--no-pipe", "--serve", "--eos", "--golden-in", "--golden-out", "--no-mpp", "--spec-pack", "--draft-k",
                "--vision", "--vision-mode", "--no-vision",
                "--kv-resident", "--kv-grow", "--no-kv-grow"}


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
                self.assertEqual((p["dmtp5"], p["vision"], p["vision_device"], p["mtp"]), (False, True, "cpu", False))
                self.assertIn("processor", p["vision_words"])
                self.assertTrue(p["unified"])
                self.assertEqual(p["mode"], "metal_unified")
        # #12287: when vision_path is provided on Mac, --vision is passed in args
        pv = N.launch_plan("Ultra", [], 128.0, backend="metal", ctx=65536, vision=True, vision_path="/m/NemoChonk-Nano-95B-A7B-Vision.strata")
        self.assertEqual(pv["args"], ["--ctx", "65536", "--vision", "/m/NemoChonk-Nano-95B-A7B-Vision.strata"])

    def test_unified_memory_is_one_pool(self):
        self.assertEqual(N.launch_plan("Ultra", [], 128.0, backend="metal")["tier"], "vram")          # 75 % of 128 GB holds the 47 GiB pack and its cache
        small = N.launch_plan("Ultra", [], 48.0, backend="metal")                                     # 48 GiB of pool: a few GiB of experts are read from the SSD
        self.assertEqual(small["tier"], "nvme")
        self.assertGreater(small["ssd_gib"], 0)
        self.assertEqual(N.launch_plan("Compact", [], 64.0, backend="metal")["tier"], "vram")
        self.assertEqual(N.plan("Compact", [], 64.0, backend="metal", vision=True, dmtp5="on")["dmtp5"], True)       # drafting: on by default on a Mac, off when said
        self.assertEqual(N.plan("Compact", [], 64.0, backend="metal")["dmtp5"], True)
        self.assertEqual(N.plan("Compact", [], 64.0, backend="metal", dmtp5="off")["dmtp5"], False)

    def test_the_mac_drafts_with_the_spec_pack_when_the_shard_is_given(self):
        self.assertTrue(F.DEFAULT_DMTP5_METAL)
        self.assertFalse(F.DEFAULT_DMTP5)                                            # the unknown-backend answer (0.2.35.1: cuda / hip follow default_dmtp5's card rule)
        self.assertTrue(F.default_dmtp5("metal"))
        self.assertFalse(F.default_dmtp5("cuda"))                                    # no card known: off
        p = N.launch_plan("Compact", [], 64.0, backend="metal", ctx=65536, dmtp5_path="/m/NemoChonk-Nano-95B-A7B-DMTP5.strata")
        self.assertEqual(p["args"], ["--ctx", "65536", "--spec-pack", "/m/NemoChonk-Nano-95B-A7B-DMTP5.strata"])
        self.assertEqual((p["dmtp5"], p["dmtp5_planned"], p["mtp"]), (True, True, True))
        off = N.launch_plan("Compact", [], 64.0, backend="metal", ctx=65536, dmtp5="off", dmtp5_path="/m/NemoChonk-Nano-95B-A7B-DMTP5.strata")
        self.assertEqual(off["args"], ["--ctx", "65536"])
        self.assertEqual((off["dmtp5"], off["dmtp5_planned"]), (False, False))
        self.assertEqual(N.launch_plan("Compact", [], 64.0, backend="metal")["dmtp5_planned"], True)   # wanted: setup fetches the shard
        cuda = N.launch_plan("Compact", [{"index": 0, "name": "NVIDIA GeForce RTX 5090", "arch": "120", "vram_gb": 31.4}], 64.0, backend="cuda", dmtp5_path="/m/D.strata")
        self.assertIn("--dmtp5", cuda["args"])                                       # 0.2.35.1: an RTX 5090 (BW_BIG) drafts by default with ncx's --dmtp5, not --spec-pack
        self.assertNotIn("--spec-pack", cuda["args"])
        other = N.launch_plan("Compact", [{"index": 0, "name": "NVIDIA GeForce RTX 2080 Ti", "arch": "75", "vram_gb": 11.0}], 64.0, backend="cuda", dmtp5_path="/m/D.strata")
        self.assertNotIn("--dmtp5", other["args"])                                   # a Turing card has no DMTP-5 chain: plain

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
    def test_adopting_files_on_a_mac_writes_model_context_and_the_drafter(self):
        from strata_cli.launch import adopt
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for n in (F.MODEL_FILES["Compact"], F.DMTP5_FILE, F.VISION_FILE):
                with open(d / n, "wb") as f:
                    sparse_sized(f, F.FILES[n][0])
            (d / "tokenizer").mkdir()
            for n in F.TOKENIZER_NEEDED:
                (d / "tokenizer" / n).write_text("{}", encoding="utf-8")
            for drafting in ("on", None):                                         # asked for, and the Mac default
                cfg, problems = adopt.plan(family="nemochonk", model="Compact", model_dir=d, data_dir=d / "data", src=d, context=65536, kv=None, model_name="nemochonk-compact", family_def={},
                                           log=d / "x.log", backend="metal", vram_gb=0.0, ram_gb=64.0, drafting=drafting)
                self.assertEqual(problems, [])
                self.assertEqual(cfg["args"], ["--model", str(d / F.MODEL_FILES["Compact"]), "--ctx", "65536", "--spec-pack", str(d / F.DMTP5_FILE), "--vision", str(d / F.VISION_FILE)], drafting)
                self.assertEqual(cfg["backend"], "metal")
                self.assertEqual(cfg[F.DMTP5_CONFIG_KEY], str(d / F.DMTP5_FILE))
                self.assertEqual(cfg[F.VISION_CONFIG_KEY], str(d / F.VISION_FILE))
                self.assertEqual(cfg[F.VISION_DEVICE_KEY], "cpu")
                self.assertNotIn("drafting", cfg)
            cfg, problems = adopt.plan(family="nemochonk", model="Compact", model_dir=d, data_dir=d / "data", src=d, context=65536, kv=None, model_name="nemochonk-compact", family_def={},
                                       log=d / "x.log", backend="metal", vram_gb=0.0, ram_gb=64.0, drafting="off")
            self.assertEqual(cfg["args"], ["--model", str(d / F.MODEL_FILES["Compact"]), "--ctx", "65536", "--vision", str(d / F.VISION_FILE)])
            self.assertNotIn(F.DMTP5_CONFIG_KEY, cfg)


class Launcher(unittest.TestCase):
    CFG = {"exe": "component:strata-nemochonk", "arch": "nemochonk", "backend": "metal", "model_name": "nemochonk-compact",
           "args": ["--model", "/Users/x/NemoChonk-Nano-95B-A7B-Compact.strata", "--ctx", "131072"]}

    def test_choices_on_a_mac_touch_the_context_and_keep_the_drafter_and_vision(self):
        out = R.apply_choices({**self.CFG, F.VISION_CONFIG_KEY: "/m/V", F.DMTP5_CONFIG_KEY: "/m/D", "args": [*self.CFG["args"], "--mtp", "1", "--mmproj", "/m/V", "--kv", "q8_0"]},
                              S.LaunchSettings(family="nemochonk", context=32768, kv="q4_0", vision="on", mtp="on", tier="C"))
        self.assertEqual(out["args"], ["--model", "/Users/x/NemoChonk-Nano-95B-A7B-Compact.strata", "--ctx", "32768"])
        self.assertEqual(out[F.DMTP5_CONFIG_KEY], "/m/D")                         # serve writes --spec-pack from the key
        self.assertEqual(out[F.VISION_CONFIG_KEY], "/m/V")                       # serve writes --vision from the key (#12287)
        self.assertEqual(out[F.VISION_DEVICE_KEY], "cpu")
        voff = R.apply_choices({**self.CFG, F.VISION_CONFIG_KEY: "/m/V", "args": [*self.CFG["args"], "--vision", "/m/V"]},
                               S.LaunchSettings(family="nemochonk", vision="off"))
        self.assertEqual(voff["args"], [*self.CFG["args"], "--no-vision"])
        for key in (F.VISION_CONFIG_KEY, F.VISION_DEVICE_KEY, F.VISION_RAM_KEY):
            self.assertNotIn(key, voff)
        off = R.apply_choices({**self.CFG, F.DMTP5_CONFIG_KEY: "/m/D", "args": [*self.CFG["args"], "--spec-pack", "/m/D"]}, S.LaunchSettings(family="nemochonk", mtp="off"))
        self.assertEqual(off["args"], self.CFG["args"])
        self.assertNotIn(F.DMTP5_CONFIG_KEY, off)

    def test_serve_writes_the_spec_pack_and_vision_from_keys_on_a_mac(self):
        sys.path.insert(0, str(ROOT))
        from serve import nemochonk_kind as K
        with mock.patch("strata_control.user_args.capture", return_value=[]):
            args = K.engine_args({**self.CFG, F.DMTP5_CONFIG_KEY: "/m/D", F.VISION_CONFIG_KEY: "/m/V", "args": [*self.CFG["args"], "--dmtp5", "/old"]})
            self.assertEqual(args, [*self.CFG["args"], "--spec-pack", "/m/D", "--vision", "/m/V"])
            self.assertEqual(K.engine_args(dict(self.CFG)), self.CFG["args"])

    def test_mac_forwards_kv_resident_and_kv_grow_in_runner_and_serve(self):
        sys.path.insert(0, str(ROOT))
        from serve import nemochonk_kind as K
        off = R.apply_choices(dict(self.CFG), S.LaunchSettings(family="nemochonk", kv_resident=0, kv_grow=False))
        self.assertEqual(off["kv_resident"], 0)
        self.assertIs(off["kv_grow"], False)
        self.assertEqual(off["args"][off["args"].index("--kv-resident") + 1], "0")
        self.assertIn("--no-kv-grow", off["args"])
        self.assertNotIn("--kv-grow", off["args"])

        on = R.apply_choices(dict(self.CFG), S.LaunchSettings(family="nemochonk", kv_resident=16384, kv_grow=True))
        self.assertEqual(on["kv_resident"], 16384)
        self.assertIs(on["kv_grow"], True)
        self.assertEqual(on["args"][on["args"].index("--kv-resident") + 1], "16384")
        self.assertIn("--kv-grow", on["args"])
        self.assertNotIn("--no-kv-grow", on["args"])

        with mock.patch("strata_control.user_args.capture", return_value=[]):
            served_off = K.engine_args({**self.CFG, "kv_resident": 0, "kv_grow": False})
            self.assertEqual(served_off[served_off.index("--kv-resident") + 1], "0")
            self.assertIn("--no-kv-grow", served_off)
            served_on = K.engine_args({**self.CFG, "kv_resident": 8192, "kv_grow": True})
            self.assertEqual(served_on[served_on.index("--kv-resident") + 1], "8192")
            self.assertIn("--kv-grow", served_on)

    def test_the_picture_choice_resolves_to_cpu_on_a_mac(self):
        r = object.__new__(R.Runner)
        r.s = S.LaunchSettings(family="nemochonk", vision="on")
        with mock.patch.object(R.Runner, "nemochonk_on_mac", return_value=True):
            self.assertEqual(r.resolved_vision(), "cpu")
        r.s = S.LaunchSettings(family="nemochonk", vision="off")
        with mock.patch.object(R.Runner, "nemochonk_on_mac", return_value=True):
            self.assertEqual(r.resolved_vision(), "off")

    def test_the_notices_on_a_mac(self):
        s = S.LaunchSettings(family="nemochonk", model="Compact", vision="on", mtp="on")
        with mock.patch.object(F, "platform_key", return_value="macos-arm64"), mock.patch.object(F, "macos_major", return_value=F.METAL_MIN_MACOS):
            text = " | ".join(n.text for n in S.check_nemochonk(s, vram_gb=None, ram_gb=64.0, unified=True, vendor="apple", cards=[]))
        self.assertNotIn("Pictures are not on the Mac yet", text)
        self.assertNotIn("Drafting", text)                                          # drafting is on the Mac now (on by default)
        self.assertNotIn("no engine for a Mac", text)


class Install(unittest.TestCase):
    def run_install(self, a, home_dir, free=900.0):
        engine_dir = home_dir / "engine-nemochonk"
        engine_dir.mkdir(exist_ok=True)
        exe = engine_dir / F.METAL_EXE
        exe.write_bytes(b"stub")
        gpu = {"index": 0, "name": "Apple M4 Max", "vendor": "apple", "vram_gb": 0.0, "unified_gb": 64.0, "uma": True, "count": 1}
        with mock.patch.object(strata_setup, "home", return_value=home_dir), mock.patch.object(strata_setup, "pip_install"), \
                mock.patch.object(strata_setup, "nemochonk_backend", return_value="metal"), \
                mock.patch.object(strata_setup, "engine_step", return_value=(None, engine_dir, {"version": "1", "component": "strata-nemochonk"}, [], gpu, "none")), \
                mock.patch.object(strata_setup, "engine_exe", return_value=str(exe)), mock.patch.object(strata_setup, "data_folder_for", return_value=(home_dir / "data", False)), \
                mock.patch.object(strata_setup, "free_gb", return_value=free), mock.patch.object(strata_setup, "hy4_pc", return_value=(None, 64.0, True)), \
                mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True), \
                mock.patch.object(strata_setup, "download", side_effect=AssertionError("a Mac start downloads no Vision or DMTP5 shard")), \
                mock.patch("builtins.input", side_effect=AssertionError("no input with --yes")):
            return strata_setup.install_nemochonk(a, F.FAMILY, gpu, False, [], None, [], 8080, 64.0, None)

    def prepare(self, home_dir):
        folder = home_dir / "models" / F.FAMILY
        (folder / "tokenizer").mkdir(parents=True)
        with open(folder / F.MODEL_FILES["Compact"], "wb") as f:
            sparse_sized(f, F.FILES[F.MODEL_FILES["Compact"]][0])
        for n in F.TOKENIZER_NEEDED:
            (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
        return folder

    def test_an_older_mac_cannot_load_the_metal_engine(self):
        with tempfile.TemporaryDirectory(prefix="strata-nemo-mac-") as td, mock.patch.dict(os.environ, {}, clear=False) as env:
            env.pop(F.BACKENDS_ENV, None)
            home_dir = Path(td)
            self.prepare(home_dir)
            with mock.patch.object(F, "platform_key", return_value="macos-arm64"), mock.patch.object(F, "macos_major", return_value=F.METAL_MIN_MACOS - 1), self.assertRaises(SystemExit):
                self.run_install(ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="yes", mtp="on"), home_dir)

    def test_the_run_config_of_a_mac(self):
        for mtp in (None, "on"):                                                    # the Mac default and asked for: DMTP5 + Vision shards (here already beside the pack: no download)
            with self.subTest(mtp=mtp), tempfile.TemporaryDirectory(prefix="strata-nemo-mac-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "metal"}):
                home_dir = Path(td)
                folder = self.prepare(home_dir)
                for fn in (F.DMTP5_FILE, F.VISION_FILE):
                    with open(folder / fn, "wb") as f:
                        sparse_sized(f, F.FILES[fn][0])
                a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="yes", mtp=mtp)
                self.assertEqual(self.run_install(a, home_dir), 0)
                cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
                self.assertEqual(cfg["args"], ["--model", str(folder / F.MODEL_FILES["Compact"]), "--ctx", "65536", "--spec-pack", str(folder / F.DMTP5_FILE), "--vision", str(folder / F.VISION_FILE)])
                self.assertEqual((cfg["arch"], cfg["backend"], cfg["model_name"]), ("nemochonk", "metal", "nemochonk-compact"))
                self.assertTrue(cfg["exe"].endswith(F.METAL_EXE))
                self.assertEqual(cfg[F.DMTP5_CONFIG_KEY], str(folder / F.DMTP5_FILE))
                self.assertEqual(cfg[F.VISION_CONFIG_KEY], str(folder / F.VISION_FILE))
                self.assertEqual(cfg[F.VISION_DEVICE_KEY], "cpu")
                self.assertEqual(cfg["nemochonk_plan"]["tier_mode"], "A")
                self.assertEqual(cfg["sampling"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})

    def test_mtp_off_on_a_mac_downloads_and_writes_no_drafter(self):
        with tempfile.TemporaryDirectory(prefix="strata-nemo-mac-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "metal"}):
            home_dir = Path(td)
            folder = self.prepare(home_dir)
            with open(folder / F.VISION_FILE, "wb") as f:
                sparse_sized(f, F.FILES[F.VISION_FILE][0])
            a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="yes", mtp="off")
            self.assertEqual(self.run_install(a, home_dir), 0)                    # (download is an AssertionError here: nothing is fetched)
            cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["args"], ["--model", str(folder / F.MODEL_FILES["Compact"]), "--ctx", "65536", "--vision", str(folder / F.VISION_FILE)])
            self.assertNotIn(F.DMTP5_CONFIG_KEY, cfg)
            self.assertFalse((folder / F.DMTP5_FILE).exists())

    def test_a_full_disk_installs_the_model_without_the_drafter(self):
        with tempfile.TemporaryDirectory(prefix="strata-nemo-mac-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "metal"}):
            home_dir = Path(td)
            folder = self.prepare(home_dir)                                         # the model is there; 0.5 GB free: no room for the 1 GiB shard
            self.assertEqual(self.run_install(ns(models_dir=str(home_dir / "models"), model="Compact", context=65536), home_dir, free=0.5), 0)   # download would raise
            cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["args"], ["--model", str(folder / F.MODEL_FILES["Compact"]), "--ctx", "65536"])   # the plain engine
            self.assertNotIn(F.DMTP5_CONFIG_KEY, cfg)

    def test_no_network_installs_the_model_without_the_drafter(self):
        real = strata_setup.nemochonk_fetch

        def fetch(a, name, folder, own):
            if name in (F.DMTP5_FILE, F.VISION_FILE):
                raise SystemExit("no source answered")
            return real(a, name, folder, own)
        with tempfile.TemporaryDirectory(prefix="strata-nemo-mac-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "metal"}):
            home_dir = Path(td)
            folder = self.prepare(home_dir)
            with mock.patch.object(strata_setup, "nemochonk_fetch", side_effect=fetch):
                self.assertEqual(self.run_install(ns(models_dir=str(home_dir / "models"), model="Compact", context=65536), home_dir), 0)
            cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["args"], ["--model", str(folder / F.MODEL_FILES["Compact"]), "--ctx", "65536"])
            self.assertNotIn(F.DMTP5_CONFIG_KEY, cfg)
            self.assertNotIn(F.VISION_CONFIG_KEY, cfg)

    def test_the_mac_default_fetches_the_vision_and_dmtp5_shards(self):
        with tempfile.TemporaryDirectory(prefix="strata-nemo-mac-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "metal"}):
            home_dir = Path(td)
            self.prepare(home_dir)
            fetched = []
            with mock.patch.object(strata_setup, "nemochonk_fetch_optional", side_effect=lambda a, n, folder, own, what: fetched.append(n)):
                self.assertEqual(self.run_install(ns(models_dir=str(home_dir / "models"), model="Compact", context=65536), home_dir), 0)
            self.assertEqual(fetched, [F.VISION_FILE, F.DMTP5_FILE])              # Mac fetches both Vision and DMTP5 (#12287)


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
        self.assertTrue(fam["images"])                                             # #12287: Mac NemoChonk enables Vision UI toggle
        sizes = {s["model"]: s for s in fam["sizes"]}
        self.assertEqual(set(sizes), set(F.offered_builds()))
        for s in sizes.values():
            self.assertTrue(s["images"])
            self.assertNotEqual(s.get("offered"), False)
            self.assertIn("processor", s["nemochonk"]["vision_words"])
            self.assertTrue(s["nemochonk"]["vision"])
            self.assertEqual(s["nemochonk"]["drafting_words"], F.METAL_DRAFTING_WORDS)        # on by default on a Mac
            self.assertTrue(s["nemochonk"]["unified"])
        self.assertEqual(sizes["Compact"]["nemochonk"]["tier"], "A")
        self.assertEqual(sizes["Ultra"]["nemochonk"]["tier"], "C")                 # 64 GB of unified memory: Ultra is more than the Metal working set allows (rc0235 measurement), so it is not a fit

    def test_rows_are_not_offered_on_an_older_mac(self):
        with mock.patch.object(F, "platform_key", return_value="macos-arm64"), mock.patch.object(F, "macos_major", return_value=F.METAL_MIN_MACOS - 1):
            fam = self.table({F.BACKENDS_ENV: ""})
        self.assertTrue(fam and all(s.get("offered") is False and f"macOS {F.METAL_MIN_MACOS}+" in s["offered_note"] for s in fam["sizes"]))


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
