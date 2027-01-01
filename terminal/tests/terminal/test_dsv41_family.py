"""Unit & schema tests for DeepSeek-V4.1-Flash-1214 (`strata-dsv41`) control catalog, Engram, DSpark-3, and fit rules."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_control import dsv41_family as fam  # noqa: E402
from strata_control import dsv41_fit as fit  # noqa: E402
from strata_control import retired, shape_engine  # noqa: E402


class Dsv41CatalogAndSources(unittest.TestCase):
    def test_three_five_shard_gsqrco_quants_and_sizes(self):
        self.assertEqual(
            fam.BUILDS,
            ("GSQ-RCO-IQ1_S", "GSQ-RCO-IQ1_M", "GSQ-RCO-IQ2_XXS"),
        )
        self.assertEqual(fam.DEFAULT_BUILD, "GSQ-RCO-IQ1_S")
        self.assertEqual(fam.BUILD_SIZE_GIB["GSQ-RCO-IQ1_S"], 96.71)
        self.assertEqual(fam.BUILD_SIZE_GIB["GSQ-RCO-IQ1_M"], 112.73)
        self.assertEqual(fam.BUILD_SIZE_GIB["GSQ-RCO-IQ2_XXS"], 129.27)
        for b in fam.BUILDS:
            self.assertEqual(fam.resolve_build(b), b)
            shards = fam.shards_of(b)
            self.assertEqual(len(shards), 5)
            self.assertEqual(fam.build_file(b), shards[0])
            self.assertTrue(shards[0].endswith("-00001-of-00005.gguf"))
            for s in shards:
                self.assertEqual(fam.build_of_file(s), b)
                self.assertGreater(fam.size_of(s), 0)
        self.assertEqual(sum(fam.size_of(s) for s in fam.shards_of("GSQ-RCO-IQ1_S")), 103_840_430_821)
        self.assertEqual(sum(fam.size_of(s) for s in fam.shards_of("GSQ-RCO-IQ1_M")), 121_039_698_661)
        self.assertEqual(sum(fam.size_of(s) for s in fam.shards_of("GSQ-RCO-IQ2_XXS")), 138_805_689_031)
        # Backward-compatible aliases & local preview filename recognition
        self.assertEqual(fam.resolve_build("1.5"), "GSQ-RCO-IQ1_S")
        self.assertEqual(fam.resolve_build("1.50"), "GSQ-RCO-IQ1_S")
        self.assertEqual(fam.resolve_build("GSQ-RCO-1.5"), "GSQ-RCO-IQ1_S")
        self.assertEqual(fam.resolve_build("IQ1_S"), "GSQ-RCO-IQ1_S")
        self.assertEqual(fam.resolve_build("1.75"), "GSQ-RCO-IQ1_M")
        self.assertEqual(fam.resolve_build("GSQ-RCO-1.75"), "GSQ-RCO-IQ1_M")
        self.assertEqual(fam.resolve_build("IQ1_M"), "GSQ-RCO-IQ1_M")
        self.assertEqual(fam.resolve_build("2.0"), "GSQ-RCO-IQ2_XXS")
        self.assertEqual(fam.resolve_build("2.00bpw"), "GSQ-RCO-IQ2_XXS")
        self.assertEqual(fam.resolve_build("GSQ-RCO-2.0"), "GSQ-RCO-IQ2_XXS")
        self.assertEqual(fam.resolve_build("IQ2_XXS"), "GSQ-RCO-IQ2_XXS")
        self.assertEqual(fam.build_of_file("1.5.gguf"), "GSQ-RCO-IQ1_S")
        self.assertEqual(fam.build_of_file("DeepSeek-V4.1-Flash-1214-GSQ-RCO-2.0.gguf"), "GSQ-RCO-IQ2_XXS")
        self.assertEqual(fam.build_of_file("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00004-of-00005.gguf"), "GSQ-RCO-IQ1_M")

    def test_files_of_and_partial_shard_guard(self):
        files = fam.files_of("GSQ-RCO-IQ1_S", vision=True, dspark=True, engram="iq4_nl")
        self.assertEqual(len(files), 8)
        self.assertEqual(files[:5], list(fam.shards_of("GSQ-RCO-IQ1_S")))
        self.assertEqual(files[5:], [fam.ENGRAM_IQ4_FILE, fam.DSPARK_FILE, fam.MMPROJ_FILE])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            shards = fam.shards_of("GSQ-RCO-IQ1_S")
            # Partial 1-of-5 download MUST NOT be reported as installed!
            (root / shards[0]).write_bytes(b"GGUF")
            self.assertFalse(fam.build_complete_in(root, "GSQ-RCO-IQ1_S"))
            self.assertIsNone(fam.local_model_in(root, "GSQ-RCO-IQ1_S"))
            self.assertIsNone(fam.local_model_in(root))
            self.assertIsNone(fam.local_model_in(root / shards[0]))
            # Write shards 2..5 -> now complete, returns shard 1
            for s in shards[1:]:
                (root / s).write_bytes(b"GGUF")
            self.assertTrue(fam.build_complete_in(root, "GSQ-RCO-IQ1_S"))
            self.assertEqual(fam.local_model_in(root, "GSQ-RCO-IQ1_S"), root / shards[0])
            self.assertEqual(fam.local_model_in(root), root / shards[0])
            self.assertEqual(fam.local_model_in(root / shards[3]), root / shards[0])
            # Active .part on shard 5 -> incomplete again
            (root / (shards[4] + ".part")).write_bytes(b"wip")
            self.assertFalse(fam.build_complete_in(root, "GSQ-RCO-IQ1_S"))
            self.assertIsNone(fam.local_model_in(root, "GSQ-RCO-IQ1_S"))

    def test_single_constant_repo_and_env_override(self):
        self.assertEqual(fam.GSQ_REPO, "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF")
        doc = json.loads((ROOT / "data" / "dsv41-sources.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["gsq_repo"], fam.GSQ_REPO)
        with mock.patch.dict(os.environ, {fam.SOURCE_ENV: ""}, clear=False):
            self.assertEqual(
                fam.sources("GSQ-RCO-IQ1_S"),
                [f"https://huggingface.co/{fam.GSQ_REPO}/resolve/main/{s}" for s in fam.shards_of("GSQ-RCO-IQ1_S")],
            )
            self.assertEqual(fam.shard_sources("GSQ-RCO-IQ1_S"), fam.sources("GSQ-RCO-IQ1_S"))
        with mock.patch.dict(os.environ, {fam.SOURCE_ENV: "https://mirror.example.test/ds41"}, clear=False):
            self.assertEqual(
                fam.sources("GSQ-RCO-IQ1_S"),
                [f"https://mirror.example.test/ds41/{s}" for s in fam.shards_of("GSQ-RCO-IQ1_S")],
            )
            self.assertEqual(
                fam.companion_url(fam.DSPARK_FILE),
                f"https://mirror.example.test/ds41/{fam.DSPARK_FILE}",
            )
            self.assertEqual(
                fam.urls_for(fam.ENGRAM_Q8_FILE),
                [f"https://mirror.example.test/ds41/{fam.ENGRAM_Q8_FILE}"],
            )
        # Q8_0 Engram is not hosted on public GSQ-RCO HF repo: must not emit a dead HTTP 404 URL.
        with mock.patch.dict(os.environ, {fam.SOURCE_ENV: ""}, clear=False):
            self.assertEqual(fam.urls_for(fam.ENGRAM_Q8_FILE), [])
            self.assertEqual(fam.companion_url(fam.ENGRAM_Q8_FILE), "")

    def test_no_private_staging_urls_or_third_party_fork_names(self):
        files = [
            ROOT / "data" / "dsv41-sources.json",
            ROOT / "strata_control" / "dsv41_family.py",
            ROOT / "strata_control" / "dsv41_fit.py",
            ROOT / "serve" / "dsv41_kind.py",
            ROOT / "serve" / "dsml.py",
            ROOT / "serve" / "ds_pictures.py",
        ]
        for path in files:
            text = path.read_text(encoding="utf-8").lower()
            for banned in ("ca92cfea", "tmp-dec-26", "basalt"):
                self.assertNotIn(banned, text, f"{banned} found in {path.name}")

    def test_unretired_and_shape_registered(self):
        self.assertFalse(retired.is_name("deepseek41"))
        self.assertFalse(retired.is_name("DeepSeek-V4.1-Flash-1214"))
        self.assertIsNone(retired.config_reason({"arch": "deepseek41", "exe": "component:strata-dsv41"}))
        self.assertIn(shape_engine.DSV41_SHAPE, shape_engine.CUSTOM_SHAPES)
        self.assertEqual(shape_engine.component_id(shape_engine.DSV41_SHAPE), "strata-dsv41")
        self.assertEqual(shape_engine.shape_of_component("strata-dsv41"), "dsv41")
        self.assertTrue(shape_engine.valid("dsv41"))
        self.assertEqual(shape_engine.exe_name("dsv41", target="linux-x86_64"), "strata-dsv41")
        self.assertEqual(shape_engine.exe_name("dsv41", target="windows-x86_64"), "strata-dsv41.exe")


class EngramDsparkVisionAndFit(unittest.TestCase):
    def test_engram_3_format_auto_selection_and_sizes(self):
        self.assertEqual(fam.ENGRAM_IQ4_BYTES, 110_595_290_720)
        self.assertEqual(fam.DSPARK_BYTES, 8_506_280_032)
        self.assertEqual(fam.VISION_BYTES, 518_043_616)
        self.assertEqual(fam.VISION_BF16_BYTES, 972_208_096)
        self.assertEqual(fam.ENGRAM_IQ4_GIB, 103.00)
        self.assertEqual(fam.ENGRAM_MXFP8_GIB, 189.12)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = root / "1.5.gguf"
            model.write_bytes(b"GGUF")
            # 1. Official 1214 MXFP8 safetensors (model-00047/00048)
            (root / "model-00047-of-00048.safetensors").write_bytes(b"st")
            (root / "model-00048-of-00048.safetensors").write_bytes(b"st")
            p, fmt = fam.engram_sidecar(model)
            self.assertEqual((p, fmt), (root, "mxfp8"))
            # 2. Q8_0 GGUF beats safetensors
            q8 = root / fam.ENGRAM_Q8_FILE
            q8.write_bytes(b"GGUF")
            p, fmt = fam.engram_sidecar(model)
            self.assertEqual((p, fmt), (q8, "q8_0"))
            # 3. IQ4_NL GGUF is default when available
            iq4 = root / fam.ENGRAM_IQ4_FILE
            iq4.write_bytes(b"GGUF")
            p, fmt = fam.engram_sidecar(model)
            self.assertEqual((p, fmt), (iq4, "iq4_nl"))
            # Explicit preference can still pick mxfp8 safetensors
            p, fmt = fam.engram_sidecar(model, preferred="mxfp8")
            self.assertEqual((p, fmt), (root, "mxfp8"))

    def test_12gb_eligibility_and_vision_and_dspark_defaults(self):
        # 8 GB discrete GPU is below 12 GB floor
        p8 = fit.plan(8.0, 64.0)
        self.assertFalse(p8.eligible)
        # 12 GB discrete GPU is eligible, CPU vision (0 VRAM), adaptive DSpark-3 ON, Suffix Lookahead ON
        p12 = fit.plan(12.0, 64.0)
        self.assertTrue(p12.eligible)
        self.assertEqual(p12.build, "GSQ-RCO-IQ1_S")
        self.assertEqual(p12.vision_mode, "cpu")
        self.assertTrue(p12.use_dspark)
        self.assertEqual(p12.dspark_mode, "auto")
        self.assertTrue(p12.use_suffix)
        self.assertGreater(p12.vram_hot_gib, 3.0)
        self.assertGreater(p12.ram_overflow_gib, 40.0)

        # 16 GB discrete GPU still defaults Vision to CPU (< 22 GB)
        self.assertEqual(fit.plan(16.0, 96.0).vision_mode, "cpu")
        # 24 GB discrete GPU and UMA default Vision to GPU, DSpark-3 ON
        p24 = fit.plan(24.0, 128.0)
        self.assertEqual(p24.vision_mode, "gpu")
        self.assertEqual(p24.dspark_mode, "on")
        puma = fit.plan(128.0, 128.0, is_uma=True)
        self.assertEqual(puma.vision_mode, "gpu")
        self.assertTrue(puma.eligible)

        # Explicit --vision-mode override wins
        self.assertEqual(fit.plan(12.0, 64.0, vision_mode="gpu").vision_mode, "gpu")
        self.assertEqual(fit.plan(32.0, 128.0, vision_mode="cpu").vision_mode, "cpu")

    def test_launch_plan_direct_gguf_no_pack(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m = root / fam.build_file("GSQ-RCO-IQ1_S")
            eg = root / fam.ENGRAM_IQ4_FILE
            ds = root / fam.DSPARK_FILE
            mm = root / fam.MMPROJ_FILE
            for f in (m, eg, ds, mm):
                f.write_bytes(b"GGUF")
            argv12 = fit.launch_plan(m, 12.0, 64.0)
            self.assertNotIn("--pack", argv12)
            self.assertEqual(argv12[argv12.index("--model") + 1], str(m))
            self.assertEqual(argv12[argv12.index("--engram") + 1], str(eg))
            self.assertEqual(argv12[argv12.index("--dspark-gguf") + 1], str(ds))
            self.assertEqual(argv12[argv12.index("--dspark") + 1], "auto")
            self.assertEqual(argv12[argv12.index("--mmproj") + 1], str(mm))
            self.assertEqual(argv12[argv12.index("--vision-mode") + 1], "cpu")
            self.assertNotIn("--vision-resident", argv12)

            argv32 = fit.launch_plan(m, 32.0, 128.0)
            self.assertEqual(argv32[argv32.index("--vision-mode") + 1], "gpu")
            self.assertNotIn("--vision-resident", argv32)

    def test_fit_row_schema_keys(self):
        row = fit.fit_row("GSQ-RCO-IQ1_S", 12.0, 96.0)
        for key in (
            "build", "label", "size_gib", "recommended", "recommended_build", "mode", "words",
            "placement", "unified", "context", "contexts", "parallel", "parallel_choices",
            "parallel_max", "dspark", "dspark_mode", "suffix", "engram_format", "vision",
            "vision_device", "vision_ram_gib", "effort_levels", "default_effort", "feasible",
            "min_vram_gb", "backend", "shipped", "backend_words", "cards",
        ):
            self.assertIn(key, row)
        self.assertEqual(row["min_vram_gb"], 12)
        self.assertTrue(row["feasible"])
        self.assertEqual(row["vision_device"], "cpu")
        self.assertEqual(row["vision_ram_gib"], 0.48)

    def test_model_delete_expands_five_shards_and_protects_shared_companions(self):
        from strata_control import model_delete
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            mdir = data / "models" / fam.FAMILY
            mdir.mkdir(parents=True)
            s_iq1s = [mdir / n for n in fam.shards_of("GSQ-RCO-IQ1_S")]
            s_iq1m = [mdir / n for n in fam.shards_of("GSQ-RCO-IQ1_M")]
            eg = mdir / fam.ENGRAM_IQ4_FILE
            ds = mdir / fam.DSPARK_FILE
            mm = mdir / fam.MMPROJ_FILE
            for p in (*s_iq1s, *s_iq1m, eg, ds, mm):
                p.write_bytes(b"GGUF")
            cfg1 = data / "strata-deepseek-v4.1-flash-gsq-rco-iq1_s.json"
            cfg2 = data / "strata-deepseek-v4.1-flash-gsq-rco-iq1_m.json"
            cfg1.write_text(json.dumps({
                "arch": "deepseek41", "exe": "component:strata-dsv41", "model_name": "deepseek-v4.1-flash-gsq-rco-iq1_s",
                "args": ["--model", str(s_iq1s[0]), "--engram", str(eg), "--dspark-gguf", str(ds), "--mmproj", str(mm)],
                fam.ENGRAM_CONFIG_KEY: str(eg), fam.DSPARK_CONFIG_KEY: str(ds), fam.VISION_CONFIG_KEY: str(mm),
            }), encoding="utf-8")
            cfg2.write_text(json.dumps({
                "arch": "deepseek41", "exe": "component:strata-dsv41", "model_name": "deepseek-v4.1-flash-gsq-rco-iq1_m",
                "args": ["--model", str(s_iq1m[0]), "--engram", str(eg), "--dspark-gguf", str(ds), "--mmproj", str(mm)],
                fam.ENGRAM_CONFIG_KEY: str(eg), fam.DSPARK_CONFIG_KEY: str(ds), fam.VISION_CONFIG_KEY: str(mm),
            }), encoding="utf-8")
            # Deleting IQ1_S while IQ1_M exists deletes all 5 IQ1_S shards and keeps shared Engram/DSpark/mmproj
            p1 = model_delete.plan_delete(cfg1, all_configs=[cfg2], managed_roots=[data])
            self.assertEqual({x.name for x in p1["disk_files"]}, {x.name for x in s_iq1s})
            self.assertEqual({x.name for x in p1["kept_shared"]}, {eg.name, ds.name, mm.name})
            # Deleting the last build (IQ1_M alone) cleans up all 5 shards AND the exclusive companions
            p2 = model_delete.plan_delete(cfg2, all_configs=[], managed_roots=[data])
            self.assertEqual({x.name for x in p2["disk_files"]}, {x.name for x in (*s_iq1m, eg, ds, mm)})
            self.assertEqual(p2["kept_shared"], [])

    def test_plan_import_dsv41_completeness_and_partial_guards(self):
        from strata_control import models
        build = "GSQ-RCO-IQ2_XXS"
        shards = fam.shards_of(build)
        gguf_hdr = b"GGUF" + (3).to_bytes(4, "little") + b"\x00" * 56
        fake_sizes = {s: len(gguf_hdr) for s in shards}
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(fam.FILE_BYTES, fake_sizes, clear=False), \
                mock.patch.object(models, "inspect_metadata", return_value={"architecture": "deepseek41"}):
            root = Path(d)
            for s in shards:
                (root / s).write_bytes(gguf_hdr)
            # Complete 5-shard set: both folder and shard 1 are plausible
            for target in (root, root / shards[0]):
                plan = models.plan_import(str(target))
                self.assertEqual(plan["file_set_status"], "plausible")
                self.assertEqual(plan["candidate_selection"]["family"], fam.FAMILY)
                self.assertEqual(plan["candidate_selection"]["model"], build)
                self.assertEqual(plan["issues"], [])
            # Truncated shard 5 (header intact, shorter than published length): both rejected
            (root / shards[4]).write_bytes(gguf_hdr[:-8])
            for target in (root, root / shards[0]):
                plan = models.plan_import(str(target))
                self.assertEqual(plan["file_set_status"], "invalid_or_incomplete")
                self.assertIsNone(plan["candidate_selection"])
                self.assertIn("incomplete_or_invalid_shard_set", plan["issues"])
            # Full-size shard 5 with sibling .part file: both folder and shard 1 rejected
            (root / shards[4]).write_bytes(gguf_hdr)
            part = root / (shards[4] + ".part")
            part.write_bytes(b"wip")
            for target in (root, root / shards[0]):
                plan = models.plan_import(str(target))
                self.assertEqual(plan["file_set_status"], "invalid_or_incomplete")
                self.assertIsNone(plan["candidate_selection"])
                self.assertIn("incomplete_or_invalid_shard_set", plan["issues"])
            # Missing shard 5: both folder and shard 1 rejected and name the missing shard
            part.unlink()
            (root / shards[4]).unlink()
            for target in (root, root / shards[0]):
                plan = models.plan_import(str(target))
                self.assertEqual(plan["file_set_status"], "invalid_or_incomplete")
                self.assertIsNone(plan["candidate_selection"])
                self.assertIn("incomplete_or_invalid_shard_set", plan["issues"])
                self.assertEqual(plan["missing_shards"], [shards[4]])


class Dsv41KindBareVision(unittest.TestCase):
    """A bare --vision (from Advanced extra --vision on, via as_argv_changes -> valueless True, then
    persisted in user_args) must not reach strata-dsv41: --vision on|off would swallow the next
    token (e.g. `--vision --vision-mode gpu` -> `unknown option gpu`)."""

    def test_bare_vision_is_dropped_and_vision_mode_survives(self):
        from serve import dsv41_kind

        cfg = {
            "args": ["--model", "x.gguf", "--mmproj", "/m.gguf", "--vision", "--vision-mode", "gpu", "--parallel", "4"],
            "user_args": ["--mmproj", "/m.gguf", "--vision", "--vision-mode", "gpu"],
            fam.VISION_CONFIG_KEY: "/m.gguf", fam.VISION_DEVICE_KEY: "gpu", "parallel": 4,
        }
        args = dsv41_kind.engine_args(cfg, announce=False)
        self.assertNotIn("--vision", args)
        self.assertEqual(args[args.index("--vision-mode") + 1], "gpu")
        self.assertIn("--mmproj", args)
        self.assertIn("--parallel", args)

    def test_explicit_vision_off_pair_is_kept(self):
        from serve import dsv41_kind

        args = dsv41_kind.engine_args({"args": ["--model", "x.gguf", "--vision", "off"], fam.VISION_CONFIG_KEY: None}, announce=False)
        self.assertEqual(args[args.index("--vision") + 1], "off")

    def test_stale_bare_vision_in_user_args_does_not_replace_explicit_pair(self):
        # A stale bare --vision persisted in user_args must not replace an explicit --vision off
        # pair in args during user_args.merge (the pair was lost when filtering only after merge).
        from serve import dsv41_kind

        cfg = {
            "args": ["--model", "x.gguf", "--vision", "off", "--parallel", "4"],
            "user_args": ["--vision", "--vision-mode", "gpu"],
            fam.VISION_CONFIG_KEY: "/mm.gguf", fam.VISION_DEVICE_KEY: "gpu",
        }
        args = dsv41_kind.engine_args(cfg, announce=False)
        self.assertEqual(args[args.index("--vision") + 1], "off")
        self.assertEqual(args[args.index("--vision-mode") + 1], "gpu")

    def test_explicit_pair_in_user_args_survives_bare_args(self):
        from serve import dsv41_kind

        cfg = {
            "args": ["--model", "x.gguf", "--vision", "--parallel", "4"],
            "user_args": ["--vision", "on"],
            fam.VISION_CONFIG_KEY: None,
        }
        args = dsv41_kind.engine_args(cfg, announce=False)
        self.assertEqual(args[args.index("--vision") + 1], "on")


if __name__ == "__main__":
    unittest.main()
