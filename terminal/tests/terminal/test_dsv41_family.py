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
    def test_five_gsqrco_quants_and_sizes(self):
        self.assertEqual(
            fam.BUILDS,
            ("GSQ-RCO-1.25", "GSQ-RCO-1.5", "GSQ-RCO-1.75", "GSQ-RCO-2.0", "GSQ-RCO-2.25"),
        )
        self.assertEqual(fam.BUILD_SIZE_GIB["GSQ-RCO-1.25"], 80.7)
        self.assertEqual(fam.BUILD_SIZE_GIB["GSQ-RCO-1.5"], 96.7)
        self.assertEqual(fam.BUILD_SIZE_GIB["GSQ-RCO-1.75"], 112.7)
        self.assertEqual(fam.BUILD_SIZE_GIB["GSQ-RCO-2.0"], 129.3)
        self.assertEqual(fam.BUILD_SIZE_GIB["GSQ-RCO-2.25"], 144.8)
        for b in fam.BUILDS:
            self.assertEqual(fam.resolve_build(b), b)
            self.assertTrue(fam.build_file(b).endswith(".gguf"))
        self.assertEqual(fam.resolve_build("1.25"), "GSQ-RCO-1.25")
        self.assertEqual(fam.resolve_build("2.00bpw"), "GSQ-RCO-2.0")
        self.assertEqual(fam.build_of_file("1.5.gguf"), "GSQ-RCO-1.5")
        self.assertEqual(fam.build_of_file("DeepSeek-V4.1-Flash-1214-GSQ-RCO-2.25.gguf"), "GSQ-RCO-2.25")

    def test_single_constant_repo_and_env_override(self):
        self.assertEqual(fam.GSQ_REPO, "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF")
        doc = json.loads((ROOT / "data" / "dsv41-sources.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["gsq_repo"], fam.GSQ_REPO)
        with mock.patch.dict(os.environ, {fam.SOURCE_ENV: ""}, clear=False):
            self.assertEqual(
                fam.sources("GSQ-RCO-1.25"),
                [f"https://huggingface.co/{fam.GSQ_REPO}/resolve/main/DeepSeek-V4.1-Flash-1214-GSQ-RCO-1.25.gguf"],
            )
        with mock.patch.dict(os.environ, {fam.SOURCE_ENV: "https://mirror.example.test/ds41"}, clear=False):
            self.assertEqual(
                fam.sources("GSQ-RCO-1.25"),
                ["https://mirror.example.test/ds41/DeepSeek-V4.1-Flash-1214-GSQ-RCO-1.25.gguf"],
            )
            self.assertEqual(
                fam.companion_url(fam.DSPARK_FILE),
                "https://mirror.example.test/ds41/dspark.gguf",
            )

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
        self.assertEqual(fam.ENGRAM_IQ4_BYTES, 110_595_290_400)
        self.assertEqual(fam.ENGRAM_IQ4_GIB, 103.00)
        self.assertEqual(fam.ENGRAM_MXFP8_GIB, 189.12)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = root / "1.25.gguf"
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
        self.assertEqual(p12.build, "GSQ-RCO-1.25")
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
            m = root / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-1.25.gguf"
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
            self.assertIn("--vision-resident", argv32)

    def test_fit_row_schema_keys(self):
        row = fit.fit_row("GSQ-RCO-1.25", 12.0, 96.0)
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


if __name__ == "__main__":
    unittest.main()
