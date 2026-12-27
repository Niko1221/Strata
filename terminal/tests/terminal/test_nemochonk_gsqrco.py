"""NemoChonk-Nano-95B-A7B GSQ-RCO GGUF integration: verified metadata, URL-swap-ready release gate,
compact trunk + RAM embeddings + VRAM residency math, unified ncx flags, DMTP-5 & Vision defaults,
and serve layer parity (without breaking existing Ultra, Compact, or legacy community GGUF behavior)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sparse_sized import sparse_sized

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import nemochonk_kind as K
from strata_control import nemochonk_family as F
from strata_control import nemochonk_fit as N

RTX5090 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "arch": "120", "vram_gb": 31.4}
RTX4090 = {"index": 0, "name": "NVIDIA GeForce RTX 4090", "arch": "89", "vram_gb": 23.5}
RTX3090 = {"index": 0, "name": "NVIDIA GeForce RTX 3090", "arch": "86", "vram_gb": 23.6}
RTX5080 = {"index": 0, "name": "NVIDIA GeForce RTX 5080", "arch": "120", "vram_gb": 15.5}
RTX2080 = {"index": 0, "name": "NVIDIA GeForce RTX 2080 Ti", "arch": "75", "vram_gb": 11.0}
R9700 = {"index": 0, "name": "AMD Radeon AI PRO R9700", "arch": "gfx1201", "vram_gb": 31.9}
GB10 = {"index": 0, "name": "NVIDIA GB10", "arch": "121", "uma": True}
STRIX_HALO = {"index": 0, "name": "AMD Radeon 8060S", "arch": "gfx1151", "uma": True}

EXPECTED_META = {
    "GSQ-RCO-IQ3_S": ("NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf", 39_965_122_144, 37.22, 2.56, 1.50, 33.16),
    "GSQ-RCO-IQ3_XXS": ("NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf", 37_009_231_456, 34.47, 2.48, 1.50, 30.49),
    "GSQ-RCO-IQ2_S": ("NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf", 34_051_706_464, 31.71, 2.36, 1.50, 27.86),
    "GSQ-RCO-IQ2_XS": ("NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf", 31_086_095_968, 28.95, 2.20, 1.50, 25.25),
    "GSQ-RCO-IQ2_XXS": ("NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf", 28_141_301_344, 26.21, 2.18, 1.50, 22.54),
}


class MetadataAndReleaseGate(unittest.TestCase):
    def test_verified_gguf_header_metadata_and_sizes(self):
        self.assertEqual(F.GSQRCO_BUILDS, ("GSQ-RCO-IQ3_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ2_XS", "GSQ-RCO-IQ2_XXS"))
        self.assertEqual(F.GSQRCO_SMARTEST_BUILD, "GSQ-RCO-IQ3_S")
        self.assertEqual(F.GSQRCO_SMALLEST_BUILD, "GSQ-RCO-IQ2_XXS")
        self.assertEqual(F.OFFICIAL_BUILDS, ("Ultra", "Compact"))
        self.assertEqual(F.CHIPS_BUILDS, ("CHiPS-Ultra", "CHiPS-Compact"))
        self.assertEqual(F.BUILDS, ("Ultra", "Compact", "CHiPS-Ultra", "CHiPS-Compact"))
        self.assertEqual(F.ALL_BUILDS, ("GSQ-RCO-IQ3_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ2_XS", "GSQ-RCO-IQ2_XXS", "Ultra", "Compact", "CHiPS-Ultra", "CHiPS-Compact"))
        for build, (fname, size_b, gib, trunk, embd, moe) in EXPECTED_META.items():
            self.assertTrue(F.is_gsqrco_build(build))
            self.assertEqual(F.build_file(build), fname)
            self.assertEqual(F.GSQRCO_FILES[fname][0], size_b)
            self.assertEqual(len(F.GSQRCO_FILES[fname][1]), 64)
            self.assertEqual(F.size_of(fname), size_b)
            self.assertEqual(round(F.gib_of(fname), 2), gib)
            self.assertEqual(F.build_of_file(f"C:/models/{fname}"), build)
            self.assertEqual(F.build_of_model_name(F.model_key(build)), build)
            self.assertEqual(F.build_of_model_name(f"nemochonk-nano-95b-a7b-{build.lower()}"), build)
            self.assertEqual(N.trunk_gib(build), trunk)
            self.assertEqual(N.embd_ram_gib(build), embd)
            self.assertEqual(N.experts_gib(build), moe)
            self.assertEqual(N.section2_gib(build), 0.0)
            self.assertEqual(F.files_of(build), [fname, F.VISION_FILE])
            self.assertEqual(F.files_of(build, dmtp5=True), [fname, F.VISION_FILE, F.DMTP5_FILE])
            self.assertIn(build, F.BUILD_ABOUT)
        # Backward-compatible aliases resolve cleanly (bare IQ* remains in COMMUNITY_SIZES)
        self.assertEqual(F.resolve_build("GSQ-3.25"), "GSQ-RCO-IQ3_S")
        self.assertEqual(F.resolve_build("gsq-iq3_s"), "GSQ-RCO-IQ3_S")
        self.assertEqual(F.resolve_build("GSQ-3.0"), "GSQ-RCO-IQ3_XXS")
        self.assertEqual(F.resolve_build("GSQ-2.75"), "GSQ-RCO-IQ2_S")
        self.assertEqual(F.resolve_build("gsq-iq2_xs"), "GSQ-RCO-IQ2_XS")
        self.assertEqual(F.resolve_build("rco-iq2_xxs"), "GSQ-RCO-IQ2_XXS")

    def test_released_official_ista_daslab_sources_and_overrides(self):
        self.assertTrue(F.GSQRCO_RELEASED)
        self.assertEqual(F.GSQRCO_SOURCE_BASE, "")
        self.assertEqual(F.GSQRCO_REVISION, "e91443894077fb5c48c426c242fe05e277bf9137")
        data = json.loads(F.SOURCES_FILE.read_text(encoding="utf-8"))
        self.assertIs(data["gsqrco_released"], True)
        self.assertEqual(len(data["gsqrco_sources"]), 3)
        self.assertIn("ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/e91443894077fb5c48c426c242fe05e277bf9137", data["gsqrco_sources"][0]["base"])
        self.assertIn("ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/main", data["gsqrco_sources"][1]["base"])
        self.assertIn("modelscope.cn/models/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/master", data["gsqrco_sources"][2]["base"])
        self.assertTrue(F.gsqrco_released())
        srcs = F.gsqrco_sources(env={})
        self.assertEqual(len(srcs), 3)
        self.assertEqual(srcs[0]["site"], "huggingface.co")
        self.assertEqual(srcs[1]["site"], "huggingface.co")
        self.assertEqual(srcs[2]["site"], "modelscope.cn")
        self.assertTrue(F.gsqrco_shown(env={}))
        self.assertEqual(F.offered_builds(env={}), F.ALL_BUILDS)
        for gsq_b in F.GSQRCO_BUILDS:
            self.assertIn(gsq_b, F.offered_builds(env={}))
            url = F.urls_for(F.GSQRCO_MODEL_FILES[gsq_b], srcs[0])[0]
            self.assertTrue(url.endswith("/" + F.GSQRCO_MODEL_FILES[gsq_b]), url)

        # Custom source via env takes priority ahead of shipped sources
        env = {F.GSQRCO_SOURCE_ENV: "https://example.org/gsq/"}
        env_srcs = F.gsqrco_sources(env=env)
        self.assertEqual(env_srcs[0], {"kind": "http", "base": "https://example.org/gsq", "files": {}})
        self.assertEqual(
            F.urls_for(F.GSQRCO_MODEL_FILES["GSQ-RCO-IQ2_S"], env_srcs[0]),
            ["https://example.org/gsq/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf"],
        )
        self.assertEqual(F.sources_for_file(F.GSQRCO_MODEL_FILES["GSQ-RCO-IQ3_XXS"], env=env), env_srcs)

        # Custom shipped file with gsqrco_released=false still honors the gate
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "nemochonk-sources.json"
            p.write_text(json.dumps({
                "released": True,
                "sources": data["sources"],
                "gsqrco_released": False,
                "gsqrco_sources": [],
            }), encoding="utf-8")
            self.assertFalse(F.gsqrco_released(shipped=p))
            self.assertEqual(F.gsqrco_sources(env={}, shipped=p), [])
            self.assertEqual(F.offered_builds(env={}, shipped=p), F.BUILDS)
            self.assertEqual(F.offered_builds(env={F.GSQRCO_SHOW_ENV: "1"}, shipped=p), F.ALL_BUILDS)

    def test_local_gsqrco_file_on_disk_offers_and_disambiguates(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            g2s = d / F.GSQRCO_MODEL_FILES["GSQ-RCO-IQ2_S"]
            with open(g2s, "wb") as f:
                sparse_sized(f, F.GSQRCO_FILES[g2s.name][0])
            self.assertEqual(set(F.local_gsqrco_files(d)), {g2s.name})
            self.assertTrue(F.gsqrco_shown(env={}, folder=d))
            self.assertEqual(F.offered_builds(env={}, folder=d), F.ALL_BUILDS)
            self.assertEqual(F.local_model_in(d), g2s)
            # Coexists cleanly with .strata pack when build is named
            compact = d / F.MODEL_FILES["Compact"]
            compact.write_bytes(b"STRP")
            self.assertIsNone(F.local_model_in(d))
            self.assertEqual(F.local_model_in(d, build="GSQ-RCO-IQ2_S"), g2s)
            self.assertEqual(F.local_model_in(d, build="Compact"), compact)

    def test_no_hardcoded_hf_urls_in_python_modules(self):
        self.assertEqual(F.GSQRCO_SOURCE_BASE, "")
        for path in (
            ROOT / "strata_control" / "nemochonk_family.py",
            ROOT / "strata_control" / "nemochonk_fit.py",
            ROOT / "serve" / "nemochonk_kind.py",
        ):
            text = path.read_text(encoding="utf-8").lower()
            self.assertNotIn("huggingface.co/", text, f"hardcoded HF URL found in {path.name}")


class FitAndNcxFlags(unittest.TestCase):
    def test_engine_flags_uses_unified_ncx_for_gsqrco_and_pr_for_legacy_gguf(self):
        for fname in F.GSQRCO_MODEL_FILES.values():
            path = f"C:/models/{fname}"
            self.assertTrue(F.is_gsqrco_path(path))
            self.assertTrue(F.is_ncx_model_path(path))
            self.assertIs(N.engine_flags(path), N.PACK_ENGINE_FLAGS)
        # Legacy community GGUF keeps PR engine flags
        for legacy in ("C:/models/NemoChonk-Nano-95B-A7B-Preview-Q4_K_M.gguf", "C:/models/NemoChonk-MXFP4_MOE.gguf"):
            self.assertFalse(F.is_gsqrco_path(legacy))
            self.assertFalse(F.is_ncx_model_path(legacy))
            self.assertIs(N.engine_flags(legacy), N.ENGINE_FLAGS)

    def test_gsqrco_launch_plan_and_build_run_config_emit_ncx_flags(self):
        out = N.launch_plan("GSQ-RCO-IQ2_S", [RTX5090], 64.0, dmtp5_path="/m/D.strata", vision_path="/m/V.strata")
        a = out["args"]
        self.assertEqual(out["engine"], "ncx")
        self.assertEqual(out["format"], "gguf")
        self.assertEqual(a[a.index("--ctx") + 1], str(F.DEFAULT_CONTEXT))
        self.assertEqual(a[a.index("--dmtp5") + 1], "/m/D.strata")
        self.assertEqual(a[a.index("--vision") + 1], "/m/V.strata")
        self.assertEqual(a[a.index("--vision-mode") + 1], "gpu")
        for pr_only in ("--gpus", "--gpu-ids", "--promote", "--mtp", "--mtp-depth", "--mmproj", "--kv", "--elastic"):
            self.assertNotIn(pr_only, a)

        cfg = F.build_run_config(
            "C:/m/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf",
            "component:strata-nemochonk",
            [RTX5090],
            64.0,
            ctx=65536,
            mtp=True,
            mtp_gguf="C:/m/NemoChonk-Nano-95B-A7B-DMTP5.strata",
            mmproj="C:/m/NemoChonk-Nano-95B-A7B-Vision.strata",
        )
        self.assertEqual(cfg["args"][:4], ["--model", str(Path("C:/m/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf")), "--ctx", "65536"])
        self.assertIn("--dmtp5", cfg["args"])
        self.assertIn("--vision", cfg["args"])
        self.assertIn("--vision-mode", cfg["args"])
        self.assertNotIn("--mmproj", cfg["args"])
        self.assertNotIn("--promote", cfg["args"])

    def test_gsqrco_vision_device_policy_and_overrides(self):
        # <23 GiB discrete -> cpu (0 VRAM); >=24 GB (>=23 GiB w/ slack) & UMA -> gpu (aligned with App & standing rule)
        for gb, want in ((8, "cpu"), (12, "cpu"), (16, "cpu"), (20, "cpu"), (22, "cpu"), (23.6, "gpu"), (24, "gpu"), (32, "gpu"), (40, "gpu"), (48, "gpu"), (96, "gpu")):
            for b in F.GSQRCO_BUILDS:
                self.assertEqual(N.vision_device(None, gb, False, env={}, build=b), want, (b, gb))
                self.assertEqual(N.plan(b, [gb], 64.0)["vision_device"], want, (b, gb))
        self.assertEqual(N.plan("GSQ-RCO-IQ2_S", [], 128.0, unified=True)["vision_device"], "gpu")
        # User override always wins
        self.assertEqual(N.plan("GSQ-RCO-IQ2_S", [16], 64.0, vision_device_choice="gpu")["vision_device"], "gpu")
        self.assertEqual(N.plan("GSQ-RCO-IQ2_S", [32], 64.0, vision_device_choice="cpu")["vision_device"], "cpu")
        self.assertEqual(N.plan("GSQ-RCO-IQ2_S", [48], 64.0, vision_device_choice="cpu")["vision_device"], "cpu")

    def test_gsq_compact_trunk_and_32gb_residency(self):
        # Compact 2.36 GiB trunk (not 4.95 GiB) + 1.50 GiB RAM embeddings -> ~96-100% VRAM residency on 32 GB cards
        p32 = N.plan("GSQ-RCO-IQ2_S", [32.0], 64.0, vision=False)
        self.assertTrue(p32["fits"])
        self.assertEqual(p32["trunk_gib"], 2.36)
        self.assertEqual(p32["embd_ram_gib"], 1.50)
        self.assertGreaterEqual(p32["resident_pct"], 96.0)
        self.assertLessEqual(p32["resident_pct"], 100.0)

        # Smallest GGUF (IQ2_XXS, 26.21 GiB) fits 100% in 32 GB VRAM with headroom!
        p32_xxs = N.plan("GSQ-RCO-IQ2_XXS", [32.0], 64.0, vision=False)
        self.assertEqual((p32_xxs["tier"], p32_xxs["tier_mode"], p32_xxs["resident_pct"], p32_xxs["ssd_gib"]), ("vram", "A", 100.0, 0.0))

        p5090 = N.plan("GSQ-RCO-IQ2_S", [31.4], 64.0, vision=False)
        self.assertGreaterEqual(p5090["resident_pct"], 96.0)

        p32_cpu_vis = N.plan("GSQ-RCO-IQ2_S", [32.0], 64.0, vision=True, vision_device_choice="cpu")
        self.assertGreaterEqual(p32_cpu_vis["resident_pct"], 96.0)
        self.assertGreaterEqual(p32_cpu_vis["ram_use_gib"], 1.50 + 1.62)

        # Much higher residency than Compact (.strata 4.95 GiB trunk) on the same 32 GB card
        compact32 = N.plan("Compact", [32.0], 64.0, vision=False)
        self.assertGreater(p32["resident_pct"], compact32["resident_pct"] + 15.0)

        # 48 GB and 96 GB cards hold 100% of GSQ-RCO-IQ2_S experts in VRAM (tier A)
        p48 = N.plan("GSQ-RCO-IQ2_S", [48.0], 64.0)
        self.assertEqual((p48["tier"], p48["tier_mode"], p48["resident_pct"], p48["ssd_gib"]), ("vram", "A", 100.0, 0.0))
        self.assertAlmostEqual(p48["ram_use_gib"], 1.50, places=2)  # RAM embeddings only

        # 8 GB card gets compact fixed footprint (~3.47 GiB vs 6.16 GiB for .strata)
        p8 = N.plan("GSQ-RCO-IQ2_S", [8.0], 64.0, ctx=131_072)
        self.assertTrue(p8["fits"])
        self.assertGreater(p8["experts_vram_gib"], 3.5)

    def test_dmtp5_default_and_gsqrco_recommend(self):
        for c, backend, want in ((RTX5090, "cuda", True), (RTX4090, "cuda", True), (RTX3090, "cuda", True), (RTX5080, "cuda", True),
                                 (R9700, "hip", True), (RTX2080, "cuda", False)):
            self.assertEqual(N.plan("GSQ-RCO-IQ2_S", [c["vram_gb"]], 128.0, card=c, backend=backend)["dmtp5"], want, c["name"])
            self.assertEqual(N.default_drafting("GSQ-RCO-IQ2_S", [c], 128.0, backend=backend), want, c["name"])
        self.assertTrue(N.default_drafting("GSQ-RCO-IQ3_XXS", [GB10], 128.0, backend="cuda", unified=True))
        self.assertTrue(N.default_drafting("GSQ-RCO-IQ3_S", [STRIX_HALO], 128.0, backend="hip", unified=True))
        self.assertEqual(N.recommend_gsqrco([48.0], 64.0), "GSQ-RCO-IQ3_S")
        self.assertEqual(N.recommend_gsqrco([24.0], 32.0), "GSQ-RCO-IQ3_S")             # compact trunk lets IQ3_S fit 24G VRAM + 32G RAM cleanly
        self.assertEqual(N.recommend_gsqrco([16.0], 32.0), "GSQ-RCO-IQ2_S")             # 16G VRAM + 32G RAM fits IQ2_S cleanly
        self.assertEqual(N.recommend_gsqrco([12.0], 32.0), "GSQ-RCO-IQ2_XS")            # 12G VRAM + 32G RAM fits IQ2_XS cleanly
        self.assertEqual(N.recommend_gsqrco([8.0], 32.0), "GSQ-RCO-IQ2_XXS")            # 8G VRAM + 32G RAM picks smallest IQ2_XXS cleanly
        self.assertEqual(N.recommend([24.0], 32.0), "Compact")                          # default behavior unchanged
        self.assertEqual(N.recommend([24.0], 32.0, include_gsqrco=True), "GSQ-RCO-IQ3_S")
        self.assertEqual(N.recommend([12.0], 32.0, include_gsqrco=True), "GSQ-RCO-IQ2_XS")


class ServeLayer(unittest.TestCase):
    def test_model_ids_and_ncx_args_for_gsqrco(self):
        for mid in (
            "nemochonk-gsq-rco-iq3_s", "nemochonk-gsq-rco-iq3_xxs", "nemochonk-gsq-rco-iq2_s", "nemochonk-gsq-rco-iq2_xs", "nemochonk-gsq-rco-iq2_xxs",
            "nemochonk-nano-95b-a7b-gsq-rco-iq3_s", "nemochonk-nano-95b-a7b-gsq-rco-iq2_xxs",
            "nemochonk-gsq-2.75", "nemochonk-gsq-3.0", "nemochonk-gsq-3.25",
        ):
            self.assertIn(mid, K.MODEL_IDS)
        gsq_path = "C:/m/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf"
        base = ["--model", gsq_path, "--ctx", "131072"]
        cfg = {
            "arch": "nemochonk",
            "args": list(base),
            "nemochonk_dmtp5": "C:/m/NemoChonk-Nano-95B-A7B-DMTP5.strata",
            "nemochonk_vision": "C:/m/NemoChonk-Nano-95B-A7B-Vision.strata",
            "nemochonk_vision_device": "gpu",
        }
        with mock.patch.object(K, "_ram_now", return_value=(64.0, 60.0)), \
                mock.patch.object(K, "_card_gib", return_value=31.4), \
                mock.patch.object(K, "_lead_card", return_value={"vendor": "nvidia", "name": "NVIDIA GeForce RTX 5090"}):
            got = K.engine_args(cfg, announce=False)
        self.assertEqual(got[got.index("--dmtp5") + 1], cfg["nemochonk_dmtp5"])
        self.assertEqual(got[got.index("--vision") + 1], cfg["nemochonk_vision"])
        self.assertEqual(got[got.index("--vision-mode") + 1], "gpu")
        self.assertEqual(float(got[got.index("--ram-gib") + 1]), 27.86)     # capped at GSQ-RCO-IQ2_S's 27.86 GiB MoE
        self.assertEqual(got[got.index("--vram-gib") + 1], "29.15")         # 31.4 - 0.35 (DMTP-5) - 1.9 (GPU vision)

        # On tight RAM, GSQ-RCO's 1.50 GiB RAM embeddings are reserved out of --ram-gib
        with mock.patch.object(K, "_ram_now", return_value=(32.0, 28.0)), \
                mock.patch.object(K, "_card_gib", return_value=16.0), \
                mock.patch.object(K, "_lead_card", return_value=None):
            tight = K.engine_args({"arch": "nemochonk", "args": list(base), "nemochonk_vision_device": "cpu", "nemochonk_vision_ram_gib": 1.62}, announce=False)
        self.assertAlmostEqual(float(tight[tight.index("--ram-gib") + 1]), 28.0 - 2.0 - 1.62 - 1.50, places=2)

        # Missing DMTP-5 key on a drafting card emits the drafting note for GSQ-RCO GGUFs too
        with mock.patch.object(K, "_lead_card", return_value={"vendor": "nvidia", "name": "NVIDIA GeForce RTX 5090"}), \
                mock.patch.object(K, "_card_gib", return_value=31.4):
            self.assertEqual(K.drafting_default_note({"args": list(base)}, list(base)), F.DRAFT_NOT_DOWNLOADED_WORDS)


if __name__ == "__main__":
    unittest.main()
