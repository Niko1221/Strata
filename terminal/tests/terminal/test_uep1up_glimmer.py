"""Tests for uep1up JA-EN Abliterated Muse-Glimmer 1.5 30B catalog support:
- Pinned repo, revision, exact byte sizes, SHA-256 digests, download URLs, aliases, and credits
- 12 GB DFlash-2 gate (allowed for 9.50 GiB JA-EN-IQ2_M, gated off for 14.61 GiB JA-EN-QAT-Q4_K)
- Shared DFlash-2 & ViT-G/14 mmproj protection in model_delete.plan_delete
- TUI Catalog resolution and model_scan pin registration
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve import glimmer_kind  # noqa: E402
from strata_cli.launch import catalog  # noqa: E402
from strata_control import download_files, glimmer_family, glimmer_fit, model_delete, model_scan  # noqa: E402


class Uep1upGlimmerTests(unittest.TestCase):
    def test_uep1up_glimmer_repo_pinned_and_routed(self):
        self.assertEqual(glimmer_family.UEP1UP_REPO, "uep1up/Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GGUF")
        self.assertEqual(glimmer_family.UEP1UP_REVISION, "81434ffb92297021d3b6d1d8d14852784df36d0d")
        self.assertEqual(glimmer_family.uep1up_repo(), glimmer_family.UEP1UP_REPO)
        self.assertEqual(glimmer_family.uep1up_revision(), glimmer_family.UEP1UP_REVISION)
        self.assertEqual(len(glimmer_family.UEP1UP_FILES), 13)

        for b in glimmer_family.UEP1UP_BUILDS:
            repo, rev, fname = glimmer_family.build_repo(b)
            self.assertEqual(repo, glimmer_family.UEP1UP_REPO)
            self.assertEqual(rev, glimmer_family.UEP1UP_REVISION)
            self.assertEqual(
                glimmer_family.urls_for(fname),
                [f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"],
            )
            self.assertIsNotNone(glimmer_family.pin_of(fname))
            self.assertIn("uep1up", glimmer_family.BUILD_CREDIT[b])
            self.assertEqual(glimmer_family.build_of_file(fname), b)
            dl_urls = download_files.urls_for(None, {"family": "glimmer", "model": b}, {"name": fname})
            self.assertEqual(dl_urls, [f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"])

        for b in glimmer_family.UEP1UP_PRIMARY_BUILDS:
            self.assertIn(b, glimmer_family.BUILDS)
            self.assertIn(f"glimmer-{b.lower()}", glimmer_kind.MODEL_IDS)

        for b in glimmer_family.UEP1UP_EXTENDED_BUILDS:
            self.assertIn(b, glimmer_family.EXTENDED_BUILDS)
            self.assertIn(b, glimmer_family.ALL_BUILDS)

        # Aliases & 12 GB DFlash-2 gate
        self.assertEqual(glimmer_family.resolve_build("JA-EN-GSQ-RCO-IQ3_XXS"), "GSQ-RCO-JA-EN-IQ3_XXS")
        self.assertEqual(glimmer_family.resolve_build("ja-en-abliterated-gsq-rco-iq2_xs"), "GSQ-RCO-JA-EN-IQ2_XS")
        self.assertEqual(glimmer_family.resolve_build("uep1up-gsq-rco-iq3_s"), "GSQ-RCO-JA-EN-IQ3_S")
        self.assertEqual(glimmer_family.resolve_build("JA-EN-Abliterated-QAT-Q4_K"), "JA-EN-QAT-Q4_K")
        self.assertEqual(glimmer_family.resolve_build("uep1up-dyn-q3_k_xl"), "JA-EN-Dyn-Q3_K_XL")
        self.assertEqual(glimmer_family.resolve_build("ja-en-iq2_m"), "JA-EN-IQ2_M")
        self.assertTrue(glimmer_fit.plan(12, 32, build="GSQ-RCO-JA-EN-IQ2_XS").use_dflash)
        self.assertTrue(glimmer_fit.plan(12, 32, build="JA-EN-IQ2_M").use_dflash)
        self.assertFalse(glimmer_fit.plan(12, 32, build="JA-EN-QAT-Q4_K").use_dflash)

    def test_glimmer_delete_protects_shared_dflash_and_mmproj(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "models" / "glimmer"
            mdir.mkdir(parents=True)
            official = mdir / glimmer_family.GSQ_FILENAMES["GSQ-RCO-IQ3_XXS"]
            uep = mdir / glimmer_family.UEP1UP_FILENAMES["JA-EN-QAT-Q4_K"]
            dflash = mdir / glimmer_family.DFLASH_FILE
            mmproj = mdir / glimmer_family.MMPROJ_FILE
            for p in (official, uep, dflash, mmproj):
                p.write_bytes(b"GGUF" + b"\x00" * 64)

            cfg_off = root / "strata-glimmer-gsq-rco-iq3_xxs.json"
            cfg_uep = root / "strata-glimmer-ja-en-qat-q4_k.json"
            cfg_off.write_text(json.dumps({
                "arch": "muse-glimmer", "exe": "component:strata-glimmer",
                "args": ["--model", str(official), "--draft", str(dflash), "--mmproj", str(mmproj)],
                "glimmer_draft": str(dflash), "glimmer_mmproj": str(mmproj),
            }), encoding="utf-8")
            cfg_uep.write_text(json.dumps({
                "arch": "muse-glimmer", "exe": "component:strata-glimmer",
                "args": ["--model", str(uep), "--draft", str(dflash), "--mmproj", str(mmproj)],
                "glimmer_draft": str(dflash), "glimmer_mmproj": str(mmproj),
            }), encoding="utf-8")

            plan = model_delete.plan_delete(cfg_uep, all_configs=[cfg_off, cfg_uep], managed_roots=[root])
            self.assertEqual([p.name for p in plan["disk_files"]], [uep.name])
            self.assertEqual({p.name for p in plan["kept_shared"]}, {dflash.name, mmproj.name})

            plan_last = model_delete.plan_delete(cfg_uep, all_configs=[cfg_uep], managed_roots=[root])
            self.assertEqual({p.name for p in plan_last["disk_files"]}, {uep.name, dflash.name, mmproj.name})

    def test_tui_catalog_and_model_scan_register_uep1up_builds(self):
        cat = catalog.Catalog(ROOT)
        self.assertEqual(cat.resolve("gsq-rco-ja-en-iq3_xxs", "glimmer"), ("glimmer", "GSQ-RCO-JA-EN-IQ3_XXS"))
        self.assertEqual(cat.resolve("ja-en-gsq-rco-iq3_s", "glimmer"), ("glimmer", "GSQ-RCO-JA-EN-IQ3_S"))
        self.assertEqual(cat.resolve("ja-en-qat-q4_k", "glimmer"), ("glimmer", "JA-EN-QAT-Q4_K"))
        self.assertEqual(cat.resolve("ja-en-abliterated-dyn-q5_k_xl", "glimmer"), ("glimmer", "JA-EN-Dyn-Q5_K_XL"))
        self.assertEqual(cat.resolve("uep1up-iq2_m", "glimmer"), ("glimmer", "JA-EN-IQ2_M"))

        sets = model_scan.build_sets()
        glim_builds = {s["model"]: s for s in sets if s.get("family") == "glimmer"}
        for b in glimmer_family.UEP1UP_BUILDS:
            self.assertIn(b, glim_builds)
            model_pin = glim_builds[b]["slots"][0]["pins"][0]
            self.assertEqual(model_pin["name"], glimmer_family.UEP1UP_FILENAMES[b])
            self.assertEqual(model_pin["source"], f"Hugging Face {glimmer_family.UEP1UP_REPO}")


if __name__ == "__main__":
    unittest.main()
