"""Comprehensive tests for Kujirachan CHiPS-Abliterated support across Muse-Glimmer 1.5 and NemoChonk-Nano-95B-A7B:
- Catalog, pins, URLs, aliases, credits, and fit planning for all 3 natively-compatible Kujirachan repos
- Strict gate keeping unreleased ISTA-DASLab NemoChonk GSQ-RCO hidden (`gsqrco_released: false`)
- Non-colliding local filenames + shared companion delete safety (`model_delete.plan_delete`)
- Tailored import guidance pointing Kujirachan NemoChonk GGUFs to native CHiPS-Ultra / CHiPS-Compact `.strata` packs
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve import glimmer_kind, nemochonk_kind  # noqa: E402
from strata_cli.launch import adopt, catalog  # noqa: E402
from strata_control import download_files, glimmer_family, glimmer_fit, model_delete, models, nemochonk_family, nemochonk_fit  # noqa: E402
from tests.terminal.test_nemochonk_gguf_import import make_gguf  # noqa: E402


class KujirachanGlimmerTests(unittest.TestCase):
    def test_both_kujirachan_glimmer_repos_pinned_and_routed(self):
        self.assertEqual(glimmer_family.KUJIRACHAN_GSQ_REPO, "Kujirachan/Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-GGUF")
        self.assertEqual(glimmer_family.KUJIRACHAN_GSQ_REVISION, "9e3e604a7b647394e010210f46a21a3c8cc1be33")
        self.assertEqual(glimmer_family.KUJIRACHAN_UNSLOTH_REPO, "Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF")
        self.assertEqual(glimmer_family.KUJIRACHAN_UNSLOTH_REVISION, "aabba3b4719fd57174013a62edaf77c0accb6708")
        self.assertEqual(len(glimmer_family.KUJIRACHAN_GSQ_FILES), 4)
        self.assertEqual(len(glimmer_family.KUJIRACHAN_UNSLOTH_FILES), 16)

        for b in glimmer_family.KUJIRACHAN_GSQ_BUILDS:
            repo, rev, fname = glimmer_family.build_repo(b)
            self.assertEqual(repo, glimmer_family.KUJIRACHAN_GSQ_REPO)
            self.assertEqual(rev, glimmer_family.KUJIRACHAN_GSQ_REVISION)
            self.assertEqual(
                glimmer_family.urls_for(fname),
                [f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"],
            )
            self.assertIsNotNone(glimmer_family.pin_of(fname))
            self.assertIn("Kujirachan", glimmer_family.BUILD_CREDIT[b])
            self.assertIn(f"glimmer-{b.lower()}", glimmer_kind.MODEL_IDS)

        for b in glimmer_family.KUJIRACHAN_UNSLOTH_BUILDS:
            repo, rev, fname = glimmer_family.build_repo(b)
            self.assertEqual(repo, glimmer_family.KUJIRACHAN_UNSLOTH_REPO)
            self.assertEqual(rev, glimmer_family.KUJIRACHAN_UNSLOTH_REVISION)
            self.assertEqual(
                glimmer_family.urls_for(fname),
                [f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"],
            )
            self.assertIsNotNone(glimmer_family.pin_of(fname))
            self.assertIn("Kujirachan", glimmer_family.BUILD_CREDIT[b])

        # Aliases & 12 GB DFlash-2 gate
        self.assertEqual(glimmer_family.resolve_build("GSQ-RCO-CHiPS-Abliterated-IQ3_XXS"), "GSQ-RCO-CHiPS-IQ3_XXS")
        self.assertEqual(glimmer_family.resolve_build("CHiPS-Abliterated-UD-Q4_K_XL"), "CHiPS-UD-Q4_K_XL")
        self.assertTrue(glimmer_fit.plan(12, 32, build="GSQ-RCO-CHiPS-IQ2_XS").use_dflash)
        self.assertFalse(glimmer_fit.plan(12, 32, build="GSQ-RCO-CHiPS-IQ3_S").use_dflash)

    def test_glimmer_delete_protects_shared_dflash_and_mmproj(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "models" / "glimmer"
            mdir.mkdir(parents=True)
            official = mdir / glimmer_family.GSQ_FILENAMES["GSQ-RCO-IQ3_XXS"]
            chips = mdir / glimmer_family.KUJIRACHAN_GSQ_FILENAMES["GSQ-RCO-CHiPS-IQ3_XXS"]
            dflash = mdir / glimmer_family.DFLASH_FILE
            mmproj = mdir / glimmer_family.MMPROJ_FILE
            for p in (official, chips, dflash, mmproj):
                p.write_bytes(b"GGUF" + b"\x00" * 64)

            cfg_off = root / "strata-glimmer-gsq-rco-iq3_xxs.json"
            cfg_chips = root / "strata-glimmer-gsq-rco-chips-iq3_xxs.json"
            cfg_off.write_text(json.dumps({
                "arch": "muse-glimmer", "exe": "component:strata-glimmer",
                "args": ["--model", str(official), "--draft", str(dflash), "--mmproj", str(mmproj)],
                "glimmer_draft": str(dflash), "glimmer_mmproj": str(mmproj),
            }), encoding="utf-8")
            cfg_chips.write_text(json.dumps({
                "arch": "muse-glimmer", "exe": "component:strata-glimmer",
                "args": ["--model", str(chips), "--draft", str(dflash), "--mmproj", str(mmproj)],
                "glimmer_draft": str(dflash), "glimmer_mmproj": str(mmproj),
            }), encoding="utf-8")

            # Deleting Kujirachan build deletes its own GGUF, keeps shared dflash & mmproj
            plan = model_delete.plan_delete(cfg_chips, all_configs=[cfg_off, cfg_chips], managed_roots=[root])
            self.assertEqual([p.name for p in plan["disk_files"]], [chips.name])
            self.assertEqual({p.name for p in plan["kept_shared"]}, {dflash.name, mmproj.name})

            # Deleting the last remaining build frees the companions too
            plan_last = model_delete.plan_delete(cfg_chips, all_configs=[cfg_chips], managed_roots=[root])
            self.assertEqual({p.name for p in plan_last["disk_files"]}, {chips.name, dflash.name, mmproj.name})


class KujirachanNemochonkTests(unittest.TestCase):
    def test_chips_strata_sources_remote_mapping_and_gsqrco_gate(self):
        data = json.loads(nemochonk_family.SOURCES_FILE.read_text(encoding="utf-8"))
        # Official ISTA-DASLab NemoChonk GSQ-RCO GGUFs are now public and released (0.2.42)
        self.assertIs(data["gsqrco_released"], True)
        self.assertEqual(len(data["gsqrco_sources"]), 3)
        self.assertIn("ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF", data["gsqrco_sources"][0]["base"])
        self.assertIn("modelscope.cn/models/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF", data["gsqrco_sources"][2]["base"])
        self.assertTrue(nemochonk_family.gsqrco_released())
        self.assertTrue(nemochonk_family.gsqrco_shown(env={}))

        # Kujirachan CHiPS-Abliterated .strata packs ARE public and routed to Kujirachan's HF repo
        self.assertTrue(nemochonk_family.chips_released())
        for build, remote_name in (("CHiPS-Ultra", "NemoChonk-Nano-95B-A7B-Ultra.strata"),
                                   ("CHiPS-Compact", "NemoChonk-Nano-95B-A7B-Compact.strata")):
            local_name = nemochonk_family.build_file(build)
            self.assertNotEqual(local_name, remote_name)  # non-colliding local name
            srcs = nemochonk_family.sources_for_file(local_name, env={})
            self.assertEqual(len(srcs), 1)
            self.assertIn("Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata", srcs[0]["base"])
            url = nemochonk_family.urls_for(local_name, srcs[0])[0]
            self.assertTrue(url.endswith("/" + remote_name), url)
            self.assertEqual(nemochonk_family.resolve_build(build.lower()), build)
            self.assertIn(f"nemochonk-{build.lower()}", nemochonk_kind.MODEL_IDS)
            # Fit math matches Ultra/Compact identically
            base_b = build.removeprefix("CHiPS-")
            self.assertEqual(nemochonk_fit.experts_gib(build), nemochonk_fit.experts_gib(base_b))

        # Companions still route to official multi-host sources (same SHA-256)
        self.assertEqual(len(nemochonk_family.sources_for_file(nemochonk_family.DMTP5_FILE, env={})), 3)
        self.assertEqual(len(nemochonk_family.sources_for_file(nemochonk_family.VISION_FILE, env={})), 3)

        # download_files routes CHiPS pack to Kujirachan HF with remote filename
        dl_urls = download_files.urls_for(None, {"family": "nemochonk", "model": "CHiPS-Ultra"}, {"name": nemochonk_family.build_file("CHiPS-Ultra")})
        self.assertEqual(len(dl_urls), 1)
        self.assertIn("Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata", dl_urls[0])
        self.assertTrue(dl_urls[0].endswith("/NemoChonk-Nano-95B-A7B-Ultra.strata"))

    def test_nemochonk_chips_gguf_import_points_to_native_chips_strata(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-Q3_K_XL.gguf"
            p.write_bytes(make_gguf(tokens=131_072, merges=532_391))
            plan = models.plan_import(str(p))
            self.assertIsNone(plan["candidate_selection"])
            self.assertEqual(plan["issues"], ["nemochonk_gguf_unsupported"])
            self.assertTrue(any("CHiPS-Ultra" in m and "CHiPS-Compact" in m for m in plan["messages"]), plan["messages"])

            cfg, probs = adopt.plan(
                family="nemochonk", model="UD-Q3_K_XL", model_dir=p, data_dir=Path(td) / "data",
                src=ROOT, context=32768, kv=None, model_name="m", family_def={}, log=Path(td) / "x.log", backend="cuda",
            )
            self.assertIsNone(cfg)
            self.assertIn("CHiPS-Ultra", probs[0])

    def test_nemochonk_delete_protects_shared_dmtp5_and_vision(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "models" / "nemochonk"
            mdir.mkdir(parents=True)
            off = mdir / nemochonk_family.MODEL_FILES["Ultra"]
            chips = mdir / nemochonk_family.MODEL_FILES["CHiPS-Ultra"]
            dmtp = mdir / nemochonk_family.DMTP5_FILE
            vis = mdir / nemochonk_family.VISION_FILE
            for p in (off, chips, dmtp, vis):
                p.write_bytes(b"STRATA\x00\x01" + b"\x00" * 64)

            cfg_off = root / "strata-nemochonk-ultra.json"
            cfg_chips = root / "strata-nemochonk-chips-ultra.json"
            cfg_off.write_text(json.dumps({
                "arch": "nemochonk", "exe": "component:strata-nemochonk",
                "args": ["--model", str(off), "--vision", str(vis), "--dmtp5", str(dmtp)],
                "nemochonk_vision": str(vis), "nemochonk_dmtp5": str(dmtp),
            }), encoding="utf-8")
            cfg_chips.write_text(json.dumps({
                "arch": "nemochonk", "exe": "component:strata-nemochonk",
                "args": ["--model", str(chips), "--vision", str(vis), "--dmtp5", str(dmtp)],
                "nemochonk_vision": str(vis), "nemochonk_dmtp5": str(dmtp),
            }), encoding="utf-8")

            plan = model_delete.plan_delete(cfg_chips, all_configs=[cfg_off, cfg_chips], managed_roots=[root])
            self.assertEqual([p.name for p in plan["disk_files"]], [chips.name])
            self.assertEqual({p.name for p in plan["kept_shared"]}, {dmtp.name, vis.name})

    def test_tui_catalog_resolves_kujirachan_builds(self):
        cat = catalog.Catalog(ROOT)
        self.assertEqual(cat.resolve("chips-ultra", "nemochonk"), ("nemochonk", "CHiPS-Ultra"))
        self.assertEqual(cat.resolve("chips-compact", "nemochonk"), ("nemochonk", "CHiPS-Compact"))
        self.assertEqual(cat.resolve("gsq-rco-chips-iq3_xxs", "glimmer"), ("glimmer", "GSQ-RCO-CHiPS-IQ3_XXS"))
        self.assertEqual(cat.resolve("chips-ud-q4_k_xl", "glimmer"), ("glimmer", "CHiPS-UD-Q4_K_XL"))
        self.assertEqual(cat.resolve("chips-abliterated-ud-q3_k_xl", "glimmer"), ("glimmer", "CHiPS-UD-Q3_K_XL"))


if __name__ == "__main__":
    unittest.main()
