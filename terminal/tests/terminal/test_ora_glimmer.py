"""Unit tests for Ora Computing Muse-Glimmer 1.5 GGUF catalog support (`Ora-3.1bpw` and `Ora-2.5bpw`)."""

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
from strata_control import glimmer_family, glimmer_fit, model_delete  # noqa: E402


class OraGlimmerTests(unittest.TestCase):
    def test_ora_repo_pinned_and_routed(self):
        self.assertEqual(glimmer_family.ORA_REPO, "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF")
        self.assertEqual(glimmer_family.ORA_REVISION, "a3a81973fb4231246bbf498d35529167044295cf")
        self.assertEqual(glimmer_family.ora_repo(), glimmer_family.ORA_REPO)
        self.assertEqual(glimmer_family.ora_revision(), glimmer_family.ORA_REVISION)
        self.assertEqual(glimmer_family.ORA_BUILDS, ("Ora-3.1bpw", "Ora-2.5bpw"))
        self.assertEqual(len(glimmer_family.ORA_FILES), 2)

        for b in glimmer_family.ORA_BUILDS:
            repo, rev, fname = glimmer_family.build_repo(b)
            self.assertEqual(repo, glimmer_family.ORA_REPO)
            self.assertEqual(rev, glimmer_family.ORA_REVISION)
            self.assertEqual(
                glimmer_family.urls_for(fname),
                [f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"],
            )
            self.assertIsNotNone(glimmer_family.pin_of(fname))
            self.assertEqual(glimmer_family.build_of_file(fname), b)
            self.assertIn("Ora Computing", glimmer_family.BUILD_CREDIT[b])
            self.assertIn("Ora Computing", glimmer_family.BUILD_ABOUT[b])
            self.assertIn(b, glimmer_family.BUILDS)
            self.assertIn(b, glimmer_family.ALL_BUILDS)
            self.assertIn(f"glimmer-{b.lower()}", glimmer_kind.MODEL_IDS)

        # Friendly aliases (without disturbing legacy `2.5` -> `GSQ-RCO-IQ2_XS`)
        self.assertEqual(glimmer_family.resolve_build("3.1"), "Ora-3.1bpw")
        self.assertEqual(glimmer_family.resolve_build("3.1bpw"), "Ora-3.1bpw")
        self.assertEqual(glimmer_family.resolve_build("ora-3.1"), "Ora-3.1bpw")
        self.assertEqual(glimmer_family.resolve_build("ora-3.1bpw"), "Ora-3.1bpw")
        self.assertEqual(glimmer_family.resolve_build("2.5bpw"), "Ora-2.5bpw")
        self.assertEqual(glimmer_family.resolve_build("ora-2.5"), "Ora-2.5bpw")
        self.assertEqual(glimmer_family.resolve_build("ora-2.5bpw"), "Ora-2.5bpw")
        self.assertEqual(glimmer_family.resolve_build("2.5"), "GSQ-RCO-IQ2_XS")

        # Both Ora builds fit 12 GB and 16 GB discrete GPUs with DFlash-2 enabled
        for b in glimmer_family.ORA_BUILDS:
            p12 = glimmer_fit.plan(12, 32, build=b)
            self.assertTrue(p12.use_dflash)
            self.assertEqual(p12.vision_mode, "cpu")
            p16 = glimmer_fit.plan(16, 32, build=b)
            self.assertTrue(p16.use_dflash)
            self.assertEqual(p16.vision_mode, "cpu")
            row16 = glimmer_fit.fit_row(b, 16, 32, backend="hip")
            self.assertTrue(row16["feasible"])
            self.assertEqual(row16["mode"], "resident")

    def test_glimmer_sources_json_contains_ora_repo(self):
        doc = glimmer_family.sources_doc()
        self.assertEqual(doc["ora_repo"], glimmer_family.ORA_REPO)
        self.assertEqual(doc["ora_revision"], glimmer_family.ORA_REVISION)

    def test_setup_registers_ora_pins_and_revision(self):
        import setup as S

        self.assertEqual(S.HF_REVISIONS[glimmer_family.ORA_REPO], glimmer_family.ORA_REVISION)
        self.assertIn(glimmer_family.ORA_REPO, S.MS_UNAVAILABLE_REPOS)
        self.assertEqual(S.REPO_PINS[glimmer_family.ORA_REPO], glimmer_family.ORA_FILES)

    def test_glimmer_delete_protects_shared_dflash_and_mmproj(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "models" / "glimmer"
            mdir.mkdir(parents=True)
            official = mdir / glimmer_family.GSQ_FILENAMES["GSQ-RCO-IQ3_XXS"]
            ora = mdir / glimmer_family.ORA_FILENAMES["Ora-3.1bpw"]
            dflash = mdir / glimmer_family.DFLASH_FILE
            mmproj = mdir / glimmer_family.MMPROJ_FILE
            for p in (official, ora, dflash, mmproj):
                p.write_bytes(b"GGUF" + b"\x00" * 64)

            cfg_off = root / "strata-glimmer-gsq-rco-iq3_xxs.json"
            cfg_ora = root / "strata-glimmer-ora-3.1bpw.json"
            cfg_off.write_text(json.dumps({
                "arch": "muse-glimmer", "exe": "component:strata-glimmer",
                "args": ["--model", str(official), "--draft", str(dflash), "--mmproj", str(mmproj)],
                "glimmer_draft": str(dflash), "glimmer_mmproj": str(mmproj),
            }), encoding="utf-8")
            cfg_ora.write_text(json.dumps({
                "arch": "muse-glimmer", "exe": "component:strata-glimmer",
                "args": ["--model", str(ora), "--draft", str(dflash), "--mmproj", str(mmproj)],
                "glimmer_draft": str(dflash), "glimmer_mmproj": str(mmproj),
            }), encoding="utf-8")

            plan = model_delete.plan_delete(cfg_ora, all_configs=[cfg_off, cfg_ora], managed_roots=[root])
            self.assertEqual([p.name for p in plan["disk_files"]], [ora.name])
            self.assertEqual({p.name for p in plan["kept_shared"]}, {dflash.name, mmproj.name})

            plan_last = model_delete.plan_delete(cfg_ora, all_configs=[cfg_ora], managed_roots=[root])
            self.assertEqual({p.name for p in plan_last["disk_files"]}, {ora.name, dflash.name, mmproj.name})

    def test_tui_catalog_resolves_ora_builds(self):
        cat = catalog.Catalog(ROOT)
        self.assertEqual(cat.resolve("ora-3.1bpw", "glimmer"), ("glimmer", "Ora-3.1bpw"))
        self.assertEqual(cat.resolve("ora-2.5bpw", "glimmer"), ("glimmer", "Ora-2.5bpw"))
        self.assertEqual(cat.resolve("3.1bpw", "glimmer"), ("glimmer", "Ora-3.1bpw"))
        self.assertEqual(cat.resolve("2.5bpw", "glimmer"), ("glimmer", "Ora-2.5bpw"))


if __name__ == "__main__":
    unittest.main()
