"""APP-QA: "Delete version" of a Qwen4 .strata build removed only the PLE file and left Balanced.strata, the MTP, the Loop and the Vision files on the disk.

Cause: tools/strata_mcp.py Strata.model_paths named a run config's files only by `--native` / `--ple-gguf` / `--embd-gguf` / `--native-dense-gguf` (and the folders `--pack` / `--mtp`).  A .strata build names its
model with `--model`, its picture reader after `--vision`, its Loop file after `--loop-adapter` (or the engine's `--loop-file`), and the draft layer and the Loop in the run config's own keys
(`qwen4_mtp`, `qwen4_loop`); a GGUF build's picture file is the "vision" section's mmproj.  Now they are the model's files too; a file another installed model still names is kept (removal_plan's `shared`),
and a custom build still keeps every file of the person's.

    python -m pytest tools/test_qwen4_delete_version.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import strata_mcp as mcp  # noqa: E402
from strata_control import provenance, qwen4_family as F  # noqa: E402


class DeleteVersion(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "strata"
        self.models = self.root / "models" / "qwen4-35b-a3b"
        self.models.mkdir(parents=True)
        state = Path(self.tmp.name) / "state"                      # the provenance ledger (strata_control/provenance.py) lives in the state folder
        env = mock.patch.dict(os.environ, {"LOCALAPPDATA": str(state), "XDG_STATE_HOME": str(state)})
        env.start()
        self.addCleanup(env.stop)

    def file(self, name: str, size: int = 10) -> Path:
        """A model file Strata downloaded: only such files are deleted, so it is in the ledger the download service and setup keep."""
        p = self.models / name
        p.write_bytes(b"x" * size)
        provenance.record_download(p, what="test")
        return p

    def strata_config(self, tag: str, model: Path, ple: Path, mtp: Path, loop: Path, vision: Path, **extra) -> Path:
        cfg = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "model_name": f"qwen4-35b-a3b-{tag}", "backend": "cuda",
               "args": ["--model", str(model), "--ple-gguf", str(ple), "--max-ctx", "32768", "--vision", str(vision), "--loop-adapter", str(loop), "--loop-passes", "2"],
               F.MTP_CONFIG_KEY: str(mtp), F.MTP_MODE_KEY: "auto", F.LOOP_CONFIG_KEY: str(loop), **extra}
        path = self.root / f"strata-qwen4-35b-a3b-{tag}.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return path

    def removed(self, plan) -> set:
        return {Path(i["path"]).name for i in plan["remove"]}

    def test_every_file_of_a_strata_build_is_in_the_delete_plan(self):
        files = dict(model=self.file("Qwen4-35B-A3B-Balanced.strata", 100), ple=self.file("Qwen4-35B-A3B-PLE-Q8_0.gguf"), mtp=self.file("Qwen4-35B-A3B-MTP.strata"),
                     loop=self.file("Qwen4-35B-A3B-Loop.safetensors"), vision=self.file("Qwen4-35B-A3B-Vision.strata"))
        config = self.strata_config("balanced", **files)
        plan = mcp.Strata(self.root).removal_plan(config)
        self.assertEqual(self.removed(plan), {p.name for p in files.values()} | {config.name}, plan)
        self.assertEqual(plan["keep"], [])

    def test_the_sidecars_of_the_key_alone_are_listed_when_the_args_do_not_name_them(self):
        """the draft layer and the Loop live in the run config's keys, not in "args" (serve turns them into flags at the start)"""
        mtp, loop = self.file("Qwen4-35B-A3B-MTP.strata"), self.file("Qwen4-35B-A3B-Loop.safetensors")
        model, ple = self.file("Qwen4-35B-A3B-Compact.strata"), self.file("Qwen4-35B-A3B-PLE-Q4.gguf")
        cfg = {"arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact", "args": ["--model", str(model), "--ple-gguf", str(ple), "--max-ctx", "32768", "--vision"],
               F.MTP_CONFIG_KEY: str(mtp), F.LOOP_CONFIG_KEY: str(loop)}
        config = self.root / "strata-qwen4-35b-a3b-compact.json"
        config.write_text(json.dumps(cfg), encoding="utf-8")
        plan = mcp.Strata(self.root).removal_plan(config)
        self.assertEqual(self.removed(plan), {model.name, ple.name, mtp.name, loop.name, config.name}, plan)       # a bare --vision names no file

    def test_a_file_another_installed_build_still_uses_stays(self):
        shared = dict(ple=self.file("Qwen4-35B-A3B-PLE-Q4.gguf"), mtp=self.file("Qwen4-35B-A3B-MTP.strata"), loop=self.file("Qwen4-35B-A3B-Loop.safetensors"),
                      vision=self.file("Qwen4-35B-A3B-Vision.strata"))
        a = self.strata_config("balanced", model=self.file("Qwen4-35B-A3B-Balanced.strata"), **shared)
        self.strata_config("ultra", model=self.file("Qwen4-35B-A3B-Ultra.strata"), **shared)
        plan = mcp.Strata(self.root).removal_plan(a)
        self.assertEqual(self.removed(plan), {"Qwen4-35B-A3B-Balanced.strata", a.name}, plan)
        self.assertEqual({Path(k["path"]).name for k in plan["keep"]}, {p.name for p in shared.values()})

    def test_a_gguf_build_takes_its_picture_file_and_the_draft_layer_folder(self):
        trunk, shard2 = self.file("trunk40.gguf", 100), self.file("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")
        mmproj = self.file("mmproj-BF16.gguf")
        rt = self.models / "mtp-rt"
        rt.mkdir()
        (rt / "dense.bin").write_bytes(b"rt")
        cfg = {"arch": F.ARCH, "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "args": ["--native", str(trunk), "--native-dense-gguf", str(trunk), "--ple-gguf", str(shard2), "--vision"],
               "vision": {"exe": "C:/e/strata-vision.exe", "mmproj": str(mmproj), "model": str(trunk)}, F.MTP_CONFIG_KEY: str(rt)}
        config = self.root / "strata-qwen4-35b-a3b-ud-q4_k_xl.json"
        config.write_text(json.dumps(cfg), encoding="utf-8")
        plan = mcp.Strata(self.root).removal_plan(config)
        self.assertEqual(self.removed(plan), {trunk.name, shard2.name, mmproj.name, rt.name, config.name}, plan)

    def test_the_first_shard_of_a_quant_whose_ple_shard_is_another_quants_goes_with_it(self):
        """UD-Q8_K_XL's --ple-gguf is the UD-Q6_K_XL shard 2 (the same Q8_0 PLE table), so nothing in its config named its own first shard (40 GB): Delete took the trunk view and left the shard"""
        q8_trunk, q8_shard1 = self.file("trunk40-UD-Q8_K_XL.gguf", 100), self.file("Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", 100)
        q6_trunk, q6_shard1, q6_shard2 = self.file("trunk40-UD-Q6_K_XL.gguf", 100), self.file("Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf", 100), self.file("Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf", 100)
        configs = {}
        for tag, trunk in (("ud-q8_k_xl", q8_trunk), ("ud-q6_k_xl", q6_trunk)):
            cfg = {"arch": F.ARCH, "model_name": f"qwen4-35b-a3b-{tag}", "args": ["--native", str(trunk), "--native-dense-gguf", str(trunk), "--ple-gguf", str(q6_shard2)]}
            configs[tag] = self.root / f"strata-qwen4-35b-a3b-{tag}.json"
            configs[tag].write_text(json.dumps(cfg), encoding="utf-8")
        plan = mcp.Strata(self.root).removal_plan(configs["ud-q8_k_xl"])
        self.assertEqual(self.removed(plan), {q8_trunk.name, q8_shard1.name, configs["ud-q8_k_xl"].name}, plan)     # the Q6 files stay: the Q6 config names them
        self.assertTrue(any(Path(k["path"]) == q6_shard2 for k in plan["keep"]), plan["keep"])
        plan = mcp.Strata(self.root).removal_plan(configs["ud-q6_k_xl"])
        self.assertIn(q6_shard1.name, self.removed(plan))
        self.assertNotIn(q8_shard1.name, self.removed(plan))
        self.assertTrue(any(Path(k["path"]) == q6_shard2 for k in plan["keep"]), plan["keep"])                        # the Q8 config still names the shared shard 2

    def test_a_custom_build_keeps_every_file_of_the_person(self):
        model, ple = self.file("my-own.strata"), self.file("my-ple.gguf")
        cfg = {"arch": F.ARCH, "custom": True, "model_name": "mine", "args": ["--model", str(model), "--ple-gguf", str(ple)], F.LOOP_CONFIG_KEY: str(self.file("my-loop.safetensors"))}
        config = self.root / "strata-qwen4-35b-a3b-custom-mine.json"
        config.write_text(json.dumps(cfg), encoding="utf-8")
        plan = mcp.Strata(self.root).removal_plan(config)
        self.assertEqual(self.removed(plan), {config.name}, plan)
        self.assertEqual(len(plan["keep"]), 3, plan["keep"])

    def test_a_file_outside_the_strata_folders_stays(self):
        outside = Path(self.tmp.name) / "elsewhere"
        outside.mkdir()
        model = outside / "Qwen4-35B-A3B-Balanced.strata"
        model.write_bytes(b"x")
        cfg = {"arch": F.ARCH, "model_name": "qwen4-35b-a3b-balanced", "args": ["--model", str(model)]}
        config = self.root / "strata-qwen4-35b-a3b-balanced.json"
        config.write_text(json.dumps(cfg), encoding="utf-8")
        plan = mcp.Strata(self.root).removal_plan(config)
        self.assertNotIn(model.name, self.removed(plan))
        self.assertTrue(any(Path(k["path"]) == model for k in plan["keep"]), plan["keep"])

    def test_qwen4_compact_main_route_deletes_conversion_dir_strata_files_and_prunes_parents(self):
        """Gate #11: Deleting a converted Qwen4 Compact.strata build leaves 0 orphaned bytes (no 21.05 GB leftover)."""
        strata = self.file("Qwen4-35B-A3B-Compact.strata", 500)
        ple = self.file("Qwen4-35B-A3B-PLE-Q4.gguf", 200)
        mtp = self.file("Qwen4-35B-A3B-MTP.strata", 100)
        vision = self.file("Qwen4-35B-A3B-Vision.strata", 100)
        conv = self.models / "main" / "compact"
        for sub in ("hf", "pack/tokenizer", "mtp/rt", "vision"):
            (conv / sub).mkdir(parents=True)
        gguf = conv / "Compact.gguf"
        gguf.write_bytes(b"g" * 400)
        (conv / "Compact.gguf.prepared.json").write_text('{"tool":"qwen4_main_gguf","version":1}', encoding="utf-8")
        (conv / "hf" / "tokenizer.json").write_text("{}", encoding="utf-8")
        (conv / "pack" / ".strata-q4s-pack-fixed").write_text("q4s-v6", encoding="utf-8")
        (conv / "pack" / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
        profile = conv / "profile.bin"
        profile.write_bytes(b"p" * 80)
        (conv / "mtp" / "rt" / "dense.bin").write_bytes(b"m" * 50)
        mmproj = conv / "vision" / "mmproj-Qwen4-35B-A3B-Vision.gguf"
        mmproj.write_bytes(b"v" * 60)
        cfg = {
            "exe": "component:strata-engine",
            "arch": F.ARCH,
            "model_name": "qwen4-35b-a3b-compact",
            "tokenizer": str(conv / "pack" / "tokenizer"),
            "args": [
                "--pack", str(conv / "pack"),
                "--native", str(gguf),
                "--native-dense-gguf", str(gguf),
                "--ple-gguf", str(ple),
                "--expert-profile", str(profile),
                "--vision",
            ],
            F.MTP_CONFIG_KEY: str(conv / "mtp" / "rt"),
            "vision": {"exe": "strata-vision", "mmproj": str(mmproj), "model": str(gguf)},
        }
        config = self.root / "strata-qwen4-35b-a3b-compact.json"
        config.write_text(json.dumps(cfg), encoding="utf-8")

        s = mcp.Strata(self.root)
        plan = s.removal_plan(config)
        self.assertEqual(plan["keep"], [], plan)
        res = mcp.Tools(s).strata_remove(model="qwen4-35b-a3b-compact", confirm=True)
        self.assertEqual(res["failed"], [], res)
        self.assertFalse(self.models.exists(), f"orphans left: {list(self.models.rglob('*')) if self.models.exists() else []}")
        self.assertFalse(config.exists())

    def test_qwen4_compact_main_route_keeps_shared_strata_files_when_balanced_installed(self):
        strata_c = self.file("Qwen4-35B-A3B-Compact.strata", 500)
        strata_b = self.file("Qwen4-35B-A3B-Balanced.strata", 600)
        ple = self.file("Qwen4-35B-A3B-PLE-Q4.gguf", 200)
        mtp = self.file("Qwen4-35B-A3B-MTP.strata", 100)
        vision = self.file("Qwen4-35B-A3B-Vision.strata", 100)
        configs = {}
        for tier, tag in (("Compact", "compact"), ("Balanced", "balanced")):
            conv = self.models / "main" / tag
            (conv / "pack" / "tokenizer").mkdir(parents=True)
            (conv / "mtp" / "rt").mkdir(parents=True)
            (conv / "vision").mkdir(parents=True)
            gguf = conv / f"{tier}.gguf"
            gguf.write_bytes(b"g" * 100)
            mmproj = conv / "vision" / "mmproj-Qwen4-35B-A3B-Vision.gguf"
            mmproj.write_bytes(b"v" * 20)
            cfg = {
                "arch": F.ARCH, "model_name": f"qwen4-35b-a3b-{tag}",
                "tokenizer": str(conv / "pack" / "tokenizer"),
                "args": ["--pack", str(conv / "pack"), "--native", str(gguf), "--ple-gguf", str(ple), "--vision"],
                F.MTP_CONFIG_KEY: str(conv / "mtp" / "rt"),
                "vision": {"mmproj": str(mmproj)},
            }
            p = self.root / f"strata-qwen4-35b-a3b-{tag}.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            configs[tag] = p
        s = mcp.Strata(self.root)
        res = mcp.Tools(s).strata_remove(model="qwen4-35b-a3b-compact", confirm=True)
        self.assertEqual(res["failed"], [])
        self.assertFalse(strata_c.exists())
        self.assertFalse((self.models / "main" / "compact").exists())
        for kept in (strata_b, ple, mtp, vision, self.models / "main" / "balanced"):
            self.assertTrue(kept.exists(), f"{kept} should have been kept for Balanced")

    def test_qwen4_unsloth_gguf_deletes_trunk_view_prepared_json_and_expert_profile(self):
        """Gate #11: Deleting UD-IQ3_XXS / Q8_0 removes trunk40-*.gguf + .prepared.json + expert-profile-40x256.bin."""
        for build, shard1_name in (
            ("UD-IQ3_XXS", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"),
            ("Q8_0", "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"),
        ):
            sub_root = Path(self.tmp.name) / f"strata-{build}"
            models = sub_root / "models" / "qwen4-35b-a3b"
            models.mkdir(parents=True)
            shard1 = models / shard1_name
            shard1.write_bytes(b"1" * 200)
            provenance.record_download(shard1, what="test")
            shard2 = models / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            shard2.write_bytes(b"2" * 200)
            provenance.record_download(shard2, what="test")
            trunk = models / f"trunk40-{build}.gguf"
            trunk.write_bytes(b"t" * 300)
            # No .done and NOT in provenance ledger: recognized solely by .prepared.json sidecar.
            trunk_stamp = models / f"trunk40-{build}.gguf.prepared.json"
            trunk_stamp.write_text('{"tool":"qwen4_split_gguf","version":1}', encoding="utf-8")
            profile = models / "expert-profile-40x256.bin"
            profile.write_bytes(b"e" * 80)
            pack = sub_root / "packs" / f"qwen4-{build.lower()}"
            (pack / "tokenizer").mkdir(parents=True)
            (pack / "native_experts.txt").write_text("v6", encoding="utf-8")
            cfg = {
                "arch": F.ARCH,
                "model_name": f"qwen4-35b-a3b-{build.lower()}",
                "tokenizer": str(pack / "tokenizer"),
                "args": [
                    "--pack", str(pack),
                    "--native", str(trunk),
                    "--native-dense-gguf", str(trunk),
                    "--ple-gguf", str(shard2),
                    "--expert-profile", str(profile),
                ],
            }
            tag = f"qwen4-35b-a3b-{build.lower()}"
            config = sub_root / f"strata-{tag}.json"
            config.write_text(json.dumps(cfg), encoding="utf-8")
            s = mcp.Strata(sub_root)
            plan = s.removal_plan(config)
            self.assertEqual(plan["keep"], [], (build, plan))
            res = mcp.Tools(s).strata_remove(model=tag, confirm=True)
            self.assertEqual(res["failed"], [], (build, res))
            self.assertFalse(models.exists(), f"{build} orphans: {list(models.rglob('*')) if models.exists() else []}")
            self.assertFalse(pack.exists())

    def test_nemochonk_delete_removes_tokenizer_and_tokenizer_serve_and_respects_shared(self):
        nemo_dir = self.root / "models" / "nemochonk"
        (nemo_dir / "tokenizer").mkdir(parents=True)
        (nemo_dir / "tokenizer-serve").mkdir(parents=True)
        (nemo_dir / "tokenizer" / "tekken.json").write_text("{}", encoding="utf-8")
        (nemo_dir / "tokenizer-serve" / "tokenizer.json").write_text("{}", encoding="utf-8")
        ultra = nemo_dir / "NemoChonk-Nano-95B-A7B-Ultra.strata"
        compact = nemo_dir / "NemoChonk-Nano-95B-A7B-Compact.strata"
        vis = nemo_dir / "NemoChonk-Nano-95B-A7B-Vision.strata"
        dmtp = nemo_dir / "NemoChonk-Nano-95B-A7B-DMTP5.strata"
        for f in (ultra, compact, vis, dmtp):
            f.write_bytes(b"n" * 100)
            provenance.record_download(f, what="test")
        for tag, m in (("nemochonk-ultra", ultra), ("nemochonk-compact", compact)):
            cfg = {
                "arch": "nemochonk", "model_name": tag,
                "tokenizer": str(nemo_dir / "tokenizer-serve"),
                "args": ["--model", str(m), "--dmtp5", str(dmtp), "--mmproj", str(vis)],
                "nemochonk_dmtp5": str(dmtp), "nemochonk_vision": str(vis),
            }
            (self.root / f"strata-{tag}.json").write_text(json.dumps(cfg), encoding="utf-8")
        s = mcp.Strata(self.root)
        # First delete keeps shared tokenizer, tokenizer-serve, vision, and dmtp5
        res1 = mcp.Tools(s).strata_remove(model="nemochonk-ultra", confirm=True)
        self.assertEqual(res1["failed"], [])
        self.assertFalse(ultra.exists())
        for kept in (compact, vis, dmtp, nemo_dir / "tokenizer", nemo_dir / "tokenizer-serve"):
            self.assertTrue(kept.exists(), f"{kept} should stay for Compact")
        # Second delete removes everything and prunes models/nemochonk/
        res2 = mcp.Tools(s).strata_remove(model="nemochonk-compact", confirm=True)
        self.assertEqual(res2["failed"], [])
        self.assertFalse(nemo_dir.exists(), f"orphans: {list(nemo_dir.rglob('*')) if nemo_dir.exists() else []}")

    def test_glimmer_delete_removes_model_companions_and_tokenizer_pack(self):
        gdir = self.root / "models" / "glimmer"
        gdir.mkdir(parents=True)
        tok = self.root / "packs" / "muse-glimmer-1.5-30b-gsq-rco-iq3_xxs" / "tokenizer"
        tok.mkdir(parents=True)
        (tok / "tokenizer.json").write_text("{}", encoding="utf-8")
        model = gdir / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
        mmproj = gdir / "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
        dflash = gdir / "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
        for f in (model, mmproj, dflash):
            f.write_bytes(b"g" * 100)
            provenance.record_download(f, what="test")
        cfg = {
            "arch": "muse-glimmer", "model_name": "muse-glimmer-1.5-30b-gsq-rco-iq3_xxs",
            "tokenizer": str(tok),
            "args": ["--model", str(model), "--mmproj", str(mmproj), "--draft", str(dflash)],
            "glimmer_mmproj": str(mmproj), "glimmer_draft": str(dflash),
        }
        tag = "muse-glimmer-1.5-30b-gsq-rco-iq3_xxs"
        (self.root / f"strata-{tag}.json").write_text(json.dumps(cfg), encoding="utf-8")
        s = mcp.Strata(self.root)
        res = mcp.Tools(s).strata_remove(model=tag, confirm=True)
        self.assertEqual(res["failed"], [])
        self.assertFalse(gdir.exists(), f"glimmer orphans: {list(gdir.rglob('*')) if gdir.exists() else []}")
        self.assertFalse(tok.parent.exists(), "empty packs/<tag> dir should be pruned")

    def test_inkling_delete_removes_model_vision_dflash2_and_tokenizer_pack(self):
        idir = self.root / "models" / "inkling-2-mini"
        idir.mkdir(parents=True)
        tok = self.root / "packs" / "inkling-2-mini-sq-10" / "tokenizer"
        tok.mkdir(parents=True)
        (tok / "tokenizer.json").write_text("{}", encoding="utf-8")
        sq10 = idir / "Inkling-2-Mini-SQ-10.strata"
        sq20 = idir / "Inkling-2-Mini-SQ-20.strata"
        vis = idir / "Inkling-2-Mini-Vision-v2.strata"
        dflash2 = idir / "dflash2.safetensors"
        for f in (sq10, sq20, vis, dflash2):
            f.write_bytes(b"i" * 100)
            provenance.record_download(f, what="test")
        for tag, m, t in (
            ("inkling-2-mini-sq-10", sq10, tok),
            ("inkling-2-mini-sq-20", sq20, self.root / "packs" / "inkling-2-mini-sq-20" / "tokenizer"),
        ):
            t.mkdir(parents=True, exist_ok=True)
            (t / "tokenizer.json").write_text("{}", encoding="utf-8")
            cfg = {
                "arch": "inkling2_loop", "model_name": tag, "tokenizer": str(t),
                "args": ["--native", str(m), "--vision", str(vis), "--max-context", "131072"],
                "drafting": "auto",
            }
            (self.root / f"strata-{tag}.json").write_text(json.dumps(cfg), encoding="utf-8")
        s = mcp.Strata(self.root)
        # Delete SQ-10 first: dflash2.safetensors and Vision-v2.strata stay for SQ-20
        res1 = mcp.Tools(s).strata_remove(model="inkling-2-mini-sq-10", confirm=True)
        self.assertEqual(res1["failed"], [])
        self.assertFalse(sq10.exists())
        self.assertFalse(tok.parent.exists())
        self.assertTrue(dflash2.exists())
        self.assertTrue(vis.exists())
        # Delete SQ-20 next: zero orphans left
        res2 = mcp.Tools(s).strata_remove(model="inkling-2-mini-sq-20", confirm=True)
        self.assertEqual(res2["failed"], [])
        self.assertFalse(idir.exists(), f"inkling orphans: {list(idir.rglob('*')) if idir.exists() else []}")
        self.assertFalse((self.root / "packs" / "inkling-2-mini-sq-20").exists())


if __name__ == "__main__":
    unittest.main()
