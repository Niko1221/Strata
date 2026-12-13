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


if __name__ == "__main__":
    unittest.main()
