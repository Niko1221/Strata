"""Unit and Textual TUI tests for #10925: deleting local model files from disk via TUI."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from strata_control import model_delete  # noqa: E402


class ModelDeleteControlTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data = self.root / "strata_data"
        (self.data / "models").mkdir(parents=True)
        (self.data / "packs").mkdir(parents=True)
        self.install = self.root / "install"
        self.install.mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def _write_cfg(self, name: str, args: list[str], extra: dict | None = None) -> Path:
        cfg = {"model_name": name, "arch": "qwen4exp_q4_lite", "args": args}
        if extra:
            cfg.update(extra)
        p = self.install / f"strata-{name}.json"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        return p

    def test_deletes_managed_shards_pack_and_sidecars_and_prunes_empty_subdir(self):
        mdir = self.data / "models" / "qwen4" / "UD-Q4_K_XL"
        mdir.mkdir(parents=True)
        s1 = mdir / "Qwen4-00001-of-00002.gguf"
        s2 = mdir / "Qwen4-00002-of-00002.gguf"
        s1.write_bytes(b"a" * 4096)
        s2.write_bytes(b"b" * 2048)
        (mdir / (s1.name + ".done")).write_text("ok", encoding="utf-8")
        pdir = self.data / "packs" / "qwen4-ud-q4"
        pdir.mkdir(parents=True)
        (pdir / "experts.bin").write_bytes(b"c" * 1024)
        cfg = self._write_cfg("qwen4-ud-q4", ["--native", str(s1), "--pack", str(pdir)])

        plan = model_delete.plan_delete(cfg, all_configs=[cfg])
        self.assertTrue(plan["can_delete_disk"])
        self.assertGreaterEqual(plan["disk_bytes"], 4096 + 2048 + 1024)

        res = model_delete.apply_delete(plan, delete_files=True, running_check=lambda _p: False)
        self.assertFalse(s1.exists())
        self.assertFalse(s2.exists())
        self.assertFalse((mdir / (s1.name + ".done")).exists())
        self.assertFalse(pdir.exists())
        self.assertFalse(cfg.exists())
        self.assertFalse(mdir.exists())  # empty model subdir pruned
        self.assertTrue((self.data / "models").is_dir())  # root models/ preserved
        self.assertTrue((self.data / "packs").is_dir())   # root packs/ preserved
        self.assertGreaterEqual(res["bytes_freed"], 4096 + 2048 + 1024)

    def test_keeps_shared_files_used_by_another_installed_model(self):
        mdir = self.data / "models" / "qwen4"
        mdir.mkdir(parents=True)
        w_a = mdir / "Compact.strata"
        w_b = mdir / "Balanced.strata"
        shared_ple = mdir / "PLE.gguf"
        w_a.write_bytes(b"a" * 2048)
        w_b.write_bytes(b"b" * 2048)
        shared_ple.write_bytes(b"p" * 1024)
        cfg_a = self._write_cfg("qwen4-compact", ["--native", str(w_a), "--ple-gguf", str(shared_ple)])
        cfg_b = self._write_cfg("qwen4-balanced", ["--native", str(w_b), "--ple-gguf", str(shared_ple)])

        plan = model_delete.plan_delete(cfg_a, all_configs=[cfg_a, cfg_b])
        self.assertTrue(plan["can_delete_disk"])
        self.assertIn(shared_ple, plan["kept_shared"])
        model_delete.apply_delete(plan, delete_files=True, running_check=lambda _p: False)
        self.assertFalse(w_a.exists())
        self.assertTrue(w_b.exists())
        self.assertTrue(shared_ple.exists())

    def test_never_deletes_custom_external_or_hf_cache_weights(self):
        ext = self.root / "my_external_weights" / "model.gguf"
        ext.parent.mkdir(parents=True)
        ext.write_bytes(b"x" * 2048)
        cfg = self._write_cfg("custom-one", ["--native", str(ext)], extra={"custom_model": True, "display_name": "My Build"})
        plan = model_delete.plan_delete(cfg, all_configs=[cfg])
        self.assertFalse(plan["can_delete_disk"])
        self.assertIn(ext, plan["kept_external"])
        model_delete.apply_delete(plan, delete_files=True, running_check=lambda _p: False)
        self.assertTrue(ext.is_file())   # external file preserved
        self.assertFalse(cfg.exists())   # only config removed

        hf_file = self.root / "hf" / "models--org--repo" / "snapshots" / "abc" / "model.gguf"
        hf_file.parent.mkdir(parents=True)
        hf_file.write_bytes(b"h" * 2048)
        cfg_hf = self._write_cfg("hf-ref", ["--native", str(hf_file)])
        plan_hf = model_delete.plan_delete(cfg_hf, all_configs=[cfg_hf], managed_roots=[self.root / "hf"])
        self.assertFalse(plan_hf["can_delete_disk"])
        self.assertTrue(hf_file.is_file())

    def test_refuses_disk_delete_while_model_is_running(self):
        mdir = self.data / "models" / "qwen4"
        mdir.mkdir(parents=True)
        w = mdir / "Compact.strata"
        w.write_bytes(b"a" * 1024)
        cfg = self._write_cfg("qwen4-compact", ["--native", str(w)])
        plan = model_delete.plan_delete(cfg, all_configs=[cfg])
        with self.assertRaises(model_delete.ModelDeleteError):
            model_delete.apply_delete(plan, delete_files=True, running_check=lambda _p: True)
        self.assertTrue(w.is_file())
        self.assertTrue(cfg.is_file())

    def test_default_check_refuses_disk_delete_while_any_model_serves(self):
        mdir = self.data / "models" / "qwen4"
        mdir.mkdir(parents=True)
        w = mdir / "Compact.strata"
        w.write_bytes(b"a" * 1024)
        cfg = self._write_cfg("qwen4-compact", ["--native", str(w)])
        plan = model_delete.plan_delete(cfg, all_configs=[cfg])
        serving = [{"profile": "a running Strata server", "state": "serving"}]
        for answer in ({"return_value": serving}, {"side_effect": RuntimeError("no answer")}):
            with mock.patch("strata_control.updater.serving_now", **answer):
                with self.assertRaises(model_delete.ModelDeleteError):
                    model_delete.apply_delete(plan, delete_files=True)
            self.assertTrue(w.is_file())
            self.assertTrue(cfg.is_file())
        with mock.patch("strata_control.updater.serving_now", return_value=[]):
            model_delete.apply_delete(plan, delete_files=True)
        self.assertFalse(w.exists())


class TuiDeleteModelFilesTests(unittest.TestCase):
    def setUp(self):
        from tests.terminal.launch_support import Home
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.data = self.root / "strata_data"
        (self.data / "models" / "qwen" / "Q2_0").mkdir(parents=True)
        self.weight = self.data / "models" / "qwen" / "Q2_0" / "model.gguf"
        self.weight.write_bytes(b"w" * 8192)
        self.cfg = self.root / "install" / "strata-q2_0.json"
        self.cfg.parent.mkdir(parents=True)
        self.cfg.write_text(json.dumps({"model_name": "qwen-Q2_0", "args": ["--native", str(self.weight)]}), encoding="utf-8")

    def _run_tui(self, body, *, presets=None):
        from strata_cli.launch import settings as S
        from strata_cli.launch import store
        from strata_cli.launch.app import Ctx, LaunchApp
        from strata_cli.launch.widgets import Glyphs
        from tests.terminal.launch_support import HW_12, catalog, text_of

        async def press(pilot, *keys, pause=0.1):
            for k in keys:
                await pilot.press(k)
                await pilot.pause(pause)

        cat = catalog(HW_12)
        orig_rows = cat.rows
        cfg_ref = self.cfg
        data_ref = self.data

        def patched_rows(hw=None):
            out = orig_rows(hw)
            for r in out:
                if (r.family, r.model) == ("qwen", "Q2_0"):
                    r.installed = cfg_ref.is_file()
            return out

        cat.rows = patched_rows
        cat.installed_config = lambda tag: cfg_ref if (tag in ("q2_0", "qwen-q2_0") and cfg_ref.is_file()) else None
        cat.data_dir = lambda: str(data_ref)

        with mock.patch.object(model_delete, "_is_model_running", return_value=False):
            for p in (presets or []):
                store.save(p)
            comp = cat.computer()
            ctx = Ctx(catalog=cat, computer=comp, rows=cat.rows(comp.raw), settings=S.LaunchSettings(), glyphs=Glyphs(True))
            a = LaunchApp(ctx)

            async def runner():
                async with a.run_test(size=(110, 40)) as pilot:
                    await pilot.pause(0.15)
                    await body(a, pilot, ctx, press, text_of, store)

            asyncio.run(runner())

    def test_model_screen_d_deletes_local_files_from_disk(self):
        async def body(a, pilot, ctx, press, text_of, _store):
            await press(pilot, "enter")  # "Set up from the beginning" -> ModelScreen
            idx = next(i for i, r in enumerate(ctx.rows) if (r.family, r.model) == ("qwen", "Q2_0"))
            await press(pilot, "home")
            if idx:
                await press(pilot, *(["down"] * idx))
            await press(pilot, "d")
            t = text_of(a)
            self.assertIn("Delete Qwen3.8-Flash-Next Q2_0?", t)
            self.assertIn("Delete model files from disk", t)
            # Default option is Cancel -> pressing enter keeps everything safe
            await press(pilot, "enter")
            self.assertTrue(self.weight.is_file())
            self.assertTrue(self.cfg.is_file())
            # Press d again, move down twice to "Delete model files from disk", press enter
            await press(pilot, "d", "down", "down", "enter")
            self.assertFalse(self.weight.exists())
            self.assertFalse(self.cfg.exists())
            self.assertIn("Deleted Qwen3.8-Flash-Next Q2_0 from disk", text_of(a))

        self._run_tui(body)

    def test_model_screen_d_remove_from_strata_keeps_disk_files(self):
        async def body(a, pilot, ctx, press, text_of, _store):
            await press(pilot, "enter")
            idx = next(i for i, r in enumerate(ctx.rows) if (r.family, r.model) == ("qwen", "Q2_0"))
            await press(pilot, "home")
            if idx:
                await press(pilot, *(["down"] * idx))
            await press(pilot, "d", "down", "enter")  # option 1: Remove from Strata only
            self.assertTrue(self.weight.is_file())
            self.assertFalse(self.cfg.exists())
            self.assertIn("Model files stay on disk", text_of(a))

        self._run_tui(body)

    def test_start_screen_preset_delete_offers_disk_cleanup(self):
        from strata_cli.launch import settings as S

        async def body(a, pilot, ctx, press, text_of, store):
            await press(pilot, "d")
            t = text_of(a)
            self.assertIn("Delete the preset 'MyQ2'?", t)
            self.assertIn("Delete preset and local model files", t)
            # Move to 3rd option ("Delete preset and local model files"), confirm second dialog
            await press(pilot, "down", "down", "enter")
            t2 = text_of(a)
            self.assertIn("Delete local model files for 'MyQ2' from disk?", t2)
            await press(pilot, "down", "enter")
            self.assertFalse(self.weight.exists())
            self.assertFalse(self.cfg.exists())
            self.assertEqual(store.list_presets(), [])
            self.assertIn("and its local model files", text_of(a))

        self._run_tui(body, presets=[S.LaunchSettings(name="MyQ2", family="qwen", model="Q2_0", context=32768)])


if __name__ == "__main__":
    unittest.main()
