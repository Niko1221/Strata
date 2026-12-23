"""Regression tests for Control / Launch / Setup fixes (#11140, #11143, #11164, #11165, #11168)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup  # noqa: E402
from strata_cli.launch import runner as launch_runner  # noqa: E402
from strata_control import dsv41_family, intel_app  # noqa: E402


class TestQwen4VisionWord(unittest.TestCase):
    """#11143: Qwen4 .strata launcher must forward explicit --vision gpu / cpu to setup."""

    def _runner(self, vision: str):
        r = object.__new__(launch_runner.Runner)
        r.s = types.SimpleNamespace(family="qwen4-35b-a3b", model="Balanced", vision=vision)
        r.resolved_vision = lambda: None
        return r

    def test_qwen4_vision_word_passes_explicit_gpu_and_cpu(self):
        self.assertEqual(self._runner("gpu").vision_word(), "gpu")
        self.assertEqual(self._runner("cpu").vision_word(), "cpu")
        self.assertEqual(self._runner("on").vision_word(), "yes")
        self.assertEqual(self._runner("off").vision_word(), "no")


class TestDsv41LinuxIntelRouting(unittest.TestCase):
    """#11164: DeepSeek-V4.1-Flash-1214 has no linux-x86_64-sycl engine yet; stop cleanly before Step 4."""

    def test_platform_shipped_matrix_and_intel_app_routing(self):
        with mock.patch.dict("os.environ", {dsv41_family.BACKENDS_ENV: ""}, clear=False):
            self.assertFalse(dsv41_family.backend_shipped("sycl", "linux-x86_64"))
            self.assertTrue(dsv41_family.backend_shipped("sycl", "windows-x86_64"))
            self.assertTrue(dsv41_family.backend_shipped("cuda", "linux-x86_64"))
            self.assertTrue(dsv41_family.backend_shipped("hip", "linux-x86_64"))
            self.assertTrue(dsv41_family.backend_shipped("metal", "macos-arm64"))
            self.assertFalse(intel_app.route_here("dsv41", platform="linux"))
            self.assertTrue(intel_app.route_here("dsv41", platform="win32"))
            self.assertEqual(intel_app.family_kind({"dsv41": True}), "dsv41")
            self.assertTrue(intel_app.can_set_up("deepseek41", {"dsv41": True}))
            self.assertIn("Linux", dsv41_family.not_shipped_words("sycl", "linux-x86_64"))

    def test_engine_offered_honors_future_feed_package(self):
        fake_feed = {"shape_engines": {"packages": [{"shape": "dsv41", "platform": "linux-x86_64", "backend": "sycl"}]}}
        with mock.patch.dict("os.environ", {dsv41_family.BACKENDS_ENV: ""}, clear=False):
            self.assertFalse(dsv41_family.engine_offered("sycl", None, "linux-x86_64"))
            self.assertTrue(dsv41_family.engine_offered("sycl", fake_feed, "linux-x86_64"))

    def test_dsv41_intel_setup_stops_at_step_1_on_linux_sycl(self):
        args = types.SimpleNamespace(family="deepseek41", backend="sycl", gpu=None, gpus=None)
        intel = [{"index": 0, "name": "Intel Arc Pro B60", "vram_gb": 24.0}]
        buf = io.StringIO()
        with mock.patch.object(dsv41_family, "backend_shipped", return_value=False), \
                mock.patch.object(dsv41_family, "not_shipped_words", return_value="no Linux Intel Arc engine yet"), \
                contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                setup.dsv41_intel_setup(args, intel)
        self.assertNotEqual(cm.exception.code, 0)
        self.assertIn("no Linux Intel Arc engine yet", buf.getvalue())


class TestWindowsMultiGenAmdShapeCheck(unittest.TestCase):
    """#11165: shape models must not be blocked at Step 1 by the installed main engine's cannot_run flag."""

    def test_shape_family_ignores_main_engine_cannot_run_for_supported_arch(self):
        rdna3 = {"index": 0, "name": "RX 7600M XT", "arch": "gfx1102", "vram_gb": 8.0}
        rdna2 = {"index": 1, "name": "RX 6950 XT", "arch": "gfx1030", "vram_gb": 16.0,
                 "cannot_run": "engine compiled for gfx1102 only"}
        igpu = {"index": 2, "name": "Radeon Graphics", "arch": "gfx1036", "vram_gb": 2.0,
                "cannot_run": "unsupported"}
        # Main engine family still honors cannot_run
        self.assertIsNotNone(setup.amd_problem(rdna2, shape=False))
        # Shape family ignores main-engine cannot_run for supported AMD_ARCHS, still rejects unsupported arch
        self.assertIsNone(setup.amd_problem(rdna2, shape=True))
        self.assertIsNotNone(setup.amd_problem(igpu, shape=True))
        chosen = setup.amd_parse_gpus("0,1", [rdna3, rdna2, igpu], shape=True)
        self.assertEqual([g["index"] for g in chosen], [0, 1])


class TestQwen4StrataV6EngineGate(unittest.TestCase):
    """#11168: packaged q4_lite lacking strata_on_main must fail before downloading/converting .strata v6 packs."""

    def test_gate_rejects_package_without_strata_on_main_and_allows_v6_capable_package(self):
        with tempfile.TemporaryDirectory() as td:
            eng = Path(td)
            # No manifest (source checkout / mock): allowed
            setup.qwen4_main_engine_gate(eng, {}, "Compact", "sycl")

            # Older Windows SYCL package (e.g. 0.1.74 without strata_on_main): rejected cleanly
            (eng / "engine-component.json").write_text(
                json.dumps({"version": "0.1.74", "backend": "sycl", "features": []}),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as cm:
                    setup.qwen4_main_engine_gate(eng, {"version": "0.1.74"}, "Compact", "sycl")
            self.assertNotEqual(cm.exception.code, 0)
            self.assertIn("strata_on_main", buf.getvalue())

            # Package declaring strata_on_main (e.g. 0.1.89+): allowed
            (eng / "engine-component.json").write_text(
                json.dumps({"version": "0.1.89", "backend": "sycl", "features": ["strata_on_main"]}),
                encoding="utf-8",
            )
            setup.qwen4_main_engine_gate(eng, {"version": "0.1.89"}, "Compact", "sycl")


class TestGlimmerNonAsciiTokenizerExport(unittest.TestCase):
    """#11140: Glimmer tokenizer export on Windows uses an ASCII alias when model path has non-ASCII characters."""

    def test_non_ascii_model_path_uses_ascii_alias_on_windows(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            non_ascii_dir = root / "模型目录"
            non_ascii_dir.mkdir()
            model = non_ascii_dir / "Muse-Glimmer.gguf"
            model.write_bytes(b"GGUF")
            dst = root / "tok_out"
            eng = root / "strata-glimmer.exe"
            eng.write_bytes(b"exe")

            seen_cmd = []

            def fake_run(cmd, **_kw):
                seen_cmd.append(list(cmd))
                self.assertTrue(cmd[2].isascii(), f"model arg must be ASCII: {cmd[2]!r}")
                self.assertTrue(Path(cmd[2]).is_file())
                (Path(cmd[3]) / "tokenizer.json").write_text("{}", encoding="utf-8")

            with mock.patch.object(setup, "WIN", True), \
                    mock.patch.object(setup, "_win_short_path", return_value=None), \
                    mock.patch.object(setup, "run", side_effect=fake_run):
                out = setup.glimmer_tokenizer_dir(model, dst, eng, non_ascii_dir)

            self.assertEqual(out, dst)
            self.assertTrue((dst / "tokenizer.json").is_file())
            self.assertEqual(len(seen_cmd), 1)
            # Temporary hardlink alias was cleaned up
            self.assertFalse(Path(seen_cmd[0][2]).exists())


class TestPinnedEngineDeclares11270(unittest.TestCase):
    """#11270: engine_declares() and qwen4_kind read features from the pinned/selected engine, not have[-1]."""

    def _make_pkg(self, comps: Path, folder: str, version: str, features: list[str]) -> Path:
        import hashlib
        from strata_control import shape_engine
        pkg_dir = shape_engine.root("q4_lite", comps) / "engine" / folder
        pkg_dir.mkdir(parents=True, exist_ok=True)
        exe_name = shape_engine.exe_name("q4_lite")
        exe_path = pkg_dir / exe_name
        data = b"stub"
        exe_path.write_bytes(data)
        manifest = {
            "schema_version": 2,
            "id": shape_engine.component_id("q4_lite"),
            "shape": "q4_lite",
            "version": version,
            "platform": "windows-x86_64" if os.name == "nt" else "linux-x86_64",
            "backend": "cuda",
            "variant": "cuda13",
            "entrypoint": exe_name,
            "build_id": f"q4_lite-{version}",
            "archs": ["sm_86"],
            "files": [{"path": exe_name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}],
            "features": features,
        }
        (pkg_dir / "engine-component.json").write_text(json.dumps(manifest), encoding="utf-8")
        return exe_path

    def test_pinned_and_exe_manifest_beat_newest_installed(self):
        from strata_control import engine_component as ec, qwen4_family as F, shape_engine
        from serve import qwen4_kind

        with tempfile.TemporaryDirectory() as td:
            comps = Path(td)
            exe_79 = self._make_pkg(comps, "0.1.79-cuda", "0.1.79", ["strata_on_main"])
            exe_89 = self._make_pkg(comps, "0.1.89-cuda", "0.1.89", ["strata_on_main", "strata_spec_long_ctx"])
            shape_root = shape_engine.root("q4_lite", comps)
            state_path = shape_root / ec.UPDATE_STATE

            # Without pin: newest (0.1.89) wins -> strata_spec_long_ctx is True.
            self.assertTrue(F.engine_declares("strata_spec_long_ctx", comps))
            self.assertEqual(F.main_spec_deep_backend("cuda", comps), "cuda")

            # Pin 0.1.79 while 0.1.89 stays installed: must read 0.1.79 manifest -> False!
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps({"engine": {"pinned": "0.1.79-cuda"}}), encoding="utf-8")
            self.assertFalse(F.engine_declares("strata_spec_long_ctx", comps))
            self.assertIsNone(F.main_spec_deep_backend("cuda", comps))

            # Explicit exe pointing at 0.1.79 (even unpinned): must read 0.1.79 -> False.
            state_path.unlink()
            self.assertFalse(F.engine_declares("strata_spec_long_ctx", comps, exe=str(exe_79)))
            self.assertIsNone(F.main_spec_deep_backend("cuda", comps, exe=str(exe_79)))
            self.assertTrue(F.engine_declares("strata_spec_long_ctx", comps, exe=str(exe_89)))
            self.assertEqual(F.main_spec_deep_backend("cuda", comps, exe=str(exe_89)), "cuda")

            # qwen4_kind.extra_args passes resolved exe so 0.1.79 gets --spec 2 (no --spec-long-ctx) and 0.1.89 gets --spec-long-ctx.
            mtp = comps / "mtp" / "rt"
            mtp.mkdir(parents=True)
            pack_dir = comps / "pack"
            pack_dir.mkdir()
            cfg = {
                "arch": F.ARCH,
                "backend": "cuda",
                "model_name": "qwen4-35b-a3b-compact",
                "exe": "component:strata-q4-lite",
                "qwen4_build": "Compact",
                "qwen4_source": "strata",
                F.MTP_CONFIG_KEY: str(mtp),
                F.MTP_MODE_KEY: "on",
                "args": ["--pack", str(pack_dir)],
            }
            with mock.patch.object(qwen4_kind, "probe", return_value=None), \
                    mock.patch.object(F, "is_main_converted_config", return_value=True), \
                    mock.patch.object(F, "mtp_files_missing", return_value=None):
                args_79 = qwen4_kind.extra_args(cfg, list(cfg["args"]), exe=str(exe_79), announce=False)
                args_89 = qwen4_kind.extra_args(cfg, list(cfg["args"]), exe=str(exe_89), announce=False)
            self.assertNotIn("--spec-long-ctx", args_79)
            self.assertEqual(args_79[args_79.index("--spec") + 1], "2")
            self.assertIn("--spec-long-ctx", args_89)
            self.assertEqual(args_89[args_89.index("--spec") + 1], "3")


if __name__ == "__main__":
    unittest.main()
