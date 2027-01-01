"""Regression tests for Lane H4 (v0.2.45.1 / v0.2.46) P0/P1 Control & Serve hotfixes:
  - #12278 / #12273 / #12253: real GPU runtime probe + honest SIGSEGV/crash classification,
    first-start EngineDied N8 auto-rollback generalized across all 7 shape engines with loop
    guard, and dynamic component-resolved vision.exe / vision.cpu_exe paths.
  - #12271: Qwen4 Unsloth BF16 PLE/engram split.tensors.count mismatch detection before
    taking --direct-native, falling back cleanly to trunk40 + --ple-gguf.
  - #12263: Muse-Glimmer DFlash-2 drafter enabled by default (stop hardcoding "drafting": "off").
  - #12233: Unsloth Qwen4 Dynamic v3.5 pins (e1bd2361) with full backward compatibility for
    previously downloaded 252c8a4e and 85a51187 local files (and UD-Q8_K_XL pinned at 252c8a4e
    for downloads while accepting v3.5 locally).
  - #12220: Unwind trailing main/<tier> and metal/<tier> subdirs on re-prepare (preventing
    main/balanced/main/balanced) + models.context_flags alignment for hy4flash / dsv41.
  - Control -> Engine CLI arg generation smoke verification (zero secret perf env wrappers).
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

import setup  # noqa: E402
from serve import muse_kind, server  # noqa: E402
from serve.server_parts import http_api  # noqa: E402
from strata_cli.launch import adopt  # noqa: E402
from strata_control import (  # noqa: E402
    engine_component as ec,
    glimmer_family,
    glimmer_fit,
    model_scan,
    models,
    qwen4_family as F,
    shape_engine,
    updater,
)


def _write_minimal_gguf(
    path: Path,
    *,
    tensor_count: int,
    split_no: int | None = None,
    split_count: int | None = None,
    split_tensors_count: int | None = None,
    arch: str = "qwen4exp",
) -> Path:
    """Write a minimal valid GGUF v3 header (matching Unsloth's UINT16 split.no/count and INT32 split.tensors.count)."""
    kvs: list[tuple[str, int, bytes]] = []
    if arch:
        raw = arch.encode("utf-8")
        kvs.append(("general.architecture", 8, struct.pack("<Q", len(raw)) + raw))
    if split_no is not None:
        kvs.append(("split.no", 2, struct.pack("<H", split_no)))
    if split_count is not None:
        kvs.append(("split.count", 2, struct.pack("<H", split_count)))
    if split_tensors_count is not None:
        kvs.append(("split.tensors.count", 5, struct.pack("<i", split_tensors_count)))
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, tensor_count, len(kvs))
    for key, kind, payload in kvs:
        kb = key.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        buf += struct.pack("<I", kind) + payload
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return path


def _make_component_pkg(root: Path, folder_name: str, exe_name: str = "strata", *, vision_bins: tuple[str, ...] = ("strata-vision",)) -> Path:
    pkg = root / folder_name
    pkg.mkdir(parents=True, exist_ok=True)
    ext = ".exe" if os.name == "nt" else ""
    (pkg / (exe_name + ext)).write_bytes(b"exe")
    for vb in vision_bins:
        (pkg / (vb + ext)).write_bytes(b"vis")
    manifest = {
        "component": "strata-q4-lite",
        "version": folder_name.split("-", 1)[0],
        "platform": "windows-x86_64" if os.name == "nt" else "linux-x86_64",
        "backend": "hip",
        "exe": exe_name + ext,
    }
    (pkg / ec.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return pkg


class TestCrashClassificationAndGpuProbe(unittest.TestCase):
    """#12278 / #12273 / #12253: SIGSEGV/crash classification + GPU runtime probe."""

    def test_crash_signal_words_recognises_posix_and_windows_crashes(self):
        self.assertIn("SIGSEGV", updater.crash_signal_words(-11) or "")
        self.assertIn("SIGSEGV", updater.crash_signal_words(139) or "")
        self.assertIn("SIGABRT", updater.crash_signal_words(-6) or "")
        self.assertIn("SIGABRT", updater.crash_signal_words(134) or "")
        self.assertIn("SIGILL", updater.crash_signal_words(-4) or "")
        self.assertIn("access violation", (updater.crash_signal_words(0xC0000005) or "").lower())
        self.assertIn("0xC0000005", updater.crash_signal_words(0xC0000005) or "")
        self.assertIn("access violation", (updater.crash_signal_words(-1073741819) or "").lower())
        self.assertIsNone(updater.crash_signal_words(0))
        self.assertIsNone(updater.crash_signal_words(1))
        self.assertIsNone(updater.crash_signal_words(2))

    def test_test_start_failed_never_calls_sigsegv_busy_gpu(self):
        # Even if log tail mentions VRAM / out of memory, a fatal crash signal is a crash, never "graphics card looks busy".
        for detail in (
            "crashed with SIGSEGV (exit -11); VRAM free=24GB",
            "exit 139 (SIGSEGV): out of memory check before crash",
            "exit code 0xC0000005 (access violation) while loading GPU runtime",
            "GPU runtime probe crashed (SIGSEGV (exit -11))",
        ):
            err = updater.TestStartFailed("0.1.97", detail)
            self.assertTrue(err.crashed, detail)
            self.assertFalse(err.busy, detail)
            self.assertIn("The engine crashed on startup.", str(err), detail)
            self.assertNotIn("busy", str(err).lower(), detail)

    def test_test_start_failed_still_marks_plain_oom_as_busy(self):
        err = updater.TestStartFailed("0.1.97", "exit 1: CUDA error: out of memory")
        self.assertFalse(err.crashed)
        self.assertTrue(err.busy)
        self.assertIn("busy", str(err).lower())

    def test_probe_gpu_runtime_headless_safe_and_catches_segfault(self):
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td)
            # No strata-device and no bundled HIP runtime: safe no-op (never false-fails headless/stub tests).
            self.assertEqual(updater.probe_gpu_runtime(pkg, dict(os.environ)), (True, ""))

            # Bundled strata-device that returns exit 1 (no GPU present on headless box): safe, no error.
            dev = pkg / ("strata-device.exe" if os.name == "nt" else "strata-device")
            dev.write_bytes(b"stub")
            with mock.patch("subprocess.run", return_value=SimpleNamespace(returncode=1, stdout="", stderr="no GPU found")):
                self.assertEqual(updater.probe_gpu_runtime(pkg, dict(os.environ)), (True, ""))

            # Bundled strata-device crashing with SIGSEGV (-11 / 139): caught cleanly!
            with mock.patch("subprocess.run", return_value=SimpleNamespace(returncode=-11, stdout="", stderr="")):
                ok_probe, reason = updater.probe_gpu_runtime(pkg, dict(os.environ))
            self.assertFalse(ok_probe)
            self.assertIn("GPU runtime probe crashed", reason)
            self.assertIn("SIGSEGV", reason)

            # Bundled HIP runtime lib crashing in hsa_init() child probe with SIGSEGV: caught cleanly!
            dev.unlink()
            hip_name = "amdhip64_6.dll" if os.name == "nt" else "libamdhip64.so.6"
            (pkg / hip_name).write_bytes(b"stub")
            with mock.patch("subprocess.run", return_value=SimpleNamespace(returncode=139, stdout="", stderr="")):
                ok_probe, reason = updater.probe_gpu_runtime(pkg, dict(os.environ))
            self.assertFalse(ok_probe)
            self.assertIn("GPU runtime probe crashed", reason)
            self.assertIn("SIGSEGV", reason)

    def test_shape_test_start_and_binary_smoke_fail_on_gpu_probe_crash(self):
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td)
            exe = pkg / ("strata.exe" if os.name == "nt" else "strata")
            exe.write_bytes(b"stub")
            comp = SimpleNamespace(exe=exe, root=pkg, version="0.1.97", backend="hip", archs=("gfx1201",), raw={})
            ok_proc = SimpleNamespace(returncode=0, stdout="strata 0.1.97", stderr="")
            crash_msg = "GPU runtime probe crashed (SIGSEGV (exit -11))"
            def fake_subproc(cmd, *a, **k):
                if "--geometry" in cmd:
                    return SimpleNamespace(returncode=0, stdout="q4_lite\n", stderr="")
                return ok_proc

            with mock.patch("subprocess.run", side_effect=fake_subproc), \
                    mock.patch.object(updater, "hip_test_cards", return_value=(None, [])), \
                    mock.patch.object(updater, "probe_gpu_runtime", return_value=(False, crash_msg)):
                with self.assertRaises(updater.TestStartFailed) as ctx1:
                    updater.binary_smoke(comp)
                self.assertFalse(ctx1.exception.busy)
                self.assertIn("The engine crashed on startup.", str(ctx1.exception))

                ok_shape, why_shape = shape_engine._test_start(exe, shape="q4_lite")
                self.assertFalse(ok_shape)
                self.assertIn("SIGSEGV", why_shape)
                err = updater.TestStartFailed("0.1.97", why_shape)
                self.assertFalse(err.busy)
                self.assertIn("The engine crashed on startup.", str(err))


class TestFirstStartRollbackAllShapes(unittest.TestCase):
    """#12278 / #12253: N8 auto-rollback on first-start EngineDied generalized across all 7 shapes."""

    def test_all_seven_shapes_are_in_unproven_promotion_set(self):
        expected = {
            "q4_lite",
            shape_engine.HY4_SHAPE,
            shape_engine.INKLING_SHAPE,
            shape_engine.LING32_SHAPE,
            shape_engine.NEMOCHONK_SHAPE,
            shape_engine.GLIMMER_SHAPE,
            shape_engine.DSV41_SHAPE,
        }
        self.assertEqual(shape_engine.UNPROVEN_PROMOTION_SHAPES, expected)

    def test_shape_of_config_recognises_all_seven_shape_families(self):
        cases = [
            ({"exe": "component:strata-q4-lite"}, "q4_lite"),
            ({"exe": "/opt/components/q4_lite/0.1.97/strata"}, "q4_lite"),
            ({"exe": "component:strata-glimmer"}, shape_engine.GLIMMER_SHAPE),
            ({"exe": "C:/c/strata-glimmer.exe"}, shape_engine.GLIMMER_SHAPE),
            ({"exe": "component:strata-hy4"}, shape_engine.HY4_SHAPE),
            ({"exe": "/opt/strata-hy4"}, shape_engine.HY4_SHAPE),
            ({"exe": "component:strata-nemochonk"}, shape_engine.NEMOCHONK_SHAPE),
            ({"exe": "/opt/strata-nemochonk"}, shape_engine.NEMOCHONK_SHAPE),
            ({"exe": "component:strata-dsv41"}, shape_engine.DSV41_SHAPE),
            ({"exe": "/opt/strata-dsv41"}, shape_engine.DSV41_SHAPE),
            ({"exe": "component:strata-inkling"}, shape_engine.INKLING_SHAPE),
            ({"exe": "/opt/strata-inkling"}, shape_engine.INKLING_SHAPE),
            ({"exe": "component:strata-ling32"}, shape_engine.LING32_SHAPE),
            ({"exe": "/opt/strata-ling32"}, shape_engine.LING32_SHAPE),
            ({"exe": "component:strata-engine"}, None),
        ]
        for cfg, expected_shape in cases:
            self.assertEqual(server._shape_of_config(cfg), expected_shape, cfg)

    def test_should_rollback_unproven_start_filters_non_crash_errors(self):
        self.assertTrue(server._should_rollback_unproven_start(server.EngineDied("engine exited with code -11 (SIGSEGV)")))
        self.assertTrue(server._should_rollback_unproven_start(server.EngineDied("engine exited with code 139")))
        self.assertTrue(server._should_rollback_unproven_start(server.EngineDied("engine crashed before READY")))
        self.assertFalse(server._should_rollback_unproven_start(server.EngineDied("CUDA error: out of memory")))
        self.assertFalse(server._should_rollback_unproven_start(server.EngineDied("engine timed out waiting for READY")))
        self.assertFalse(server._should_rollback_unproven_start(server.EngineDied("engine exited with code -9 (SIGKILL)")))
        self.assertFalse(server._should_rollback_unproven_start(server.EngineDied("unknown option --bogus")))
        self.assertFalse(server._should_rollback_unproven_start(server.EngineDied("no such file or directory: model.gguf")))

    def test_start_engine_or_fallback_rolls_back_once_on_first_start_crash_for_every_shape(self):
        shapes = [
            ("q4_lite", "component:strata-q4-lite", "strata"),
            (shape_engine.GLIMMER_SHAPE, "component:strata-glimmer", "strata-glimmer"),
            (shape_engine.HY4_SHAPE, "component:strata-hy4", "strata-hy4"),
            (shape_engine.NEMOCHONK_SHAPE, "component:strata-nemochonk", "strata-nemochonk"),
            (shape_engine.DSV41_SHAPE, "component:strata-dsv41", "strata-dsv41"),
            (shape_engine.INKLING_SHAPE, "component:strata-inkling", "strata-inkling"),
            (shape_engine.LING32_SHAPE, "component:strata-ling32", "strata-ling32"),
        ]
        for shape, ref, exe_stem in shapes:
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                old_pkg = _make_component_pkg(root, "0.1.94-linux-x86_64-hip-rx9070", exe_stem, vision_bins=("strata-vision", "strata-vision-hip"))
                new_pkg = _make_component_pkg(root, "0.1.97-linux-x86_64-hip-rx9070", exe_stem, vision_bins=("strata-vision", "strata-vision-hip"))
                ext = ".exe" if os.name == "nt" else ""
                new_exe = new_pkg / (exe_stem + ext)
                old_exe = old_pkg / (exe_stem + ext)
                rb_info = {
                    "rolled_back": True,
                    "shape": shape,
                    "from_version": "0.1.97",
                    "from_folder": new_pkg.name,
                    "to_version": "0.1.94",
                    "to_folder": old_pkg.name,
                }
                cfg = {
                    "exe": str(new_exe),
                    "_component_exe_ref": ref,
                    "args": ["--model", "m.gguf"],
                    "cwd": str(root),
                    "log": str(root / "log.txt"),
                    "backend": "hip",
                    "vision": {
                        "exe": str(new_pkg / ("strata-vision-hip" + ext)),
                        "cpu_exe": str(new_pkg / ("strata-vision" + ext)),
                        "mmproj": "mm.gguf",
                        "gpu": True,
                    },
                }
                spawned_exes: list[str] = []
                spawned_envs: list[dict] = []

                def fake_strata_engine(exe, args, cwd=None, log=None, env=None, **kw):
                    spawned_exes.append(str(exe))
                    spawned_envs.append(dict(env or {}))
                    if len(spawned_exes) == 1:
                        raise server.EngineDied("engine exited with code -11 (SIGSEGV)")
                    eng = mock.Mock()
                    eng.n_ctx = 65536
                    eng.info = {}
                    return eng

                lib_var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
                base_env = {lib_var: f"{new_pkg}{os.pathsep}/usr/lib"}
                with mock.patch.object(server, "StrataEngine", side_effect=fake_strata_engine), \
                        mock.patch.object(server, "engine_args", side_effect=lambda c, e: list(c.get("args") or [])), \
                        mock.patch.object(server, "child_env", return_value=dict(base_env)), \
                        mock.patch.object(shape_engine, "unproven_info", return_value={"folder": new_pkg.name, "version": "0.1.97"}), \
                        mock.patch.object(shape_engine, "rollback_unproven", return_value=rb_info) as rb_mock, \
                        mock.patch.object(ec, "expand", return_value=str(old_exe)), \
                        mock.patch.object(ec, "expand_with_backend", return_value=(str(old_exe), "hip")), \
                        mock.patch.object(ec, "package_lib_dirs", return_value=[str(old_pkg)]):
                    eng = server.start_engine_or_fallback(cfg, str(new_exe), None, base_env, False, None)
                self.assertIsNotNone(eng)
                self.assertEqual(rb_mock.call_count, 1)
                self.assertEqual(rb_mock.call_args[0][0], shape)
                self.assertEqual(spawned_exes, [str(new_exe), str(old_exe)])
                # Env after rollback stripped the crashed 0.1.97 folder and prepended 0.1.94.
                self.assertNotIn(str(new_pkg), spawned_envs[1][lib_var])
                self.assertTrue(spawned_envs[1][lib_var].startswith(str(old_pkg)))
                # Vision paths remapped dynamically to rolled-back 0.1.94 folder!
                used_cfg = eng._rolled_back_cfg
                self.assertEqual(Path(used_cfg["vision"]["exe"]), old_pkg / ("strata-vision-hip" + ext))
                self.assertEqual(Path(used_cfg["vision"]["cpu_exe"]), old_pkg / ("strata-vision" + ext))
                self.assertEqual(eng._unproven_rollback["to_folder"], old_pkg.name)

    def test_first_start_rollback_loop_guard_tries_at_most_once(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            old_pkg = _make_component_pkg(root, "0.1.94-linux-x86_64-hip-rx9070", "strata")
            new_pkg = _make_component_pkg(root, "0.1.97-linux-x86_64-hip-rx9070", "strata")
            ext = ".exe" if os.name == "nt" else ""
            rb_info = {"rolled_back": True, "shape": "q4_lite", "from_version": "0.1.97", "from_folder": new_pkg.name, "to_version": "0.1.94", "to_folder": old_pkg.name}
            cfg = {"exe": str(new_pkg / ("strata" + ext)), "_component_exe_ref": "component:strata-q4-lite", "args": [], "cwd": str(root), "backend": "hip"}
            attempts = []

            def always_crash(exe, *a, **kw):
                attempts.append(exe)
                raise server.EngineDied("engine exited with code 139 (SIGSEGV)")

            with mock.patch.object(server, "StrataEngine", side_effect=always_crash), \
                    mock.patch.object(server, "engine_args", return_value=[]), \
                    mock.patch.object(server, "child_env", return_value={}), \
                    mock.patch.object(shape_engine, "unproven_info", return_value={"folder": new_pkg.name, "version": "0.1.97"}), \
                    mock.patch.object(shape_engine, "rollback_unproven", return_value=rb_info) as rb_mock, \
                    mock.patch.object(ec, "expand", return_value=str(old_pkg / ("strata" + ext))), \
                    mock.patch.object(ec, "expand_with_backend", return_value=(str(old_pkg / ("strata" + ext)), "hip")), \
                    mock.patch.object(ec, "package_lib_dirs", return_value=[str(old_pkg)]):
                with self.assertRaises(server.EngineDied):
                    server.start_engine_or_fallback(cfg, cfg["exe"], None, {}, False, None)
            self.assertEqual(rb_mock.call_count, 1)
            self.assertEqual(len(attempts), 2)


class TestDynamicVisionComponentPaths(unittest.TestCase):
    """#12278: Dynamic component-resolved vision.exe / vision.cpu_exe paths + stale path remapping."""

    def test_setup_vision_component_ref_writes_dynamic_ref_for_managed_component(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pkg = _make_component_pkg(root, "0.1.97-linux-x86_64-hip-rx9070", "strata", vision_bins=("strata-vision", "strata-vision-hip"))
            ext = ".exe" if os.name == "nt" else ""
            old_shape = dict(setup.SHAPE_ENGINE)
            try:
                setup.SHAPE_ENGINE.clear()
                setup.SHAPE_ENGINE["shape"] = "q4_lite"
                self.assertEqual(
                    setup.vision_component_ref(pkg / ("strata-vision-hip" + ext), pkg),
                    "component:strata-q4-lite/strata-vision-hip",
                )
                self.assertEqual(
                    setup.vision_component_ref(pkg / ("strata-vision" + ext), pkg),
                    "component:strata-q4-lite/strata-vision",
                )
                # Custom reader outside component folder stays literal.
                custom = root / ("strata-vision-hip" + ext)
                custom.write_bytes(b"custom")
                self.assertEqual(setup.vision_component_ref(custom, pkg), str(custom))
                # Mock/unmanaged engine dir without engine-component.json stays literal (preserves unit test contracts).
                plain = root / "plain-engine"
                plain.mkdir()
                (plain / ("strata-vision" + ext)).write_bytes(b"v")
                self.assertEqual(setup.vision_component_ref(plain / ("strata-vision" + ext), plain), str(plain / ("strata-vision" + ext)))
            finally:
                setup.SHAPE_ENGINE.clear()
                setup.SHAPE_ENGINE.update(old_shape)

    def test_with_current_reader_remaps_both_component_refs_and_stale_absolute_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            old_pkg = _make_component_pkg(root, "0.1.94-linux-x86_64-hip-rx9070", "strata", vision_bins=("strata-vision", "strata-vision-hip"))
            new_pkg = _make_component_pkg(root, "0.1.97-linux-x86_64-hip-rx9070", "strata", vision_bins=("strata-vision", "strata-vision-hip"))
            ext = ".exe" if os.name == "nt" else ""

            # Case 1: dynamic component references resolve into active/rolled-back package.
            cfg_ref = {
                "vision": {
                    "exe": "component:strata-q4-lite/strata-vision-hip",
                    "cpu_exe": "component:strata-q4-lite/strata-vision",
                    "mmproj": "mm.gguf",
                }
            }
            resolved = http_api.with_current_reader(cfg_ref, old_pkg)
            self.assertEqual(Path(resolved["vision"]["exe"]), old_pkg / ("strata-vision-hip" + ext))
            self.assertEqual(Path(resolved["vision"]["cpu_exe"]), old_pkg / ("strata-vision" + ext))

            # Case 2: legacy hardcoded 0.1.97 absolute paths remap into rolled-back 0.1.94 package (both exe & cpu_exe).
            cfg_abs = {
                "vision": {
                    "exe": str(new_pkg / ("strata-vision-hip" + ext)),
                    "cpu_exe": str(new_pkg / ("strata-vision" + ext)),
                    "mmproj": "mm.gguf",
                }
            }
            remapped = http_api.with_current_reader(cfg_abs, old_pkg)
            self.assertEqual(Path(remapped["vision"]["exe"]), old_pkg / ("strata-vision-hip" + ext))
            self.assertEqual(Path(remapped["vision"]["cpu_exe"]), old_pkg / ("strata-vision" + ext))

    def test_engine_component_expand_supports_vision_program_for_core_and_shape(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            comp_root = root / "engine"
            pkg = _make_component_pkg(comp_root, "0.1.94-linux-x86_64-hip-rx9070", "strata", vision_bins=("strata-vision", "strata-vision-hip"))
            ext = ".exe" if os.name == "nt" else ""
            # Patch manifest component id to strata-engine for core test.
            m = json.loads((pkg / ec.MANIFEST).read_text(encoding="utf-8"))
            m["component"] = "strata-engine"
            (pkg / ec.MANIFEST).write_text(json.dumps(m), encoding="utf-8")
            with mock.patch.object(ec, "resolve", return_value=SimpleNamespace(exe=pkg / ("strata" + ext), root=pkg, version="0.1.94")):
                out = ec.expand("component:strata-engine/strata-vision-hip", {"backend": "hip"}, full=False)
            self.assertEqual(Path(out), pkg / ("strata-vision-hip" + ext))


class TestGgufSplitHeaderMismatch(unittest.TestCase):
    """#12271: Detect Unsloth engram/set_split.py split.tensors.count mismatch before --direct-native."""

    def test_mismatched_split_tensors_count_disables_direct_native_and_falls_back_to_trunk(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            s1 = _write_minimal_gguf(
                folder / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                tensor_count=911, split_no=0, split_count=2, split_tensors_count=912,
            )
            s2 = _write_minimal_gguf(
                folder / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                tensor_count=1, split_no=1, split_count=2, split_tensors_count=882,
            )
            m1 = F.read_gguf_split_meta(s1)
            m2 = F.read_gguf_split_meta(s2)
            self.assertEqual(m1, {"tensor_count": 911, "split_no": 0, "split_count": 2, "split_tensors_count": 912})
            self.assertEqual(m2, {"tensor_count": 1, "split_no": 1, "split_count": 2, "split_tensors_count": 882})

            why = F.split_shards_header_mismatch(s1)
            self.assertIsNotNone(why)
            self.assertIn("912", why)
            self.assertIn("882", why)
            self.assertFalse(F.split_shards_complete(s1))

            # Verify setup.qwen4_gguf_prepare falls back to qwen4_split_gguf.py (trunk40) + iq_pack.py (no --direct-native).
            pack = folder / "pack"
            ran: list[list[str]] = []
            said: list[str] = []

            def fake_run(cmd, *a, **kw):
                c = [str(x) for x in cmd]
                ran.append(c)
                if "qwen4_split_gguf.py" in c[1]:
                    out = Path(c[c.index("--out") + 1])
                    _write_minimal_gguf(out, tensor_count=882)
                elif "iq_pack.py" in c[1]:
                    out = Path(c[c.index("--out") + 1])
                    (out / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (out / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
                    (out / "native_experts.txt").write_text("ok\n", encoding="utf-8")

            with mock.patch.object(F, "validate_gguf_header_before_copy", return_value={"ok": True}), \
                    mock.patch.object(setup, "run", side_effect=fake_run), \
                    mock.patch.object(setup, "say", said.append):
                result = setup.qwen4_gguf_prepare(folder, s1, pack, "UD-Q4_K_XL", backend="cuda", direct_native=True)

            self.assertEqual(result, folder / F.gguf_trunk_view("UD-Q4_K_XL"))
            self.assertEqual([Path(c[1]).name for c in ran], ["qwen4_split_gguf.py", "iq_pack.py"])
            self.assertNotIn("--direct-native", ran[1])
            self.assertTrue(any("falling back to single-file trunk view" in line for line in said), said)

    def test_missing_split_tensors_count_on_shard2_also_falls_back(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            s1 = _write_minimal_gguf(
                folder / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                tensor_count=911, split_no=0, split_count=2, split_tensors_count=912,
            )
            _write_minimal_gguf(
                folder / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                tensor_count=1, split_no=1, split_count=2, split_tensors_count=None,
            )
            self.assertIsNotNone(F.split_shards_header_mismatch(s1))
            self.assertFalse(F.split_shards_complete(s1))

    def test_matching_split_shards_keep_direct_native_enabled(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            s1 = _write_minimal_gguf(
                folder / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                tensor_count=911, split_no=0, split_count=2, split_tensors_count=912,
            )
            _write_minimal_gguf(
                folder / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                tensor_count=1, split_no=1, split_count=2, split_tensors_count=912,
            )
            self.assertIsNone(F.split_shards_header_mismatch(s1))
            self.assertTrue(F.split_shards_complete(s1))

            pack = folder / "pack"
            ran: list[list[str]] = []

            def fake_run(cmd, *a, **kw):
                c = [str(x) for x in cmd]
                ran.append(c)
                if "iq_pack.py" in c[1]:
                    out = Path(c[c.index("--out") + 1])
                    (out / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (out / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
                    (out / "native_experts.txt").write_text("ok\n", encoding="utf-8")

            with mock.patch.object(F, "validate_gguf_header_before_copy", return_value={"ok": True}), \
                    mock.patch.object(setup, "run", side_effect=fake_run), \
                    mock.patch.object(setup, "say", lambda *a: None):
                result = setup.qwen4_gguf_prepare(folder, s1, pack, "UD-Q4_K_XL", backend="cuda", direct_native=True)

            self.assertEqual(result, s1)
            self.assertEqual([Path(c[1]).name for c in ran], ["iq_pack.py"])
            self.assertIn("--direct-native", ran[0])


    def test_numbered_single_file_bundle_uses_trunk_converter(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            shards = []
            for index, tensor_count in enumerate((15, 95, 802)):
                shards.append(_write_minimal_gguf(
                    folder / f"ThinkingCap-Qwen4-35B-A3B-IQ4_XS-{index + 1:05d}-of-00003.gguf",
                    tensor_count=tensor_count, split_no=index, split_count=3, split_tensors_count=912,
                ))
            self.assertTrue(F.split_shards_complete(shards[0]))

            pack = folder / "pack"
            ran: list[list[str]] = []

            def fake_run(cmd, *a, **kw):
                c = [str(x) for x in cmd]
                ran.append(c)
                if "qwen4_split_gguf.py" in c[1]:
                    out = Path(c[c.index("--out") + 1])
                    _write_minimal_gguf(out, tensor_count=882)
                elif "iq_pack.py" in c[1]:
                    out = Path(c[c.index("--out") + 1])
                    (out / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (out / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
                    (out / "native_experts.txt").write_text("ok\n", encoding="utf-8")

            with mock.patch.object(F, "validate_gguf_header_before_copy", return_value={"ok": True, "single_file_bundle": True}), \
                    mock.patch.object(setup, "run", side_effect=fake_run), \
                    mock.patch.object(setup, "say", lambda *a: None):
                result = setup.qwen4_gguf_prepare(folder, shards[0], pack, "UD-IQ4_XS", backend="cuda", direct_native=True)

            self.assertEqual(result, folder / F.gguf_trunk_view("UD-IQ4_XS"))
            self.assertEqual([Path(c[1]).name for c in ran], ["qwen4_split_gguf.py", "iq_pack.py"])
            self.assertNotIn("--direct-native", ran[1])


class TestGlimmerDrafterEnabledByDefault(unittest.TestCase):
    """#12263: Muse-Glimmer drafter must NOT be disabled by hardcoded 'drafting': 'off'."""

    def _run_install_glimmer(self, root: Path, *, drafting=None, mtp=None, seed_old_cfg: dict | None = None) -> dict:
        build = glimmer_family.DEFAULT_BUILD
        models_dir = root / "models" / glimmer_family.FAMILY
        models_dir.mkdir(parents=True, exist_ok=True)
        model_file = models_dir / glimmer_family.build_file(build)
        model_file.write_bytes(b"GGUF" + b"0" * 32)
        dflash_file = models_dir / glimmer_family.DFLASH_FILE
        dflash_file.write_bytes(b"GGUF" + b"D" * 32)
        mmproj_file = models_dir / glimmer_family.MMPROJ_FILE
        mmproj_file.write_bytes(b"GGUF" + b"V" * 32)
        eng_dir = root / "eng"
        eng_dir.mkdir(parents=True, exist_ok=True)
        (eng_dir / glimmer_family.EXE).write_bytes(b"exe")
        tag = f"glimmer-{build.lower()}"
        tok_dir = root / "data" / "packs" / tag / "tokenizer"
        tok_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = root / f"strata-{tag}.json"
        if seed_old_cfg is not None:
            cfg_path.write_text(json.dumps(seed_old_cfg), encoding="utf-8")

        args = SimpleNamespace(
            family="glimmer",
            model=build,
            context=65536,
            parallel=1,
            kv="auto",
            vision=None,
            vision_mode=None,
            mtp=mtp,
            drafting=drafting,
            effort=None,
            gguf_dir=None,
            models_dir=str(root / "models"),
            data_dir=str(root / "data"),
            backend="cuda",
            gpu=None,
            gpus=None,
            host=None,
            api_key=None,
            browser=None,
            yes=True,
            no_start=True,
            custom_label=None,
            port=8080,
        )
        gpu = {"index": 0, "name": "RTX 4090", "vram_gb": 24.0, "arch": "sm_89", "count": 1}
        with mock.patch.object(setup, "home", return_value=root), \
                mock.patch.object(setup, "data_folder_for", return_value=(root / "data", False)), \
                mock.patch.object(setup, "pip_install", lambda *a, **k: None), \
                mock.patch.object(setup, "engine_step", return_value=(None, eng_dir, {"component": "strata-glimmer"}, [], gpu, None)), \
                mock.patch.object(setup, "glimmer_fetch", return_value=model_file), \
                mock.patch.object(setup, "glimmer_tokenizer_dir", return_value=tok_dir), \
                mock.patch.object(setup, "glimmer_fetch_optional", side_effect=lambda a, n, *r: mmproj_file if "mmproj" in n else dflash_file), \
                mock.patch.object(setup, "write_run_script", return_value=root / "run.bat"), \
                mock.patch.object(setup, "say", lambda *a, **k: None), \
                mock.patch.object(setup, "ok", lambda *a, **k: None), \
                mock.patch.object(setup, "warn", lambda *a, **k: None), \
                mock.patch.object(setup, "step", lambda *a, **k: None):
            rc = setup.install_glimmer(args, "glimmer", gpu, False, [], None, [], 8080, 64.0, None)
        self.assertEqual(rc, 0)
        return json.loads(cfg_path.read_text(encoding="utf-8"))

    def test_install_glimmer_enables_drafting_by_default_and_fixes_reprepare(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Fresh install: drafting is "auto" (NOT "off"), --draft is wired.
            cfg = self._run_install_glimmer(root)
            self.assertEqual(cfg["drafting"], "auto")
            self.assertIn("--draft", cfg["args"])
            self.assertIn(glimmer_family.DRAFT_CONFIG_KEY, cfg)

            # Re-prepare over legacy 0.2.45 config with "drafting": "off": overwritten to "auto"!
            cfg_re = self._run_install_glimmer(root, seed_old_cfg={**cfg, "drafting": "off"})
            self.assertEqual(cfg_re["drafting"], "auto")
            self.assertIn("--draft", cfg_re["args"])

            # Explicit --drafting dflash2 writes "dflash2".
            cfg_exp = self._run_install_glimmer(root, drafting="dflash2")
            self.assertEqual(cfg_exp["drafting"], "dflash2")
            self.assertIn("--draft", cfg_exp["args"])

            # Explicit --drafting off disables drafting cleanly (re-prepare drops --draft & sets drafting="off").
            cfg_off = self._run_install_glimmer(root, drafting="off")
            self.assertEqual(cfg_off["drafting"], "off")
            self.assertNotIn("--draft", cfg_off["args"])

            # Fresh install with --drafting off omits glimmer_draft too.
            fresh_root = root / "fresh_off"
            fresh_root.mkdir()
            cfg_fresh_off = self._run_install_glimmer(fresh_root, drafting="off")
            self.assertEqual(cfg_fresh_off["drafting"], "off")
            self.assertNotIn("--draft", cfg_fresh_off["args"])
            self.assertNotIn(glimmer_family.DRAFT_CONFIG_KEY, cfg_fresh_off)

    def test_adopt_glimmer_enables_drafting_when_dflash_sidecar_present(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "model"
            mdir.mkdir()
            build = glimmer_family.DEFAULT_BUILD
            (mdir / glimmer_family.build_file(build)).write_bytes(b"GGUF" + b"0" * 32)
            (mdir / glimmer_family.DFLASH_FILE).write_bytes(b"GGUF" + b"D" * 32)
            cfg, problems = adopt.plan(
                family="glimmer",
                model=build,
                model_dir=mdir,
                data_dir=root / "data",
                src=root,
                context=65536,
                kv="auto",
                model_name=f"glimmer-{build.lower()}",
                family_def={"name": "glimmer"},
                log=root / "glimmer.log",
                backend="cuda",
                vram_gb=24.0,
                ram_gb=64.0,
            )
            self.assertEqual(problems, [])
            self.assertIsNotNone(cfg)
            self.assertEqual(cfg["drafting"], "auto")
            self.assertIn("--draft", cfg["args"])
            self.assertIn(glimmer_family.DRAFT_CONFIG_KEY, cfg)


class TestUnslothDynamicV35Pins(unittest.TestCase):
    """#12233: Unsloth Qwen4 Dynamic v3.5 pins + backward compatibility with pre-v3.5 local files."""

    def test_v35_primary_pins_and_ud_q8_k_xl_download_guard(self):
        self.assertEqual(F.GGUF_REVISION, "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda")
        self.assertEqual(F.gguf_source("UD-Q4_K_XL", "shard1"), (F.GGUF_REPO, "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"))
        # F22: UD-Q8_K_XL uses Dynamic v3.5 (e1bd2361) for downloads while keeping v2 (252c8a4e) in GGUF_SHARD1_ALT.
        self.assertEqual(F.gguf_source("UD-Q8_K_XL", "shard1"), (F.GGUF_REPO, "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"))
        self.assertIsNotNone(F.gguf_pin_for_size("UD-Q8_K_XL", "shard1", 41_651_081_312))
        self.assertIsNotNone(F.gguf_pin_for_size("UD-Q8_K_XL", "shard1", 40_530_169_952))

    def test_both_v35_and_pre_v35_files_are_recognised_by_build_scan_and_models(self):
        s1_name = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        # build_for_shard1 accepts both v3.5 (25.096 GB) and pre-v3.5 (24.719 GB) sizes.
        self.assertEqual(F.build_for_shard1(s1_name, 25_096_552_544), "UD-Q4_K_XL")
        self.assertEqual(F.build_for_shard1(s1_name, 24_719_106_144), "UD-Q4_K_XL")
        self.assertIsNone(F.build_for_shard1(s1_name, 12345))

        # Same-size v3.5 builds keep prior 252c8a4e SHAs in gguf_earlier_shas.
        self.assertIn("f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406", F.gguf_earlier_shas("UD-Q2_K_XL", "shard1"))
        self.assertIn("8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810", F.gguf_earlier_shas("UD-Q3_K_XL", "shard1"))
        self.assertIn("7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a", F.gguf_earlier_shas("UD-Q6_K", "shard1"))

        # model_scan.build_sets emits BOTH v3.5 and pre-v3.5 shard1 pins for UD-Q4_K_XL.
        sets = model_scan.build_sets(setup=False)
        q4xl = next(s for s in sets if s["family"] == F.FAMILY and s["model"] == "UD-Q4_K_XL")
        s1_slot = next(sl for sl in q4xl["slots"] if sl["role"] == "shard1")
        pin_sizes = {p["size"] for p in s1_slot["pins"]}
        self.assertIn(25_096_552_544, pin_sizes)
        self.assertIn(24_719_106_144, pin_sizes)

        # models._qwen4_published_gguf accepts BOTH v3.5 and pre-v3.5 header payload/file sizes!
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p1 = d / s1_name
            p2 = d / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            p1.write_bytes(b"x")
            p2.write_bytes(b"x")
            s2_sz = F.GGUF_PLE_SHARDS["IQ4_NL"][1]
            for s1_sz, payload in ((25_096_552_544, 36_605_804_032), (24_719_106_144, 36_228_357_632)):
                fake_stats = {p1: SimpleNamespace(st_size=s1_sz), p2: SimpleNamespace(st_size=s2_sz)}
                orig_stat = Path.stat
                with mock.patch.object(Path, "stat", lambda self, *a, **k: fake_stats.get(self) or orig_stat(self, *a, **k)):
                    got = models._qwen4_published_gguf([p1, p2], 912, payload, {"Q4_K", "Q5_K", "Q6_K"})
                self.assertIsNotNone(got, (s1_sz, payload))
                self.assertEqual(got["model"], "UD-Q4_K_XL")

    def test_qwen4_gguf_fetch_accepts_existing_pre_v35_size_without_redownload(self):
        v35_blob = b"GGUF" + b"V" * 80
        old_blob = b"GGUF" + b"P" * 60
        v35_sha = hashlib.sha256(v35_blob).hexdigest()
        old_sha = hashlib.sha256(old_blob).hexdigest()
        name = F.GGUF_QUANTS["UD-Q4_K_XL"]["shard1"][0]
        patched_q = dict(F.GGUF_QUANTS["UD-Q4_K_XL"], shard1=(name, len(v35_blob), v35_sha))
        patched_files = dict(F.GGUF_FILES, shard1=(name, len(v35_blob), v35_sha))
        with mock.patch.dict(F.GGUF_QUANTS, {"UD-Q4_K_XL": patched_q}), \
                mock.patch.dict(F.GGUF_FILES, patched_files), \
                mock.patch.dict(F.GGUF_SHARD1_ALT, {"UD-Q4_K_XL": ((len(old_blob), old_sha),)}):
            with tempfile.TemporaryDirectory() as td:
                folder = Path(td)
                dst = folder / name
                dst.write_bytes(old_blob)
                with mock.patch.object(setup, "download", side_effect=AssertionError("must not re-download")), \
                        mock.patch.object(setup, "say", lambda *a: None), \
                        mock.patch.object(setup, "ok", lambda *a: None):
                    got = setup.qwen4_gguf_fetch(SimpleNamespace(gguf_dir=None), "shard1", folder, False, "UD-Q4_K_XL")
                self.assertEqual(got, dst)
                self.assertIn(f"sha256 {old_sha}", setup.mark_text(dst) or "")

    def test_unsloth_post_dec7_blk40_accepts_v35_and_252c8a4e_and_rejects_85a51187(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
            p.write_bytes(b"GGUF" + b"\x00" * 16 + b"blk.40.ffn_gate.weight")
            mark = p.with_name(p.name + ".done")
            # Dynamic v3.5 mark -> True
            mark.write_text("sha256 a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce\n", encoding="utf-8")
            self.assertTrue(F.unsloth_has_post_dec7_blk40(p, "UD-Q4_K_XL"))
            # 2026-12-07 (252c8a4e) mark -> True
            mark.write_text("sha256 df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6\n", encoding="utf-8")
            self.assertTrue(F.unsloth_has_post_dec7_blk40(p, "UD-Q4_K_XL"))
            # Pre-Dec-7 (85a51187) mark -> False
            mark.write_text("sha256 c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8\n", encoding="utf-8")
            self.assertFalse(F.unsloth_has_post_dec7_blk40(p, "UD-Q4_K_XL"))


class TestNoDoubledPathAndContextFlags(unittest.TestCase):
    """#12220: Prevent main/balanced/main/balanced nesting + align models.context_flags."""

    def test_strip_conversion_subdir_and_paths_never_nest(self):
        base = Path("/models/qwen4-35b-a3b")
        self.assertEqual(F.strip_conversion_subdir(base, "Balanced"), base)
        self.assertEqual(F.strip_conversion_subdir(base / "main" / "balanced", "Balanced"), base)
        self.assertEqual(F.strip_conversion_subdir(base / "main" / "balanced" / "main" / "balanced", "Balanced"), base)
        self.assertEqual(F.strip_conversion_subdir(base / "metal" / "compact" / "metal" / "compact", "Compact"), base)
        self.assertEqual(F.strip_conversion_subdir(base / "main" / "ultra-0123456789ab", "Ultra"), base)
        # Unrelated directories are untouched.
        other = Path("/models/my-custom/balanced")
        self.assertEqual(F.strip_conversion_subdir(other, "Balanced"), other)

        # main_paths and metal_paths never double even on already-nested inputs.
        self.assertEqual(F.main_paths(base / "main" / "balanced", "Balanced")["dir"], base / "main" / "balanced")
        self.assertEqual(F.main_paths(base / "main" / "balanced" / "main" / "balanced", "Balanced")["dir"], base / "main" / "balanced")
        self.assertEqual(F.metal_paths(base / "metal" / "compact", "Compact")["dir"], base / "metal" / "compact")

        # setup.qwen4_folder unwinds --gguf-dir pointing into main/balanced or main/balanced/Balanced.gguf.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "qwen4-35b-a3b"
            nested = root / "main" / "balanced" / "main" / "balanced"
            nested.mkdir(parents=True)
            gguf = nested / "Balanced.gguf"
            gguf.write_bytes(b"GGUF")
            self.assertEqual(setup.qwen4_folder(SimpleNamespace(gguf_dir=str(nested))), root)
            self.assertEqual(setup.qwen4_folder(SimpleNamespace(gguf_dir=str(gguf))), root)

    def test_context_flags_aligned_for_hy4flash_and_dsv41(self):
        self.assertEqual(models.context_flags("hy4-flash"), ("--context", "--max-context"))
        self.assertEqual(models.context_flags("hy4flash"), ("--context", "--max-context"))
        self.assertEqual(models.context_flags("deepseek41"), ("--max-context", "--ctx"))
        self.assertEqual(models.context_flags("dsv41"), ("--max-context", "--ctx"))

        self.assertEqual(models.context_word({"arch": "hy4flash", "args": ["--model", "m.strata", "--max-context", "65536"]}), "65536")
        self.assertEqual(models.context_word({"arch": "hy4-flash", "args": ["--model", "m.gguf", "--context", "131072"]}), "131072")
        self.assertEqual(models.context_word({"arch": "dsv41", "args": ["--model", "m.gguf", "--ctx", "131072"]}), "131072")
        self.assertEqual(models.context_word({"arch": "deepseek41", "args": ["--model", "m.gguf", "--max-context", "65536"]}), "65536")


class TestControlToEngineSmokeAndZeroSecretPerfEnv(unittest.TestCase):
    """Real Control -> Engine argument generation smoke check: exact CLI flags, zero secret STRATA_*=1 perf env wrappers."""

    def test_glimmer_and_qwen4_generated_args_clean(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Glimmer CLI args via glimmer_fit.launch_plan + muse_kind.engine_args
            build = glimmer_family.DEFAULT_BUILD
            model = root / glimmer_family.build_file(build)
            dflash = root / glimmer_family.DFLASH_FILE
            mmproj = root / glimmer_family.MMPROJ_FILE
            for p in (model, dflash, mmproj):
                p.write_bytes(b"GGUF")
            g_args = glimmer_fit.launch_plan(
                model, 24.0, 64.0, build=build, context=65536,
                draft_path=dflash, mmproj_path=mmproj, vision=True, data_dir=root,
            )
            cfg = {"exe": "component:strata-glimmer", "arch": glimmer_family.ARCH, "args": g_args, "drafting": "auto"}
            final_args = muse_kind.engine_args(cfg, announce=False)
            self.assertIn("--model", final_args)
            self.assertIn("--draft", final_args)
            self.assertEqual(final_args[final_args.index("--draft") + 1], str(dflash))
            self.assertIn("--mmproj", final_args)
            self.assertNotIn("env", cfg)  # Zero secret STRATA_*=1 perf env overrides.

            # 2) Qwen4 GGUF direct-native vs fallback CLI args
            s1 = root / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
            s2 = root / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            trunk = root / "trunk40.gguf"
            dn_args = F.gguf_engine_args(s1, s2, pack=root / "pack", profile=root / "p.bin", ctx=65536, backend="cuda", direct_native=True)
            self.assertIn("--native", dn_args)
            self.assertEqual(dn_args[dn_args.index("--native") + 1], str(s1))
            self.assertNotIn("--native-dense-gguf", dn_args)
            fb_args = F.gguf_engine_args(trunk, s2, pack=root / "pack", profile=root / "p.bin", ctx=65536, backend="cuda", direct_native=False)
            self.assertEqual(fb_args[fb_args.index("--native") + 1], str(trunk))
            self.assertEqual(fb_args[fb_args.index("--native-dense-gguf") + 1], str(trunk))
            self.assertEqual(fb_args[fb_args.index("--ple-gguf") + 1], str(s2))


if __name__ == "__main__":
    unittest.main()
