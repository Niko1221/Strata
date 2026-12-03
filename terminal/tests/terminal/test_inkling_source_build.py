"""The Inkling-2-Mini engine on a card the update feed has no engine for (gfx803, the RX 570 / 580 / 590).

The feed has a `strata-inkling` for the cards it was built for, but none for gfx803 (ROCm 5.7 is the last line with
the card's kernels, and no ready-made engine carries them).  The setup stops with "The update feed has no engine for
Inkling-2-Mini for this computer." - the shape engine is now compiled from source for that card instead, against the
ROCm that has its kernels (the same ROCm the Strata engine is compiled against).

    python -m pytest tests/terminal/test_inkling_source_build.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402
from strata_control import shape_engine  # noqa: E402

SHAPE = shape_engine.INKLING_SHAPE
EXE = "strata-inkling.exe" if os.name == "nt" else "strata-inkling"


class Archs(unittest.TestCase):
    """The card's architectures that no ready-made engine has code for."""

    def test_the_rx_570_needs_a_source_build(self):
        self.assertEqual(setup.source_build_archs({"arch": "gfx803"}), ["gfx803"])

    def test_a_card_with_a_ready_made_engine_does_not(self):
        self.assertEqual(setup.source_build_archs({"arch": "gfx1100"}), [])
        self.assertEqual(setup.source_build_archs({"arch": "gfx1200"}), [])

    def test_the_cards_of_a_layer_split_are_all_asked(self):
        self.assertEqual(setup.source_build_archs({"archs": ["gfx1100", "gfx803"], "arch": "gfx803"}), ["gfx803"])

    def test_no_card_is_no_source_build(self):
        self.assertEqual(setup.source_build_archs({}), [])


class FeedWithoutAnEngine(unittest.TestCase):
    """setup.shape_engine_step: the feed has no engine for this PC -> it is compiled from source for gfx803."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.eng = self.home / "engine-inkling2"
        self.eng.mkdir(parents=True)
        (self.eng / EXE).write_bytes(b"ELF")
        (self.eng / "BUILD.json").write_text(json.dumps(
            {"version": "local", "backend": "hip", "source": "local-hip", "shape": SHAPE, "archs": ["gfx803"],
             "lib_dirs": ["/opt/rocm/lib"]}), encoding="utf-8")
        setup.SHAPE_ENGINE.clear()
        setup.SHAPE_ENGINE["shape"] = SHAPE
        setup.SHAPE_ENGINE["title"] = "Inkling-2-Mini"
        self.addCleanup(setup.SHAPE_ENGINE.clear)

    def feed_without(self, note="The update feed has no engine for Inkling-2-Mini for this computer."):
        def ensure(shape, source, *, emit, **kw):
            emit(note)
            return None
        return mock.patch.object(shape_engine, "ensure", ensure)

    def test_the_engine_is_compiled_for_the_card(self):
        a = SimpleNamespace(build=False, yes=True, feed=None)
        with self.feed_without(), \
                mock.patch.object(setup, "build_shape_engine_source", return_value=self.eng) as build, \
                mock.patch("strata_cli.update_cmd._feed_source", return_value="https://feed.invalid/"):
            _llama, eng, meta, lib_dirs, _gpu, _vis = setup.shape_engine_step(a, {"index": 0, "arch": "gfx803"},
                                                                             "none", hip=True)
        self.assertTrue(build.called)
        self.assertEqual(eng, self.eng)
        self.assertEqual(meta["archs"], ["gfx803"])
        self.assertEqual(lib_dirs, ["/opt/rocm/lib"])       # the ROCm's libraries: the engine needs them to start
        self.assertEqual(setup.engine_exe(eng), str(self.eng / EXE))

    def test_a_card_with_a_ready_made_engine_is_not_compiled(self):
        a = SimpleNamespace(build=False, yes=True, feed=None)
        with self.feed_without(), \
                mock.patch.object(setup, "cmake_build", side_effect=AssertionError("no build")), \
                mock.patch("strata_cli.update_cmd._feed_source", return_value="https://feed.invalid/"), \
                self.assertRaises(SystemExit):
            setup.shape_engine_step(a, {"index": 0, "arch": "gfx1100"}, "none", hip=True)

    def test_the_feed_has_the_engine(self):
        a = SimpleNamespace(build=False, yes=True, feed=None)
        found = SimpleNamespace(root=str(self.home / "component"), version="0.1.71", backend="hip")
        with mock.patch.object(shape_engine, "ensure", return_value=str(self.eng / EXE)), \
                mock.patch.object(shape_engine, "find", return_value=found), \
                mock.patch.object(setup, "build_shape_engine_source", return_value=self.eng) as build, \
                mock.patch("strata_cli.update_cmd._feed_source", return_value="https://feed.invalid/"):
            _llama, eng, _meta, _libs, _gpu, _vis = setup.shape_engine_step(a, {"index": 0, "arch": "gfx803"},
                                                                             "none", hip=True)
        self.assertFalse(build.called)
        self.assertEqual(eng, Path(found.root))

    def test_the_reason_the_feed_gave_is_the_stopping_hint(self):
        """The stop says why (the feed's line), as before the source build was added."""
        a = SimpleNamespace(build=False, yes=True, feed=None)
        events = []
        with self.feed_without("The update feed has no engine for Inkling-2-Mini for this computer."), \
                mock.patch.object(setup, "cmake_build", side_effect=AssertionError("no build")), \
                mock.patch.object(setup, "event", lambda name, **f: events.append((name, f))), \
                mock.patch("strata_cli.update_cmd._feed_source", return_value="https://feed.invalid/"), \
                self.assertRaises(SystemExit):
            setup.shape_engine_step(a, {"index": 0, "arch": "gfx1100"}, "none", hip=True)
        errors = [f for n, f in events if n == "error"]
        self.assertEqual(len(errors), 1)
        self.assertIn("no engine for Inkling-2-Mini for this computer.", errors[0]["hint"])


class SourceBuild(unittest.TestCase):
    """setup.build_shape_engine_source: the CMake build for the card, against the ROCm that has its kernels."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.rocm = self.base / "rocm-5.7"
        (self.rocm / "lib").mkdir(parents=True)
        (self.rocm / "include").mkdir(parents=True)
        (self.rocm / "amdgcn" / "bitcode").mkdir(parents=True)
        self.clang = self.base / "clang++"

    def test_the_build_is_for_the_card_against_that_rocm(self):
        calls = {}

        def cmake_build(src, bdir, target, defs, vcvars, bat_name, cmake_below=None):
            calls.update(src=src, bdir=bdir, target=target, defs=defs, cmake_below=cmake_below)
            (Path(bdir) / "src" / "inkling2").mkdir(parents=True, exist_ok=True)
            (Path(bdir) / "src" / "inkling2" / EXE).write_bytes(b"ELF")

        with mock.patch.object(setup, "rocm_root", return_value=(self.rocm, [str(self.rocm / "lib")])), \
                mock.patch.object(setup, "rocm_bitcode", return_value=self.rocm / "amdgcn" / "bitcode"), \
                mock.patch.object(setup, "rocm_clang", return_value=self.clang), \
                mock.patch.object(setup, "rocm_version", return_value=(5, 7)), \
                mock.patch.object(setup, "hip_probe", return_value=(True, "")), \
                mock.patch.object(setup, "source_hash", return_value="abc123"), \
                mock.patch.object(setup, "cmake_build", side_effect=cmake_build), \
                mock.patch.object(setup, "home", return_value=self.base):
            out = setup.build_shape_engine_source(SHAPE, {"index": 0, "arch": "gfx803"})
        self.assertIsNotNone(out)
        self.assertEqual(calls["target"], "strata-inkling")
        self.assertEqual(calls["cmake_below"], 4)             # ROCm 5.x's cmake files need CMake 3
        self.assertIn("-DCMAKE_HIP_ARCHITECTURES=gfx803", calls["defs"])
        self.assertIn(f"-DCMAKE_HIP_COMPILER={self.clang}", calls["defs"])
        self.assertIn(f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={self.rocm}", calls["defs"])
        self.assertIn("-DSTRATA_ENABLE_HIP=ON", calls["defs"])
        self.assertIn("-DSTRATA_BUILD_INKLING=ON", calls["defs"])
        meta = json.loads((out / "BUILD.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["archs"], ["gfx803"])
        self.assertEqual(meta["backend"], "hip")
        self.assertEqual(meta["lib_dirs"], [str(self.rocm / "lib")])
        self.assertTrue((out / EXE).is_file())

    def test_the_engine_is_not_compiled_again_when_the_sources_are_the_same(self):
        out = self.base / "engine-inkling2"
        out.mkdir(parents=True)
        (out / EXE).write_bytes(b"ELF")
        (out / "BUILD.json").write_text(json.dumps(
            {"version": "local", "backend": "hip", "source": "local-hip", "shape": SHAPE, "archs": ["gfx803"],
             "lib_dirs": [str(self.rocm / "lib")], "src": "abc123"}), encoding="utf-8")
        with mock.patch.object(setup, "rocm_root", return_value=(self.rocm, [str(self.rocm / "lib")])), \
                mock.patch.object(setup, "rocm_bitcode", return_value=self.rocm / "amdgcn" / "bitcode"), \
                mock.patch.object(setup, "rocm_clang", return_value=self.clang), \
                mock.patch.object(setup, "rocm_version", return_value=(5, 7)), \
                mock.patch.object(setup, "hip_probe", return_value=(True, "")), \
                mock.patch.object(setup, "source_hash", return_value="abc123"), \
                mock.patch.object(setup, "cmake_build", side_effect=AssertionError("no build")), \
                mock.patch.object(setup, "home", return_value=self.base):
            out_dir = setup.build_shape_engine_source(SHAPE, {"index": 0, "arch": "gfx803"})
        self.assertEqual(out_dir, out)

    def test_a_card_with_a_ready_made_engine_is_not_compiled(self):
        with mock.patch.object(setup, "cmake_build", side_effect=AssertionError("no build")):
            self.assertIsNone(setup.build_shape_engine_source(SHAPE, {"index": 0, "arch": "gfx1100"}))

    def test_a_rocm_without_the_card_kernels_stops_the_setup(self):
        with mock.patch.object(setup, "rocm_root", return_value=(self.rocm, [str(self.rocm / "lib")])), \
                mock.patch.object(setup, "rocm_bitcode", return_value=self.rocm / "amdgcn" / "bitcode"), \
                mock.patch.object(setup, "rocm_clang", return_value=self.clang), \
                mock.patch.object(setup, "rocm_version", return_value=(5, 7)), \
                mock.patch.object(setup, "hip_probe", return_value=(False, "no device libraries for gfx803")), \
                mock.patch.object(setup, "cmake_build", side_effect=AssertionError("no build")), \
                self.assertRaises(SystemExit):
            setup.build_shape_engine_source(SHAPE, {"index": 0, "arch": "gfx803"})


if __name__ == "__main__":
    unittest.main()
