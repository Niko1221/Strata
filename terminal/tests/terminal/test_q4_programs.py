"""One component, two programs: the component strata-q4-lite holds `strata` (the qwen4exp engine at q4_lite: the Unsloth GGUF build) and `strata-q4-lite` (the standalone host:
the owner's .strata builds Compact / Balanced / Ultra).  A run config names the one it runs on: "component:strata-q4-lite" (the manifest's own program, byte for byte as before)
or "component:strata-q4-lite/strata-q4-lite".

What these tests pin:
  * expand: the second program is resolved from the same folder after the component's hashes and signature are checked; a package that lacks it is skipped for an older installed package that holds it,
    and when none holds it the refusal names the missing program (ShapeEngineMissing, exit 5); the plain reference and the other components are unchanged; a bad program name never reaches the disk;
  * parsing: split_reference / reference_component / reference_program / program_reference, `.exe` dropped, a plain reference byte for byte; the updater reads the component of both;
  * the install test start asks the second program for `--version` and wants its own name first (Ling's pattern); a package without it still installs;
  * qwen4_family: exe_reference by build, program_of, engine_has_program (and QWEN4_STRATA_ENGINE_MIN), the catalog row's engine_has_program;
  * setup writes the exe by source; a package with only `strata` keeps the GGUF build working and a .strata build names the missing program.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "tools" / "packaging"))

import feed_tool  # noqa: E402
import package_engine  # noqa: E402
import setup  # noqa: E402
from strata_control import components, engine_component as ec, qwen4_family as F, shape_engine, updater  # noqa: E402
from tests.terminal import test_shape_engine as TS  # noqa: E402

SECOND = F.STRATA_PROGRAM
SUFFIX = ".exe" if os.name == "nt" else ""
SECOND_FILE = SECOND + SUFFIX
PLAIN = "component:strata-q4-lite"
HOST = "component:strata-q4-lite/strata-q4-lite"
CUDA = {"backend": "cuda"}


def build_two(parent: Path, version: str, key: dict, *, second: bool = True) -> Path:
    """A signed q4_lite package: `strata` always, `strata-q4-lite` when `second`."""
    src = parent / f"src-{version}"
    src.mkdir(parents=True)
    (src / TS.EXE).write_bytes(f"stub strata {version} ".encode() + b"x" * 100)
    if second:
        (src / SECOND_FILE).write_bytes(f"stub standalone host {version} ".encode() + b"y" * 100)
    (src / ("cudart64_13.dll" if os.name == "nt" else "libcudart.so.13")).write_bytes(b"a runtime library " * 50)
    out = parent / "built"
    out.mkdir(parents=True, exist_ok=True)
    # One engine (owner 2026-12-14): the packager refuses strata-q4-lite outside an AMD package (package_engine.Q4LITE_PACKAGE_BACKENDS).  These cases exercise the two-program MECHANICS (the sibling program, the checks, the floor) on a
    # stand-in package, so the switch is opened for the build only; test_package_engine_main_route.py pins the refusal itself.
    with mock.patch.object(package_engine, "Q4LITE_PACKAGE_BACKENDS", ("hip", "cuda")):
        folder = package_engine.build(src, "cuda", version, components.host_platform(), out, entry=TS.EXE, archs=("sm_86",), min_driver={"nvidia": "580.65"},
                                      build_id=f"two-{version}", variant="cuda13", shape=TS.SHAPE, include=[SECOND_FILE] if second else [])    # the packager takes the entrypoint and the libraries; the second program is --include'd
    feed_tool.sign_package(folder, key)
    return folder


class Installed(TS.Base):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, {"STRATA_QWEN4_ON_MAIN": "0"})       # these tests are about the standalone host: the route default (it reads this PC's card) stays out
        patch.start()
        self.addCleanup(patch.stop)

    def put(self, second: bool = True, version: str = "0.2.30") -> Path:
        """The package copied into <components>/shapes/q4_lite/engine/ (what the install leaves); returns its folder."""
        folder = build_two(self.root / f"two-{version}-{int(second)}", version, self.key, second=second)
        dest = self.comp / "shapes" / TS.SHAPE / "engine" / folder.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(folder, dest)
        return dest


class Expand(Installed):
    def test_the_second_program_is_the_sibling_of_the_first(self):
        folder = self.put()
        own = Path(ec.expand(PLAIN, CUDA))
        host = Path(ec.expand(HOST, CUDA))
        self.assertEqual(own, folder / TS.EXE)
        self.assertEqual(host, folder / SECOND_FILE)
        self.assertEqual(host.parent, own.parent)
        self.assertTrue(host.is_file())
        self.assertEqual(Path(ec.expand("component:strata-q4-lite/strata", CUDA)), own)       # the component's own program by name: the same file
        self.assertEqual(Path(ec.expand(HOST + ".exe", CUDA)), host)                          # a .exe spelling names the same program

    def test_every_file_is_checked_before_the_second_program_is_returned(self):
        folder = self.put()
        host = folder / SECOND_FILE
        host.write_bytes(b"z" * host.stat().st_size)                                           # the same size, other bytes: only the hash can tell
        with self.assertRaises(ec.EngineIntegrityError):
            ec.expand(HOST, CUDA)                                                              # the start path: full hash check
        with self.assertRaises(ec.EngineIntegrityError):
            ec.expand(PLAIN, CUDA)                                                             # the manifest covers the file, whichever program is asked for
        self.assertEqual(Path(ec.expand(HOST, CUDA, full=False)), host)                       # the quick look checks sizes only

    def test_a_package_damaged_after_install_reports_the_integrity_error_for_both_references(self):
        folder = self.put()
        (folder / SECOND_FILE).unlink()                                                       # the manifest still lists the program: the install is damaged
        for ref in (PLAIN, HOST):
            with self.assertRaises(ec.EngineIntegrityError, msg=ref):
                ec.expand(ref, CUDA)
        shutil.rmtree(folder)
        self.put(second=False, version="0.2.31")                                              # a healthy package that never held the program: the missing-program refusal
        with self.assertRaises(shape_engine.ShapeEngineMissing) as caught:
            ec.expand(HOST, CUDA)
        self.assertIn("does not have the strata-q4-lite program", str(caught.exception))

    def test_a_package_without_the_second_program_names_the_missing_program(self):
        self.put(second=False)
        self.assertTrue(Path(ec.expand(PLAIN, CUDA)).is_file())                                # the GGUF build keeps working
        with self.assertRaises(shape_engine.ShapeEngineMissing) as caught:
            ec.expand(HOST, CUDA)
        exc = caught.exception
        self.assertIsInstance(exc, ec.EngineMissing)
        self.assertEqual(exc.exit_code, 5)
        self.assertIn("does not have the strata-q4-lite program", str(exc))
        self.assertNotIn("needs a newer engine", str(exc))
        self.assertIn("Qwen4-35B-A3B", str(exc))
        self.assertIn("strata update", str(exc))
        self.assertIn("strata components use", str(exc))
        self.assertNotIn("q4_lite", str(exc))
        self.assertEqual(str(exc), shape_engine.missing_program_words("q4_lite", None, SECOND))
        with self.assertRaises(shape_engine.ShapeEngineMissing) as titled:                    # a title in the config does not change the Qwen4 sentence
            ec.expand(HOST, {**CUDA, "shape_title": "Some Title"})
        self.assertIn("Qwen4-35B-A3B", str(titled.exception))

    def test_an_installed_package_that_still_has_the_program_is_used_when_the_newest_lacks_it(self):
        older = self.put(second=True, version="0.2.29")
        newest = self.put(second=False, version="0.2.30")
        self.assertFalse((newest / SECOND_FILE).is_file())
        host = Path(ec.expand(HOST, CUDA))
        self.assertEqual(host, older / SECOND_FILE)                                           # the newest package without the program is skipped
        self.assertEqual(Path(ec.expand(PLAIN, CUDA)), newest / TS.EXE)                        # the GGUF build still takes the newest package

    def test_no_engine_installed_is_still_the_old_plain_refusal(self):
        with self.assertRaises(shape_engine.ShapeEngineMissing) as caught:
            ec.expand(HOST, CUDA)
        self.assertIn("never downloads", str(caught.exception))
        self.assertNotIn("needs a newer engine", str(caught.exception))

    def test_a_program_name_is_a_plain_file_name_and_only_a_shape_has_programs(self):
        self.put()
        for bad in ("component:strata-q4-lite/../strata", "component:strata-q4-lite/a/b", "component:strata-q4-lite/.hidden", "component:strata-q4-lite/x y"):
            with self.assertRaises(ec.EngineMissing, msg=bad):
                ec.expand(bad, CUDA)
        with self.assertRaises(ec.EngineMissing):
            ec.expand("component:strata-engine/strata", CUDA)                                  # the Strata engine's component has only its own program
        with self.assertRaises(ec.EngineMissing):
            ec.expand("component:strata-nonsense/strata", CUDA)
        self.assertTrue(Path(ec.expand("component:strata-q4-lite/", CUDA)).is_file())          # an empty program is the plain reference
        self.assertEqual(ec.expand("/some/path/strata-q4-lite"), "/some/path/strata-q4-lite")  # a path is untouched

    def test_the_strata_engine_and_the_other_shapes_are_untouched(self):
        self.put()
        strata = Path(ec.expand("component:strata-engine", CUDA))
        self.assertEqual(strata.parent.parent.name, "engine")
        self.assertEqual(self.strata_before, TS.tree(self.comp / "engine"))


class Parsing(unittest.TestCase):
    def test_split_reference(self):
        self.assertEqual(ec.split_reference(HOST), ("strata-q4-lite", "strata-q4-lite"))
        self.assertEqual(ec.split_reference(PLAIN), ("strata-q4-lite", ""))
        self.assertEqual(ec.split_reference("component:strata-engine"), ("strata-engine", ""))
        self.assertEqual(ec.split_reference("component:"), ("", ""))
        self.assertEqual(ec.split_reference(HOST + ".EXE"), ("strata-q4-lite", "strata-q4-lite"))
        self.assertEqual(ec.split_reference("C:/x/strata"), ("", ""))
        self.assertEqual(ec.split_reference(None), ("", ""))
        self.assertEqual((ec.reference_component(HOST), ec.reference_program(HOST)), ("strata-q4-lite", "strata-q4-lite"))
        self.assertEqual((ec.reference_component(PLAIN), ec.reference_program(PLAIN)), ("strata-q4-lite", ""))

    def test_a_plain_reference_is_byte_for_byte_what_it_was(self):
        for name in ("strata-engine", "strata-q4-lite", "strata-hy4", "strata-inkling", "strata-ling32"):
            self.assertEqual(ec.program_reference(name), "component:" + name)
            self.assertEqual(ec.program_reference(name, ""), "component:" + name)
        self.assertEqual(shape_engine.reference("q4_lite"), PLAIN)
        self.assertEqual(ec.program_reference("strata-q4-lite", "strata-q4-lite"), HOST)
        self.assertTrue(ec.is_reference(HOST))
        self.assertEqual(shape_engine.shape_of_component("strata-q4-lite"), "q4_lite")

    def test_the_updater_names_the_same_component_for_both(self):
        for exe in (PLAIN, HOST):
            self.assertEqual(updater._config_component_id({"exe": exe, "args": []}), "strata-q4-lite", exe)
            self.assertEqual(updater._config_component_id({"exe": exe, "arch": "qwen4exp_q4_lite"}), "strata-q4-lite", exe)
        self.assertEqual(updater._config_component_id({"exe": "component:strata-hy4", "args": []}), "strata-hy4")
        self.assertEqual(updater._config_component_id({"exe": "component:strata-engine", "args": []}), "strata-engine")


class TestStart(unittest.TestCase):
    """The install test start (shape_engine._test_start): `strata --version`, `strata --geometry`, and the second program's `--version` when it is in the package."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="strata-q4prog-")
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.exe = self.folder / TS.EXE
        self.exe.write_bytes(b"x")

    def run_with(self, answers: dict):
        """_test_start with subprocess.run answered by program name: {name: (returncode, stdout)}."""
        calls = []

        def fake(cmd, **kw):
            name = Path(cmd[0]).name
            name = name[:-4] if name.endswith(".exe") else name
            calls.append((name, cmd[1]))
            code, out = answers.get(name + " " + cmd[1], answers.get(name, (0, "")))
            return mock.Mock(returncode=code, stdout=out, stderr="")
        with mock.patch("subprocess.run", side_effect=fake):
            return shape_engine._test_start(self.exe, shape="q4_lite"), calls

    def good(self, **more):
        return {"strata --version": (0, "strata 0.2.30\n"), "strata --geometry": (0, "q4_lite\n"), **more}

    def test_a_package_with_both_programs_asks_each_for_its_version(self):
        (self.folder / SECOND_FILE).write_bytes(b"y")
        (result, calls) = self.run_with(self.good(**{"strata-q4-lite --version": (0, "strata-q4-lite 0.2.30\n")}))
        self.assertEqual(result, (True, "strata 0.2.30"))
        self.assertIn(("strata-q4-lite", "--version"), calls)
        self.assertIn(("strata", "--geometry"), calls)                                        # the existing check of `strata` stays

    def test_the_second_program_must_name_itself(self):
        (self.folder / SECOND_FILE).write_bytes(b"y")
        for answer in ((0, "strata 0.2.30\n"), (0, "strata-q4-lite-x 0.2.30\n"), (0, ""), (1, "strata-q4-lite 0.2.30\n")):
            (result, _) = self.run_with(self.good(**{"strata-q4-lite --version": answer}))
            self.assertEqual(result, (False, shape_engine.NO_SHAPE_ANSWER), answer)

    def test_a_package_without_the_second_program_still_installs(self):
        (result, calls) = self.run_with(self.good())
        self.assertEqual(result, (True, "strata 0.2.30"))
        self.assertNotIn(("strata-q4-lite", "--version"), calls)

    def test_the_first_program_is_still_checked_first(self):
        (self.folder / SECOND_FILE).write_bytes(b"y")
        (result, _) = self.run_with({"strata --version": (0, "strata 0.2.30\n"), "strata --geometry": (0, "q4_mid\n"),
                                     "strata-q4-lite --version": (0, "strata-q4-lite 0.2.30\n")})
        self.assertFalse(result[0])
        self.assertIn("different model shape", result[1])

    def test_other_shapes_have_no_extra_programs(self):
        self.assertEqual(shape_engine.extra_programs("q4_lite"), ("strata-q4-lite",))
        for shape in ("hy4", "inkling2", "ling32", "q4_mid", None):
            self.assertEqual(shape_engine.extra_programs(shape), ())
        self.assertEqual(shape_engine.exe_name("q4_lite"), TS.EXE)                           # the manifest's program stays `strata`


class Family(Installed):
    def test_the_reference_follows_the_build(self):
        for build in F.BUILDS:
            self.assertEqual(F.exe_reference(build, "hip"), HOST, build)
        self.assertEqual(F.exe_reference(F.GGUF_BUILD), PLAIN)
        self.assertEqual(F.exe_reference(None), PLAIN)
        self.assertEqual((F.STRATA_PROGRAM, F.GGUF_PROGRAM), ("strata-q4-lite", "strata"))
        self.assertEqual((F.program_file("strata"), F.STRATA_EXE, F.EXE), ("strata" + SUFFIX, SECOND_FILE, TS.EXE))
        self.assertEqual(F.QWEN4_STRATA_ENGINE_MIN, "0.1.74")           # 0.2.26's one engine version, every engine and Control

    def test_program_of(self):
        self.assertEqual(F.program_of(HOST), "strata-q4-lite")
        self.assertEqual(F.program_of(PLAIN), "strata")
        self.assertEqual(F.program_of("component:strata-q4-lite/strata"), "strata")
        self.assertEqual(F.program_of("C:/c/shapes/q4_lite/engine/x/strata-q4-lite.exe"), "strata-q4-lite")
        self.assertEqual(F.program_of("/c/x/strata"), "strata")
        self.assertEqual(F.program_of("component:strata-hy4"), "")
        self.assertEqual(F.program_of(None), "")

    def test_engine_has_program(self):
        self.assertIsNone(F.engine_has_program(self.comp))                                    # nothing installed: not judged
        self.put(second=False, version="0.2.29")
        self.assertIs(F.engine_has_program(self.comp), False)
        self.put(second=True, version="0.2.30")
        self.assertIs(F.engine_has_program(self.comp), True)                                  # the newest installed one decides
        with mock.patch.object(F, "QWEN4_STRATA_ENGINE_MIN", "0.2.31"):
            self.assertIs(F.engine_has_program(self.comp), False)                             # the version floor
        with mock.patch.object(F, "QWEN4_STRATA_ENGINE_MIN", "0.2.30"):
            self.assertIs(F.engine_has_program(self.comp), True)

    def test_the_0_1_74_floor(self):
        self.put(second=True, version="0.1.73")
        self.assertIs(F.engine_has_program(self.comp), False)                                 # 0.2.25's component (0.1.73) is below the 0.1.74 floor even with the file there
        self.put(second=True, version="0.1.74")
        self.assertIs(F.engine_has_program(self.comp), True)                                  # 0.2.26's stamp

    # (the .strata builds on their own program: AMD, the only backend that still has strata-q4-lite; owner 2026-12-14)
    def test_the_catalog_row_carries_it_for_the_strata_builds_only(self):
        from tools import strata_mcp
        row = strata_mcp.Strata.qwen4_program_row
        self.assertEqual(row("Compact"), {})                                                  # no engine installed: nothing to say
        self.put(second=False)
        for build in F.BUILDS:
            self.assertEqual(row(build, "hip"), {"engine_has_program": False}, build)
        self.assertEqual(row(F.GGUF_BUILD), {})                                               # the GGUF build never asks for the second program
        self.put(second=True, version="0.2.31")
        self.assertEqual(row("Balanced", "hip"), {"engine_has_program": True})


class SetupWritesTheProgram(unittest.TestCase):
    def exe_for(self, shape_engine_state: dict) -> str:
        with mock.patch.dict(setup.SHAPE_ENGINE, shape_engine_state, clear=True):
            return setup.engine_exe(Path("engine"))

    def test_the_written_exe_follows_the_source(self):
        self.assertEqual(self.exe_for({"shape": "q4_lite", "title": "Qwen Qwen4-35B-A3B", "program": F.STRATA_PROGRAM}), HOST)           # install_qwen4: a .strata build
        self.assertEqual(self.exe_for({"shape": "q4_lite", "title": "Qwen Qwen4-35B-A3B"}), PLAIN)                                       # install_qwen4_gguf: the GGUF build
        self.assertEqual(self.exe_for({"shape": "q4_mid"}), "component:strata-q4-mid")                                                    # another shape: unchanged
        self.assertEqual(self.exe_for({"shape": "hy4"}), "component:strata-hy4")
        self.assertEqual(self.exe_for({"shape": "q4_lite", "local_exe": "C:/b/strata.exe", "program": F.STRATA_PROGRAM}), "C:/b/strata.exe")  # a local build is a path

    def test_the_installers_set_the_program_by_source(self):
        text = (ROOT / "setup.py").read_text(encoding="utf-8")
        gguf = text[text.index("def install_qwen4_gguf("):text.index("def install_qwen4(")]
        start = text.index("def install_qwen4(")
        strata = text[start:text.index("\ndef ", start + 1)]          # the whole function (a fixed window broke when the function grew)
        self.assertNotIn('SHAPE_ENGINE["program"]', gguf)
        self.assertIn('SHAPE_ENGINE["program"] = qwen4_family.STRATA_PROGRAM', strata)

    def test_the_title_reaches_a_config_that_names_the_program(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "strata-q.json"
            cfg = {"exe": HOST, "args": ["--model", "m.strata"], "port": 8080}
            with mock.patch.dict(setup.SHAPE_ENGINE, {"shape": "q4_lite", "title": "Qwen Qwen4-35B-A3B"}, clear=True):
                setup.write_setup_config(path, cfg)
            self.assertEqual(cfg.get("shape_title"), "Qwen Qwen4-35B-A3B")


class OnlyStrataInThePackage(Installed):
    """A package with only `strata`: the GGUF build runs, the .strata builds name the missing program."""

    def test_the_gguf_build_keeps_working_and_a_strata_build_says_why(self):
        from serve import qwen4_kind
        folder = self.put(second=False)
        gguf_exe = ec.expand(F.exe_reference(F.GGUF_BUILD), CUDA)
        self.assertEqual(Path(gguf_exe), folder / TS.EXE)
        self.assertFalse(qwen4_kind.is_strata_q4_exe(gguf_exe))                                # the GGUF build's start is the generic one
        with self.assertRaises(shape_engine.ShapeEngineMissing) as caught:
            ec.expand(F.exe_reference("Compact", "hip"), CUDA)
        self.assertIn("does not have the strata-q4-lite program", str(caught.exception))

    def test_with_both_the_resolved_path_is_the_standalone_program(self):
        from serve import qwen4_kind
        self.put(second=True)
        host = ec.expand(F.exe_reference("Compact", "hip"), CUDA)
        self.assertTrue(qwen4_kind.is_strata_q4_exe(host))                                    # serve's q4s_engine detection by program name works on the resolved path
        self.assertFalse(qwen4_kind.is_strata_q4_exe(ec.expand(F.exe_reference(F.GGUF_BUILD), CUDA)))
        cfg = {"exe": F.exe_reference("Compact", "hip"), "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata"], "model_name": "qwen4-35b-a3b-compact"}
        self.assertTrue(qwen4_kind.is_qwen4(cfg))
        self.assertTrue(qwen4_kind.is_qwen4({"exe": PLAIN}))
        self.assertTrue(qwen4_kind.is_qwen4({"exe": HOST}))
        self.assertFalse(qwen4_kind.is_qwen4({"exe": "component:strata-hy4"}))


if __name__ == "__main__":
    unittest.main()
