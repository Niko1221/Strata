"""The Ling-3.2-Air engine package (tools/packaging/ling32): the manifest package_engine.py --shape ling32 writes, the checks of verify_pkg.py, and the scripts' command lines.
Every folder is a throwaway and small (a stub program, no GPU tool is run, no model file is made)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from strata_control import components, shape_engine

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT.parent / "tools" / "packaging"
sys.path.insert(0, str(PACK))
sys.path.insert(0, str(PACK / "ling32"))
import package_engine  # noqa: E402
import engine_version  # noqa: E402
import verify_pkg  # noqa: E402

WINDOWS = os.name == "nt"
V = engine_version.engine_version()                 # the ONE version (engine/CMakeLists.txt): packages here are built with it
PC = components.host_platform()
EXE = "strata-ling32.exe" if WINDOWS else "strata-ling32"


def stage(folder: Path, binary: bytes = b"ling32-program-" * 50, notice: bool = True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / EXE).write_bytes(binary)
    (folder / "BUILD.json").write_text(json.dumps({"version": V, "shape": "ling32"}))
    if notice:
        (folder / "licenses").mkdir()
        shutil_copy(PACK / "ling32" / "NOTICE-ling32.txt", folder / "licenses" / "NOTICE-ling32.txt")
    return folder


def shutil_copy(src: Path, dst: Path) -> None:
    dst.write_bytes(src.read_bytes())


def ec_read(folder: Path):
    from strata_control import engine_component as ec
    return ec.read_manifest_any(folder)


class Package(unittest.TestCase):
    def build(self, td, **kw):
        src = stage(Path(td) / "stage", **{k: kw.pop(k) for k in ("binary", "notice") if k in kw})
        args = dict(backend="cuda", version=V, target=PC, out=Path(td) / "out", entry=EXE, archs=("sm_80", "sm_86", "compute_86"), min_driver={"nvidia": "580.65"},
                    variant="cuda13", shape="ling32", include=["licenses/*"])
        args.update(kw)
        (Path(td) / "out").mkdir(exist_ok=True)
        return package_engine.build(src, **args)

    def test_a_package_is_the_ling_component_and_passes_the_check(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.build(td)
            m = json.loads((folder / "engine-component.json").read_text())
            self.assertEqual((m["id"], m["name"], m["shape"], m["entrypoint"]), ("strata-ling32", "strata-ling32", "ling32", EXE))
            self.assertEqual(verify_pkg.check(folder, run=False), [])
            self.assertTrue((folder / "licenses" / "NOTICE-ling32.txt").is_file())

    def test_the_cuda12_package_needs_no_pascal_arch_for_ling_but_the_qwen_engine_still_does(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.build(td, variant="cuda12", min_driver={"nvidia": "575.51"})              # sm_80 and newer: accepted for the Ling engine
            self.assertEqual(verify_pkg.check(folder, run=False), [])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = Path(td) / "s"
            src.mkdir()
            (src / ("strata.exe" if WINDOWS else "strata")).write_bytes(b"qwen" * 50)
            with self.assertRaises(SystemExit) as caught:
                package_engine.build(src, backend="cuda", version=V, target=PC, out=Path(td) / "o", archs=("sm_80", "sm_86"), variant="cuda12")
            self.assertIn("without sm_60", str(caught.exception))

    def test_a_ggml_symbol_or_a_missing_notice_is_refused(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.build(td, binary=b"x" * 100 + b"ggml_backend_init" + b"y" * 100)
            problems = verify_pkg.check(folder, run=False)
            self.assertTrue(any("ggml markers" in p for p in problems), problems)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = stage(Path(td) / "stage", notice=False)
            (Path(td) / "out").mkdir()
            folder = package_engine.build(src, backend="cuda", version=V, target=PC, out=Path(td) / "out", entry=EXE, archs=("sm_86",), variant="cuda13", shape="ling32")
            self.assertTrue(any("NOTICE-ling32" in p for p in verify_pkg.check(folder, run=False)))

    def test_the_wrong_component_is_refused(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = Path(td) / "s"
            src.mkdir()
            (src / ("strata-inkling.exe" if WINDOWS else "strata-inkling")).write_bytes(b"ink" * 50)
            (Path(td) / "o").mkdir()
            folder = package_engine.build(src, backend="cuda", version=V, target=PC, out=Path(td) / "o", entry="strata-inkling.exe" if WINDOWS else "strata-inkling",
                                          archs=("sm_86",), variant="cuda13", shape="inkling2")
            problems = verify_pkg.check(folder, run=False)
            self.assertTrue(any("not the Ling engine" in p for p in problems), problems)

    @unittest.skipIf(WINDOWS, "the stub program is a shell script")
    def test_the_version_check_runs_the_program(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            good = self.build(td, binary=("#!/bin/sh\necho 'strata-ling32 " + V + "'\n").encode())
            self.assertEqual(verify_pkg.check(good, run=True), [])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            bad = self.build(td, binary=b"#!/bin/sh\necho 'strata 0.1.70'\n")
            self.assertTrue(any("not 'strata-ling32 <version>'" in p for p in verify_pkg.check(bad, run=True)))

    def test_the_packager_adds_the_notices_of_the_bundled_libraries_and_verify_pkg_checks_them(self):
        """The generic rule (tools/packaging/lib_notices.py, called by package_engine.py): the ROCm / LLVM libraries bring their notices into the package, and verify_pkg.py checks them."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = stage(Path(td) / "stage")
            for name in ("libamdhip64.so.7", "libamd_comgr.so.3", "libLLVM.so.23.0git", "libhsa-runtime64.so.1", "librocm_sysdeps_z.so.1"):
                (src / name).write_bytes(b"lib" * 40)
            (Path(td) / "out").mkdir()
            folder = package_engine.build(src, backend="cuda", version=V, target=PC, out=Path(td) / "out", entry=EXE, archs=("sm_86",), variant="cuda13", shape="ling32", include=["licenses/*"])
            names = {f["path"] for f in json.loads((folder / "engine-component.json").read_text())["files"]}
            for n in ("rocm-hip.txt", "rocm-comgr-llvm.txt", "rocm-rocr.txt", "rocm-sysdeps.txt", "strata-static-components.txt", "NOTICE-ling32.txt"):
                self.assertIn(f"licenses/{n}", names)
            self.assertEqual(verify_pkg.check(folder, run=False), [])
            (folder / "licenses" / "rocm-hip.txt").unlink()                                 # a package that lost a notice fails verify_pkg
            self.assertTrue(any("rocm-hip.txt" in p for p in verify_pkg.check(folder, run=False)))

    def test_the_checked_in_oneapi_licence_sets_are_complete_and_match_their_recorded_hashes(self):
        import hashlib
        import lib_notices
        sources = (PACK / "notices" / "intel-oneapi" / "SOURCES.txt").read_text(encoding="utf-8")
        for plat, folder in lib_notices.INTEL_SETS.items():
            files = lib_notices.intel_license_files(plat)
            names = {p.name for p in files}
            for need in ("intel-oneapi-license.htm", "intel-oneapi-compiler-third-party-programs.txt", "intel-oneapi-openmp-third-party-programs.txt", "intel-oneapi-umf-license.txt",
                         "intel-oneapi-umf-third-party-programs.txt", "intel-oneapi-tcm-license.txt", "intel-oneapi-tcm-third-party-programs.txt"):
                self.assertIn(need, names, folder)
            self.assertTrue(any(n.startswith("intel-oneapi-compiler-license.") for n in names), folder)
            for p in files:
                data = p.read_bytes()
                self.assertGreater(len(data), 1000, p.name)                                 # a real text, not a stub
                self.assertIn(f"{hashlib.sha256(data).hexdigest()}  {p.name}", sources, f"{folder}/{p.name} is not the file SOURCES.txt records")

    def test_a_sycl_package_carries_the_oneapi_licence_texts_and_verify_pkg_requires_them(self):
        import lib_notices
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = stage(Path(td) / "stage")
            for name in ("libsycl.so.9", "libur_adapter_level_zero.so.0", "libumf.so.1", "libhwloc.so.15"):
                (src / name).write_bytes(b"lib" * 40)
            (Path(td) / "out").mkdir()
            folder = package_engine.build(src, backend="sycl", version=V, target="linux-x86_64", out=Path(td) / "out", entry=EXE, archs=("intel-arc", "bmg_g31"), shape="ling32", include=["licenses/*"])
            held = {f["path"] for f in json.loads((folder / "engine-component.json").read_text())["files"]}
            for p in lib_notices.intel_license_files("linux"):
                self.assertIn(f"licenses/{p.name}", held)                                    # copied from the checked-in set, whatever the build machine has
            self.assertIn("licenses/intel-oneapi.txt", held)
            self.assertFalse([p for p in verify_pkg.check(folder, run=False) if "oneAPI" in p or "intel-oneapi" in p], verify_pkg.check(folder, run=False))
            (folder / "licenses" / "intel-oneapi-umf-license.txt").unlink()                  # a SYCL package that lost one text fails verify_pkg
            self.assertTrue(any("intel-oneapi-umf-license.txt" in p for p in verify_pkg.check(folder, run=False)))

    def test_a_windows_oneapi_library_brings_the_windows_set(self):
        import lib_notices
        self.assertEqual(lib_notices.intel_platform(["sycl8.dll", "ur_loader.dll"]), "windows")
        self.assertEqual(lib_notices.intel_platform(["libsycl.so.9"]), "linux")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            staging = Path(td)
            names = ("sycl8.dll", "sycl9.dll", "umf.dll", "ur_loader.dll", "ur_adapter_level_zero.dll", "libmmd.dll", "svml_dispmd.dll", "libhwloc-15.dll")     # what the Windows SYCL engine bundles (a real build on the B70 box)
            for n in names:
                (staging / n).write_bytes(b"x" * 20)
            entries = [{"path": n, "sha256": "0", "bytes": 20} for n in names]
            added = lib_notices.ensure(staging, entries, entrypoint=EXE, backend="sycl")
            have = {a["path"] for a in added}
            for p in lib_notices.intel_license_files("windows"):
                self.assertIn(f"licenses/{p.name}", have)
            self.assertIn("licenses/intel-oneapi-compiler-license.rtf", have)
            (staging / "licenses" / "intel-oneapi-tcm-license.txt").unlink()
            self.assertTrue(any("intel-oneapi-tcm-license.txt" in m for m in lib_notices.missing(staging, EXE)))

    def test_a_library_no_rule_knows_stops_the_packaging(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = stage(Path(td) / "stage")
            (src / "libmystery.so.1").write_bytes(b"x" * 20)
            (Path(td) / "out").mkdir()
            with self.assertRaises(SystemExit) as caught:
                package_engine.build(src, backend="cuda", version=V, target=PC, out=Path(td) / "out", entry=EXE, archs=("sm_86",), variant="cuda13", shape="ling32", include=["licenses/*"])
            self.assertIn("libmystery.so.1", str(caught.exception))

    def test_a_linux_package_with_a_build_machine_runpath_fails_verify_pkg(self):
        """The rule itself lives in tools/packaging/elf_check.py (package_engine.py refuses such a package; test_engine_runpath.py); verify_pkg.py checks a finished package with it."""
        from test_engine_runpath import elf_with
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = Path(td) / "pkg"
            folder.mkdir()
            (folder / "licenses").mkdir()
            (folder / "licenses" / "NOTICE-ling32.txt").write_text("MIT")
            (folder / "strata-ling32").write_bytes(elf_with(["/usr/local/cuda-13.0/targets/sbsa-linux/lib"]))
            self.assertEqual(len(verify_pkg.elf_check.problems(folder / "strata-ling32")), 1)
            (folder / "strata-ling32").write_bytes(elf_with(["$ORIGIN"]))
            self.assertEqual(verify_pkg.elf_check.problems(folder / "strata-ling32"), [])

    def test_the_hip_release_list_covers_rdna2_and_rdna3_and_is_one_list(self):
        import re
        from strata_control import ling32_family as LF
        want = {"gfx1030", "gfx1031", "gfx1032", "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1200", "gfx1201"}
        self.assertEqual(set(LF.HIP_RELEASE_ARCHS), want)                                          # the owner's targets (2026-12-02): RDNA2 and RDNA3 with RDNA4 and the Strix chips
        sh = (PACK / "ling32" / "build_linux.sh").read_text(encoding="utf-8")
        py = (PACK / "ling32" / "build_windows.py").read_text(encoding="utf-8")
        linux = re.search(r"hip_archs=\$\{HIP_ARCHS:-([a-z0-9;]+)\}", sh).group(1)
        windows = re.search(r'"--hip-archs", default="([a-z0-9;]+)"', py).group(1)
        self.assertEqual(set(linux.split(";")), want)
        self.assertEqual(set(windows.split(";")), want)                                             # the same list in the Linux and the Windows script
        for arch in sorted(want):                                                                    # no card of the list is called unsupported by the launcher's own rule
            self.assertIn(LF.hip_support(arch)[0], ("tested", "compiled"), arch)
        self.assertEqual(LF.hip_support("gfx1031")[0], "compiled")
        self.assertEqual(LF.hip_support("gfx1100")[0], "compiled")
        self.assertEqual(LF.hip_support("gfx906")[0], "unsupported")

    def test_the_cuda12_package_adds_pascal_and_volta_and_cuda13_does_not(self):
        import build_windows                                                                  # the script's own default, as the Linux script writes it
        self.assertEqual(build_windows.default_cuda_archs("cuda12"), "61;70;75;80;86;89;120")
        self.assertEqual(build_windows.default_cuda_archs("cuda13"), "75;80;86;89;120")      # CUDA 13 cannot compile for sm_61 / sm_70
        sh = (PACK / "ling32" / "build_linux.sh").read_text(encoding="utf-8")
        self.assertIn("cuda12) archs=${ARCHS:-61;70;75;80;86;89;120}", sh)
        self.assertIn("*) archs=${ARCHS:-75;80;86;89;120}", sh)
        for arch in ("61", "70"):                                                             # a cuda12 package that holds code for them is allowed (the cuda12 Pascal rule exempts this shape either way)
            self.assertIn(arch, build_windows.default_cuda_archs("cuda12").split(";"))

    # ---- one version everywhere (coordinator, 2026-12-02: Ling follows the engine scheme 0.1.x, one source)
    def test_the_version_has_one_source_and_no_program_carries_a_literal(self):
        repo = PACK.parent.parent
        cmake = (repo / "engine" / "src" / "ling32" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("project\\\\(strata VERSION", cmake)                                  # reads the shared engine project line
        self.assertIn("LING32_VERSION=", cmake)                                             # and passes it to the program as a define
        self.assertEqual(engine_version.engine_version(), engine_version.PATTERN.search((repo / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")).group(1))
        for rel in ("engine/src/ling32/ling32_main.cpp", "engine/src/ling32/metal/ling32_metal_main.cpp"):
            text = (repo / rel).read_text(encoding="utf-8")
            self.assertIn("#error", text, rel)                                              # no define, no build
            self.assertNotRegex(text, r'"strata-ling32 \d', rel)                            # no literal version string
            self.assertNotRegex(text, r'#define\s+(L32|LING32)_VERSION\s+"', rel)           # no default one either
            self.assertIn("LING32_VERSION", text, rel)
        for rel in ("tools/packaging/ling32/build_linux.sh", "tools/packaging/ling32/build_mac.sh", "engine/src/ling32/metal/build_mac.sh"):
            self.assertIn("engine_version.py", (repo / rel).read_text(encoding="utf-8"), rel)
        win = (repo / "tools" / "packaging" / "ling32" / "build_windows.py").read_text(encoding="utf-8")
        self.assertIn("engine_version", win)
        self.assertNotIn("required=True", win.split('"--version"')[1].split("\n")[0])      # the Windows script does not ask for a version by hand

    def test_a_package_whose_manifest_folder_program_or_build_file_disagree_fails(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.build(td)
            self.assertEqual(verify_pkg.check(folder, run=False), [])                       # agrees with the source tree's version
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.build(td, version="0.9.9")                                        # a version that is not the source tree's
            self.assertTrue(any("engine version is " + V in p for p in verify_pkg.check(folder, run=False)), verify_pkg.check(folder, run=False))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.build(td)
            moved = folder.with_name("0.0.1-" + folder.name.split("-", 1)[1])
            folder.rename(moved)                                                            # the folder name says another version
            self.assertTrue(any("is named" in p for p in verify_pkg.check(moved, run=False)))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.build(td)
            (folder / "BUILD.json").write_text(json.dumps({"version": "0.0.1"}))            # BUILD.json says another (it is not a manifest file: the hash check is the packager's)
            self.assertTrue(any("BUILD.json says version" in p for p in verify_pkg.version_problems(folder, ec_read(folder))))

    def test_the_program_line_and_the_archive_name_must_carry_the_version(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.build(td)
            comp = ec_read(folder)
            self.assertEqual(verify_pkg.version_problems(folder, comp, f"strata-ling32 {V}", V), [])
            self.assertEqual(verify_pkg.version_problems(folder, comp, f"strata-ling32 {V} (metal, build x)", V), [])      # the Mac program adds its build id
            self.assertTrue(any("the program says" in p for p in verify_pkg.version_problems(folder, comp, "strata-ling32 0.2.24", V)))
            self.assertTrue(any("the program says" in p for p in verify_pkg.version_problems(folder, comp, "strata 0.1.72", V)))
            import feed_tool
            arch = Path(td) / "arch"
            arch.mkdir()
            entry = feed_tool.pack_engine(folder, arch)
            name = Path(entry["url"]).name
            self.assertTrue(name.startswith(f"strata-ling32-{V}-"), name)                  # package_engine / feed_tool name it from the manifest version

    def test_the_scripts_exist_and_name_the_ling_shape(self):
        sh = (PACK / "ling32" / "build_linux.sh").read_text(encoding="utf-8")
        py = (PACK / "ling32" / "build_windows.py").read_text(encoding="utf-8")
        for text in (sh, py):
            self.assertIn("--shape ling32" if text is sh else '"--shape", "ling32"', text)
            self.assertIn("verify_pkg.py", text)
            self.assertIn("strata-ling32", text)
        self.assertEqual(shape_engine.exe_name("ling32", target="linux-x86_64"), "strata-ling32")
        self.assertEqual(shape_engine.exe_name("ling32", target="windows-x86_64"), "strata-ling32.exe")


if __name__ == "__main__":
    unittest.main()
