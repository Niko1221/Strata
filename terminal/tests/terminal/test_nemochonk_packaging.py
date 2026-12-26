"""The NemoChonk-Nano-95B-A7B engine component (`strata-nemochonk`, shape `nemochonk`): the registry words, the packaging plan of tools/packaging/nemochonk/build.py (shown with --dry-run: no
compiler, no GPU, no toolkit is started), the package check tools/packaging/nemochonk/verify_pkg.py against throwaway packages, and the feed round trip (pack-engine, build-feed, the Control's
feed parser).  Every folder is a throwaway; the keys are test keys."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from strata_control import components, engine_component as ec, feed as feedmod, shape_engine, updater
from tests.terminal import update_fixture as fx

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
PACK = REPO / "tools" / "packaging"
NC = PACK / "nemochonk"
sys.path.insert(0, str(PACK))
sys.path.insert(0, str(NC))
import package_engine  # noqa: E402
import engine_version  # noqa: E402


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


build = load("nemochonk_build", NC / "build.py")
verify = load("nemochonk_verify_pkg", NC / "verify_pkg.py")
VERSION = engine_version.engine_version()
WINDOWS = os.name == "nt"
HERE = components.host_platform()
EXE = "strata-nemochonk.exe" if WINDOWS else "strata-nemochonk"
PLATFORM = HERE if HERE != "macos-arm64" else "linux-x86_64"
GOOD_ID = f"3f9a1c0b2d4e+cuda13.0-{build.ARCH_WORDS[PLATFORM]}"


class Registry(unittest.TestCase):
    def test_the_shape_is_a_custom_shape_with_its_own_program(self):
        self.assertEqual(shape_engine.NEMOCHONK_SHAPE, "nemochonk")
        self.assertIn("nemochonk", shape_engine.CUSTOM_SHAPES)
        self.assertTrue(shape_engine.valid("nemochonk"))
        self.assertEqual(shape_engine.component_id("nemochonk"), "strata-nemochonk")
        self.assertEqual(shape_engine.shape_of_component("strata-nemochonk"), "nemochonk")
        self.assertEqual(shape_engine.reference("nemochonk"), "component:strata-nemochonk")
        self.assertEqual(shape_engine.exe_name("nemochonk", target="windows-x86_64"), "strata-nemochonk.exe")
        self.assertEqual(shape_engine.exe_name("nemochonk", target="linux-aarch64"), "strata-nemochonk")

    def test_the_family_module_and_the_registry_agree(self):
        from strata_control import nemochonk_family as nf
        self.assertEqual((nf.SHAPE, nf.COMPONENT), (shape_engine.NEMOCHONK_SHAPE, shape_engine.component_id(shape_engine.NEMOCHONK_SHAPE)))
        self.assertEqual(nf.EXE.replace(".exe", ""), "strata-nemochonk")

    def test_a_saved_run_config_of_this_engine_updates_its_own_component(self):
        for cfg in ({"exe": "component:strata-nemochonk"}, {"exe": "C:/x/strata-nemochonk.exe"}, {"arch": "nemochonk"},
                    {"args": ["--model", "D:/m/NemoChonk-Nano-95B-A7B-Ultra.strata"]}):
            self.assertEqual(updater._config_component_id(cfg), "strata-nemochonk", cfg)
        self.assertEqual(updater._config_component_id({"args": ["--model", "D:/m/Ling-3.2-Air-SQ-96.strata"]}), "strata-ling32")


class Plan(unittest.TestCase):
    def plan(self, backend, platform, **kw):
        kw.setdefault("dialect", "pack")                  # these are the integration pack's CMake options; the PR engine's tree is tested in PrEngineTree
        return build.make_plan(backend=backend, platform=platform, **kw)

    def test_the_version_is_the_shared_engine_version(self):
        self.assertEqual(self.plan("cuda", "linux-x86_64")["version"], VERSION)
        with self.assertRaises(SystemExit):
            self.plan("cuda", "linux-x86_64", version="9.9.9")

    def test_cuda13_is_the_checklist_line(self):
        p = self.plan("cuda", "linux-x86_64")
        cfg = p["configure"]
        for word in ("-DNEMOCHONK_CUDA=ON", "-DNEMOCHONK_CUDA_ARCH=75;86;89;90a;120a", "-DNEMOCHONK_VENDORED_ZSTD=ON", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN"):
            self.assertIn(word, cfg)
        self.assertEqual(Path(cfg[cfg.index("-S") + 1]).as_posix().rsplit("/", 3)[-3:], ["engine", "src", "nemochonk"])
        self.assertNotIn("-DSTRATA_EXPERIMENTAL_SM60=ON", cfg)
        self.assertNotIn("-DCMAKE_CUDA_FLAGS=-DNEMOCHONK_ENABLE_PTX_MXF4=1", cfg)             # off until the CUDA lane proves the PTX path on a real card
        self.assertEqual(p["build"][3], "--target"); self.assertIn(p["build"][4], ("strata-nemochonk", "ncx"))     # the tree that has the ncx runtime (nc/cuda) builds ncx and ships it as strata-nemochonk
        self.assertEqual(p["manifest_archs"], ["sm_75", "sm_86", "sm_89", "sm_90", "sm_120", "compute_120"])
        self.assertEqual(p["min_driver"], {"nvidia": "580.65"})
        self.assertEqual((p["variant"], p["program"]), ("cuda13", "strata-nemochonk"))

    def test_the_ptx_switch_is_explicit(self):
        self.assertIn("-DCMAKE_CUDA_FLAGS=-DNEMOCHONK_ENABLE_PTX_MXF4=1", self.plan("cuda", "linux-x86_64", ptx_mxf4=True)["configure"])

    def test_cuda12_is_the_pascal_volta_package(self):
        p = self.plan("cuda", "linux-x86_64", variant="cuda12")
        self.assertIn("-DSTRATA_EXPERIMENTAL_SM60=ON", p["configure"])
        self.assertIn("-DNEMOCHONK_CUDA_ARCH=60;61;70;75", p["configure"])
        self.assertEqual(p["manifest_archs"][:3], ["sm_60", "sm_61", "sm_70"])
        self.assertEqual(p["min_driver"], {"nvidia": "575.51"})
        # the packager refuses a cuda12 package without a Pascal / Volta arch: this plan has them
        self.assertTrue(set(p["manifest_archs"]) & {"sm_60", "sm_61", "sm_70"})

    def test_the_dgx_spark_is_aarch64_sm121(self):
        p = self.plan("cuda", "linux-aarch64")
        self.assertTrue(p["spark"])
        self.assertIn("-DNEMOCHONK_CUDA_ARCH=121a", p["configure"])
        self.assertEqual(p["manifest_archs"], ["sm_121", "compute_121"])
        self.assertIn("linux-aarch64", p["package"])
        with self.assertRaises(SystemExit):
            self.plan("hip", "linux-aarch64")                                                    # no HIP, SYCL or Metal on the Spark
        with self.assertRaises(SystemExit):
            self.plan("cuda", "linux-aarch64", variant="cuda12")

    def test_windows_cuda_names_the_exe_and_the_platform(self):
        p = self.plan("cuda", "windows-x86_64")
        self.assertEqual(p["program"], "strata-nemochonk.exe")
        self.assertIn("-DNEMOCHONK_CUDA_ARCH=75;86;89;90a;120a", p["configure"])
        self.assertNotIn("-DCMAKE_INSTALL_RPATH=$ORIGIN", p["configure"])                       # RUNPATH is an ELF word
        self.assertEqual(p["package"][p["package"].index("--entrypoint") + 1], "strata-nemochonk.exe")

    def test_hip_and_sycl_lines(self):
        h = self.plan("hip", "linux-x86_64")
        self.assertIn("-DNEMOCHONK_HIP=ON", h["configure"])
        self.assertIn("-DNEMOCHONK_HIP_ARCH=" + build.HIP_ARCHS, h["configure"])
        self.assertEqual(h["manifest_archs"], ["gfx1030", "gfx1031", "gfx1032", "gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200", "gfx1201"])
        self.assertIn("gfx1102", h["manifest_archs"])                                            # RX 7600 XT (#10333)
        self.assertEqual(h["min_driver"], {})
        hw = self.plan("hip", "windows-x86_64")
        self.assertIn("--tree", hw["package"])
        self.assertEqual(len(hw["manifest_archs"]), 10)                                          # Win 10-arch HIP including gfx1102
        self.assertIn("gfx1102", hw["manifest_archs"])
        hw_sub = self.plan("hip", "windows-x86_64", hip_archs="gfx1151;gfx1201")
        self.assertEqual(hw_sub["manifest_archs"], ["gfx1151", "gfx1201"])
        s = self.plan("sycl", "linux-x86_64")
        for word in ("-DNEMOCHONK_SYCL=ON", "-DNEMOCHONK_SYCL_TARGETS=spir64,intel_gpu_bmg_g31", "-DCMAKE_CXX_COMPILER=icpx"):
            self.assertIn(word, s["configure"])
        self.assertEqual(s["manifest_archs"], ["intel-arc", "bmg_g31"])

    def test_metal_is_the_clang_script_and_packages_the_kernel_sources(self):
        p = self.plan("metal", "macos-arm64")
        self.assertEqual(p["configure"][0], "bash")
        self.assertTrue(p["configure"][1].replace("\\", "/").endswith("engine/src/nemochonk/pack/metal/build_mac.sh"))
        self.assertTrue((REPO / "engine" / "src" / "nemochonk" / "pack" / "metal" / "build_mac.sh").is_file())
        self.assertEqual(p["manifest_archs"], ["apple-gpu"])
        self.assertEqual(p["build"], [])
        self.assertIn("*.metal", p["package"])
        self.assertIn("*.metallib", p["package"])                                   # the engine loads nc_kernels.metallib from beside itself

    def test_a_combination_the_project_does_not_commit_to_is_refused(self):
        for backend, platform in (("metal", "windows-x86_64"), ("metal", "linux-x86_64"), ("hip", "macos-arm64"), ("cuda", "macos-arm64")):
            with self.assertRaises(SystemExit, msg=(backend, platform)):
                self.plan(backend, platform)

    def test_every_plan_packages_the_shape_without_a_model(self):
        for backend, platform in (("cuda", "linux-x86_64"), ("cuda", "windows-x86_64"), ("cuda", "linux-aarch64"), ("hip", "linux-x86_64"), ("sycl", "linux-x86_64"), ("metal", "macos-arm64")):
            p = self.plan(backend, platform)
            pk = p["package"]
            self.assertEqual(pk[pk.index("--shape") + 1], "nemochonk")
            self.assertEqual(pk[pk.index("--platform") + 1], platform)
            self.assertEqual(pk[pk.index("--version") + 1], VERSION)
            self.assertIn("--include", pk)
            self.assertFalse([x for x in pk if str(x).endswith((".strata", ".gguf"))], pk)
            self.assertEqual(p["build_json"]["shape"], "nemochonk")
            self.assertEqual(p["build_json"]["model_family"], "nemochonk-nano-95b-a7b")
            self.assertTrue(build.BUILD_ID_RE.match(p["build_id"]), p["build_id"])

    def test_cuda_arch_words(self):
        self.assertEqual(build.manifest_cuda_archs("90a;120a;121a"), ["sm_90", "sm_120", "sm_121", "compute_121"])
        self.assertEqual(build.manifest_cuda_archs("75-real;86-real;86-virtual"), ["sm_75", "sm_86", "compute_86"])

    def test_dry_run_prints_the_plan_and_starts_no_toolchain(self):
        env = dict(os.environ, PATH=os.path.dirname(sys.executable))              # nothing but python on the PATH: no nvcc, no cmake, no ninja
        r = subprocess.run([sys.executable, "-I", "-B", str(NC / "build.py"), "--backend", "cuda", "--platform", "linux-x86_64", "--dialect", "pack", "--dry-run"], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        plan = json.loads(r.stdout)
        self.assertEqual(plan["version"], VERSION)
        self.assertIn("-DNEMOCHONK_CUDA=ON", plan["configure"])

    def test_the_build_script_refuses_an_unknown_variant(self):
        r = subprocess.run([sys.executable, "-I", "-B", str(NC / "build.py"), "--backend", "cuda", "--variant", "cuda11", "--dry-run"], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)


PR_CMAKE = """cmake_minimum_required(VERSION 3.24)
project(strata_nemochonk LANGUAGES CXX)
set(NEMOCHONK_VERSION "" CACHE STRING "override engine version")
enable_language(CUDA)
add_executable(strata-nemochonk nc_main.cpp)
"""


class PrEngineTree(unittest.TestCase):
    """The community engine of PR #10138 (merged by nc-cuda): CUDA is the project's language, the architectures are CMAKE_CUDA_ARCHITECTURES, no GPU option, no simulator, no zstd option."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(prefix="strata-ncpr-")
        self.addCleanup(self.dir.cleanup)
        self.repo = Path(self.dir.name)
        (self.repo / "engine" / "src" / "nemochonk").mkdir(parents=True)
        (self.repo / "engine" / "CMakeLists.txt").write_text("project(strata VERSION 0.1.84 LANGUAGES CXX)\n", encoding="utf-8")
        (self.repo / "engine" / "src" / "nemochonk" / "CMakeLists.txt").write_text(PR_CMAKE, encoding="utf-8")

    def plan(self, backend="cuda", platform="linux-x86_64", **kw):
        return build.make_plan(backend=backend, platform=platform, repo=self.repo, **kw)

    def test_the_dialect_is_read_from_the_tree(self):
        src = self.repo / "engine" / "src" / "nemochonk"
        self.assertEqual(build.cmake_dialect(src), "pr")
        (src / "CMakeLists.txt").write_text(PR_CMAKE + "option(NEMOCHONK_CUDA \"x\" OFF)\n", encoding="utf-8")
        self.assertEqual(build.cmake_dialect(src), "pack")
        self.assertEqual(build.cmake_dialect(self.repo / "nowhere"), "pack")

    def test_cuda_is_the_architecture_variable_and_nothing_else(self):
        p = self.plan()
        cfg = p["configure"]
        self.assertEqual(p["dialect"], "pr")
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=75;80;86;89;90;120a", cfg)
        self.assertFalse([x for x in cfg if "NEMOCHONK_CUDA" in x or "VENDORED_ZSTD" in x or "EXPERIMENTAL_SM60" in x], cfg)
        self.assertIn("-DCMAKE_INSTALL_RPATH=$ORIGIN", cfg)
        self.assertIn("-DNCX_FLEET_RPATH=OFF", cfg)                     # the release package: RUNPATH $ORIGIN only, not the fleet DT_RPATH $ORIGIN:$ORIGIN/lib
        self.assertEqual(p["build"][3], "--target"); self.assertIn(p["build"][4], ("strata-nemochonk", "ncx"))     # the tree that has the ncx runtime (nc/cuda) builds ncx and ships it as strata-nemochonk
        self.assertEqual(p["manifest_archs"], ["sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "compute_120"])
        self.assertEqual(p["version"], "0.1.84")
        self.assertEqual(p["build_json"]["cmake_dialect"], "pr")

    def test_pascal_and_the_spark(self):
        c12 = self.plan(variant="cuda12")
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=61;70;75;80;86;89;90;120a", c12["configure"])          # the nc-final fleet list: no sm_60 (__dp4a needs sm_61)
        self.assertEqual(c12["manifest_archs"], ["sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "compute_120"])
        s = self.plan(platform="linux-aarch64")
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=121a", s["configure"])
        self.assertEqual(s["manifest_archs"], ["sm_121", "compute_121"])

    def test_windows_needs_no_extra_flags(self):
        p = self.plan(platform="windows-x86_64")
        self.assertEqual(p["program"], "strata-nemochonk.exe")
        self.assertNotIn("-DCMAKE_INSTALL_RPATH=$ORIGIN", p["configure"])

    def test_a_backend_the_tree_has_no_build_for_is_refused_with_the_reason(self):
        for backend, platform in (("hip", "linux-x86_64"), ("sycl", "linux-x86_64"), ("cpu", "windows-x86_64")):
            with self.assertRaises(SystemExit) as cm:
                self.plan(backend, platform)
            self.assertIn("no " + backend + " build", str(cm.exception))
        (self.repo / "engine" / "src" / "nemochonk" / "CMakeLists.txt").write_text(PR_CMAKE + "option(NEMOCHONK_HIP \"hip\" OFF)\n", encoding="utf-8")
        self.assertIn("-DNEMOCHONK_HIP=ON", self.plan("hip")["configure"])                # an engine lane added it: the plan takes it

    def test_metal_does_not_depend_on_the_cmake_dialect(self):
        self.assertEqual(self.plan("metal", "macos-arm64")["manifest_archs"], ["apple-gpu"])


NCSY_CMAKE = """cmake_minimum_required(VERSION 3.24)
project(ncsy LANGUAGES C CXX)
set(NCSY_TARGETS "intel_gpu_bmg_g31" CACHE STRING "SYCL AOT device targets")
set(NCSY_VERSION "0.1.85" CACHE STRING "version printed by --version")
add_executable(ncsy ncsy_main.cpp ncsy_engine.cpp)
set_target_properties(ncsy PROPERTIES OUTPUT_NAME strata-nemochonk)
"""


class EngineTreePerBackend(unittest.TestCase):
    """Which CMake tree and target each backend ships (rc0235-sw 12-19): SYCL is nc-sycl's own project engine/src/nemochonk/sycl/ncsy (target ncsy, OUTPUT_NAME strata-nemochonk),
    never the root CMake's NEMOCHONK_SYCL build of the pack's SYCL files; CUDA / HIP stay on engine/src/nemochonk; Metal is the clang script."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(prefix="strata-ncsy-")
        self.addCleanup(self.dir.cleanup)
        self.repo = Path(self.dir.name)
        self.nc = self.repo / "engine" / "src" / "nemochonk"
        (self.nc / "sycl" / "ncsy").mkdir(parents=True)
        (self.repo / "engine" / "CMakeLists.txt").write_text("project(strata VERSION 0.1.85 LANGUAGES CXX)\n", encoding="utf-8")
        (self.nc / "CMakeLists.txt").write_text(PR_CMAKE + "add_executable(ncx ncx/ncx_main.cu)\n", encoding="utf-8")
        (self.nc / "sycl" / "ncsy" / "CMakeLists.txt").write_text(NCSY_CMAKE, encoding="utf-8")

    def plan(self, backend, platform="windows-x86_64", **kw):
        return build.make_plan(backend=backend, platform=platform, repo=self.repo, commit="3f9a1c0b2d4e", **kw)

    def src_of(self, p):
        return Path(p["configure"][p["configure"].index("-S") + 1]).as_posix()

    def test_sycl_builds_the_ncsy_project_and_ships_its_program(self):
        for platform, cxx in (("windows-x86_64", "icx"), ("linux-x86_64", "icpx")):
            p = self.plan("sycl", platform)
            cfg = p["configure"]
            self.assertTrue(self.src_of(p).endswith("engine/src/nemochonk/sycl/ncsy"), self.src_of(p))
            self.assertEqual(p["dialect"], "ncsy")
            self.assertEqual(p["build_json"]["cmake_dialect"], "ncsy")
            self.assertEqual((p["build"][3], p["build"][4]), ("--target", "ncsy"))
            self.assertEqual(p["built"], ["strata-nemochonk", "ncsy"])                     # OUTPUT_NAME strata-nemochonk first; an older ncsy tree made ncsy[.exe]
            for word in ("-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_COMPILER=icx", "-DCMAKE_CXX_COMPILER=" + cxx, "-DNCSY_TARGETS=intel_gpu_bmg_g31,intel_gpu_bmg_g21", "-DNCSY_VERSION=0.1.85",
                         "-DNCSY_WITH_PACK_KERNELS=OFF"):                                          # the pack's sycl/nemochonk_sy_*.cpp are not in the release tree (and not the forward pass)
                self.assertIn(word, cfg)
            self.assertFalse([x for x in cfg if "NEMOCHONK_SYCL" in x or "VENDORED_ZSTD" in x or "NCX_FLEET" in x], cfg)   # none of the root CMake's options
            self.assertEqual(p["manifest_archs"], ["bmg-g31", "bmg-g21"])                    # AOT Battlemage B70 + B580 (#11668)
            self.assertEqual(p["program"], "strata-nemochonk.exe" if platform.startswith("windows") else "strata-nemochonk")
            self.assertEqual(p["version"], "0.1.85")
        self.assertIn("-DCMAKE_INSTALL_RPATH=$ORIGIN", self.plan("sycl", "linux-x86_64")["configure"])

    def test_the_manifest_words_meet_the_control_arch_gate(self):
        from strata_control import feed as fm
        p = self.plan("sycl")
        pkg = fm.EnginePackage(version=p["version"], platform="windows-x86_64", backend="sycl", variant="", archs=tuple(p["manifest_archs"]), min_driver={}, min_runtime=None,
                               build_id=p["build_id"], url="https://example.invalid/x.zip", format="zip", size=1, sha256="0" * 64, manifest_sha256="0" * 64, installed_bytes=1,
                               shape="nemochonk")
        hw = {"platform": "windows-x86_64", "backend": "sycl"}
        self.assertEqual(fm.engine_fit_reasons(pkg, dict(hw, intel_archs=["bmg-g31"])), [])
        self.assertEqual(fm.engine_fit_reasons(pkg, dict(hw, intel_archs=["bmg-g21"])), [])
        self.assertTrue(fm.engine_fit_reasons(pkg, dict(hw, intel_archs=["acm-g10"])))            # an Alchemist PC is not offered a Battlemage-only build

    def test_the_target_list_and_the_version_can_be_named(self):
        p = self.plan("sycl", sycl_targets="intel_gpu_bmg_g31,intel_gpu_bmg_g21", jobs=4)
        self.assertIn("-DNCSY_TARGETS=intel_gpu_bmg_g31,intel_gpu_bmg_g21", p["configure"])
        self.assertEqual(p["manifest_archs"], ["bmg-g31", "bmg-g21"])
        self.assertEqual(p["build"][-2:], ["-j", "4"])
        self.assertEqual(build.ncsy_arch_words("spir64,intel_gpu_acm_g10"), ["spir64", "acm-g10"])

    def test_the_other_backends_keep_the_root_tree(self):
        c = self.plan("cuda")
        self.assertTrue(self.src_of(c).endswith("engine/src/nemochonk"), self.src_of(c))
        self.assertEqual((c["dialect"], c["build"][4]), ("pr", "ncx"))
        self.assertEqual(c["built"], ["ncx"])
        m = self.plan("metal", "macos-arm64")
        self.assertTrue(m["configure"][1].replace("\\", "/").endswith("engine/src/nemochonk/pack/metal/build_mac.sh"))
        with self.assertRaises(SystemExit):
            self.plan("cuda", dialect="ncsy")                                                   # ncsy is the SYCL tree only

    def hip_project(self):
        (self.nc / "hip").mkdir()
        (self.nc / "hip" / "CMakeLists.txt").write_text("project(strata_nemochonk_hip LANGUAGES C CXX)\nadd_executable(ncx ncx_main.cu)\n", encoding="utf-8")

    def test_linux_hip_builds_the_hip_project_one_package_per_card_family(self):
        self.hip_project()
        for variant, archs in (("rx9070", ["gfx1200", "gfx1201"]), ("rx7900", ["gfx1100", "gfx1101", "gfx1102"]),
                               ("rx6000", ["gfx1030", "gfx1031", "gfx1032"]), ("halo", ["gfx1151"]), ("gfx1151", ["gfx1151"])):
            p = self.plan("hip", "linux-x86_64", variant=variant)
            self.assertTrue(self.src_of(p).endswith("engine/src/nemochonk/hip"), self.src_of(p))
            self.assertEqual((p["dialect"], p["build"][4], p["built"]), ("hip", "ncx", ["strata-nemochonk", "ncx"]))
            self.assertIn("-DNC_HIP_ARCH=" + ";".join(archs), p["configure"])
            self.assertIn("-DCMAKE_INSTALL_RPATH=$ORIGIN", p["configure"])
            self.assertFalse([x for x in p["configure"] if "NEMOCHONK_HIP" in x or "NCX_FLEET" in x], p["configure"])      # the root CMake's options
            self.assertEqual(p["manifest_archs"], archs)
            self.assertEqual(p["package"][p["package"].index("--variant") + 1], variant)
            self.assertIn("--tree", p["package"])                                                # the rocBLAS / hipBLASLt kernel folders
        self.assertEqual(self.plan("hip", "linux-x86_64", variant="rx9070", hip_archs="gfx1201")["manifest_archs"], ["gfx1201"])

    def test_the_hip_project_handles_linux_and_windows_hip(self):
        with self.assertRaises(SystemExit):
            self.plan("hip", "linux-x86_64", dialect="hip")                                      # the tree has no hip project
        self.hip_project()
        with self.assertRaises(SystemExit):
            self.plan("cuda", "linux-x86_64", dialect="hip")
        for platform, variant in (("windows-x86_64", "rx9070"), ("linux-x86_64", "cuda13")):
            with self.assertRaises(SystemExit):
                self.plan("hip", platform, variant=variant)
        win_hip = self.plan("hip", "windows-x86_64")
        self.assertTrue(self.src_of(win_hip).endswith("engine/src/nemochonk/hip"), self.src_of(win_hip))
        self.assertEqual((win_hip["dialect"], win_hip["build"][4], win_hip["built"]), ("hip", "ncx", ["strata-nemochonk", "ncx"]))
        self.assertIn("-DNC_HIP_ARCH=" + build.HIP_ARCHS, win_hip["configure"])
        self.assertEqual(win_hip["build_json"].get("lib_dirs"), ["rocm/bin"])
        self.assertTrue(self.src_of(self.plan("hip", "windows-x86_64", dialect="pack")).endswith("engine/src/nemochonk"))      # explicit --dialect pack stays on root CMake
        self.assertTrue(self.src_of(self.plan("cuda", "linux-x86_64")).endswith("engine/src/nemochonk"))

    def test_a_rocm_without_the_cards_kernels_is_named(self):
        lib = self.repo / "rocm" / "lib" / "rocblas" / "library"
        lib.mkdir(parents=True)
        for name in ("TensileLibrary_lazy_gfx1200.dat", "Kernels.so-000-gfx1201.hsaco", "TensileManifest.txt"):
            (lib / name).write_text("x", encoding="utf-8")
        self.assertEqual(build.archs_without_kernels(self.repo / "rocm", ["gfx1200", "gfx1201"]), [])
        self.assertEqual(build.archs_without_kernels(self.repo / "rocm", ["gfx1100", "gfx1201"]), ["gfx1100"])
        self.assertEqual(build.archs_without_kernels(self.repo / "nowhere", ["gfx1201"]), ["gfx1201"])

    def test_without_the_ncsy_project_sycl_is_the_old_rule(self):
        (self.nc / "sycl" / "ncsy" / "CMakeLists.txt").unlink()
        with self.assertRaises(SystemExit) as cm:                                               # the PR / ncx root tree has no SYCL build: refused with the reason, as before
            self.plan("sycl")
        self.assertIn("no sycl build", str(cm.exception))
        with self.assertRaises(SystemExit):
            self.plan("sycl", dialect="ncsy")
        p = self.plan("sycl", dialect="pack")                                                   # an explicit --dialect pack is still the root CMake's NEMOCHONK_SYCL line
        self.assertIn("-DNEMOCHONK_SYCL=ON", p["configure"])
        self.assertTrue(self.src_of(p).endswith("engine/src/nemochonk"))

    def test_dry_run_of_the_sycl_row(self):
        env = dict(os.environ, PATH=os.path.dirname(sys.executable))
        r = subprocess.run([sys.executable, "-I", "-B", str(NC / "build.py"), "--backend", "sycl", "--platform", "windows-x86_64", "--repo", str(self.repo), "--commit", "3f9a1c0b2d4e",
                            "--jobs", "6", "--dry-run"], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        plan = json.loads(r.stdout)
        self.assertEqual((plan["dialect"], plan["target"], plan["manifest_archs"]), ("ncsy", "ncsy", ["bmg-g31", "bmg-g21"]))
        self.assertEqual(plan["build"][-2:], ["-j", "6"])


class BuildId(unittest.TestCase):
    """Rows of the feed differ by id: <12hex source commit>+<toolchain>-<platform word>, and the id reaches the manifest and BUILD.json."""

    def test_the_two_linux_rows_have_different_ids_with_the_commit_in_them(self):
        a = build.make_plan(backend="cuda", platform="linux-x86_64", dialect="pack", commit="3f9a1c0b2d4e", toolkit_version="13.0")
        b = build.make_plan(backend="cuda", platform="linux-aarch64", dialect="pack", commit="3f9a1c0b2d4e", toolkit_version="13.0")
        self.assertEqual(a["build_id"], "3f9a1c0b2d4e+cuda13.0-x86_64")
        self.assertEqual(b["build_id"], "3f9a1c0b2d4e+cuda13.0-aarch64")
        for p in (a, b):
            self.assertTrue(build.BUILD_ID_RE.match(p["build_id"]), p["build_id"])
            self.assertEqual(p["package"][p["package"].index("--build-id") + 1], p["build_id"])
            self.assertEqual(p["build_json"]["build_id"], p["build_id"])
            self.assertEqual(p["build_json"]["commit"], "3f9a1c0b2d4e")

    def test_every_row_of_the_grid_is_unique(self):
        ids = set()
        rows = (("cuda", "linux-x86_64", "cuda13"), ("cuda", "linux-x86_64", "cuda12"), ("cuda", "linux-aarch64", "cuda13"), ("cuda", "windows-x86_64", "cuda13"),
                ("cuda", "windows-x86_64", "cuda12"), ("hip", "linux-x86_64", None), ("hip", "windows-x86_64", None), ("sycl", "linux-x86_64", None), ("metal", "macos-arm64", None))
        for backend, platform, variant in rows:
            ids.add(build.make_plan(backend=backend, platform=platform, variant=variant, dialect="pack", commit="3f9a1c0b2d4e")["build_id"])
        self.assertEqual(len(ids), len(rows), ids)

    def test_the_toolkit_version_found_at_build_time_reaches_every_place(self):
        p = build.make_plan(backend="cuda", platform="linux-x86_64", dialect="pack", commit="3f9a1c0b2d4e")
        self.assertEqual(p["build_id"], "3f9a1c0b2d4e+cuda13-x86_64")                     # the dry run knows only the variant's major
        build.finalize_build_id(p, "13.0.88")
        self.assertEqual(p["build_id"], "3f9a1c0b2d4e+cuda13.0.88-x86_64")
        self.assertEqual(p["build_json"]["build_id"], p["build_id"])
        self.assertEqual(p["package"][p["package"].index("--build-id") + 1], p["build_id"])

    def test_the_commit_is_read_from_git_of_the_source_tree(self):
        sha = build.source_commit(REPO)
        self.assertRegex(sha, r"^[0-9a-f]{12}(-dirty)?$")
        with unittest.mock.patch.dict(os.environ, {"STRATA_COMMIT": ""}):
            self.assertEqual(build.source_commit(Path(tempfile.gettempdir()) / "no-such-repo"), "0" * 12)

    def test_a_source_archive_takes_the_commit_from_strata_commit_or_build_id(self):
        with tempfile.TemporaryDirectory() as d:                                    # a git archive: no .git
            nogit = {"GIT_DIR": str(Path(d) / ".git")}                              # even when the temp folder sits inside some git checkout
            with unittest.mock.patch.dict(os.environ, {"STRATA_COMMIT": "d270f65ac0aea625d53338427fdb431a3340a444", **nogit}):
                self.assertEqual(build.source_commit(Path(d)), "d270f65ac0ae")
            with unittest.mock.patch.dict(os.environ, {"STRATA_COMMIT": "", **nogit}):
                Path(d, "BUILD_ID").write_text("0a8f1624b7db\n", encoding="utf-8")
                self.assertEqual(build.source_commit(Path(d)), "0a8f1624b7db")
                Path(d, "BUILD_ID").write_text("not-a-commit\n", encoding="utf-8")
                self.assertEqual(build.source_commit(Path(d)), "0" * 12)

    def test_verify_and_build_share_the_words(self):
        self.assertEqual(verify.BUILD_ID_RE.pattern, build.BUILD_ID_RE.pattern)
        self.assertEqual(verify.ARCH_WORDS, build.ARCH_WORDS)

    def test_verify_refuses_an_id_without_commit_or_with_the_wrong_row(self):
        dir_ = tempfile.TemporaryDirectory(prefix="strata-ncid-")
        self.addCleanup(dir_.cleanup)
        root = Path(dir_.name)
        folder = make_package(root)
        comp = ec.read_manifest_any(folder)
        self.assertEqual(verify.build_id_problems(folder, comp), [])
        for bad in ("release-0.1.84-nemochonk-linux-cuda-cuda13", "test-0.1.84", "3f9a1c0b2d4e+cuda13.0-" + ("aarch64" if WINDOWS else "win-x86_64")):
            (folder / "BUILD.json").write_text(json.dumps({"build_id": bad}), encoding="utf-8")
            self.assertTrue(verify.build_id_problems(folder, comp), bad)
        (folder / "BUILD.json").write_text(json.dumps({"build_id": "ffffffffffff+cuda13.0-" + build.ARCH_WORDS[PLATFORM]}), encoding="utf-8")
        self.assertTrue(any("BUILD.json build_id" in p for p in verify.build_id_problems(folder, comp)))


class NcxTarget(unittest.TestCase):
    def test_a_tree_with_the_ncx_runtime_ships_it_under_the_program_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            (src / "CMakeLists.txt").write_text("add_executable(strata-nemochonk nc_main.cpp)\nadd_executable(ncx ncx/ncx_main.cu)\n", encoding="utf-8")
            self.assertEqual(build.cmake_target(src), "ncx")
            (src / "CMakeLists.txt").write_text("add_executable(strata-nemochonk nc_main.cpp)\n", encoding="utf-8")
            self.assertEqual(build.cmake_target(src), "strata-nemochonk")
        p = build.make_plan(backend="cuda", platform="linux-x86_64", dialect="pack", target="ncx")
        self.assertEqual(p["build"][3:5], ["--target", "ncx"])
        self.assertEqual(p["program"], "strata-nemochonk")


class NcxRuntimeVerification(unittest.TestCase):
    """verify_pkg against a stand-in that answers like the ncx runtime: --version names the program; no --help flag text (usage on stderr, exit 1); no --doctor."""

    NCX = {("--version",): (0, "strata-nemochonk %s (ncx runtime, NemoChonk .strata v3.1, CUDA)\n" % VERSION, ""),
           ("--help",): (1, "", "ncx: no command (use serve / --serve, --info FILE, --version)\n"),
           ("--doctor", "--json"): (1, "", "ncx: no command (use serve / --serve, --info FILE, --version)\n"),
           ("--info",): (1, "", "info: no pack given (--info FILE)\n"),
           (): (1, "", "usage: ncx s5check|run|golden|dumptaps --model PACK ...\n")}

    def run_check(self, table, **kw):
        tmp = tempfile.TemporaryDirectory(prefix="strata-ncx-")
        self.addCleanup(tmp.cleanup)
        folder = make_package(Path(tmp.name))

        def fake(argv, **_kw):
            code, out, err = table.get(tuple(argv[1:]), (127, "", "not found"))
            return subprocess.CompletedProcess(argv, code, out, err)
        from unittest import mock
        notes: list[str] = []
        with mock.patch.object(verify.subprocess, "run", fake):
            problems = verify.check(folder, run=True, notes=notes, **kw)
        return problems, notes

    def test_the_ncx_answers_pass_with_warnings_only(self):
        problems, notes = self.run_check(self.NCX)
        self.assertEqual(problems, [], notes)
        self.assertTrue(any("--help: not part of the ncx runtime" in n for n in notes), notes)
        self.assertTrue(any("--info: present (ncx runtime)" in n for n in notes), notes)
        self.assertTrue(any("--doctor: not in this engine" in n for n in notes), notes)

    def test_an_ncx_runtime_without_the_info_command_is_refused(self):
        table = dict(self.NCX)
        table[("--info",)] = (1, "", "ncx: no command (use serve / --serve, --version)\n")
        problems, _ = self.run_check(table)
        self.assertTrue(any("--info without a file" in p for p in problems), problems)

    def test_the_ncx_fixture_is_read_with_info_file(self):
        tmp = tempfile.TemporaryDirectory(prefix="strata-ncx-fx-")
        self.addCleanup(tmp.cleanup)
        fx = Path(tmp.name) / "tiny.strata"
        fx.write_bytes(b"x")
        table = dict(self.NCX)
        table[("--info", str(fx))] = (0, "pack: tiny\n", "")
        problems, notes = self.run_check(table, fixture=fx)
        self.assertEqual(problems, [], notes)
        self.assertTrue(any(n == "--info FILE: exit 0" for n in notes), notes)
        table[("--info", str(fx))] = (1, "", "info: cannot open\n")
        problems, _ = self.run_check(table, fixture=fx)
        self.assertTrue(any("--info tiny.strata" in p for p in problems), problems)

    def test_a_program_that_answers_nothing_is_refused(self):
        problems, _ = self.run_check({(): (1, "", ""), ("--version",): (1, "", "")})
        self.assertTrue(any("--version said" in p for p in problems), problems)

    def test_a_version_line_that_does_not_name_the_program_is_a_warning_when_the_program_ran(self):
        table = dict(self.NCX)
        table[("--version",)] = (0, VERSION + "\n", "")
        problems, notes = self.run_check(table)
        self.assertEqual(problems, [], notes)
        self.assertTrue(any("version is not checked" in n for n in notes), notes)

    def test_a_wrong_version_in_a_named_line_is_still_refused(self):
        table = dict(self.NCX)
        table[("--version",)] = (0, "strata-nemochonk 0.2.33 (ncx runtime)\n", "")
        problems, _ = self.run_check(table)
        self.assertTrue(any("0.2.33" in p for p in problems), problems)

    def test_a_doctor_that_exists_is_still_held_to_its_words(self):
        table = dict(self.NCX)
        table[("--doctor", "--json")] = (0, json.dumps({"ok": True, "engine": "strata-nemochonk", "version": VERSION, "backend_mode": "sim_gpu"}), "")
        problems, _ = self.run_check(table)
        self.assertTrue(any("sim_gpu" in p for p in problems), problems)


class DoctorTolerance(unittest.TestCase):
    def result(self, code, out="", err=""):
        return subprocess.CompletedProcess([], code, out, err)

    def test_a_command_the_engine_does_not_have_is_not_a_failure(self):
        self.assertTrue(verify.allow_missing_doctor(self.result(2, err="strata-nemochonk: unknown option '--doctor'")))
        self.assertTrue(verify.allow_missing_doctor(self.result(1, err="Usage: strata-nemochonk --model DIR")))
        self.assertFalse(verify.allow_missing_doctor(self.result(0, out="{}")))
        self.assertFalse(verify.allow_missing_doctor(self.result(1, err="CUDA error: no kernel image is available")))


def make_stage(folder: Path, *, extra: dict | None = None, version: str = VERSION, exe_bytes: bytes = b"strata-nemochonk program bytes " * 50, notice: str | None = None) -> Path:
    folder.mkdir(parents=True)
    (folder / EXE).write_bytes(exe_bytes)
    (folder / "BUILD.json").write_text(json.dumps({"version": version, "shape": "nemochonk", "backend": "cuda", "build_id": GOOD_ID}), encoding="utf-8")
    (folder / "licenses").mkdir()
    (folder / "licenses" / "NOTICE-nemochonk.txt").write_text(notice if notice is not None else (NC / "NOTICE-nemochonk.txt").read_text(encoding="utf-8"), encoding="utf-8")
    for name, body in (extra or {}).items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(body)
    return folder


def make_package(root: Path, *, version: str = VERSION, backend: str = "cuda", archs=("sm_86", "compute_86"), shape: str = "nemochonk", stage_kw=None) -> Path:
    stage = make_stage(root / f"stage-{version}-{shape or 'none'}", **(stage_kw or {}))
    out = root / "out"
    out.mkdir(exist_ok=True)
    return package_engine.build(stage, backend, version, HERE if backend != "cuda" or HERE != "macos-arm64" else "linux-x86_64", out, archs=archs, min_driver={"nvidia": "580.65"} if backend == "cuda" else None,
                                build_id=GOOD_ID, include=["licenses/*"], shape=shape, variant="cuda13" if backend == "cuda" else "")


class VerifyPackage(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(prefix="strata-ncpkg-")
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    def test_a_good_package_passes_and_is_the_shape_component(self):
        folder = make_package(self.root)
        comp = ec.read_manifest_any(folder)
        self.assertEqual((comp.id, comp.shape, comp.entrypoint, comp.version), ("strata-nemochonk", "nemochonk", EXE, VERSION))
        self.assertEqual(verify.check(folder, run=False), [])

    def test_the_package_holds_no_model_file(self):
        for bad in ("NemoChonk-Nano-95B-A7B-Ultra.strata", "tokenizer/tekken.json", "m.gguf"):
            sub =self.root / ("p" + str(abs(hash(bad))))
            sub.mkdir()
            stage = make_stage(sub / "stage", extra={bad: b"x" * 64})
            out = sub / "out"
            out.mkdir()
            folder = package_engine.build(stage, "cuda", VERSION, HERE if HERE != "macos-arm64" else "linux-x86_64", out, archs=("sm_86",), min_driver={"nvidia": "580.65"}, build_id=GOOD_ID, tree=True,
                                          shape="nemochonk", variant="cuda13")
            problems = verify.check(folder, run=False)
            self.assertTrue(any("model file" in p for p in problems), (bad, problems))

    def test_a_ggml_program_is_refused(self):
        folder = make_package(self.root, stage_kw={"exe_bytes": b"...ggml_init...llama_model_load..." * 20})
        self.assertTrue(any("ggml" in p for p in verify.check(folder, run=False)))

    def test_the_licence_notice_must_name_mistral(self):
        folder = make_package(self.root, stage_kw={"notice": "some other text"})
        self.assertTrue(any("NOTICE-nemochonk" in p for p in verify.check(folder, run=False)))

    def test_the_strata_engine_package_is_not_this_engine(self):
        stage = make_stage(self.root / "stage-plain")
        out = self.root / "out-plain"
        out.mkdir()
        folder = package_engine.build(stage, "cuda", VERSION, HERE if HERE != "macos-arm64" else "linux-x86_64", out, entry=EXE, archs=("sm_86",), min_driver={"nvidia": "580.65"}, build_id=GOOD_ID,
                                      include=["licenses/*"], variant="cuda13")
        self.assertTrue(any("not the NemoChonk engine" in p for p in verify.check(folder, run=False)))

    def test_a_version_that_is_not_the_engine_version_is_refused(self):
        folder = make_package(self.root, version="0.9.9", stage_kw={"version": "0.9.9"})
        self.assertTrue(any("engine version" in p for p in verify.check(folder, run=False)))

    def test_build_json_must_agree_with_the_manifest(self):
        folder = make_package(self.root, stage_kw={"version": "0.5.5"})
        self.assertTrue(any("BUILD.json says version" in p for p in verify.check(folder, run=False)))

    def test_the_program_must_name_itself_and_the_version(self):
        comp = ec.read_manifest_any(make_package(self.root))
        folder = self.root / f"{VERSION}-x"
        folder.mkdir()
        self.assertEqual(verify.version_problems(folder, comp, f"strata-nemochonk {VERSION} (.strata v1.2/v3.1)", VERSION), [])
        self.assertTrue(verify.version_problems(folder, comp, "0.1.84", VERSION))                      # the Metal program today: a bare version number
        self.assertTrue(verify.version_problems(folder, comp, "strata-nemochonk 0.2.33 (.strata)", VERSION))    # nemochonk_main.cpp's hard-coded constant

    def test_doctor_json_rules(self):
        comp = ec.read_manifest_any(make_package(self.root))
        good = {"ok": True, "engine": "strata-nemochonk", "version": VERSION, "backend_mode": "cuda"}
        self.assertEqual(verify.doctor_problems(good, comp), [])
        self.assertTrue(verify.doctor_problems(dict(good, backend_mode="sim_gpu"), comp))               # the CPU simulator is not a CUDA engine
        self.assertEqual(verify.doctor_problems(dict(good, backend_mode="sim_gpu"), comp, allow_sim=True), [])
        self.assertTrue(verify.doctor_problems(dict(good, engine="strata"), comp))
        self.assertTrue(verify.doctor_problems(dict(good, version="0.2.33"), comp))
        self.assertTrue(verify.doctor_problems(dict(good, backend_mode="hip"), comp))
        self.assertTrue(verify.doctor_problems([], comp))

    def test_a_package_runs_through_the_whole_check_with_a_stand_in_program(self):
        """The full run (--version, --help, --doctor --json) against a stand-in program made of a Python script: the check's own plumbing, with no GPU."""
        if WINDOWS:
            self.skipTest("the stand-in is a shell script")
        script = ("#!/bin/sh\ncase \"$1\" in\n --version) echo 'strata-nemochonk %s (.strata v1.2/v3.1 NemoChonk-Nano-95B-A7B)';;\n --help) echo 'strata-nemochonk usage: strata-nemochonk serve --model FILE';;\n"
                  " --doctor) echo '{\"ok\": true, \"engine\": \"strata-nemochonk\", \"version\": \"%s\", \"backend_mode\": \"cuda\"}';;\nesac\n" % (VERSION, VERSION)).encode()
        folder = make_package(self.root, stage_kw={"exe_bytes": script})
        notes: list[str] = []
        self.assertEqual(verify.check(folder, run=True, notes=notes), [], notes)
        self.assertTrue(any(n.startswith("--doctor: backend_mode=cuda") for n in notes), notes)


class FeedRoundTrip(unittest.TestCase):
    def test_the_shape_package_goes_into_the_signed_feed_and_the_control_reads_it(self):
        from feed_tool import build_feed, pack_engine
        with tempfile.TemporaryDirectory(prefix="strata-ncfeed-") as tmp:
            root = Path(tmp)
            key = fx.make_key()
            folder = fx.build_package(root / "pub", VERSION, key=key, backend="cuda", variant="cuda13", shape="nemochonk")
            shapes = root / "shapes"
            shapes.mkdir()
            entry = pack_engine(folder, shapes, url_prefix="")
            self.assertEqual(entry["shape"], "nemochonk")
            self.assertTrue((shapes / f"strata-nemochonk-{folder.name}.tar.gz").is_file() or (shapes / f"strata-nemochonk-{folder.name}.zip").is_file()
                            or any(p.name.startswith("strata-nemochonk-") for p in shapes.iterdir()))
            doc = build_feed(root, key=key, sequence=1, shapes_dir=shapes)
            members = doc["shape_engines"]["packages"]
            self.assertEqual([m["shape"] for m in members], ["nemochonk"])
            self.assertTrue(components.host_platform() in {m["platform"] for m in members})
            parsed = feedmod.parse(json.dumps(doc).encode(), source="test", key_id=key["key_id"])
            self.assertEqual([p.shape for p in parsed.shape_engines], ["nemochonk"])
            self.assertEqual(shape_engine.component_id(parsed.shape_engines[0].shape), "strata-nemochonk")

    def test_windows_hip_stages_rocm_bin_and_kpack(self):
        with tempfile.TemporaryDirectory(prefix="strata-nchip-") as tmp:
            root = Path(tmp)
            rocm = root / "rocm"
            rbin = rocm / "bin"
            (rbin / "rocblas" / "library").mkdir(parents=True)
            (rbin / "hipblaslt" / "library" / "gfx1201").mkdir(parents=True)
            (rbin / "hipblaslt" / "library" / "gfx90a").mkdir(parents=True)
            (rocm / ".kpack").mkdir(parents=True)
            for name in ("amdhip64_7.dll", "rocblas.dll", "hipblas.dll", "rocm_kpack.dll"):
                (rbin / name).write_bytes(b"MZ" + b"\x00" * 64)
            (rbin / "rocblas" / "library" / "TensileLibrary_lazy_gfx1201.dat").write_bytes(b"ok")
            (rbin / "rocblas" / "library" / "TensileLibrary_lazy_gfx90a.dat").write_bytes(b"skip")
            (rbin / "hipblaslt" / "library" / "gfx1201" / "k.co").write_bytes(b"ok")
            (rbin / "hipblaslt" / "library" / "gfx90a" / "k.co").write_bytes(b"skip")
            (rocm / ".kpack" / "blas_lib_gfx1201.kpack").write_bytes(b"kp")
            (rocm / ".kpack" / "blas_lib_gfx90a.kpack").write_bytes(b"skip")
            stage = root / "stage"
            stage.mkdir()
            exe = stage / "strata-nemochonk.exe"
            exe.write_bytes(b"MZ" + b"\x00" * 64)
            with unittest.mock.patch.object(build.shutil, "which", return_value=None):
                build.stage_windows_hip_rocm(stage, rocm, ["gfx1201"], exe)
            self.assertTrue((stage / "rocm" / "bin" / "rocblas.dll").is_file())
            self.assertTrue((stage / "rocm" / "bin" / "hipblas.dll").is_file())
            self.assertTrue((stage / "rocm" / "bin" / "rocblas" / "library" / "TensileLibrary_lazy_gfx1201.dat").is_file())
            self.assertFalse((stage / "rocm" / "bin" / "rocblas" / "library" / "TensileLibrary_lazy_gfx90a.dat").exists())
            self.assertTrue((stage / "rocm" / "bin" / "hipblaslt" / "library" / "gfx1201" / "k.co").is_file())
            self.assertFalse((stage / "rocm" / "bin" / "hipblaslt" / "library" / "gfx90a").exists())
            self.assertTrue((stage / "rocm" / ".kpack" / "blas_lib_gfx1201.kpack").is_file())
            self.assertFalse((stage / "rocm" / ".kpack" / "blas_lib_gfx90a.kpack").exists())

    def test_windows_hip_lib_dirs_verify_pkg_kpack_guard_and_dsv41_parity(self):
        import binary_deps
        # 1. nemochonk/build.py emits lib_dirs=["rocm/bin"] in BUILD.json and routes Windows HIP to engine/src/nemochonk/hip.
        nc_plan = build.make_plan(backend="hip", platform="windows-x86_64", commit="3f9a1c0b2d4e")
        self.assertEqual(nc_plan["build_json"].get("lib_dirs"), ["rocm/bin"])
        self.assertEqual(nc_plan["dialect"], "hip")
        self.assertTrue(Path(nc_plan["source_dir"]).as_posix().endswith("engine/src/nemochonk/hip"))

        # 2. binary_deps.uncovered() sees DLLs inside rocm/bin/ when BUILD.json declares lib_dirs=["rocm/bin"].
        with tempfile.TemporaryDirectory(prefix="strata-nchip-verify-") as tmp:
            root = Path(tmp)
            stage = root / "stage"
            stage.mkdir()
            (stage / "strata-nemochonk.exe").write_bytes(b"MZ" + b"\x00" * 64)
            (stage / "rocm" / "bin").mkdir(parents=True)
            (stage / "rocm" / "bin" / "rocblas.dll").write_bytes(b"MZ" + b"\x00" * 64)
            (stage / "rocm" / ".kpack").mkdir(parents=True)
            (stage / "rocm" / ".kpack" / "blas_lib_gfx1201.kpack").write_bytes(b"kp")
            (stage / "BUILD.json").write_text(json.dumps(nc_plan["build_json"]), encoding="utf-8")
            (stage / "licenses").mkdir()
            (stage / "licenses" / "NOTICE-nemochonk.txt").write_text((NC / "NOTICE-nemochonk.txt").read_text(encoding="utf-8"), encoding="utf-8")
            with unittest.mock.patch.object(binary_deps, "imports", side_effect=lambda p: ("pe", ["rocblas.dll"]) if p.name == "strata-nemochonk.exe" else ("pe", [])):
                self.assertEqual(binary_deps.uncovered(stage), [])
            # verify_pkg refuses flat rocblas.dll at root (#11488) and missing rocm/.kpack
            out = root / "out"
            out.mkdir()
            folder = package_engine.build(stage, "hip", VERSION, "windows-x86_64", out, archs=("gfx1201",), build_id=nc_plan["build_id"], tree=True, shape="nemochonk")
            with unittest.mock.patch.object(binary_deps, "imports", return_value=("pe", [])):
                self.assertEqual(verify.check(folder, run=False), [])
                (folder / "rocblas.dll").write_bytes(b"MZ")
                bad_flat = verify.check(folder, run=False)
                self.assertTrue(any("#11488" in p and "rocblas.dll" in p for p in bad_flat), bad_flat)
                (folder / "rocblas.dll").unlink()
                for f in (folder / "rocm" / ".kpack").iterdir():
                    f.unlink()
                (folder / "rocm" / ".kpack").rmdir()
                bad_kp = verify.check(folder, run=False)
                self.assertTrue(any(".kpack" in p for p in bad_kp), bad_kp)

        # 3. dsv41/build.py emits lib_dirs=["rocm/bin"] on Windows HIP, parses comma-separated --hip-archs, and adds rocm/bin to PATH in version_line().
        dsv_build = load("dsv41_build", PACK / "dsv41" / "build.py")
        dsv_plan = dsv_build.make_plan(backend="hip", platform="windows-x86_64", hip_archs="gfx1151,gfx1201", commit="3f9a1c0b2d4e")
        self.assertEqual(dsv_plan["build_json"].get("lib_dirs"), ["rocm/bin"])
        self.assertEqual(dsv_plan["manifest_archs"], ["gfx1151", "gfx1201"])
        with tempfile.TemporaryDirectory(prefix="strata-dsv-vl-") as td:
            st = Path(td)
            (st / "rocm" / "bin").mkdir(parents=True)
            captured = {}
            def fake_run(cmd, **kw):
                captured["env"] = kw.get("env") or {}
                return subprocess.CompletedProcess(cmd, 0, f"strata-dsv41 {VERSION}\n", "")
            with unittest.mock.patch.object(dsv_build.os, "name", "nt"), \
                 unittest.mock.patch.object(dsv_build.subprocess, "run", side_effect=fake_run):
                line = dsv_build.version_line(st, dsv_plan)
            self.assertTrue(line.startswith(f"strata-dsv41 {VERSION}"))
            self.assertIn(str(st / "rocm" / "bin"), captured["env"].get("PATH", ""))


if __name__ == "__main__":
    unittest.main()
