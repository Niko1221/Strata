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
        self.assertEqual(p["build"][3:5], ["--target", "strata-nemochonk"])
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
        self.assertIn("-DNEMOCHONK_HIP_ARCH=gfx1030;gfx1100;gfx1151;gfx1201", h["configure"])
        self.assertEqual(h["manifest_archs"], ["gfx1030", "gfx1100", "gfx1151", "gfx1201"])
        self.assertEqual(h["min_driver"], {})
        hw = self.plan("hip", "windows-x86_64", hip_archs="gfx1151;gfx1201")
        self.assertIn("--tree", hw["package"])
        self.assertEqual(hw["manifest_archs"], ["gfx1151", "gfx1201"])
        s = self.plan("sycl", "linux-x86_64")
        for word in ("-DNEMOCHONK_SYCL=ON", "-DNEMOCHONK_SYCL_TARGETS=spir64,intel_gpu_bmg_g31", "-DCMAKE_CXX_COMPILER=icpx"):
            self.assertIn(word, s["configure"])
        self.assertEqual(s["manifest_archs"], ["intel-arc", "bmg_g31"])

    def test_metal_is_the_clang_script_and_packages_the_kernel_sources(self):
        p = self.plan("metal", "macos-arm64")
        self.assertEqual(p["configure"][0], "bash")
        self.assertTrue(p["configure"][1].replace("\\", "/").endswith("engine/src/nemochonk/metal/build_mac.sh"))
        self.assertEqual(p["manifest_archs"], ["apple-gpu"])
        self.assertEqual(p["build"], [])
        self.assertIn("*.metal", p["package"])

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
            self.assertIn(VERSION, p["build_id"])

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
        self.assertEqual(p["build"][3:5], ["--target", "strata-nemochonk"])
        self.assertEqual(p["manifest_archs"], ["sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "compute_120"])
        self.assertEqual(p["version"], "0.1.84")
        self.assertEqual(p["build_json"]["cmake_dialect"], "pr")

    def test_pascal_and_the_spark(self):
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=61;75;80;86;89", self.plan(variant="cuda12")["configure"])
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
    (folder / "BUILD.json").write_text(json.dumps({"version": version, "shape": "nemochonk", "backend": "cuda"}), encoding="utf-8")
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
                                build_id=f"test-{version}", include=["licenses/*"], shape=shape, variant="cuda13" if backend == "cuda" else "")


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
            folder = package_engine.build(stage, "cuda", VERSION, HERE if HERE != "macos-arm64" else "linux-x86_64", out, archs=("sm_86",), min_driver={"nvidia": "580.65"}, build_id="t", tree=True,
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
        folder = package_engine.build(stage, "cuda", VERSION, HERE if HERE != "macos-arm64" else "linux-x86_64", out, entry=EXE, archs=("sm_86",), min_driver={"nvidia": "580.65"}, build_id="t",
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


if __name__ == "__main__":
    unittest.main()
