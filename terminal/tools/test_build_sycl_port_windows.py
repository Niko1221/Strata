"""packaging/build_sycl_port_windows.py: the Windows Intel q4_lite port package recipe.  No GPU, no Windows:
the --aot device list must reach package_engine.py as repeated --arch (the manifest's `archs` is the whole
hardware offer: the Windows package has no SPIR-V fallback), and the port build's -DQ4LITE_SYCL_TARGETS must
name the same devices.  The subprocess seam (cmake / probes / package_engine / verify) is faked; what is
asserted is the builder's own argument flow.

    python -m unittest tools.test_build_sycl_port_windows -v
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "tools" / "packaging"))
import build_sycl_port_windows as B  # noqa: E402

VER = B.engine_version()
FOLDER = f"{VER}-windows-x86_64-sycl-port"


class PortTargets(unittest.TestCase):
    def test_the_aot_list_maps_to_port_targets(self):
        self.assertEqual(B.port_sycl_targets("bmg-g31,bmg-g21"), "intel_gpu_bmg_g31,intel_gpu_bmg_g21")
        self.assertEqual(B.port_sycl_targets("bmg-g31"), "intel_gpu_bmg_g31")
        self.assertEqual(B.port_sycl_targets("bmg-g31,spir64"), "intel_gpu_bmg_g31,spir64")   # spir64 passes through (it is not an intel_gpu_* token)
        self.assertEqual(B.port_sycl_targets("bmg-g31; bmg-g21"), "intel_gpu_bmg_g31,intel_gpu_bmg_g21")
        self.assertEqual(B.port_sycl_targets(""), "intel_gpu_bmg_g31")


class Forwarding(unittest.TestCase):
    """main() with prebuilt programs: every external step is faked, the package_engine command is captured."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        oneapi = self.root / "oneapi"
        (oneapi / "compiler" / "latest" / "bin").mkdir(parents=True)
        (oneapi / "setvars.bat").write_text("@rem fake")
        (oneapi / "compiler" / "latest" / "bin" / "ur_loader.dll").write_bytes(b"dll")
        self.oneapi = oneapi
        self.vcvars = self.root / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        self.vcvars.parent.mkdir(parents=True)
        self.vcvars.write_text("@rem fake")
        self.strata = self.root / "strata.exe"
        self.port = self.root / "strata-q4-lite.exe"
        self.strata.write_bytes(b"engine-binary-" * 40)
        self.port.write_bytes(b"port-binary-" * 40)
        self.out = self.root / "out"
        self.build = self.root / "build"
        self.captured = []
        self.cmake_lines = []

    def fake_run(self, cmd, **kw):
        if isinstance(cmd, str):                       # the cmd /c lines: cmake and the probes (--geometry / --version / --features)
            if "cmake" in cmd:
                self.cmake_lines.append(cmd)
                if "--build" in cmd:                   # the fake build "produces" the exe the real one would
                    if "b-strata" in cmd:
                        d = self.build / "b-strata"
                        d.mkdir(parents=True, exist_ok=True)
                        (d / "strata.exe").write_bytes(b"engine-binary-" * 40)
                    if "b-port" in cmd:
                        d = self.build / "b-port"
                        d.mkdir(parents=True, exist_ok=True)
                        (d / "strata-q4-lite.exe").write_bytes(b"port-binary-" * 40)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            out = ""
            code = 1
            if "--geometry" in cmd:
                out, code = "q4_lite\n", 0
            elif "--version" in cmd:
                out, code = f"strata-q4-lite {VER}\n", 0
            return subprocess.CompletedProcess(cmd, code, stdout=out, stderr="")
        cmd = [str(c) for c in cmd]
        self.captured.append(cmd)
        if any(c.endswith("package_engine.py") for c in cmd) and "--src" in cmd:
            archs = [cmd[i + 1] for i, c in enumerate(cmd) if c == "--arch"]
            folder = self.out / FOLDER
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "engine-component.json").write_text(json.dumps({
                "schema_version": 2, "id": "strata-q4-lite", "name": "strata-q4-lite", "version": VER,
                "platform": "windows-x86_64", "backend": "sycl", "variant": "port", "shape": "q4_lite",
                "archs": archs, "min_driver": {}, "build_id": "b", "entrypoint": "strata.exe", "files": [],
                "signature": None}))
        return subprocess.CompletedProcess(cmd, 0)

    def run_main(self, *extra):
        argv = ["--oneapi", str(self.oneapi), "--vcvars", str(self.vcvars),
                "--strata-exe", str(self.strata), "--port-exe", str(self.port),
                "--out", str(self.out), *extra]
        env = {"STRATA_KEEP_SYMBOLS": "0"}
        with mock.patch.object(B.subprocess, "run", side_effect=self.fake_run), \
             mock.patch.dict("os.environ", env):
            return B.main(argv)

    def package_engine_cmd(self):
        for cmd in self.captured:
            if any(c.endswith("package_engine.py") for c in cmd) and "--src" in cmd:
                return cmd
        self.fail(f"package_engine.py was never invoked: {self.captured}")

    def run_main_build(self, *extra):
        argv = ["--oneapi", str(self.oneapi), "--vcvars", str(self.vcvars),
                "--build-dir", str(self.build), "--out", str(self.out), *extra]
        with mock.patch.object(B.subprocess, "run", side_effect=self.fake_run), \
             mock.patch.dict("os.environ", {"STRATA_KEEP_SYMBOLS": "0"}):
            return B.main(argv)

    def configure_line(self, marker):
        for line in self.cmake_lines:
            if "--build" not in line and marker in line:
                return line
        self.fail(f"no cmake configure line with {marker}: {self.cmake_lines}")

    def test_both_cmake_paths_get_both_architectures(self):
        # no --strata-exe / --port-exe: the builder's own two compile paths (still no GPU: the compile is faked,
        # what is asserted is the real configure lines each path makes)
        self.assertEqual(self.run_main_build("--aot", "bmg-g31,bmg-g21"), 0)
        engine = self.configure_line("b-strata")
        self.assertIn("-DSTRATA_SYCL_AOT=bmg-g31,bmg-g21", engine)        # the GGUF engine: the raw --aot list
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", engine)
        port = self.configure_line("b-port")
        self.assertIn("-DQ4LITE_SYCL_TARGETS=intel_gpu_bmg_g31,intel_gpu_bmg_g21", port)   # the port: intel_gpu_* tokens of the same devices
        self.assertIn("-DQ4LITE_SYCL=ON", port)
        builds = [c for c in self.cmake_lines if "--build" in c]
        self.assertEqual(len(builds), 2)                                   # one compile per program, after its configure

    def test_a_default_build_configures_both_paths_dual_arch(self):
        self.assertEqual(self.run_main_build(), 0)
        self.assertIn("-DSTRATA_SYCL_AOT=bmg-g31,bmg-g21", self.configure_line("b-strata"))
        self.assertIn("-DQ4LITE_SYCL_TARGETS=intel_gpu_bmg_g31,intel_gpu_bmg_g21", self.configure_line("b-port"))

    def test_both_arc_targets_reach_package_engine(self):
        self.assertEqual(self.run_main("--aot", "bmg-g31,bmg-g21"), 0)
        cmd = self.package_engine_cmd()
        archs = [cmd[i + 1] for i, c in enumerate(cmd) if c == "--arch"]
        self.assertEqual(archs, ["bmg-g31", "bmg-g21"])          # the manifest's archs: the whole offer, order kept
        for flag, value in (("--platform", "windows-x86_64"), ("--shape", "q4_lite"),
                            ("--variant", "port"), ("--entrypoint", "strata.exe"), ("--backend", "sycl")):
            self.assertIn(flag, cmd)
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertIn("strata-q4-lite.exe", cmd)                 # both programs of the shape ship

    def test_the_default_build_covers_every_card_the_route_admits(self):
        self.assertEqual(self.run_main(), 0)                     # no --aot: the default must not strand a card the Control offers Qwen4 to
        cmd = self.package_engine_cmd()
        archs = [cmd[i + 1] for i, c in enumerate(cmd) if c == "--arch"]
        from strata_control import intel_app
        self.assertEqual(tuple(archs), tuple(intel_app.QWEN4_SYCL_WINDOWS_ARCHS))


if __name__ == "__main__":
    unittest.main()
