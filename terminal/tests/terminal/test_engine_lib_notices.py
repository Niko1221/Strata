"""Licence notices of the libraries an engine package bundles (tools/packaging/lib_notices.py, called by package_engine.py for every package).
Every folder is a throwaway and tiny; no GPU tool is run."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from strata_control import components

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT.parent / "tools" / "packaging"
sys.path.insert(0, str(PACK))
import lib_notices  # noqa: E402
import package_engine  # noqa: E402

HERE = components.host_platform()
WINDOWS = os.name == "nt"
EXE = "strata.exe" if WINDOWS else "strata"

#: the bundled shared libraries of the 0.2.24 engine and Inkling packages (the 81 distinct names of C:\r0224rel3\FINAL\UPLOAD): every one must have a rule
LIBS_0224 = """cublas64_12.dll cublas64_13.dll cublasLt64_12.dll cublasLt64_13.dll cudart64_12.dll libcublas.so.12 libcublas.so.13 libcublasLt.so.12 libcublasLt.so.13 libcudart.so.12 libcudart.so.13
amd_comgr.dll amdhip64_7.dll hipblas.dll hiprtc-builtins0717.dll hiprtc0717.dll libLLVM.so.22.0git libLLVM.so.23.0git libamd_comgr.so.3 libamd_comgr_loader.so.1 libamdhip64.so.7
libclang-cpp.so.23.0git libhipblas.so.3 libhipblaslt.dll libhipblaslt.so.1 libhiprtc-builtins.so.7 libhiprtc.so.7 libhsa-runtime64.so.1 librocblas.so.5 librocm_kpack.so.0
librocm_sysdeps_bz2.so librocm_sysdeps_drm.so.2 librocm_sysdeps_drm_amdgpu.so.1 librocm_sysdeps_elf.so.1 librocm_sysdeps_liblzma.so.5 librocm_sysdeps_numa.so.1 librocm_sysdeps_z.so.1
librocm_sysdeps_zstd.so.1 librocprofiler-register.so.0 librocsolver.so.0 libtensilelite-host.dll origami.dll rocblas.dll rocm_kpack.dll rocsolver.dll libatomic.so.1 libgomp.so.1
libhwloc.so.15 librocroller.so.1 libroctx64.so.4 libz.so.1 libimf.so libintlc.so.5 libiomp5.so libirng.so libmkl_core.so.3 libmkl_intel_lp64.so.3 libmkl_sequential.so.3
libmkl_sycl_blas.so.6 libmkl_sycl_data_fitting.so.6 libmkl_sycl_dft.so.6 libmkl_sycl_lapack.so.6 libmkl_sycl_rng.so.6 libmkl_sycl_sparse.so.6 libmkl_sycl_stats.so.6 libmkl_sycl_vm.so.6
libsvml.so libsycl.so.9 libumf.so.1 libur_adapter_level_zero.so.0 libur_adapter_level_zero_v2.so.0 libur_adapter_opencl.so.0 libur_loader.so.0
MSVCP140.dll VCOMP140.DLL VCRUNTIME140.dll VCRUNTIME140_1.dll msvcp140.dll msvcp140_atomic_wait.dll vcruntime140.dll vcruntime140_1.dll""".split()


class Rules(unittest.TestCase):
    def test_every_library_of_the_0_2_24_packages_has_a_rule_and_its_text_exists(self):
        self.assertEqual(len(LIBS_0224), 81)
        for name in LIBS_0224:
            notices = lib_notices.rule_for(name)
            self.assertIsNotNone(notices, name)
            for n in notices:
                self.assertTrue((lib_notices.NOTICES / n).is_file(), f"{name}: {n}")
        self.assertTrue((lib_notices.NOTICES / lib_notices.STATIC).is_file())

    def test_the_texts_are_the_real_licences(self):
        n = lib_notices.NOTICES
        comgr = (n / "rocm-comgr-llvm.txt").read_text(encoding="utf-8")
        self.assertIn("Apache License", comgr)
        self.assertIn("LLVM Exceptions", comgr)
        self.assertIn("MIT License", (n / "rocm-hip.txt").read_text(encoding="utf-8"))
        self.assertIn("University of Illinois/NCSA", (n / "rocm-rocr.txt").read_text(encoding="utf-8"))
        math = (n / "rocm-math-libs.txt").read_text(encoding="utf-8")
        for word in ("hipBLASLt", "rocBLAS", "rocSOLVER", "rocRoller", "roctx"):
            self.assertIn(word, math)
        static = (n / lib_notices.STATIC).read_text(encoding="utf-8")
        self.assertIn("Zstandard", static)
        self.assertIn("stb_image", static)

    def test_no_notice_is_left_open_and_the_upstream_ones_name_their_source(self):
        n = lib_notices.NOTICES
        for f in sorted(n.glob("*.txt")):
            self.assertNotIn("OPEN:", f.read_text(encoding="utf-8"), f.name)
        for name in ("rocm-hip", "rocm-comgr-llvm", "rocm-rocr", "rocm-rocprofiler-register", "rocm-kpack", "rocm-math-libs", "rocm-sysdeps", "libhwloc", "nvidia-cuda-runtime"):
            head = (n / f"{name}.txt").read_text(encoding="utf-8").split("\n\n", 1)[0]
            self.assertIn("Source: ", head, name)
        sysdeps = (n / "rocm-sysdeps.txt").read_text(encoding="utf-8")
        for word in ("zlib 1.3.2", "bzip2 1.0.8", "Zstandard 1.5.7", "xz 5.8.1", "elfutils 0.192", "numactl 2.0.19", "libdrm 2.4.127", "GNU LESSER GENERAL PUBLIC LICENSE", "Permission is hereby granted"):
            self.assertIn(word, sysdeps)
        self.assertIn("hwloc", (n / "libhwloc.txt").read_text(encoding="utf-8"))
        self.assertIn("Redistribution and use", (n / "libhwloc.txt").read_text(encoding="utf-8"))
        self.assertIn("Attachment A", (n / "nvidia-cuda-runtime.txt").read_text(encoding="utf-8"))

    def test_a_library_nobody_knows_has_no_rule(self):
        self.assertIsNone(lib_notices.rule_for("libmystery.so.1"))
        self.assertEqual(lib_notices.rule_for("libstrata_kq.so"), ())          # the engine's own library: no third-party notice


class Packaging(unittest.TestCase):
    def package(self, td, libs, **kw):
        src = Path(td) / "src"
        src.mkdir()
        (src / EXE).write_bytes(b"engine-" * 40)
        for name in libs:
            (src / name).write_bytes(b"lib-" * 40)
        out = Path(td) / "out"
        out.mkdir()
        return package_engine.build(src, "cuda", "9.9.9", HERE, out, archs=("sm_86",), variant="cuda13", **kw)

    def test_a_package_gets_the_notice_of_each_bundled_library_and_the_static_notice(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.package(td, ["libcudart.so.13", "libcublas.so.13", "libz.so.1"])
            data = json.loads((folder / "engine-component.json").read_text())
            names = {f["path"] for f in data["files"]}
            self.assertIn("licenses/nvidia-cuda-runtime.txt", names)
            self.assertIn("licenses/libz.txt", names)
            self.assertIn("licenses/strata-static-components.txt", names)
            self.assertEqual(lib_notices.missing(folder, EXE), [])              # and a finished package passes the read-only check

    def package_as(self, td, backend, program, extra_libs=()):
        src = Path(td) / "src"
        src.mkdir()
        (src / EXE).write_bytes(program)
        for name in extra_libs:
            (src / name).write_bytes(b"lib-" * 40)
        out = Path(td) / "out"
        out.mkdir()
        folder = package_engine.build(src, backend, "9.9.9", HERE, out, archs=("sm_86" if backend == "cuda" else "gfx1201",), variant="cuda13" if backend == "cuda" else "",
                                      **({} if backend == "cuda" else {"shape": "hy4", "entry": EXE}))        # a custom shape runner: no hipBLASLt tuning check
        return {f["path"] for f in json.loads((folder / "engine-component.json").read_text())["files"]}

    def test_a_cuda_package_carries_the_nvidia_notice_even_when_cudart_is_linked_statically(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            names = self.package_as(td, "cuda", b"engine-" * 40)                    # no CUDA DLL / .so bundled (CUDA 13 links the runtime statically)
            self.assertIn("licenses/nvidia-cuda-runtime.txt", names)
            self.assertIn("licenses/strata-static-components.txt", names)

    def test_a_program_with_a_cuda_marker_gets_it_whatever_the_backend_says(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            self.assertIn("licenses/nvidia-cuda-runtime.txt", self.package_as(td, "hip", b"engine-" * 40 + b"cudart64_13.dll"))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            self.assertNotIn("licenses/nvidia-cuda-runtime.txt", self.package_as(td, "hip", b"engine-" * 40 + b"libcuda.so nvcuda.dll"))       # the driver library names alone are not NVIDIA code in the package

    def test_a_hip_package_without_cuda_has_no_nvidia_notice(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            names = self.package_as(td, "hip", b"engine-" * 40 + b"hipErrorInvalidDevice")
            self.assertNotIn("licenses/nvidia-cuda-runtime.txt", names)

    def test_a_library_without_a_rule_stops_the_packaging(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            with self.assertRaises(SystemExit) as caught:
                self.package(td, ["libcudart.so.13", "libmystery.so.1"])
            self.assertIn("libmystery.so.1", str(caught.exception))
            self.assertIn("no licence notice", str(caught.exception))
            self.assertFalse((Path(td) / "out" / f"9.9.9-{HERE}-cuda-cuda13").exists())        # nothing was left behind

    def test_the_read_only_check_names_a_package_that_lacks_a_notice(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            d = Path(td)
            (d / "libamdhip64.so.7").write_bytes(b"x")
            (d / "libLLVM.so.23.0git").write_bytes(b"x")
            (d / "licenses").mkdir()
            (d / "licenses" / "GPL-3.txt").write_text("x")
            got = lib_notices.missing(d)
            self.assertEqual(len(got), 2, got)
            self.assertTrue(all("is missing" in g for g in got))


if __name__ == "__main__":
    unittest.main()
