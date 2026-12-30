"""Cross-platform, cross-vendor CPU image encoding cap (~70% of effective logical CPUs + BELOW_NORMAL
priority on Windows / nice +5 on POSIX) so CPU Vision never freezes desktops across NVIDIA, AMD HIP,
Intel SYCL, Apple Silicon, old 2-core CPUs, modern multi-core CPUs, and Linux cgroup containers."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import serve.server as server
from serve import muse_kind

BASE = {"exe": "strata-vision", "mmproj": "m.gguf", "model": "t.gguf"}


class CpuVisionCap(unittest.TestCase):
    def test_default_cpu_threads_targets_70_percent_across_old_and_new_cpus(self):
        expected = {
            1: 1,
            2: 1,
            3: 2,
            4: 2,
            6: 4,
            8: 5,
            12: 8,
            16: 11,
            24: 16,
            32: 22,
            64: 44,
            128: 89,
        }
        for cpus, want in expected.items():
            with self.subTest(cpus=cpus):
                got = server.Vision.default_cpu_threads(cpus)
                self.assertEqual(got, want)
                if cpus >= 4:
                    self.assertLessEqual(got / cpus, 0.70 + 1e-9)
                    self.assertLessEqual(got, cpus - 2)

    def test_cgroup_v2_and_v1_quota_parsing(self):
        with tempfile.TemporaryDirectory() as td:
            v2 = Path(td) / "cpu.max"
            v2.write_text("400000 100000\n", encoding="utf-8")
            self.assertEqual(server.Vision._cgroup_cpu_quota(v2_path=str(v2), v1_quota="/nope", v1_period="/nope"), 4)

            v2.write_text("max 100000\n", encoding="utf-8")
            v1q, v1p = Path(td) / "q", Path(td) / "p"
            v1q.write_text("600000\n", encoding="utf-8")
            v1p.write_text("100000\n", encoding="utf-8")
            self.assertEqual(server.Vision._cgroup_cpu_quota(v2_path=str(v2), v1_quota=str(v1q), v1_period=str(v1p)), 6)

    def test_cpu_reader_args_adds_default_threads_unless_explicit(self):
        with mock.patch.object(server.Vision, "default_cpu_threads", return_value=8):
            args = server.Vision.reader_args({**BASE, "gpu": False})
            self.assertIn("--threads", args)
            self.assertEqual(args[args.index("--threads") + 1], "8")

            explicit = server.Vision.reader_args({**BASE, "gpu": False, "threads": 4})
            self.assertEqual(explicit[explicit.index("--threads") + 1], "4")

            gpu_args = server.Vision.reader_args({**BASE, "gpu": True})
            self.assertIn("--gpu", gpu_args)
            self.assertNotIn("--threads", gpu_args)

    def test_all_vendor_fallbacks_inherit_70_percent_thread_cap(self):
        with mock.patch.object(server.Vision, "default_cpu_threads", return_value=8), \
             mock.patch.object(server.Vision, "work_dir", return_value=Path(".")):
            # NVIDIA / Mac same-program fallback
            v_nv = server.Vision({**BASE, "gpu": True}, lazy=True)
            self.assertIsNotNone(v_nv.fallback)
            self.assertEqual(v_nv.fallback[0][v_nv.fallback[0].index("--threads") + 1], "8")
            # AMD HIP -> CPU fallback
            v_amd = server.Vision({**BASE, "exe": "/e/strata-vision-hip.exe", "cpu_exe": "/e/strata-vision.exe", "gpu": True}, lazy=True)
            self.assertIsNotNone(v_amd.fallback)
            self.assertEqual(v_amd.fallback[0][v_amd.fallback[0].index("--threads") + 1], "8")
            # Intel SYCL -> CPU fallback
            v_sycl = server.Vision({**BASE, "exe": "/e/strata-vision-sycl", "cpu_exe": "/e/strata-vision", "gpu": True}, lazy=True)
            self.assertIsNotNone(v_sycl.fallback)
            self.assertEqual(v_sycl.fallback[0][v_sycl.fallback[0].index("--threads") + 1], "8")

    def test_is_cpu_args_handles_amd_and_sycl_gpu_binaries(self):
        self.assertTrue(server.Vision._is_cpu_args(["/e/strata-vision.exe", "--mmproj", "m"]))
        self.assertFalse(server.Vision._is_cpu_args(["/e/strata-vision.exe", "--mmproj", "m", "--gpu"]))
        self.assertFalse(server.Vision._is_cpu_args(["/e/strata-vision-hip.exe", "--mmproj", "m"]))
        self.assertFalse(server.Vision._is_cpu_args(["/e/strata-vision-sycl", "--mmproj", "m"]))

    def test_cpu_start_reader_sets_omp_env_and_below_normal_priority(self):
        v = server.Vision.__new__(server.Vision)
        v.spawn = (["strata-vision", "--mmproj", "m.gguf", "--model", "t.gguf", "--threads", "8"], None, {"PATH": "x"})
        v.dir = Path(".")
        v.cache = {}
        v.stopped = True
        v.proc = None
        captured = {}

        class FakeProc:
            pid = 424242
            def poll(self): return None
            def kill(self): pass
            def wait(self, timeout=None): pass

        def fake_popen(what, args, **kw):
            captured["args"] = args
            captured["kw"] = kw
            return FakeProc()

        with mock.patch.object(v, "_ensure_dir", return_value=False), \
             mock.patch.object(v, "_await_ready", return_value="READY 2048 own"), \
             mock.patch.object(server, "popen", fake_popen):
            if os.name == "nt":
                v._start_reader()
                flags = captured["kw"].get("creationflags", 0)
                below_normal = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
                self.assertTrue(flags & below_normal)
            else:
                with mock.patch("os.setpriority", create=True) as setprio:
                    v._start_reader()
                    setprio.assert_called_once_with(os.PRIO_PROCESS, 424242, 5)
            env = captured["kw"]["env"]
            self.assertEqual(env["OMP_NUM_THREADS"], "8")
            self.assertEqual(env["OPENBLAS_NUM_THREADS"], "8")
            self.assertEqual(env["MKL_NUM_THREADS"], "8")

    def test_gpu_start_reader_keeps_normal_priority_and_unmodified_env(self):
        v = server.Vision.__new__(server.Vision)
        base_env = {"PATH": "x"}
        v.spawn = (["strata-vision", "--mmproj", "m.gguf", "--model", "t.gguf", "--gpu"], None, base_env)
        v.dir = Path(".")
        v.cache = {}
        v.stopped = True
        v.proc = None
        captured = {}

        class FakeProc:
            pid = 424243
            def poll(self): return None

        def fake_popen(what, args, **kw):
            captured["kw"] = kw
            return FakeProc()

        with mock.patch.object(v, "_ensure_dir", return_value=False), \
             mock.patch.object(v, "_await_ready", return_value="READY 2048 own"), \
             mock.patch.object(server, "popen", fake_popen):
            v._start_reader()
            self.assertNotIn("creationflags", captured["kw"])
            self.assertIs(captured["kw"]["env"], base_env)

    def test_child_env_sets_ncxv_threads_for_nemochonk_and_muse(self):
        with mock.patch.object(server.Vision, "default_cpu_threads", return_value=8), \
             mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NCXV_THREADS", None)
            nc_env = server.child_env({"arch": "nemochonk", "backend": "hip", "args": []})
            self.assertEqual(nc_env["NCXV_THREADS"], "8")
            mu_env = server.child_env({"arch": muse_kind.ARCH, "backend": "cuda", "args": []})
            self.assertEqual(mu_env["NCXV_THREADS"], "8")
            # Explicit user env override is preserved
            nc_user = server.child_env({"arch": "nemochonk", "backend": "hip", "env": {"NCXV_THREADS": "4"}, "args": []})
            self.assertEqual(nc_user["NCXV_THREADS"], "4")


if __name__ == "__main__":
    unittest.main()
