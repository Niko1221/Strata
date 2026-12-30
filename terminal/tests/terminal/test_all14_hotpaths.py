"""ALL-14 Control/Python hot-path tests (#10418, #11807, #6928, #9464):
- Fast Windows dual-vendor GPU presence query preference order (native cfgmgr32 -> pwsh -> powershell Get-WmiObject) + per-process cache
- Per-command `resolve(full=False)` memoization backed by shared `engine_component.engine_world()`: `verify` called ONCE per package across 20 run configs
- Diagnostic timing log line on stderr when `models.list_installed()` takes > 10 s (keeping stdout clean)
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import engine_component as ec, models  # noqa: E402
from tests.terminal.test_engine_component import EXE, PC, make_package, rewrite, speak_about_pc  # noqa: E402

GOOD_PS = ("PCI\\VEN_10DE&DEV_2F04&SUBSYS_1|NVIDIA GeForce RTX 5070|12884901888\n"
           "PCI\\VEN_1002&DEV_164E&SUBSYS_2|AMD Radeon(TM) Graphics|536870912\n")


class FastWindowsGpuQueryOrder(unittest.TestCase):
    """#10418 / ALL-14: Windows dual-vendor GPU query prefers fast native cfgmgr32, then pwsh (PowerShell 7),
    then Windows PowerShell 5.1 with Get-WmiObject before Get-CimInstance, and caches per process."""

    def setUp(self):
        ec._CIM_CACHE.clear()
        self.addCleanup(ec._CIM_CACHE.clear)

    def test_native_cfgmgr32_skips_powershell_and_caches_per_process(self):
        nvidia = {"vendor": "10de", "device": 0x2F04, "name": "NVIDIA GeForce RTX 5070", "vram_gb": 12.0}
        amd = {"vendor": "1002", "device": 0x7550, "name": "AMD Radeon RX 9070 XT", "vram_gb": 16.0}
        native_calls = []

        def fake_native():
            native_calls.append(1)
            return [{"vendor": "1002", "device": 0x7550, "name": "", "vram_gb": 0.0}]

        with mock.patch.object(ec.os, "name", "nt"), \
                mock.patch.object(ec, "_windows_display_adapters_registry", return_value=[nvidia, amd]), \
                mock.patch.object(ec, "_windows_present_adapters_cfgmgr32", side_effect=fake_native), \
                mock.patch.object(ec.subprocess, "run", side_effect=AssertionError("must not spawn PowerShell")):
            first = ec.windows_display_adapters()
            second = ec.windows_display_adapters()
        self.assertEqual(first, [amd])
        self.assertEqual(second, [amd])
        self.assertEqual(len(native_calls), 1)       # cached per process

    def test_fallback_prefers_pwsh_over_windows_powershell(self):
        seen_cmds = []

        def fake_run(cmd, **kw):
            seen_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, GOOD_PS, "")

        def fake_which(name):
            return {"pwsh": r"C:\Program Files\PowerShell\7\pwsh.exe",
                    "powershell": r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"}.get(name)

        with mock.patch.object(ec.os, "name", "nt"), \
                mock.patch.object(ec.shutil, "which", side_effect=fake_which), \
                mock.patch.object(ec.subprocess, "run", side_effect=fake_run):
            got = ec._windows_adapters_cim()
            again = ec._windows_adapters_cim()
        self.assertEqual(len(seen_cmds), 1)          # cached per process
        self.assertEqual(seen_cmds[0][0], r"C:\Program Files\PowerShell\7\pwsh.exe")
        self.assertIn("Get-CimInstance", seen_cmds[0][-1])
        self.assertEqual(got, again)
        self.assertEqual({a["vendor"] for a in got}, {"10de", "1002"})

    def test_windows_powershell_fallback_prefers_get_wmiobject_over_get_ciminstance(self):
        seen_cmds = []

        def fake_run(cmd, **kw):
            seen_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, GOOD_PS, "")

        def fake_which(name):
            return {"powershell": r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"}.get(name)

        with mock.patch.object(ec.os, "name", "nt"), \
                mock.patch.object(ec.shutil, "which", side_effect=fake_which), \
                mock.patch.object(ec.subprocess, "run", side_effect=fake_run):
            got = ec._windows_adapters_cim()
        self.assertEqual(len(seen_cmds), 1)
        self.assertEqual(seen_cmds[0][0], r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe")
        script = seen_cmds[0][-1]
        self.assertIn("Get-WmiObject", script)
        self.assertLess(script.index("Get-WmiObject"), script.index("Get-CimInstance"))
        self.assertEqual({a["vendor"] for a in got}, {"10de", "1002"})


class ResolveMemoAndListInstalled(unittest.TestCase):
    """#11807 / ALL-14: `models list --installed` across 20 run configs verifies each installed engine package ONCE."""

    def setUp(self):
        speak_about_pc(self)
        ec.clear_resolve_cache()
        ec._HASHED_OK.clear()
        self.addCleanup(ec.clear_resolve_cache)
        self.addCleanup(ec._HASHED_OK.clear)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.comp = self.root / "components"
        self.install = self.root / "install"
        self.install.mkdir()
        self.tok_dir = self.root / "tok"
        self.tok_dir.mkdir()
        for f in ("vocab.json", "merges.txt", "token_type.json"):
            (self.tok_dir / f).write_text("{}", encoding="utf-8")
        # Install 3 engine packages in components_dir
        self.pkgs = [make_package(self.comp, version=v, backend="cuda") for v in ("0.1.92", "0.1.93", "0.1.94")]
        # Write 20 run configs referencing the component engine
        for i in range(20):
            cfg = {
                "model_name": f"model-{i:02d}",
                "exe": "component:strata-engine",
                "backend": "cuda",
                "tokenizer": str(self.tok_dir),
                "args": ["--max-context", "32768"],
            }
            (self.install / f"strata-model-{i:02d}.json").write_text(json.dumps(cfg), encoding="utf-8")

    def test_twenty_run_configs_verify_each_package_once(self):
        env = {ec.ENV_DIR: str(self.comp), ec.ENV_BACKEND: "cuda"}
        real_verify = ec.verify
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(ec, "cuda_archs_present", return_value=["sm_89"]), \
                mock.patch.object(ec, "nvidia_driver_version", return_value="580.65"), \
                mock.patch.object(ec, "verify", side_effect=real_verify) as spy:
            listed = models.list_installed(str(self.install))
        self.assertEqual(listed["model_count"], 20)
        self.assertTrue(all(m["component_status"] == "present" for m in listed["models"]), listed["models"][:2])
        # 3 installed engine packages verified ONCE total across all 20 run configs (not 20 * 3 = 60!)
        self.assertEqual(spy.call_count, len(self.pkgs))

    def test_resolve_cache_separates_keys_and_invalidates_on_disk_changes(self):
        real_verify = ec.verify
        with mock.patch.object(ec, "cuda_archs_present", return_value=["sm_89"]), \
                mock.patch.object(ec, "nvidia_driver_version", return_value="580.65"), \
                mock.patch.object(ec, "verify", side_effect=real_verify) as spy:
            a = ec.resolve(self.comp, backend="cuda", target=PC)
            b = ec.resolve(self.comp, backend="cuda", target=PC)
            self.assertEqual((a.version, b.version), ("0.1.94", "0.1.94"))
            self.assertEqual(spy.call_count, 3)

            # Mutating the returned object must not pollute the cache
            a.older_engine_notice = "mutated"
            c = ec.resolve(self.comp, backend="cuda", target=PC)
            self.assertFalse(hasattr(c, "older_engine_notice"))
            self.assertEqual(spy.call_count, 3)

            # Different program key misses cleanly
            with self.assertRaises(ec.EngineMissing):
                ec.resolve(self.comp, backend="cuda", target=PC, program="other-prog")
            self.assertEqual(spy.call_count, 6)
            # Second call with same missing program hits cached failure without re-walking
            with self.assertRaises(ec.EngineMissing):
                ec.resolve(self.comp, backend="cuda", target=PC, program="other-prog")
            self.assertEqual(spy.call_count, 6)

            # Pinning in update-state.json changes engine_world() and invalidates the cache
            state = self.comp / ec.UPDATE_STATE
            state.parent.mkdir(parents=True, exist_ok=True)
            state.write_text(json.dumps({"engine": {"pinned": self.pkgs[0].name}}), encoding="utf-8")
            pinned = ec.resolve(self.comp, backend="cuda", target=PC)
            self.assertEqual(pinned.version, "0.1.92")
            self.assertEqual(spy.call_count, 9)

            # Rewriting a manifest invalidates the cache
            rewrite(self.pkgs[0], notes="changed")
            ec.resolve(self.comp, backend="cuda", target=PC)
            self.assertEqual(spy.call_count, 12)

            # full=True always bypasses the full=False memo
            ec.resolve(self.comp, backend="cuda", target=PC, full=True)
            self.assertGreater(spy.call_count, 12)

    def test_slow_list_installed_logs_per_config_timings_to_stderr(self):
        env = {ec.ENV_DIR: str(self.comp), ec.ENV_BACKEND: "cuda"}
        # Advance monotonic clock by 1.0 s per call so 20 configs take > 10 s without sleeping
        clock = iter(float(i) for i in range(1, 200))
        err, out = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(ec, "cuda_archs_present", return_value=["sm_89"]), \
                mock.patch.object(ec, "nvidia_driver_version", return_value="580.65"), \
                mock.patch.object(models.time, "monotonic", side_effect=lambda: next(clock)), \
                contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
            listed = models.list_installed(str(self.install))
        self.assertEqual(listed["model_count"], 20)
        self.assertEqual(out.getvalue(), "")         # stdout stays untouched for --output json
        log = err.getvalue()
        self.assertIn("models list --installed took", log)
        self.assertIn("model-00=", log)
        self.assertIn("model-19=", log)

    def test_fast_list_installed_writes_nothing_to_stderr(self):
        env = {ec.ENV_DIR: str(self.comp), ec.ENV_BACKEND: "cuda"}
        err = io.StringIO()
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(ec, "cuda_archs_present", return_value=["sm_89"]), \
                mock.patch.object(ec, "nvidia_driver_version", return_value="580.65"), \
                contextlib.redirect_stderr(err):
            models.list_installed(str(self.install))
        self.assertEqual(err.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
