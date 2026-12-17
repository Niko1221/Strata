"""AMD-ONE item 6 (0.2.33): the Qwen4 main route on AMD (hip) starts without --kv-grow (a ROCm virtual-memory fault, see qwen4_family.HIP_MAIN_NO_KV_GROW)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import qwen4_family as F


class NoKvGrowOnHipMain(unittest.TestCase):
    def test_the_hip_main_route_starts_without_kv_grow_and_cuda_keeps_it(self):
        self.assertNotIn("--kv-grow", F.main_run_args("hip", platform="linux"))
        self.assertIn("--kv-grow", F.main_run_args("cuda"))
        self.assertIn("--kv-grow", F.main_run_args("sycl"))
        self.assertEqual([a for a in F.main_run_args("cuda") if a != "--kv-grow"], F.main_run_args("hip", platform="linux"))   # nothing else changes
        with tempfile.TemporaryDirectory() as td, mock.patch.object(F.sys, "platform", "linux"):
            root = Path(td)
            mp = {"pack": root / "main" / "compact" / "pack", "gguf": root / "main" / "compact" / "Compact.gguf", "profile": root / "main" / "compact" / "profile.bin"}
            hip = F.main_engine_args(mp, "/m/PLE.gguf", ctx=131072, kv="int8", build="Compact", backend="hip")
            cuda = F.main_engine_args(mp, "/m/PLE.gguf", ctx=131072, kv="int8", build="Compact", backend="cuda")
            self.assertNotIn("--kv-grow", hip)
            self.assertIn("--kv-grow", cuda)
            self.assertEqual(hip[hip.index("--prefill") + 1], "4096")                                  # the flag after it is untouched

    def test_windows_keeps_kv_grow_on_the_hip_main_route(self):
        # R9700-DEC (0.2.34): the elastic K/V grows and gives back on Windows HIP; Linux keeps it off until the RX 7900 XT fault is re-checked
        self.assertTrue(F.hip_main_kv_grow("win32"))
        self.assertFalse(F.hip_main_kv_grow("linux"))
        self.assertEqual(F.main_run_args("hip", platform="win32"), F.main_run_args("cuda"))
        with tempfile.TemporaryDirectory() as td, mock.patch.object(F.sys, "platform", "win32"):
            root = Path(td)
            mp = {"pack": root / "main" / "ultra" / "pack", "gguf": root / "main" / "ultra" / "Ultra.gguf", "profile": root / "main" / "ultra" / "profile.bin"}
            hip = F.main_engine_args(mp, "/m/PLE.gguf", ctx=131072, kv="int8", build="Ultra", backend="hip")
            self.assertIn("--kv-grow", hip)
            self.assertLess(hip.index("--kv-grow"), hip.index("--prefill"))

    def test_serve_puts_kv_grow_back_into_a_saved_windows_hip_main_start(self):
        from serve import qwen4_kind as K
        src = Path(K.__file__).read_text(encoding="utf-8")
        self.assertIn('elif main_conv and be == "hip" and "--kv-grow" not in args:', src)
        args = ["--expert-cache", "auto", "--prefill", "4096"]
        i = args.index("--prefill")
        self.assertEqual(args[:i] + ["--kv-grow"] + args[i:], ["--expert-cache", "auto", "--kv-grow", "--prefill", "4096"])

    def test_a_saved_hip_main_config_is_still_known_as_the_main_route_without_the_flag(self):
        cfg = {"backend": "hip", "exe": "component:strata-qwen4/strata", "model_name": "qwen4-35b-a3b-compact",
               "args": ["--pack", "/c/main/compact/pack", "--native", "/c/main/compact/Compact.gguf", "--prefill", "4096"]}
        with mock.patch.object(F, "program_of", return_value=F.GGUF_PROGRAM):
            self.assertTrue(F.is_main_converted_config(cfg))                                          # the /main/ folder says so (the old marker --kv-grow is gone)

    def test_serve_drops_kv_grow_from_a_saved_hip_main_start(self):
        from serve import qwen4_kind as K
        self.assertEqual(K._without(["--expert-cache", "auto", "--kv-grow", "--prefill", "4096"], ("--kv-grow",)),
                         ["--expert-cache", "auto", "--prefill", "4096"])
        src = Path(K.__file__).read_text(encoding="utf-8")
        self.assertIn('if main_conv and "--kv-grow" not in qwen4_family.main_run_args(be):', src)


if __name__ == "__main__":
    unittest.main()
