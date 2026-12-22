"""R9700-DEC: the Qwen4 GGUF builds (GSQ-RCO, K-quants, Unsloth UD) start with --kv-grow and without --kv-resident on Windows HIP on the Radeon 890M
(gfx1150) only, the card class it was measured on (qwen4_family.gguf_kv_grow); discrete cards, the other integrated chips, Linux, CUDA, SYCL and Metal keep the
0.2.33 start until each has its own A/B."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from strata_control import qwen4_family as F

M890 = ["gfx1150"]


class GgufKvGrow(unittest.TestCase):
    def test_only_the_890m_on_windows_grows(self):
        self.assertTrue(F.gguf_kv_grow("hip", platform="win32", archs=M890))
        self.assertTrue(F.gguf_kv_grow("hip", platform="win32", archs=["gfx1150:xnack-"]))
        for archs in (["gfx1151"], ["gfx1103"], ["gfx1201"], ["gfx1200"], ["gfx1100"], ["gfx1031"], ["gfx1150", "gfx1201"], ["gfx1150", "gfx1100"], []):
            self.assertFalse(F.gguf_kv_grow("hip", platform="win32", archs=archs), archs)       # Strix Halo / 780M / R9700 (x0.77-0.83 at 16K) / 7900 / RDNA2 / an 890M beside a card
        self.assertFalse(F.gguf_kv_grow("hip", platform="linux", archs=M890))
        self.assertFalse(F.gguf_kv_grow("cuda"))                     # an RTX 5070 Ti decoded 14-24 % slower with the elastic K/V than streamed when everything fits
        self.assertFalse(F.gguf_kv_grow("sycl"))
        self.assertFalse(F.gguf_kv_grow("metal"))

    def test_an_unreadable_card_keeps_the_old_start(self):
        with mock.patch.object(F, "_hip_archs_detected", side_effect=RuntimeError("no card")):
            self.assertFalse(F.gguf_kv_grow("hip", platform="win32"))

    def test_run_args_put_kv_grow_before_prefill_on_the_890m(self):
        win = F.gguf_run_args("hip", platform="win32", archs=M890)
        self.assertIn("--kv-grow", win)
        self.assertLess(win.index("--kv-grow"), win.index("--prefill"))
        self.assertEqual([a for a in win if a != "--kv-grow"], list(F.GGUF_RUN_ARGS))   # nothing else changes
        self.assertEqual(F.gguf_run_args("hip", platform="win32", archs=["gfx1201"]), list(F.GGUF_RUN_ARGS))
        self.assertEqual(F.gguf_run_args("hip", platform="linux", archs=M890), list(F.GGUF_RUN_ARGS))
        self.assertEqual(F.gguf_run_args("cuda"), list(F.GGUF_RUN_ARGS))
        self.assertEqual(F.gguf_run_args("metal"), list(F.GGUF_RUN_ARGS))
        self.assertEqual(F.gguf_run_args("sycl"), list(F.GGUF_RUN_ARGS))

    def test_engine_args_on_the_890m_grow_and_do_not_stream(self):
        with mock.patch.object(F, "hip_main_kv_grow", lambda platform=None: True), mock.patch.object(F, "_hip_archs_detected", lambda archs=None: list(M890)):
            a = F.gguf_engine_args("/m/trunk40.gguf", "/m/ple.gguf", profile="/m/profile.bin", ctx=131072, kv="int8", vram_gb=32.0, ram_gb=128.0, unified=True, backend="hip")
        self.assertIn("--kv-grow", a)
        self.assertNotIn("--kv-resident", a)                           # the engine turns --kv-grow off beside --kv-resident N

    def test_engine_args_on_a_discrete_windows_card_keep_the_stream(self):
        with mock.patch.object(F, "hip_main_kv_grow", lambda platform=None: True), mock.patch.object(F, "_hip_archs_detected", lambda archs=None: ["gfx1201"]):
            a = F.gguf_engine_args("/m/trunk40.gguf", "/m/ple.gguf", profile="/m/profile.bin", ctx=131072, kv="int8", vram_gb=32.0, ram_gb=128.0, backend="hip")
        self.assertNotIn("--kv-grow", a)
        self.assertEqual(a[a.index("--max-context"):], ["--max-context", "131072"] + F.kv_resident_args(32.0, 128.0, 131072, kv="int8", backend="hip"))

    def test_engine_args_elsewhere_are_unchanged(self):
        with mock.patch.object(F, "hip_main_kv_grow", lambda platform=None: False):
            hip = F.gguf_engine_args("/m/trunk40.gguf", "/m/ple.gguf", profile="/m/profile.bin", ctx=131072, kv="int8", vram_gb=20.0, ram_gb=64.0, backend="hip")
        self.assertNotIn("--kv-grow", hip)
        cuda = F.gguf_engine_args("/m/trunk40.gguf", "/m/ple.gguf", profile="/m/profile.bin", ctx=131072, kv="int8", vram_gb=16.0, ram_gb=64.0, backend="cuda")
        self.assertNotIn("--kv-grow", cuda)
        self.assertEqual(cuda[cuda.index("--max-context"):], ["--max-context", "131072"] + F.kv_resident_args(16.0, 64.0, 131072, kv="int8", backend="cuda"))

    def test_with_kv_grow_is_idempotent(self):
        self.assertEqual(F._with_kv_grow(["--expert-cache", "auto", "--kv-grow", "--prefill", "4096"]), ["--expert-cache", "auto", "--kv-grow", "--prefill", "4096"])
        self.assertEqual(F._with_kv_grow(["--expert-cache", "auto"]), ["--expert-cache", "auto", "--kv-grow"])

    def test_serve_adds_it_to_a_saved_gguf_config_and_drops_the_stream(self):
        from serve import qwen4_kind as K
        src = Path(K.__file__).read_text(encoding="utf-8")
        self.assertIn('elif not main_conv and qwen4_family.is_gguf_build(build) and "--kv-grow" not in args and qwen4_family.gguf_kv_grow(be):', src)
        self.assertIn('args = qwen4_family._with_kv_grow(_without(args, ("--kv-resident",)))', src)
        got = F._with_kv_grow(K._without(["--expert-cache", "auto", "--prefill", "4096", "--max-context", "131072", "--kv-resident", "32768"], ("--kv-resident",)))
        self.assertEqual(got, ["--expert-cache", "auto", "--kv-grow", "--prefill", "4096", "--max-context", "131072"])


if __name__ == "__main__":
    unittest.main()
