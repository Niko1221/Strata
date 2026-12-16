"""Qwen4 RAM the system keeps (owner rule, 0.2.27 branch): 2 GiB for "Full performance", 20 % of the physical RAM for "Leave room for my work", the person's own reserve over both.
The flag is strata-q4-lite's (`--ram-reserve-mib`, ELASTIC); the qwen4exp `strata` has none; passed since 0.2.27 (STRATA_BUILD_FLAG_READY["ram_reserve"] is True; the engine's own default without it is 2 GiB).

    python -m pytest tests/terminal/test_q4_ram_reserve.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind as K  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

STRATA = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact",
          "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/P.gguf", "--max-ctx", "8192"]}

# ---- the 0.2.33 AMD route table (LITE-OUT, 0.2.34): a .strata tier on hip ran on the standalone strata-q4-lite.  No route reaches that host since 0.2.34 (owner 2026-12-16: one engine on AMD
# too); the cases below pin the host's own behaviour, which a saved config that is not moved yet can still reach, so the module runs with the old table put back.
_Q4LITE_LEGACY: list = []


def setUpModule():
    from unittest import mock as _mock
    from strata_control import qwen4_family as _F
    _Q4LITE_LEGACY[:] = [_mock.patch.object(_F, "Q4LITE_BACKENDS", ("hip",)),
                         _mock.patch.dict(_F.PROGRAM_BY_SOURCE_BACKEND, {("strata", "hip"): _F.STRATA_PROGRAM}),
                         _mock.patch.dict(_F.PACKAGE_PROGRAMS, {"hip": (_F.GGUF_PROGRAM, _F.STRATA_PROGRAM)}),
                         _mock.patch.object(_F, "main_route_default", lambda build=None, backend=None, **kw: build in _F.BUILDS and str(backend or "cuda").strip().lower() in ("cuda", "sycl"))]
    for p in _Q4LITE_LEGACY:
        p.start()


def tearDownModule():
    for p in reversed(_Q4LITE_LEGACY):
        p.stop()
    _Q4LITE_LEGACY.clear()


class Numbers(unittest.TestCase):
    def test_the_rule(self):
        self.assertEqual(F.qwen4_ram_reserve_mib("performance", 64), 2048)
        self.assertEqual(F.qwen4_ram_reserve_mib("performance", 8), 2048)
        self.assertEqual(F.qwen4_ram_reserve_mib("work", 64), 13107)           # 64 GiB x 0.20
        self.assertEqual(F.qwen4_ram_reserve_mib("work", 16), 3277)             # 16 GiB: 3.2 GiB against 2 GiB for Full performance
        self.assertEqual(F.qwen4_ram_reserve_mib(None, 32), 6554)               # no profile: the app's default is Leave room for my work
        self.assertEqual(F.qwen4_ram_reserve_mib("weird", 32), 6554)
        self.assertEqual(F.qwen4_ram_reserve_mib("work", 64, 10), 10240)        # the person's own reserve (GiB) replaces the 20 %
        self.assertEqual(F.qwen4_ram_reserve_mib("performance", 64, 6), 6144)   # and the 2 GiB
        self.assertEqual(F.qwen4_ram_reserve_mib("work", 64, 0), 13107)         # zero is not a reserve
        self.assertEqual(F.qwen4_ram_reserve_mib("work", None), 0)              # RAM unknown: nothing to compute
        self.assertEqual(F.qwen4_ram_reserve_mib("work", 64, "x"), 13107)

    def test_the_video_memory_reserve_of_the_work_profile(self):
        self.assertEqual(F.VRAM_RESERVE_WORK_MIB, 2048)                        # server/qwen4.mjs QWEN4_VRAM_RESERVE_WORK_MIB mirrors it (the host test pins both)
        self.assertIn("--vram-reserve", F.STRATA_SERVE_FLAGS)                  # strata-q4-lite takes it (serve keeps it: a start that names one is never changed)

    def test_the_words(self):
        self.assertEqual(F.ram_reserve_hint("work"), "Keeps 20% of memory free for other programs.")
        self.assertEqual(F.ram_reserve_hint("performance"), "Keeps 2 GB of memory free for the system.")
        self.assertEqual(F.ram_reserve_hint(None), F.RAM_RESERVE_WORK_HINT)


class Argv(unittest.TestCase):
    def test_the_released_engine_does_not_take_it_and_a_package_without_it_gets_nothing(self):
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.74"):
            self.assertFalse(F.ram_reserve_flag_ready())                              # strata-q4-lite 0.1.74 exits 2 on --ram-reserve-mib (new in 0.1.75, F.ENGINE_FEATURE_MIN)
        with mock.patch.object(F, "installed_engine_version", lambda components=None: F.ENGINE_FEATURE_MIN["ram_reserve"]):
            self.assertTrue(F.ram_reserve_flag_ready())
        with mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"ram_reserve": False}):
            for build, backend in (("Compact", "cuda"), ("Balanced", "hip"), ("Ultra", "metal"), ("UD-Q4_K_XL", "cuda")):
                self.assertEqual(F.ram_reserve_args(build, backend, 2048), [], (build, backend))

    def test_ready_strata_q4_lite_gets_the_flag_and_the_qwen4exp_engine_nothing(self):
        with mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"ram_reserve": True}):
            self.assertEqual(F.ram_reserve_args("Compact", "hip", 2048), ["--ram-reserve-mib", "2048"])          # AMD: the standalone host (NVIDIA's tier is the main route: no such flag)
            self.assertEqual(F.ram_reserve_args("Balanced", "hip", 13107), ["--ram-reserve-mib", "13107"])
            self.assertEqual(F.ram_reserve_args("Compact", "metal", 2048), [])          # a Mac tier runs the qwen4exp strata
            self.assertEqual(F.ram_reserve_args("UD-Q4_K_XL", "cuda", 2048), [])         # the GGUF build too: no such flag there
            self.assertEqual(F.ram_reserve_args("Compact", "cuda", 0), [])
            self.assertEqual(F.ram_reserve_args("Compact", "cuda", None), [])

    def test_serve_passes_the_flag_only_when_ready(self):
        cfg = {**STRATA, "args": [*STRATA["args"], "--ram-reserve-mib", "2048"]}
        with mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"ram_reserve": False}):
            self.assertNotIn("--ram-reserve-mib", K.strata_engine_args(cfg, announce=False))      # an engine that does not take it would end with exit 2
        with mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"ram_reserve": True}):
            out = K.strata_engine_args(cfg, announce=False)
            self.assertEqual(out[out.index("--ram-reserve-mib") + 1], "2048")
            self.assertEqual(out.count("--ram-reserve-mib"), 1)


if __name__ == "__main__":
    unittest.main()
