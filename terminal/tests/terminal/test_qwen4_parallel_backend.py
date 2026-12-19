"""Qwen4's "fit to your card" requests and the backend: a card that is not NVIDIA gets one request at a time unless a person asked for more.

STRIX-HIP found it on the int-0227 head: runner.fit_parallel_for asked qwen4_family.parallel_for(..., backend="cuda") whatever the card was, ensure_profile wrote the
answer (parallel=16 on a Strix Halo) into the launch profile, and the server adds `--parallel 16` for an engine that takes it.  The documented rule is "AMD is not measured:
1 request" (qwen4_family.parallel_for).  Now the launch passes the backend of the run config (else the detected one).  An explicit --parallel still wins.

    python -m pytest tests/terminal/test_qwen4_parallel_backend.py
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest import mock

from strata_cli.launch import settings as S
from strata_cli.launch.runner import Runner, fit_parallel_for
from strata_control import profiles
from strata_control import qwen4_family as F
from tests.terminal.launch_support import HW_12, Home, catalog
import serve.server  # noqa: F401

CARD24 = {"name": "NVIDIA GeForce RTX 3090", "vram_gb": 24.0, "usable": True, "vendor": "nvidia", "index": 0}
HW_NVIDIA = {**HW_12, "ram_gb": 64.0, "disk_free_gb": 900.0, "engine_vendor": "nvidia", "gpus": [CARD24]}
HALO = {"name": "AMD Radeon 8060S", "vram_gb": 96.0, "usable": True, "vendor": "amd", "arch": "gfx1151", "index": 0}
HW_HALO = {**HW_12, "ram_gb": 128.0, "disk_free_gb": 900.0, "engine_vendor": "amd", "gpus": [HALO]}

CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "port": 8080, "tokenizer": "/m/tok",
       "args": ["--model", "/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "/m/PLE-Q4.gguf", "--max-ctx", "32768"]}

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


def ready():
    """The engine takes --parallel (0.1.75.1 and later)."""
    return mock.patch.object(F, "strata_parallel_ready", lambda *a, **k: True)


class FitNumber(unittest.TestCase):
    def setUp(self):
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)

    def fit(self, backend, *, vram=24.0, loop=None, model="Compact"):
        s = S.LaunchSettings(family="qwen4-35b-a3b", model=model, context=32768, loop=loop)
        return fit_parallel_for(catalog(HW_NVIDIA), s, vram, backend)

    def test_cuda_asks_for_the_fitted_number_capped_at_the_main_route_window(self):          # one engine (owner 2026-12-14): every NVIDIA tier is on the main route, whose default is one request (the person asks for more); strata-q4-lite's fitted number is gone with the program
        with ready():
            want = F.parallel_for("Compact", 24.0, 32768, False, backend="cuda")
            self.assertEqual(want, min(F.parallel_default("Compact", 24.0, 32768), F.MAIN_PARALLEL_MAX))          # the q4-lite rule's number, capped at the batch window (owner 2026-12-14, one engine; PAR measured main --batch >= q4-lite at N = 2..4)
            self.assertEqual(want, 8)
            self.assertGreater(want, 1, "the 24 GB card runs more than one request: the test would prove nothing otherwise")
            self.assertEqual(self.fit("cuda"), want)
            self.assertEqual(self.fit(None), want, "no backend named: cuda, as before")
            self.assertEqual(self.fit("CUDA"), want)

    def test_hip_metal_and_sycl_get_one(self):
        with ready():
            for backend in ("hip", "metal", "sycl"):
                self.assertEqual(self.fit(backend), 1, backend)
                self.assertEqual(self.fit(backend, vram=96.0), 1, backend + " on a big card")

    def test_loop_on_is_one_everywhere(self):
        with ready():
            self.assertEqual(self.fit("cuda", loop="on"), 1)


class LaunchProfile(unittest.TestCase):
    """What Runner.ensure_profile saves for a Qwen4 .strata build: the profile's `parallel` override."""

    def setUp(self):
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        for patch in (mock.patch.object(Runner, "intel_chosen", lambda self: False), ready()):
            patch.start()
            self.addCleanup(patch.stop)

    def overrides(self, cfg_backend, *, hw, parallel=None, detected=None):
        cfg = dict(CFG)
        if cfg_backend:
            cfg["backend"] = cfg_backend
        cfgfile = Path(self.home.base) / "cfg.json"
        cfgfile.write_text(json.dumps(cfg), encoding="utf-8")
        s = S.LaunchSettings(family="qwen4-35b-a3b", model="Compact", context=32768, tune="skip", parallel=parallel)
        r = Runner(s, catalog=catalog(hw))
        with mock.patch("strata_cli.launch.runner.engine_backend", lambda: detected):
            r.ensure_profile(cfgfile)
        prof, _rev = profiles.load(r.profile)
        return dict(prof.get("overrides") or {})

    def test_cuda_writes_the_fitted_number_capped_at_the_main_route_window(self):
        ov = self.overrides(None, hw=HW_NVIDIA, detected="cuda")
        self.assertEqual(ov.get("parallel"), F.parallel_for("Compact", 24.0, 32768, False, backend="cuda"))
        self.assertGreater(ov["parallel"], 1)
        self.assertLessEqual(ov["parallel"], F.MAIN_PARALLEL_MAX)

    def test_hip_run_config_writes_no_more_than_one(self):
        ov = self.overrides("hip", hw=HW_HALO, detected="hip")
        self.assertIn(ov.get("parallel"), (None, 1), ov)

    def test_the_run_configs_backend_decides_before_the_detected_one(self):
        self.assertIn(self.overrides("hip", hw=HW_HALO, detected="cuda").get("parallel"), (None, 1))
        self.assertGreater(self.overrides(None, hw=HW_NVIDIA, detected="cuda").get("parallel"), 1)

    def test_no_saved_backend_uses_the_detected_one(self):
        self.assertIn(self.overrides(None, hw=HW_HALO, detected="hip").get("parallel"), (None, 1))

    def test_metal_and_sycl_run_configs_write_no_more_than_one(self):
        for backend in ("metal", "sycl"):
            self.assertIn(self.overrides(backend, hw=HW_HALO, detected=backend).get("parallel"), (None, 1), backend)

    def test_an_explicit_parallel_still_wins_on_nvidia(self):
        self.assertEqual(self.overrides(None, hw=HW_NVIDIA, parallel=4, detected="cuda").get("parallel"), 4)

    def test_an_explicit_parallel_still_wins_on_hip(self):
        self.assertEqual(self.overrides("hip", hw=HW_HALO, parallel=4, detected="hip").get("parallel"), 4)


class CudaGgufLaunchNotices(unittest.TestCase):
    def test_a_small_gguf_slot_request_is_supported(self):
        for build in ("GSQ-RCO-IQ3_XXS", "UD-Q4_K_XL"):
            with self.subTest(build=build), mock.patch.object(S, "qwen4_planned_slots", return_value=None):
                settings = S.LaunchSettings(family="qwen4-35b-a3b", model=build, parallel=3)
                self.assertEqual(S.check_parallel(settings, vram_gb=None, vendor="nvidia"), [])

    def test_the_notice_keeps_the_engine_slot_cap(self):
        settings = S.LaunchSettings(family="qwen4-35b-a3b", model="UD-Q4_K_XL", parallel=64)
        for planned, cap in ((None, 8), (32, 32)):
            with self.subTest(planned=planned), mock.patch.object(S, "qwen4_planned_slots", return_value=planned):
                note, = S.check_parallel(settings, vram_gb=None, vendor="nvidia")
                self.assertIn(f"it keeps {cap}", note.line())

    def test_loop_still_limits_a_supported_gguf_build_to_one_request(self):
        settings = S.LaunchSettings(family="qwen4-35b-a3b", model="UD-Q4_K_XL", loop="on", parallel=3)
        with mock.patch.object(F, "loop_ready", return_value=True):
            note, = S.check_parallel(settings, vram_gb=None, vendor="nvidia")
        self.assertIn("--parallel 3 is not used while Loop is on", note.line())


if __name__ == "__main__":
    unittest.main()
