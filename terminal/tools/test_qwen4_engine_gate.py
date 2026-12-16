# One engine (owner decision 2026-12-14): the standalone strata-q4-lite is AMD's only, so the flag-gate cases of its tiers name hip (a tier on NVIDIA is on the main route).
"""0.2.28 ships with the RELEASED engines (strata-q4-lite 0.1.74 and its `strata` program).  A feature that is new in the engine head is gated on the INSTALLED engine's version
(qwen4_family.ENGINE_FEATURE_MIN): the released engine gets exactly the 0.2.27 flag set (strata-q4-lite ends a start with exit 2 on a flag it does not know), the same Control
switches the features on when the feed delivers a newer engine."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strata_control import qwen4_family as q4, qwen4_fit  # noqa: E402

RELEASED = ("0.1.74", "0.1.73", "0.1.70")
NEW = q4.ENGINE_FEATURE_MIN["parallel"]
NEW_FLAGS = ("--parallel", "--batch", "--slots", "--ram-reserve-mib")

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


def on_engine(version):
    return mock.patch.object(q4, "installed_engine_version", lambda components=None: version)


class ReleasedEngine(unittest.TestCase):
    def test_no_new_flags_for_a_tier_on_cuda_or_hip(self):
        for version in RELEASED + (None,):
            with on_engine(version):
                for build in q4.BUILDS:
                    for backend in ("hip", "hip"):
                        self.assertEqual(q4.parallel_args(16, build, backend), [], (version, build, backend))
                        self.assertEqual(q4.ram_reserve_args(build, backend, 4096), [], (version, build, backend))
                        self.assertFalse(q4.parallel_offered(build, backend))
                        self.assertEqual(q4.parallel_for(build, 24.0, 8192, False, backend), 1)

    def test_the_whitelist_drops_the_new_flags(self):
        from serve import qwen4_kind
        for version in RELEASED:
            with on_engine(version):
                cfg = {"model_name": q4.model_key("Compact"), "backend": "hip",
                       "args": ["--model", "m.strata", "--parallel", "8", "--ram-reserve-mib", "4096", "--max-ctx", "131072"]}
                out = qwen4_kind.strata_engine_args(cfg, announce=False)
                for flag in NEW_FLAGS:
                    self.assertNotIn(flag, out, version)
                self.assertIn("--max-ctx", out)

    def test_the_strata_context_stops_at_512k(self):
        for version in RELEASED + (None,):
            with on_engine(version):
                for build in q4.BUILDS:
                    self.assertEqual(qwen4_fit.max_context_for(build), 524288, (version, build))
                    self.assertEqual(qwen4_fit.clamp_context(build, 1048576), 524288)
                self.assertEqual(qwen4_fit.max_context_for("UD-Q4_K_XL"), 1048576)       # the GGUF builds run on `strata`, which takes 1M

    def test_a_mac_offers_no_ud_quant_that_needs_the_new_metal_engine(self):
        for version in RELEASED + (None,):
            with on_engine(version):
                offered = q4.offered_builds("metal")
                for quant in q4.METAL_NEW_ENGINE_QUANTS:
                    self.assertNotIn(quant, offered, version)
                self.assertIn("UD-Q4_K_XL", offered)
                for backend in ("cuda", "hip"):                                      # CUDA / HIP run them on the released strata (Q4-UD's matrix)
                    for quant in q4.METAL_NEW_ENGINE_QUANTS:
                        self.assertIn(quant, q4.offered_builds(backend))


class ReleasedArgvEqualsTheLastRelease(unittest.TestCase):
    """The start argv of the 0.2.28 Control with a released engine installed (or none) equals what rel-02261e (619a0d3d9d, the 0.2.27 Control) writes for the same config: the fixture
    is qwen4_argv_probe.py run against that tree."""

    def test_the_argv_grid(self):
        import importlib.util
        import json
        here = Path(__file__).resolve()
        spec = importlib.util.spec_from_file_location("qwen4_argv_probe", here.with_name("qwen4_argv_probe.py"))
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        want = json.loads((here.parents[1] / "tests" / "data" / "qwen4" / "released_argv_0227.json").read_text(encoding="utf-8"))
        for version in RELEASED + (None,):
            with on_engine(version):
                got = probe.probe(here.parents[2])        # the repo root (the probe adds its terminal/ to the path)
            self.assertEqual(sorted(got), sorted(want))
            for key in want:
                self.assertEqual(got[key], want[key], (version, key))


class FourPartVersions(unittest.TestCase):
    """0.1.74.1 is the new Mac package (released 0.1.74 Metal engine + the hyper-connection and 40-block streaming fixes) and the HIP engine with one fix: it is newer than 0.1.74 and older than 0.1.75."""

    def test_the_compare_is_part_by_part(self):
        from strata_control import engine_component as ec
        self.assertGreater(ec._version_key("0.1.74.1"), ec._version_key("0.1.74"))
        self.assertLess(ec._version_key("0.1.74.1"), ec._version_key("0.1.75"))
        self.assertLess(ec._version_key("0.1.74.1"), ec._version_key("0.1.74.2"))
        self.assertEqual(q4.ENGINE_FEATURE_MIN["metal_q5_q8"], "0.1.74.1")

    def test_the_mac_package_switches_the_mac_quants_on_and_nothing_else(self):
        with on_engine("0.1.74.1"):
            self.assertTrue(q4.engine_has("metal_q5_q8"))
            for feature in ("parallel", "ram_reserve", "context_1m"):
                self.assertFalse(q4.engine_has(feature), feature)                   # a 0.1.74.1 HIP / Mac engine is the old engine plus a fix
            for quant in q4.METAL_NEW_ENGINE_QUANTS:
                self.assertIn(quant, q4.offered_builds("metal"))
            for build in q4.BUILDS:
                for backend in ("hip", "hip"):
                    self.assertEqual(q4.parallel_args(8, build, backend), [])
                    self.assertEqual(q4.ram_reserve_args(build, backend, 4096), [])
            self.assertEqual(qwen4_fit.max_context_for("Compact"), 524288)
        with on_engine("0.1.74"):
            self.assertFalse(q4.engine_has("metal_q5_q8"))

    def test_a_small_mac_with_the_released_engine_is_not_offered_a_quant_that_would_stream(self):
        with on_engine("0.1.74"):
            self.assertNotIn("UD-Q4_K_XL", q4.offered_builds("metal", ram_gb=32))        # about 40 GB of RAM for the files and the windows
            self.assertIn("UD-Q4_K_XL", q4.offered_builds("metal", ram_gb=48))
            self.assertIn("UD-Q4_K_XL", q4.offered_builds("metal"))                      # RAM unknown: not judged
            self.assertIn("UD-Q4_K_XL", q4.offered_builds("cuda", ram_gb=16))            # only a Mac streams through the broken path
        with on_engine("0.1.74.1"):
            self.assertIn("UD-Q4_K_XL", q4.offered_builds("metal", ram_gb=32))


class NewEngine(unittest.TestCase):
    def test_the_features_switch_on_by_the_version(self):
        with on_engine(NEW):
            self.assertTrue(q4.parallel_offered("Compact", "hip"))
            self.assertEqual(q4.parallel_args(4, "Compact", "hip"), ["--parallel", "4"])
            self.assertEqual(q4.ram_reserve_args("Compact", "hip", 4096), ["--ram-reserve-mib", "4096"])
            self.assertEqual(qwen4_fit.max_context_for("Compact"), 1048576)
            for quant in q4.METAL_NEW_ENGINE_QUANTS:
                self.assertIn(quant, q4.offered_builds("metal"))
        with on_engine("0.2.0"):
            self.assertTrue(q4.engine_has("parallel"))

    def test_an_explicit_number_gets_slots_only_with_the_new_engine(self):          # (the fitted default N0 belonged to q4-lite on NVIDIA; AMD is not measured: one request unless asked)
        from serve import qwen4_kind
        cfg = {"model_name": q4.model_key("Compact"), "backend": "hip", "parallel": 4, "args": q4.engine_args("/m/Qwen4-Compact.strata", ple="/m/ple.gguf", ctx=32768, device=0, backend="hip")}
        with mock.patch.object(q4, "card_vram_gib", lambda device=None, *, models=None: 24.0):
            with on_engine("0.1.74"):
                self.assertNotIn("--parallel", qwen4_kind.strata_engine_args(cfg, announce=False))     # REL's real start: "unknown option --parallel" on the released engine
            with on_engine(NEW):
                out = qwen4_kind.strata_engine_args(cfg, announce=False)
                self.assertEqual(out[out.index("--parallel") + 1], "4")

    def test_gguf_builds_and_the_mac_never_take_the_standalone_flags(self):
        with on_engine(NEW):
            self.assertEqual(q4.parallel_args(4, "UD-Q4_K_XL", "hip"), [])
            self.assertEqual(q4.parallel_args(4, "Compact", "metal"), [])
            self.assertEqual(q4.ram_reserve_args("UD-Q4_K_XL", "hip", 4096), [])

    def test_a_table_flag_still_turns_a_feature_on_for_a_development_engine(self):
        with on_engine("0.1.74"), mock.patch.dict(q4.STRATA_BUILD_FLAG_READY, {"parallel": True, "ram_reserve": True}):
            self.assertEqual(q4.parallel_args(4, "Compact", "hip"), ["--parallel", "4"])
            self.assertEqual(q4.ram_reserve_args("Compact", "hip", 4096), ["--ram-reserve-mib", "4096"])

    def test_the_tables_are_off_for_the_released_engines(self):
        self.assertFalse(q4.STRATA_BUILD_FLAG_READY["parallel"])
        self.assertFalse(q4.STRATA_BUILD_FLAG_READY["ram_reserve"])


if __name__ == "__main__":
    unittest.main()
