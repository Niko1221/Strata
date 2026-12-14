"""The default route of the Qwen4-35B-A3B .strata tiers (owner, 2026-12-10): the main `strata` engine where it wins, `strata-q4-lite` everywhere else.

The main route is chosen for a tier by itself when ALL of these hold: the backend is CUDA or SYCL, the tier does not fit the card by the Control's own fit numbers (judged with the size of the file that is
installed, v2 or v3; Ultra included), this PC's RAM covers the main route's own need, and the installed engine declares `strata_on_main`.  Otherwise `strata-q4-lite`: a tier that fits, every AMD (HIP) card,
a Mac, an engine that does not declare it.  STRATA_QWEN4_ON_MAIN=1 / 0 still force either route.

Also: the engine package declares `strata_on_main` (package_engine.py), and the RAM fit counts the main route's own memory.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
PACKAGING = TERMINAL.parent / "tools" / "packaging"
if str(PACKAGING) not in sys.path:
    sys.path.insert(0, str(PACKAGING))

from strata_control import qwen4_family as F  # noqa: E402
from strata_control import qwen4_fit as FIT  # noqa: E402

V2 = FIT.BUILD_BYTES_V2
ON, OFF = {F.QWEN4_ON_MAIN_ENV: "1"}, {F.QWEN4_ON_MAIN_ENV: "0"}


def declares(*words):
    return mock.patch("strata_control.shape_engine.installed", return_value=[SimpleNamespace(version="0.1.79", exe=Path("/eng/strata"), raw={"features": list(words)})])


class RouteRule(unittest.TestCase):
    def main(self, build, backend, vram, ram=64.0, **kw):
        return F.uses_main_converter(build, backend, env={}, vram_gib=vram, ram_gib=ram, **kw)

    def test_a_tier_that_does_not_fit_the_card_runs_on_the_main_route_on_cuda_and_sycl_with_pictures_off_on_intel(self):
        with declares("strata_on_main"):
            for backend in ("cuda", "sycl"):
                self.assertTrue(self.main("Compact", backend, 12.0, pictures=False), backend)          # v3 Compact: 14.2 GiB + context
                self.assertTrue(self.main("Compact", backend, 16.0, pictures=False), backend)          # v3 Compact spills a 16 GB card too
                self.assertTrue(self.main("Balanced", backend, 24.0, pictures=False), backend)         # v3 Balanced: 23.2 GiB + context
                self.assertTrue(self.main("Ultra", backend, 24.0, pictures=False), backend)            # Ultra included (the drift is accepted)
                self.assertTrue(self.main("Ultra", backend, 12.0, pictures=False), backend)

    def test_intel_with_pictures_on_stays_on_q4_lite_and_nvidia_is_unchanged(self):
        """The Intel main route has no picture reader (the SYCL package holds no strata-vision): a spilling tier that reads pictures (the default) stays on strata-q4-lite; NVIDIA runs strata-vision beside the main route."""
        with declares("strata_on_main"):
            for build, gib in (("Compact", 12.0), ("Compact", 16.0), ("Balanced", 24.0), ("Ultra", 24.0)):
                self.assertFalse(self.main(build, "sycl", gib), (build, gib))                       # pictures not named: the default is on
                self.assertFalse(self.main(build, "sycl", gib, pictures=True), (build, gib))
                self.assertTrue(self.main(build, "sycl", gib, pictures=False), (build, gib))
                self.assertTrue(self.main(build, "cuda", gib), (build, gib))                       # NVIDIA: unchanged
                self.assertTrue(self.main(build, "cuda", gib, pictures=True), (build, gib))
            self.assertTrue(F.uses_main_converter("Compact", "sycl", env=ON, vram_gib=32.0, ram_gib=64.0, pictures=True))          # forced: the switch speaks
            self.assertFalse(F.vision_ready("Compact", "sycl", env=ON))                             # ... and the Intel main route says it has no picture reader
            self.assertTrue(F.vision_ready("Compact", "cuda", env=ON))
            self.assertTrue(F.vision_ready("Compact", "sycl", env=OFF))                             # q4-lite on Intel reads pictures itself

    def test_the_update_hint_reaches_intel_where_v3_spills_and_the_route_stays_q4_lite(self):
        """The same line as AMD: v2 fit the card, v3 does not, the route stays strata-q4-lite (pictures on)."""
        with declares("strata_on_main"):
            self.assertEqual(F.tier_update_hint("Compact", "sycl", 16.0), F.TIER_AMD_SLOWER_NOTE)          # v2 fits 16 GB, v3 does not; pictures on: q4-lite
            self.assertIsNone(F.tier_update_hint("Compact", "sycl", 16.0, pictures=False))                 # pictures off: the update goes to the main route, faster
            self.assertIsNone(F.tier_update_hint("Compact", "sycl", 32.0))                                 # v3 fits
            self.assertIsNone(F.tier_update_hint("Compact", "cuda", 16.0))                                 # NVIDIA: the main route, no hint
            self.assertEqual(F.tier_update_hint("Compact", "hip", 16.0), F.TIER_AMD_SLOWER_NOTE)

    def test_a_tier_that_fits_stays_on_q4_lite(self):
        with declares("strata_on_main"):
            for backend in ("cuda", "sycl"):
                self.assertFalse(self.main("Compact", backend, 24.0), backend)
                self.assertFalse(self.main("Compact", backend, 48.0), backend)
                self.assertFalse(self.main("Balanced", backend, 32.0), backend)
                self.assertFalse(self.main("Ultra", backend, 32.0), backend)
                self.assertFalse(self.main("Ultra", backend, 96.0), backend)

    def test_amd_always_stays_on_q4_lite_and_so_does_a_mac(self):
        with declares("strata_on_main"):
            for b in F.BUILDS:
                self.assertFalse(self.main(b, "hip", 12.0), b)
                self.assertFalse(self.main(b, "hip", 8.0), b)
                self.assertFalse(self.main(b, "metal", 12.0), b)
                self.assertEqual(F.program_for(b, "hip", env={}, vram_gib=12.0, ram_gib=64.0), F.STRATA_PROGRAM)
            self.assertTrue(F.uses_metal_converter("Compact", "metal"))                   # the Mac is the Mac's own conversion, unchanged
            self.assertEqual(F.program_for("Compact", "metal", env={}), F.GGUF_PROGRAM)

    def test_the_engine_must_declare_the_capability(self):
        for words in ((), ("strata_tiers",), ("something_else",)):
            with declares(*words):
                self.assertFalse(self.main("Compact", "cuda", 12.0), words)
        with mock.patch("strata_control.shape_engine.installed", return_value=[]), mock.patch("strata_control.shape_engine.planned_package", return_value=None),                 mock.patch("strata_control.feed_models.cached_feed", return_value=None):
            self.assertTrue(self.main("Compact", "cuda", 12.0))                       # no engine yet and no feed kept: the engine of this Control's generation declares it (test_qwen4_fresh_install)
        with mock.patch("strata_control.shape_engine.installed", return_value=[]), mock.patch("strata_control.shape_engine.planned_package", return_value=None),                 mock.patch("strata_control.feed_models.cached_feed", return_value=object()):
            self.assertFalse(self.main("Compact", "cuda", 12.0))                      # a kept feed that has no engine for this PC: nothing is planned

    def test_an_unknown_card_is_not_judged(self):
        with declares("strata_on_main"):
            self.assertFalse(F.uses_main_converter("Compact", "cuda", env={}, vram_gib=0.0, ram_gib=64.0))
            with mock.patch.object(F, "route_vram_gib", return_value=None):
                self.assertFalse(F.uses_main_converter("Compact", "cuda", env={}, ram_gib=64.0))
            with mock.patch.object(F, "route_vram_gib", return_value=12.0):
                self.assertTrue(F.uses_main_converter("Compact", "cuda", env={}, ram_gib=64.0))

    def test_the_installed_file_decides_v2_fits_a_16_gb_card_v3_does_not(self):
        v3 = F.FILES[F.MODEL_FILES["Compact"]][0]
        with declares("strata_on_main"):
            self.assertTrue(self.main("Compact", "cuda", 16.0))                          # no file yet: a new install is v3, which spills a 16 GB card
            self.assertTrue(self.main("Compact", "cuda", 16.0, model_bytes=v3))
            self.assertTrue(self.main("Compact", "cuda", 12.0, model_bytes=v3))
            self.assertTrue(self.main("Balanced", "cuda", 24.0, model_bytes=F.FILES[F.MODEL_FILES["Balanced"]][0]))
            self.assertFalse(self.main("Compact", "cuda", 24.0, model_bytes=v3))
            self.assertTrue(self.main("Ultra", "cuda", 24.0, model_bytes=F.FILES[F.MODEL_FILES["Ultra"]][0]))        # Ultra stays v2-era: judged like any other

    def test_an_installed_v2_file_stays_on_q4_lite_until_it_is_updated(self):
        # measured on the owner PC (RTX 5070 12 GB): v2 Compact answers 77 / 74 tok/s on q4-lite and 46 / 28 tok/s on the main route, so a v2 install keeps what it ran on; the update then judges v3
        with declares("strata_on_main"):
            for build in ("Compact", "Balanced"):
                for vram in (8.0, 12.0, 16.0, 24.0):
                    self.assertFalse(self.main(build, "cuda", vram, model_bytes=V2[build]), (build, vram))
            self.assertFalse(F.uses_main_converter("Compact", "sycl", env={}, vram_gib=12.0, ram_gib=64.0, model_bytes=V2["Compact"]))
            # forced on, a v2 file goes to the main route like any other
            self.assertTrue(F.uses_main_converter("Compact", "cuda", env=ON, vram_gib=12.0, ram_gib=64.0, model_bytes=V2["Compact"]))
            # the rule of the brief, literally: judge a v2 file by the fit numbers (MAIN_ROUTE_FOR_LEGACY)
            with mock.patch.object(F, "MAIN_ROUTE_FOR_LEGACY", True):
                self.assertTrue(self.main("Compact", "cuda", 12.0, model_bytes=V2["Compact"]))
                self.assertFalse(self.main("Compact", "cuda", 16.0, model_bytes=V2["Compact"]))          # v2 fits a 16 GB card, v3 does not
                self.assertTrue(self.main("Balanced", "cuda", 24.0, model_bytes=V2["Balanced"]))

    def test_an_installed_v2_file_goes_to_main_on_nvidia_with_the_tier_engine_fitting_or_not(self):
        # owner 2026-12-14 (one engine): with an engine that declares strata_q4s_tier, v2 runs on the main route on NVIDIA on every card (RTX 5070 12 GB: prompt 2.1x, 4K / 16K decode +35-53 %,
        # short -9 %; whole RTX 5090 where it fits: prompt +35-48 %, decode equal or better), RAM permitting
        with declares("strata_on_main", "strata_q4s_tier"):
            for build in ("Compact", "Balanced"):
                for vram in (8.0, 12.0, 16.0, 24.0, 32.0, 96.0):
                    self.assertTrue(self.main(build, "cuda", vram, ram=128.0, model_bytes=V2[build]), (build, vram))
            self.assertFalse(self.main("Compact", "cuda", 12.0, ram=8.0, model_bytes=V2["Compact"]))           # short of RAM: q4-lite
            self.assertFalse(F.uses_main_converter("Compact", "sycl", env={}, vram_gib=12.0, ram_gib=64.0, model_bytes=V2["Compact"], pictures=False))   # Intel: not yet
            self.assertFalse(F.uses_main_converter("Compact", "hip", env={}, vram_gib=12.0, ram_gib=64.0, model_bytes=V2["Compact"]))   # AMD: the owner's
            self.assertFalse(self.main("Compact", "cuda", 0.0, model_bytes=V2["Compact"]))                   # an unknown card is not judged
            v3 = F.FILES[F.MODEL_FILES["Compact"]][0]
            self.assertFalse(self.main("Compact", "cuda", 24.0, model_bytes=v3))                             # a v3 tier that fits keeps its rule
        with declares("strata_on_main"):                                                                       # the 0.1.79 engine: no tier, v2 stays
            self.assertFalse(self.main("Compact", "cuda", 12.0, model_bytes=V2["Compact"]))

    def test_the_switch_forces_either_route(self):
        with declares("strata_on_main"):
            self.assertFalse(F.uses_main_converter("Compact", "cuda", env=OFF, vram_gib=8.0, ram_gib=64.0))
            self.assertTrue(F.uses_main_converter("Compact", "cuda", env=ON, vram_gib=96.0, ram_gib=64.0))          # a tier that fits, forced
            self.assertTrue(F.uses_main_converter("Compact", "hip", env=ON, vram_gib=96.0, ram_gib=64.0))           # AMD, forced
            self.assertFalse(F.uses_main_converter("Compact", "hip", env=OFF, vram_gib=8.0, ram_gib=64.0))
        with declares():
            self.assertTrue(F.uses_main_converter("Compact", "cuda", env=ON, vram_gib=96.0, ram_gib=64.0))          # forced on without the capability, as before
        self.assertFalse(F.uses_main_converter("Compact", "metal", env=ON))
        self.assertFalse(F.uses_main_converter(F.GGUF_BUILD, "cuda", env=ON))
        for word in ("1", "true", "ON", "yes"):
            self.assertTrue(F.qwen4_on_main_forced({F.QWEN4_ON_MAIN_ENV: word}))
        for word in ("0", "false", "off", "No"):
            self.assertIs(F.qwen4_on_main_forced({F.QWEN4_ON_MAIN_ENV: word}), False)
        self.assertIsNone(F.qwen4_on_main_forced({}))
        self.assertIsNone(F.qwen4_on_main_forced({F.QWEN4_ON_MAIN_ENV: "  "}))

    def test_several_requests_at_once_stay_on_q4_lite(self):
        with declares("strata_on_main"):
            self.assertTrue(self.main("Compact", "cuda", 12.0, parallel=1))
            self.assertFalse(self.main("Compact", "cuda", 12.0, parallel=4))

    def test_the_main_route_runs_several_requests_where_a_backend_is_listed_and_none_is_listed_today(self):
        """ONE-ENG/PAR 2026-12-14: the main engine's slots measured behind strata-q4-lite (MAIN_PARALLEL_BACKENDS comment), so the list is empty and every N > 1 stays on q4-lite; the lift is one entry."""
        self.assertEqual(F.MAIN_PARALLEL_BACKENDS, ())
        self.assertEqual(F.MAIN_PARALLEL_MAX, 8)
        with declares("strata_on_main"), mock.patch.object(F, "route_vram_gib", return_value=12.0), mock.patch.object(F, "route_ram_gib", return_value=64.0):
            self.assertFalse(F.main_parallel_offered("Compact", "cuda", env={}))
            self.assertFalse(F.parallel_offered("Compact", "cuda", env={}))
        with declares("strata_on_main"), mock.patch.object(F, "MAIN_PARALLEL_BACKENDS", ("cuda",)):
            for n in (1, 2, 3, 4, 8):
                self.assertTrue(self.main("Compact", "cuda", 12.0, parallel=n), n)                 # a tier that does not fit: main with one request or several
                self.assertTrue(self.main("Balanced", "cuda", 24.0, parallel=n), n)
                self.assertFalse(self.main("Compact", "cuda", 32.0, parallel=n), n)               # a tier that fits: q4-lite as with one request
            self.assertFalse(self.main("Compact", "sycl", 12.0, parallel=4, pictures=False))       # Intel: not listed
            self.assertFalse(F.uses_main_converter("Compact", "hip", env=ON, vram_gib=12.0, ram_gib=64.0, parallel=4))
            self.assertTrue(F.uses_main_converter("Compact", "cuda", env=ON, vram_gib=96.0, ram_gib=64.0, parallel=4))          # the switch speaks on a listed backend
            with mock.patch.object(F, "route_vram_gib", return_value=12.0), mock.patch.object(F, "route_ram_gib", return_value=64.0):
                self.assertTrue(F.main_parallel_offered("Compact", "cuda", env={}))
                self.assertTrue(F.parallel_offered("Compact", "cuda", env={}))                     # the Parallel choice shows for a main-route tier
                self.assertEqual(F.parallel_for("Compact", 12.0, 32768, False, backend="cuda", env={}), 1)          # the default stays one request: the person asks for more
                self.assertEqual(F.parallel_args(4, "Compact", "cuda", env={}), [])               # never `--parallel N` of the standalone host: the server's generic path writes `--batch N`

    def test_a_pc_without_the_ram_for_the_main_route_stays_on_q4_lite(self):
        need = FIT.main_ram_need_gib("Balanced", 16.0, F.DEFAULT_CONTEXT)
        with declares("strata_on_main"):
            self.assertTrue(self.main("Balanced", "cuda", 16.0, ram=need + 0.5))
            self.assertFalse(self.main("Balanced", "cuda", 16.0, ram=need - 0.5))
            self.assertTrue(F.uses_main_converter("Balanced", "cuda", env={}, vram_gib=16.0, ram_gib=None) in (True, False))        # RAM not readable: not judged


class SetupAsksTheRule(unittest.TestCase):
    def test_the_lazy_preparation_follows_the_rule_and_the_installed_file(self):
        import setup
        folder_cfg = {"model_name": "qwen4-35b-a3b-compact", "exe": "component:strata-q4-lite/strata-q4-lite", "args": ["--model", "/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "/m/ple.gguf", "--max-ctx", "131072"]}
        seen = {}

        def fake(build, be, **kw):
            seen.update(kw)
            return False
        with mock.patch.object(F, "uses_main_converter", side_effect=fake):
            self.assertIs(setup.qwen4_main_prepare_if_needed(folder_cfg, vram_gib=12.0), folder_cfg)
        self.assertEqual((seen["vram_gib"], seen["ctx"]), (12.0, 131072))


class RamFit(unittest.TestCase):
    def test_the_main_route_counts_its_own_memory_beside_the_spilled_experts(self):
        # measured 2026-12-09: Balanced v3 on a 16 GB card held 21.4 GB (19.9 GiB) of RAM, Compact v3 on a 12 GB card 14.3 GB (13.3 GiB)
        bal = FIT.main_ram_need_gib("Balanced", 16.0, F.DEFAULT_CONTEXT)
        com = FIT.main_ram_need_gib("Compact", 12.0, F.DEFAULT_CONTEXT)
        self.assertGreater(bal, 19.9 + FIT.OS_RESERVE_GIB)
        self.assertGreater(com, 13.3 + FIT.OS_RESERVE_GIB)
        spill = FIT.main_spilled_expert_gib("Balanced", 16.0, F.DEFAULT_CONTEXT, mtp=True, kv="int8")
        self.assertAlmostEqual(bal, spill + FIT.MAIN_ENGINE_RAM_GIB["Balanced"] + FIT.OS_RESERVE_GIB, delta=0.5)

    def test_advise_on_main_says_it_and_the_memory_edge(self):
        adv = FIT.advise(16.0, 28.0, build="Balanced", backend="cuda", on_main=True, kv="int8")
        self.assertEqual(adv["mode"], "hybrid")
        self.assertAlmostEqual(adv["ram_need_gib"], FIT.main_ram_need_gib("Balanced", 16.0, None, vision=False, mtp=True, kv="int8"), delta=0.1)
        self.assertTrue(any("memory edge" in w for w in adv["warnings"]), adv["warnings"])           # the B70 box: 31.5 GB host, 1.8 GB free at the lowest
        roomy = FIT.advise(16.0, 64.0, build="Balanced", backend="cuda", on_main=True, kv="int8")
        self.assertFalse(any("memory edge" in w for w in roomy["warnings"]))
        short = FIT.advise(16.0, 16.0, build="Balanced", backend="cuda", on_main=True, kv="int8")
        self.assertEqual(short["mode"], "drive")

    def test_a_resident_tier_has_no_main_route_ram_warning(self):
        adv = FIT.advise(96.0, 32.0, build="Compact", backend="cuda", on_main=True, kv="int8")
        self.assertEqual(adv["mode"], "resident")
        self.assertFalse(any("memory edge" in w for w in adv["warnings"]))


class EngineDeclares(unittest.TestCase):
    def build(self, backend, shape, variant="", features=None):
        import package_engine
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            src.mkdir()
            (src / "strata").write_bytes(b"\x7fELF fake")
            (src / "strata-q4-lite").write_bytes(b"\x7fELF fake 2")
            folder = package_engine.build(src, backend, "9.9.9", "linux-x86_64", out, archs=("sm_86",) if backend != "cpu" else (), include=["strata-q4-lite"], variant=variant, shape=shape, features=features)
            return json.loads((folder / "engine-component.json").read_text(encoding="utf-8"))

    def test_a_q4_lite_package_on_cuda_declares_strata_on_main(self):
        with mock.patch.object(sys.modules["package_engine"] if "package_engine" in sys.modules else __import__("package_engine"), "_build_machine_runpaths", return_value=[]):
            m = self.build("cuda", "q4_lite")
        self.assertEqual(m["features"], ["strata_on_main", "strata_q4s_tier", "strata_spec_long_ctx"])   # + the page-locked tier word and --spec-long-ctx (CUDA only)
        self.assertEqual(m["shape"], "q4_lite")

    def test_other_packages_declare_nothing(self):
        import package_engine
        with mock.patch.object(package_engine, "_build_machine_runpaths", return_value=[]):
            self.assertNotIn("features", self.build("cuda", ""))                         # the Strata engine itself
            self.assertEqual(self.build("sycl", "q4_lite", variant="port")["features"], ["strata_on_main"])   # 0.2.30: the SYCL port package declares the main route too (its `strata` is the q4_lite engine with the Q4S route); build_sycl_port_* add strata_tiers
            self.assertEqual(self.build("cuda", "q4_lite", features=["x"])["features"], ["strata_on_main", "strata_q4s_tier", "strata_spec_long_ctx", "x"])

    def test_the_manifest_word_is_the_one_the_control_reads(self):
        import package_engine
        self.assertEqual(package_engine.MAIN_ROUTE_FEATURE, F.ENGINE_CAPABILITY_FLAGS["strata_on_main"])
        self.assertEqual(package_engine.Q4S_TIER_FEATURE, F.ENGINE_CAPABILITY_FLAGS["q4s_tier"])
        self.assertEqual(package_engine.SPEC_LONG_FEATURE, F.ENGINE_CAPABILITY_FLAGS["spec_long_ctx"])
        self.assertEqual(package_engine.Q4_LITE_SHAPE, F.SHAPE)


if __name__ == "__main__":
    unittest.main()
