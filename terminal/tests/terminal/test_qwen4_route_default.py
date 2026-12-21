"""The route of the Qwen4-35B-A3B .strata tiers: ONE ENGINE (owner decision 2026-12-14, end state of release 0.2.32).

On NVIDIA (cuda) and Intel Arc (sycl) every tier runs on the main `strata` engine, always: no fit rule, no RAM rule, no v2 / v3 rule, no picture rule, no several-requests rule, no engine-word rule, and
STRATA_QWEN4_ON_MAIN=0 cannot send a tier to a program that is not in the package any more.  A Mac converts the tier and runs `strata` (uses_metal_converter).  AMD (hip) too since 0.2.34 (owner 2026-12-16):
every card class, one request or several, and STRATA_QWEN4_ON_MAIN is retired (read nowhere).  (Until 0.2.31 the main route was chosen when the tier did not fit the card, the RAM covered it and the engine declared `strata_on_main`; the tests of that
rule are replaced by the ones below.)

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
    def main(self, build, backend, vram=None, ram=64.0, **kw):
        return F.uses_main_converter(build, backend, env={}, vram_gib=vram, ram_gib=ram, **kw)

    def test_every_tier_runs_on_the_main_route_on_nvidia_and_intel_whatever_the_card(self):
        with declares("strata_on_main"):
            for backend in ("cuda", "sycl"):
                for build in F.BUILDS:
                    for vram in (6.0, 12.0, 16.0, 24.0, 32.0, 48.0, 96.0):          # a card that spills and a card that fits: the same answer
                        self.assertTrue(self.main(build, backend, vram), (backend, build, vram))
                        self.assertEqual(F.program_for(build, backend, env={}, vram_gib=vram, ram_gib=64.0), F.GGUF_PROGRAM, (backend, build, vram))
                        self.assertFalse(F.uses_standalone_host(build, backend, env={}), (backend, build))

    def test_no_other_input_changes_it(self):
        """No fit, RAM, v2 file, picture, several-requests, card-read or engine-word carve-out is left (owner 2026-12-14)."""
        for words in ((), ("strata_tiers",), ("something_else",), ("strata_on_main",)):
            with declares(*words):
                self.assertTrue(self.main("Compact", "cuda", 12.0), words)             # an engine that does not declare the word: still the main route (the page says "needs a newer engine": tier_engine_ready)
        with declares("strata_on_main"):
            for backend in ("cuda", "sycl"):
                self.assertTrue(self.main("Compact", backend, 12.0, ram=8.0), backend)                                  # little RAM
                self.assertTrue(self.main("Compact", backend, 0.0), backend)                                            # an unknown card
                self.assertTrue(F.uses_main_converter("Compact", backend, env={}), backend)                             # nothing is known
                for build in ("Compact", "Balanced"):
                    self.assertTrue(self.main(build, backend, 12.0, model_bytes=V2[build]), (backend, build))            # an installed v2 file
                    self.assertTrue(self.main(build, backend, 24.0, model_bytes=V2[build]), (backend, build))
                for pictures in (None, True, False):
                    self.assertTrue(self.main("Compact", backend, 12.0, pictures=pictures), (backend, pictures))
                for n in (1, 2, 4, 8, 16):
                    self.assertTrue(self.main("Compact", backend, 12.0, parallel=n), (backend, n))                       # several requests at once
            with mock.patch.object(F, "route_vram_gib", return_value=None), mock.patch.object(F, "route_ram_gib", return_value=None):
                self.assertTrue(F.uses_main_converter("Compact", "cuda", env={}))
            self.assertTrue(F.main_route_default("Ultra", "cuda"))
            self.assertTrue(F.main_route_default("Ultra", "sycl"))
            self.assertTrue(F.qwen4_on_main_enabled({}, build="Balanced", backend="cuda"))
        with mock.patch("strata_control.shape_engine.installed", return_value=[]), mock.patch("strata_control.shape_engine.planned_package", return_value=None), \
                mock.patch("strata_control.feed_models.cached_feed", return_value=object()):                    # no engine and a kept feed that has none for this PC
            self.assertTrue(self.main("Compact", "cuda", 12.0))

    def test_the_retired_switch_cannot_send_a_tier_anywhere(self):
        with declares("strata_on_main"):
            for backend in ("cuda", "hip", "sycl"):
                self.assertTrue(F.uses_main_converter("Compact", backend, env=OFF, vram_gib=8.0, ram_gib=64.0), backend)
                self.assertTrue(F.uses_main_converter("Compact", backend, env=ON, vram_gib=96.0, ram_gib=64.0), backend)
                self.assertEqual(F.program_for("Compact", backend, env=OFF), F.GGUF_PROGRAM, backend)
                self.assertTrue(F.qwen4_on_main_enabled(OFF, build="Compact", backend=backend), backend)
            with mock.patch.dict("os.environ", {F.QWEN4_ON_MAIN_ENV: "0"}):
                for backend in ("cuda", "hip"):
                    self.assertTrue(F.uses_main_converter("Compact", backend), backend)
                    self.assertEqual(F.program_for("Ultra", backend), F.GGUF_PROGRAM, backend)
        self.assertFalse(hasattr(F, "qwen4_on_main_forced"))

    def test_a_saved_config_that_still_names_q4_lite_keeps_running_as_saved_until_it_moves(self):
        cfg = {"model_name": "qwen4-35b-a3b-compact", "exe": "component:strata-q4-lite/strata-q4-lite", "args": ["--model", "/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "/m/ple.gguf"]}
        for backend in ("cuda", "hip", "sycl"):
            env = F.saved_route_env({**cfg, "backend": backend})
            self.assertEqual(env[F.SAVED_Q4LITE_ENV], "1", backend)
            self.assertTrue(F.saved_q4lite(env))
            self.assertFalse(F.uses_main_converter("Compact", backend, env=env), backend)
            self.assertTrue(F.uses_standalone_host("Compact", backend, env=env), backend)
            self.assertEqual(F.program_for("Compact", backend, env=env), F.STRATA_PROGRAM, backend)
            self.assertTrue(F.uses_main_converter("Compact", backend, env={}), backend)                    # the move (and every fresh decision) ignores the marker: it asks without it
        # the person's own STRATA_QWEN4_ON_MAIN (retired) does not carry the marker and picks nothing
        self.assertFalse(F.saved_q4lite(OFF))
        for word in ("0", "1"):
            with mock.patch.dict("os.environ", {F.QWEN4_ON_MAIN_ENV: word}):
                for backend in ("cuda", "hip"):
                    self.assertTrue(F.saved_q4lite(F.saved_route_env({**cfg, "backend": backend})), (word, backend))     # a saved config is read as saved whatever the variable says
        self.assertIsNone(F.saved_route_env({**cfg, "backend": "metal"}))

    def test_every_amd_card_runs_on_main_and_a_mac_runs_strata(self):
        # 0.2.34 (owner 2026-12-16): no AMD card keeps strata-q4-lite (the 0.2.33 gated classes are in test_amd_one_0233.py)
        with declares("strata_on_main"), mock.patch.object(F, "_hip_archs_detected", return_value=["gfx906"]):
            for b in F.BUILDS:
                for vram in (8.0, 12.0, 24.0, 96.0):
                    self.assertTrue(self.main(b, "hip", vram), (b, vram))
                    self.assertEqual(F.program_for(b, "hip", env={}, vram_gib=vram, ram_gib=64.0), F.GGUF_PROGRAM, (b, vram))
                    self.assertFalse(F.uses_standalone_host(b, "hip", env={}))
                self.assertFalse(self.main(b, "metal", 12.0), b)                              # the Mac is not the main converter's: its own conversion, unchanged
            self.assertTrue(F.uses_metal_converter("Compact", "metal"))
            self.assertEqual(F.program_for("Compact", "metal", env={}), F.GGUF_PROGRAM)
            self.assertFalse(F.uses_standalone_host("Compact", "metal", env={}))
            self.assertTrue(F.main_route_default("Compact", "hip"))
        self.assertFalse(F.uses_main_converter("Compact", "metal", env=ON))
        self.assertFalse(F.uses_main_converter(F.GGUF_BUILD, "cuda", env=ON))
        self.assertFalse(F.uses_main_converter(F.GGUF_BUILD, "hip", env={}))

    def test_no_backend_has_a_q4_lite(self):
        self.assertEqual(F.Q4LITE_BACKENDS, ())
        self.assertEqual([b for b in F.BACKENDS if F.has_q4lite(b)], [])
        for backend in ("cuda", "hip", "sycl", "metal"):
            self.assertNotIn(F.STRATA_PROGRAM, F.PACKAGE_PROGRAMS[backend])
            self.assertFalse(F.package_has_program(F.STRATA_PROGRAM, backend))
            self.assertEqual(F.PROGRAM_BY_SOURCE_BACKEND[("strata", backend)], F.GGUF_PROGRAM, backend)
            for build in F.BUILDS:
                self.assertEqual(F.program_for(build, backend, env={}), F.GGUF_PROGRAM, (backend, build))

    def test_the_main_route_runs_several_requests_on_nvidia_and_amd(self):
        """ONE-ENG/PAR 2026-12-14: the main engine's slots measured at least as fast as strata-q4-lite --parallel N on an RTX 4090 (MAIN_PARALLEL_BACKENDS comment): N does not change the route.
        AMD (0.2.34): the choice moves from strata-q4-lite's --parallel to the main route's slots; its default stays one request (MAIN_PARALLEL_DEFAULT_ONE)."""
        self.assertEqual(F.MAIN_PARALLEL_BACKENDS, ("cuda", "hip"))
        self.assertEqual(F.MAIN_PARALLEL_DEFAULT_ONE, ("hip",))
        self.assertEqual(F.MAIN_PARALLEL_MAX, 8)
        with declares("strata_on_main"):
            for n in (1, 2, 3, 4, 8):
                for backend in ("cuda", "hip"):
                    self.assertTrue(self.main("Compact", backend, 12.0, parallel=n), (backend, n))
                    self.assertTrue(self.main("Compact", backend, 32.0, parallel=n), (backend, n))       # a tier that fits: the main route as with one request (one engine)
            self.assertTrue(self.main("Compact", "sycl", 12.0, parallel=4))                   # Intel: the route does not depend on it (no q4-lite to hand it to); the slot flags are withheld (INTEL_TIER_WITHHELD_FLAGS)
            with mock.patch.object(F, "route_vram_gib", return_value=12.0), mock.patch.object(F, "route_ram_gib", return_value=64.0):
                for backend in ("cuda", "hip"):
                    self.assertTrue(F.main_parallel_offered("Compact", backend, env={}), backend)
                    self.assertTrue(F.parallel_offered("Compact", backend, env={}), backend)       # the Parallel choice shows for a main-route tier
                    self.assertEqual(F.parallel_args(4, "Compact", backend, env={}), [], backend)  # never `--parallel N` of the standalone host: the server's generic path writes `--batch N`
                self.assertFalse(F.parallel_offered("Compact", "sycl", env={}))                    # ... not on Intel Arc: no slots measured there
                self.assertEqual(F.parallel_for("Compact", 12.0, 32768, False, backend="cuda", env={}), 1)          # a 12 GB card at 32K: the fitted number (here 1); a 24 GB card gets 8, the cap
                self.assertEqual(F.parallel_for("Compact", 24.0, 32768, False, backend="cuda", env={}), 8)
                self.assertEqual(F.parallel_for("Compact", 24.0, 32768, False, backend="hip", env={}), 1)           # AMD: one request unless the person asks


class IntelPicturesOnTheMainRoute(unittest.TestCase):
    """The Intel main route reads pictures with the CPU `strata-vision` of the SYCL package (branch oneeng-0232-syclvis, merged here; capability word `strata_vision`).  With no q4-lite left on Intel the route is
    main whatever the package holds; the reader decides only whether pictures are on (an older package: off).  tests/terminal/test_qwen4_sycl_main_pictures.py has the rest."""

    def test_the_tier_stays_on_the_main_route_and_pictures_follow_the_reader_of_the_package(self):
        with declares("strata_on_main", "strata_vision"):
            for build in F.BUILDS:
                for pictures in (None, True, False):
                    self.assertTrue(F.uses_main_converter(build, "sycl", env={}, pictures=pictures), (build, pictures))
            self.assertTrue(F.vision_ready("Compact", "sycl", env={}))                           # a package with the reader: pictures on, as on NVIDIA
            self.assertTrue(F.MAIN_ROUTE_PICTURES["sycl"])
            self.assertTrue(F.vision_ready("Compact", "cuda", env={}))
            self.assertTrue(F.mtp_ready("Compact", "sycl", env={}))                              # the draft layer is the main route's
            self.assertFalse(F.loop_ready("Compact", "sycl", env={}))                            # Loop: no row for sycl on the main route
        with declares("strata_on_main"):                                                          # an older package: the same route, pictures off (no q4-lite to read them)
            self.assertTrue(F.uses_main_converter("Compact", "sycl", env={}))
            self.assertFalse(F.vision_ready("Compact", "sycl", env={}))

    def test_the_update_hint_is_for_a_tier_left_on_q4_lite_only(self):
        with declares("strata_on_main"):
            self.assertIsNone(F.tier_update_hint("Compact", "sycl", 16.0))
            self.assertIsNone(F.tier_update_hint("Compact", "cuda", 16.0))
            self.assertIsNone(F.tier_update_hint("Compact", "hip", 16.0))                 # 0.2.34: every AMD tier's update goes to the main route, where v3 is not slower
            with mock.patch.object(F, "uses_main_converter", return_value=False):            # a saved config still on strata-q4-lite (the q4-lite fit numbers)
                self.assertEqual(F.tier_update_hint("Compact", "hip", 16.0), F.TIER_AMD_SLOWER_NOTE)


class EngineReady(unittest.TestCase):
    def test_a_tier_needs_the_main_route_word_on_every_backend_but_the_mac(self):
        with declares():
            for backend in ("cuda", "hip", "sycl"):
                self.assertFalse(F.tier_engine_ready("Compact", backend), backend)          # an older engine: "needs a newer engine"
        with declares("strata_on_main"):
            for backend in ("cuda", "hip", "sycl"):
                self.assertTrue(F.tier_engine_ready("Compact", backend), backend)
            self.assertIsNone(F.tier_engine_ready("Compact", "metal"))                   # a Mac runs the converted file on any Metal engine
            self.assertIsNone(F.tier_engine_ready(F.GGUF_BUILD, "cuda"))
        with mock.patch("strata_control.shape_engine.installed", return_value=[]):
            self.assertIsNone(F.tier_engine_ready("Compact", "cuda"))                    # no engine yet: the install fetches it
        with declares("strata_on_main"), mock.patch.object(F, "engine_has_program", return_value=False):
            self.assertTrue(F.tier_engine_ready("Compact", "hip"))                       # AMD no longer asks for the strata-q4-lite program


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


class FitHintsFollowTheRoute(unittest.TestCase):
    """Owner decision 2026-12-14 (AMD 2026-12-16): the Models-page hints (mode_of, advise, rows) use the main route's numbers on every backend but the Mac (its own pool rule)."""

    def test_cuda_hip_and_sycl_default_to_the_main_numbers(self):
        self.assertTrue(FIT.main_by_default(None) and FIT.main_by_default("cuda") and FIT.main_by_default("sycl") and FIT.main_by_default("hip"))
        self.assertFalse(FIT.main_by_default("metal"))
        for backend in ("cuda", "hip", "sycl"):
            for ram in (8.0, 16.0, 32.0, 64.0):
                for build in F.BUILDS:
                    self.assertEqual(FIT.mode_of(build, 12.0, ram, "Q4", backend=backend), FIT.mode_of(build, 12.0, ram, "Q4", backend=backend, on_main=True), (backend, build, ram))
            self.assertEqual(FIT.advise(16.0, 32.0, backend=backend)["download_gb"], FIT.advise(16.0, 32.0, backend=backend, on_main=True)["download_gb"])
        self.assertEqual(FIT.advise(16.0, 32.0, backend="hip")["download_gb"], FIT.advise(16.0, 32.0, backend="cuda")["download_gb"])          # AMD writes the converted dense GGUF too
        rows = FIT.rows(12.0, 32.0, backend="cuda")
        self.assertEqual([r["mode"] for r in rows], [FIT.mode_of(r["build"], 12.0, 32.0, r["ple"], backend="cuda", on_main=True) for r in rows])

    def test_the_amd_auto_plain_rule_is_per_class_on_the_main_route(self):
        """0.2.34: the AMD 'Auto plain' rule for a tier that spills (HIP_SPILL_PLAIN) is off for the RX 6000 class (measured on the main route: faster, the same answers) and for the
        RDNA3 class (RX 7900 XT Balanced: faster, golden equal to plain; owner 2026-12-17: quality is the gate), and stays for RDNA4 until measured
        (tests/terminal/test_qwen4_hip_spill_plain.py)."""
        self.assertTrue(FIT.HIP_SPILL_PLAIN)
        for archs in (["gfx1031"], ["gfx1100"], ["gfx1101"], ["gfx1102"], ["gfx1031", "gfx1100"]):
            self.assertIsNone(FIT.mtp_auto_off_build("Compact", 12.0, "hip", archs=archs), archs)
        for archs in (["gfx1201"], ["gfx1200"], ["gfx1100", "gfx1201"], []):
            self.assertEqual(FIT.mtp_auto_off_build("Compact", 12.0, "hip", archs=archs), FIT.HIP_SPILL_PLAIN_WHY, archs)
        self.assertIsNone(FIT.mtp_auto_off_build("Compact", 48.0, "hip", archs=["gfx1201"]))
        self.assertIsNone(FIT.mtp_auto_off_build("Compact", None, "hip", archs=["gfx1201"]))
        with mock.patch.object(FIT, "HIP_SPILL_PLAIN", False):
            self.assertIsNone(FIT.mtp_auto_off_build("Compact", 12.0, "hip", archs=["gfx1201"]))


class EngineDeclares(unittest.TestCase):
    def build(self, backend, shape, variant="", features=None, include=()):
        import package_engine
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            src.mkdir()
            (src / "strata").write_bytes(b"\x7fELF fake")
            (src / "strata-q4-lite").write_bytes(b"\x7fELF fake 2")
            folder = package_engine.build(src, backend, "9.9.9", "linux-x86_64", out, archs=("sm_86",) if backend != "cpu" else (), include=list(include), variant=variant, shape=shape, features=features)
            return json.loads((folder / "engine-component.json").read_text(encoding="utf-8"))

    def test_a_q4_lite_package_on_cuda_declares_strata_on_main(self):
        with mock.patch.object(sys.modules["package_engine"] if "package_engine" in sys.modules else __import__("package_engine"), "_build_machine_runpaths", return_value=[]):
            m = self.build("cuda", "q4_lite")
        self.assertEqual(m["features"], ["strata_on_main", "strata_q4s_tier", "strata_spec_long_ctx"])   # + the page-locked tier word and --spec-long-ctx (CUDA only)
        self.assertEqual(m["shape"], "q4_lite")
        self.assertNotIn("strata-q4-lite", [f["path"] for f in m["files"]])                                # one engine: the program is not packaged (it is not selected without --include)

    def test_other_packages_declare_nothing_they_did_not(self):
        import package_engine
        with mock.patch.object(package_engine, "_build_machine_runpaths", return_value=[]):
            self.assertNotIn("features", self.build("cuda", ""))                         # the Strata engine itself
            self.assertEqual(self.build("sycl", "q4_lite", variant="port")["features"], ["strata_on_main"])
            self.assertEqual(self.build("cuda", "q4_lite", features=["x"])["features"], ["strata_on_main", "strata_q4s_tier", "strata_spec_long_ctx", "x"])

    def test_no_package_may_carry_the_program(self):
        import package_engine
        with mock.patch.object(package_engine, "_build_machine_runpaths", return_value=[]):
            for backend in ("cuda", "sycl"):
                with self.assertRaises(SystemExit) as cm:
                    self.build(backend, "q4_lite", include=["strata-q4-lite"])
                self.assertIn("one engine", str(cm.exception))

    def test_the_manifest_word_is_the_one_the_control_reads(self):
        import package_engine
        self.assertEqual(package_engine.MAIN_ROUTE_FEATURE, F.ENGINE_CAPABILITY_FLAGS["strata_on_main"])
        self.assertEqual(package_engine.Q4S_TIER_FEATURE, F.ENGINE_CAPABILITY_FLAGS["q4s_tier"])
        self.assertEqual(package_engine.SPEC_LONG_FEATURE, F.ENGINE_CAPABILITY_FLAGS["spec_long_ctx"])
        self.assertEqual(package_engine.Q4_LITE_SHAPE, F.SHAPE)


if __name__ == "__main__":
    unittest.main()
