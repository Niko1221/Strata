"""Intel Arc: the .strata tiers (Compact / Balanced / Ultra) are an OPTION only when the installed SYCL strata-q4-lite DECLARES the capability (engine-component.json "features" holds "strata_tiers": only the engine
port that serves them will), the engine holds the strata-q4-lite program, and the PC runs Windows (this round).  Today's SYCL "strata-q4-lite" packages are the GGUF strata engine at the q4_lite shape (L32-SYCL: the
Intel .strata port has no --serve yet): a version gate would offer tiers that engine cannot run.  UD-Q4_K_XL stays the recommendation and comes first; Drafting, Loop and Read pictures are off for the tiers there
(STRATA_SYCL_READY: one table INT flips after the L32-SYCL gates); no slots and no RAM-reserve flag on Intel yet."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strata_control import qwen4_family as F, qwen4_fit  # noqa: E402

TIERS = tuple(F.BUILDS)
GGUFS = tuple(g for g in F.GGUF_BUILDS if g not in F.GSQ_BUILDS)
FLAG = F.ENGINE_CAPABILITY_FLAGS["sycl_tiers"]


def engine(declares=True, holds_program=True, windows=True, version="0.1.75"):
    """An installed SYCL q4_lite engine: does it declare the flag, hold strata-q4-lite, on Windows or not."""
    return (mock.patch.object(F, "installed_engine_version", lambda components=None: version),
            mock.patch.object(F, "engine_has_program", lambda components=None, program=F.STRATA_PROGRAM: holds_program),
            mock.patch.object(F, "engine_declares", lambda flag, components=None: bool(declares) and flag == FLAG),
            mock.patch.object(F, "sycl_tiers_platform", lambda: windows))


class Offer(unittest.TestCase):
    def offered(self, backend="sycl", **kw):
        a, b, c, d = engine(**kw)
        with a, b, c, d:
            return F.offered_builds(backend), F.default_build_for(backend)

    def test_the_flag_is_strata_tiers(self):
        self.assertEqual(FLAG, "strata_tiers")

    def test_no_flag_means_no_tiers_whatever_the_version(self):
        for version in ("0.1.73", "0.1.74", "0.1.75", "0.1.75.1", "0.2.0", None):
            offered, default = self.offered(declares=False, version=version)
            self.assertEqual(offered, GGUFS, version)                          # a version alone does not offer tiers the engine cannot run
            self.assertEqual(default, "UD-Q4_K_XL", version)

    def test_the_flag_without_the_program_or_off_windows_offers_nothing_new(self):
        self.assertEqual(self.offered(declares=True, holds_program=False)[0], GGUFS)       # the engine must actually hold the serving program
        for version in ("0.1.75", "0.2.0"):
            offered, default = self.offered(declares=True, windows=False, version=version)  # Linux Intel: UD only this round
            self.assertEqual(offered, GGUFS, version)
            self.assertEqual(default, "UD-Q4_K_XL", version)

    def test_flag_program_and_windows_offer_the_tiers_after_the_ud_builds_and_ud_stays_the_default(self):
        offered, default = self.offered(declares=True)
        self.assertEqual(offered, GGUFS + TIERS)                               # UD first, the tiers as options
        self.assertEqual(default, "UD-Q4_K_XL")                                # recommend, never force

    def test_other_backends_keep_their_order_and_default(self):
        for backend in ("cuda", "hip"):
            for kw in ({"declares": True}, {"declares": False}):
                offered, default = self.offered(backend=backend, **kw)
                self.assertEqual(offered, TIERS + GGUFS, (backend, kw))
                self.assertEqual(default, "Compact", (backend, kw))


class Declaration(unittest.TestCase):
    """engine_declares reads the installed engine's manifest ("features": a list or a {word: 1} object)."""

    def declares(self, raw, installed=True):
        have = [SimpleNamespace(raw=raw, version="0.1.75")] if installed else []
        with mock.patch("strata_control.shape_engine.installed", lambda shape, components=None: have):
            return F.engine_declares(FLAG)

    def test_list_and_object_forms(self):
        self.assertTrue(self.declares({"features": ["strata_tiers"]}))
        self.assertTrue(self.declares({"features": {"strata_tiers": 1}}))
        self.assertTrue(self.declares({"features": ["x", "strata_tiers"]}))

    def test_absent_empty_zero_or_other_flags_do_not_declare(self):
        for raw in ({}, {"features": []}, {"features": {"strata_tiers": 0}}, {"features": ["other"]}, {"features": None}, {"notes": "strata_tiers"}):
            self.assertFalse(self.declares(raw), raw)
        self.assertFalse(self.declares({"features": ["strata_tiers"]}, installed=False))    # no engine installed

    def test_a_broken_manifest_never_raises(self):
        with mock.patch("strata_control.shape_engine.installed", side_effect=RuntimeError("x")):
            self.assertFalse(F.engine_declares(FLAG))


class Recommendation(unittest.TestCase):
    def test_the_rule_never_recommends_a_tier_on_intel(self):
        rows = qwen4_fit.rows(16.0, 32.0, backend="sycl")
        self.assertTrue(rows)
        self.assertFalse([r for r in rows if r["recommended"]], "no tier is recommended on Intel")
        self.assertTrue([r for r in qwen4_fit.rows(16.0, 32.0, backend="cuda") if r["recommended"]], "other backends keep theirs")
        adv = qwen4_fit.advise(16.0, 32.0, backend="sycl", build="Compact")
        self.assertEqual(adv["recommended"]["build"], "UD-Q4_K_XL")
        self.assertEqual(adv["build"], "Compact")                              # the person's choice is respected
        adv = qwen4_fit.advise(16.0, 32.0, backend="cuda")
        self.assertIn(adv["recommended"]["build"], TIERS)


class Features(unittest.TestCase):
    def test_a_tier_on_intel_has_no_drafting_loop_or_pictures(self):
        for build in TIERS:
            self.assertFalse(F.mtp_ready(build, "sycl"), build)
            self.assertFalse(F.vision_ready(build, "sycl"), build)
            self.assertFalse(F.loop_ready(build, "sycl"), build)
        self.assertEqual(F.STRATA_SYCL_READY, {"mtp": False, "vision": False, "loop": False})

    def test_the_table_is_the_switch_and_nothing_else_changes(self):
        with mock.patch.dict(F.STRATA_SYCL_READY, {"mtp": True, "vision": True, "loop": True}):
            for build in TIERS:
                self.assertTrue(F.mtp_ready(build, "sycl") and F.vision_ready(build, "sycl") and F.loop_ready(build, "sycl"), build)
        for build in TIERS:                                                     # cuda / hip / metal untouched
            self.assertTrue(F.mtp_ready(build, "cuda"), build)
            self.assertTrue(F.loop_ready(build, "cuda"), build)
            self.assertTrue(F.mtp_ready(build, "metal") and F.vision_ready(build, "metal"), build)
        self.assertTrue(F.mtp_ready("UD-Q4_K_XL", "sycl"))                      # the UD build on Intel: as before
        self.assertTrue(F.vision_ready("UD-Q4_K_XL", "sycl"))

    def test_no_slots_and_no_ram_reserve_flag_on_intel_even_with_a_new_engine(self):
        a, b, c, d = engine()
        with a, b, c, d:
            for build in TIERS:
                self.assertFalse(F.parallel_offered(build, "sycl"), build)
                self.assertEqual(F.parallel_args(8, build, "sycl"), [])
                self.assertEqual(F.ram_reserve_args(build, "sycl", 4096), [])
                self.assertEqual(F.parallel_args(8, build, "cuda"), ["--parallel", "8"])          # the other backends are as before
                self.assertEqual(F.ram_reserve_args(build, "cuda", 4096), ["--ram-reserve-mib", "4096"])

    def test_the_start_of_an_intel_tier_withholds_every_flag_the_port_lacks(self):
        """L32-SYCL (B70): the Intel .strata port has no --parallel / --kv / --ram-reserve-mib / --vram-reserve (an unknown option ends the start).  Whatever wrote them, they are not sent; Loop, the draft layer
        and the picture reader are off there, so their flags go too; the model, PLE file, context and device stay."""
        from serve import qwen4_kind as K
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            loop, mtp, vis = (Path(d) / n for n in ("Loop.safetensors", "MTP.strata", "Vision.strata"))
            for f in (loop, mtp, vis):
                f.write_bytes(b"x")
            base = F.engine_args("D:/m/Qwen4-35B-A3B-Compact.strata", ple="D:/m/ple.gguf", ctx=131072, device=0, kv="int8", backend="sycl")
            self.assertNotIn("--kv", base)                                        # setup never writes --kv for a tier on sycl
            self.assertIn("--kv", F.engine_args("D:/m/Qwen4-35B-A3B-Compact.strata", ple="D:/m/ple.gguf", ctx=131072, device=0, kv="int8", backend="cuda"))
            for loop_on in (False, True):
                for mode in ("auto", "off"):
                    cfg = {"model_name": F.model_key("Compact"), "backend": "sycl",
                           "args": [*base, "--parallel", "8", "--batch", "4", "--ram-reserve-mib", "4096", "--vram-reserve", "2048", "--kv", "q4_0", "--vision", str(vis)],
                           F.MTP_MODE_KEY: mode, **({F.MTP_CONFIG_KEY: str(mtp)} if mode == "auto" else {}), **({F.LOOP_CONFIG_KEY: str(loop)} if loop_on else {})}
                    out = K.strata_engine_args(cfg, announce=False)
                    for flag in (*F.INTEL_TIER_WITHHELD_FLAGS, "--mtp", "--spec", "--vision", "--loop", "--loop-adapter", "--loop-file"):
                        self.assertNotIn(flag, out, (loop_on, mode, flag))
                    self.assertEqual(out, ["--model", "D:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "D:/m/ple.gguf", "--max-ctx", "131072", "--device", "0"])
            cuda = {"model_name": F.model_key("Compact"), "backend": "cuda", "args": [*F.engine_args("D:/m/Qwen4-35B-A3B-Compact.strata", ple="D:/m/ple.gguf", ctx=131072, device=0, kv="int8", backend="cuda"), "--ram-reserve-mib", "4096"]}
            a, b, c, e = engine()
            with a, b, c, e:
                self.assertIn("--kv", K.strata_engine_args(cuda, announce=False))        # NVIDIA is as before

    def test_the_plain_note(self):
        self.assertEqual(F.INTEL_TIER_NOTE, "Slower prompt reading on Intel for now.")
        self.assertTrue(F.sycl_tier("Compact", "sycl"))
        self.assertFalse(F.sycl_tier("UD-Q4_K_XL", "sycl"))
        self.assertFalse(F.sycl_tier("Compact", "cuda"))


if __name__ == "__main__":
    unittest.main()
