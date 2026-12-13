"""The K/V cache format of Qwen4-35B-A3B on both engines (Q4-KV's final data, merged into int-0226 as f-0226-q4-kv 9ac2b10705 and its crash fix f-0226-q4-kvfix e79432dd9c; tables in phaseA-tests/qwen4/KV-FORMATS.md).

What these tests pin:
  * one readiness table, KV_READY per (source, format): every format is ready on both sources (`--kv fp16|int8|fp8|k8v4|q4_0` on `strata` and on `strata-q4-lite`, whose crash on the four non-fp16 formats is fixed).
    The choices, the default (int8 on both sources; fp16 where int8 is off), the `--kv X` of the argv and serve's flag gate all follow it, both ways: the tests run today's table and the table with entries turned off
    (an engine package from before the fix is turned off the same way);
  * a Mac: the Metal window stores K/V as int8 only and ignores --kv, for both sources: int8 is the only choice, no --kv is written or passed, the memory term is the int8 bytes, one plain line says so;
  * the automatic step-down when the chosen context does not fit: int8 -> k8v4 -> q4_0, never fp8, never fp16, never over a format the person named; used by advise, rows, setup, the catalog row and the launcher;
  * the engines' own default without --kv is fp16, so Strata passes `--kv`: int8 for both sources, and a word that is not ready becomes the default.
"""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import setup  # noqa: E402
from serve import qwen4_kind  # noqa: E402
from strata_cli.launch import runner as R  # noqa: E402
from strata_cli.launch import settings as S  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402
from strata_control import qwen4_fit as QF  # noqa: E402

STRATA_LACKS_KV = {("strata", k): False for k in ("int8", "k8v4", "q4_0", "fp8")}              # an engine package from before the fix: the host takes only its own fp16
NO_FP8 = {("gguf", "fp8"): False, ("strata", "fp8"): False}
BUILDS = ("Compact", "Balanced", "Ultra")
GGUF = F.GGUF_BUILD
FAM = F.FAMILY
FIVE = ["int8", "fp16", "k8v4", "fp8", "q4_0"]
FOUR = ["int8", "fp16", "k8v4", "q4_0"]


def value(args, flag):
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


class Table(unittest.TestCase):
    def test_the_table_today(self):
        self.assertEqual(F.KV_READY, {("gguf", "fp16"): True, ("gguf", "int8"): True, ("gguf", "k8v4"): True, ("gguf", "q4_0"): True, ("gguf", "fp8"): True,
                                      ("strata", "fp16"): True, ("strata", "int8"): True, ("strata", "k8v4"): True, ("strata", "q4_0"): True, ("strata", "fp8"): True})
        for src in ("gguf", "strata"):
            self.assertEqual(F.KV_CHOICES[src], FIVE, src)                                             # the choices of both engines are the same five
            self.assertEqual(F.KV_DEFAULT[src], "int8", src)                                           # int8 on every VRAM class on both paths
            self.assertTrue(all((src, k) in F.KV_READY for k in F.KV_CHOICES[src]), "every format has its own readiness entry")

    def test_the_bytes_per_token_are_the_measured_ones(self):
        self.assertEqual(QF.KV_BYTES_PER_TOKEN, {"fp16": 20_480, "int8": 10_560, "fp8": 10_560, "k8v4": 8_160, "q4_0": 5_760})

    def test_defaults_and_choices_with_everything_ready(self):
        self.assertTrue(F.strata_kv_flag_ready())
        for b in BUILDS + (GGUF,):
            self.assertEqual(F.kv_default(b), "int8", b)                                               # int8 on both engines
            self.assertEqual(F.kv_choices(b), FIVE, b)                                                 # no backend means cuda: fp8 is offered
            self.assertEqual(F.kv_choices(b, "cuda"), FIVE, b)
            self.assertEqual(F.kv_choices(b, "hip"), FOUR, b)                                          # fp8: NVIDIA first
            self.assertEqual(F.kv_word("fp8", b, "cuda"), ("fp8", None))
            self.assertEqual(F.kv_word("q4_0", b), ("q4_0", None))
            self.assertEqual(F.kv_word("fp16", b), ("fp16", None))                                     # fp16 only when asked
            self.assertEqual(F.kv_word(None, b), ("int8", None))
        kv, note = F.kv_word("fp8", "Compact", "hip")
        self.assertEqual(kv, "int8")
        self.assertIn("does not take that K/V format yet", note)
        kv, note = F.kv_word("k8v8", GGUF)
        self.assertEqual(kv, "int8")
        self.assertIn("is not a K/V format of this build", note)

    def test_defaults_and_choices_when_the_strata_formats_are_off(self):
        with mock.patch.dict(F.KV_READY, STRATA_LACKS_KV):
            self.assertFalse(F.strata_kv_flag_ready())
            for b in BUILDS:
                self.assertEqual(F.kv_default(b), "fp16", b)                                           # int8 is off: the engine's own fp16
                self.assertEqual(F.kv_choices(b), ["fp16"], b)
            self.assertEqual(F.kv_default(GGUF), "int8")
            self.assertEqual(F.kv_choices(GGUF), FIVE)                                                 # the GGUF source is its own entries
            kv, note = F.kv_word("q4_0", "Compact")
            self.assertEqual(kv, "fp16")
            self.assertIn("does not take that K/V format yet", note)

    def test_fp8_off_on_both_engines(self):
        with mock.patch.dict(F.KV_READY, NO_FP8):
            for b in BUILDS + (GGUF,):
                self.assertEqual(F.kv_choices(b, "cuda"), FOUR, b)
                self.assertEqual(F.kv_word("fp8", b, "cuda")[0], "int8", b)

    def test_a_default_that_is_off_is_fp16(self):
        with mock.patch.dict(F.KV_READY, {("strata", "int8"): False}):
            self.assertEqual(F.kv_default("Compact"), "fp16")
            self.assertTrue(F.strata_kv_flag_ready())                                                  # k8v4 / q4_0 / fp8 are still ready: the flag exists
        with mock.patch.dict(F.KV_READY, {("gguf", "int8"): False}):
            self.assertEqual(F.kv_default(GGUF), "fp16")
            self.assertEqual(F.kv_default("Compact"), "int8")

    def test_the_quality_words(self):
        self.assertEqual(F.KV_WORDS["int8"], "same quality as fp16, faster prompt reading")
        self.assertEqual(F.KV_WORDS["k8v4"], "less memory for long context")
        self.assertEqual(F.KV_WORDS["q4_0"], "less memory for long context")
        self.assertEqual(F.KV_WORDS["fp16"], "the reference, most memory")
        self.assertEqual(F.KV_WORDS["fp8"], "like int8, slightly less exact; NVIDIA first")


class Mac(unittest.TestCase):
    """The Metal window stores K/V as int8 only and ignores --kv (Q4-METAL): both sources offer int8 alone on a Mac, whatever the other engines' readiness, and nobody writes or passes the flag there."""

    NOTE = "On a Mac the context memory is int8 (the only format the Mac engine has)."
    GGUF_CFG = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "backend": "metal", "port": 8095,
                "args": ["--native", "C:/m/trunk40.gguf", "--max-context", "65536", "--kv", "k8v4"]}
    STRATA_CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact", "backend": "metal", "port": 8095,
                  "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/P.gguf", "--max-ctx", "65536", "--kv", "fp16"]}

    def test_the_table(self):
        self.assertEqual(F.KV_BACKEND_CHOICES, {"metal": ["int8"]})
        self.assertEqual(F.KV_BACKEND_NOTES["metal"], self.NOTE)
        self.assertFalse(F.kv_flag_wanted("metal"))
        self.assertFalse(F.kv_flag_wanted("Metal"))
        for be in (None, "cuda", "hip", "sycl", ""):
            self.assertTrue(F.kv_flag_wanted(be), be)

    def test_a_mac_offers_int8_only_on_both_sources_whatever_the_table_says(self):
        for patch in ({}, STRATA_LACKS_KV, {("strata", "int8"): False, ("gguf", "int8"): False}):
            with mock.patch.dict(F.KV_READY, patch):
                for b in BUILDS + (GGUF,):
                    self.assertEqual(F.kv_choices(b, "metal"), ["int8"], (b, patch))
                    self.assertEqual(F.kv_word(None, b, "metal"), ("int8", None), b)                   # the memory term is the int8 bytes
                    self.assertEqual(F.kv_word("int8", b, "metal"), ("int8", None), b)
                    for word in ("fp16", "fp8", "k8v4", "q4_0"):
                        self.assertEqual(F.kv_word(word, b, "metal"), ("int8", self.NOTE), (b, word))

    def test_cuda_and_hip_are_what_they_were(self):
        for b in BUILDS + (GGUF,):
            self.assertEqual(F.kv_choices(b, "cuda"), FIVE, b)
            self.assertEqual(F.kv_choices(b, "hip"), FOUR, b)

    def test_nothing_writes_or_passes_kv_on_a_mac(self):
        for patch in ({}, STRATA_LACKS_KV):
            with mock.patch.dict(F.KV_READY, patch):
                for kv in (None, "int8", "k8v4"):
                    self.assertNotIn("--kv", F.gguf_engine_args("/t/trunk", "/t/s2", kv=kv, backend="metal"))
                    self.assertNotIn("--kv", F.engine_args("/m/Qwen4-35B-A3B-Compact.strata", ple="/m/P.gguf", ctx=8192, kv=kv, backend="metal"))
                    self.assertNotIn("--kv", setup.qwen4_engine_args("C:/m/Qwen4-35B-A3B-Balanced.strata", "C:/m/P.gguf", None, None, 65536, kv=kv, backend="metal"))
                self.assertEqual(F.strata_kv_args("int8", "Compact", "metal"), [])
        for be in ("cuda", "hip", None):                                                             # cuda / hip: the flag as before, on both engines
            self.assertEqual(value(F.gguf_engine_args("/t/trunk", "/t/s2", kv="k8v4", backend=be), "--kv"), "k8v4", be)
            self.assertEqual(value(F.engine_args("/m/Qwen4-35B-A3B-Compact.strata", ple="/m/P.gguf", kv="k8v4", backend=be), "--kv"), "k8v4", be)

    def test_serve_leaves_a_stale_kv_out_quietly_on_a_mac(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            args = qwen4_kind.strata_engine_args(self.STRATA_CFG, None)
            self.assertNotIn("--kv", args)
            self.assertEqual(value(qwen4_kind.strata_engine_args({**self.STRATA_CFG, "backend": "cuda"}, None), "--kv"), "fp16")
        self.assertNotIn("--kv", out.getvalue(), "a Mac config with an old --kv is not a complaint")
        self.assertEqual(value(args, "--max-ctx"), "65536")

    def test_the_launcher_writes_no_kv_on_a_mac(self):
        for patch in ({}, STRATA_LACKS_KV):
            with mock.patch.dict(F.KV_READY, patch):
                for cfg in (self.GGUF_CFG, self.STRATA_CFG):
                    for kw in ({}, {"kv": "q4_0"}, {"kv": "int8"}):
                        self.assertNotIn("--kv", R.apply_choices(cfg, S.LaunchSettings(family=FAM, **kw))["args"], (cfg["backend"], kw))      # an old one is removed too
        cuda = {**self.GGUF_CFG, "backend": "cuda"}
        self.assertEqual(value(R.apply_choices(cuda, S.LaunchSettings(family=FAM))["args"], "--kv"), "k8v4")

    def test_the_memory_term_is_int8_and_nothing_steps(self):
        with mock.patch.object(QF, "strata_below_floor", return_value=False):
            tight = next(v / 4 for v in range(16, 193) if QF.kv_step_down("Compact", 262144, v / 4, 20.0)[1])                    # a card where cuda would step down
            mac = QF.advise(tight, 20.0, ctx=262144, build="Compact", mtp=False, kv=F.kv_word(None, "Compact", "metal")[0], kv_auto=True, backend="metal")
            self.assertEqual((mac["kv"], mac["kv_stepped"]), ("int8", False))
            self.assertAlmostEqual(mac["vram_need_gib"], QF.vram_need_gib("Compact", 262144, kv="int8"), places=2)
            cuda = QF.advise(tight, 20.0, ctx=262144, build="Compact", mtp=False, kv="int8", kv_auto=True, backend="cuda")
            self.assertTrue(cuda["kv_stepped"])
        self.assertEqual(QF.kv_step_down(GGUF, 262144, 13.0, 30.0, ready=F.kv_choices(GGUF, "metal")), ("int8", False))

    def test_the_gguf_check_says_the_mac_line(self):
        notices = S._check_qwen4_gguf(S.LaunchSettings(family=FAM, model=GGUF, kv="q4_0"), vram_gb=16.0, ram_gb=32.0, unified=True, vendor="apple", cards=[])
        self.assertTrue(any(n.text == self.NOTE for n in notices))
        plain = S._check_qwen4_gguf(S.LaunchSettings(family=FAM, model=GGUF, kv="q4_0"), vram_gb=24.0, ram_gb=64.0, unified=False, vendor="nvidia", cards=[])
        self.assertFalse(any(n.text == self.NOTE for n in plain))


class Argv(unittest.TestCase):
    """The engines' own default without --kv is fp16: Strata passes --kv, on both."""

    def test_the_gguf_argv_always_carries_a_ready_format(self):
        for kv, want in ((None, "int8"), ("int8", "int8"), ("fp16", "fp16"), ("k8v4", "k8v4"), ("q4_0", "q4_0"), ("fp8", "fp8"), ("k8v8", "int8")):
            args = F.gguf_engine_args("/t/trunk", "/t/s2", kv=kv)
            self.assertEqual(args.count("--kv"), 1)
            self.assertEqual(value(args, "--kv"), want, kv)
        with mock.patch.dict(F.KV_READY, NO_FP8):
            self.assertEqual(value(F.gguf_engine_args("/t/trunk", "/t/s2", kv="fp8"), "--kv"), "int8")       # fp8 off: never forwarded

    def test_the_strata_argv_always_has_kv(self):
        model = "/m/Qwen4-35B-A3B-Compact.strata"
        args = F.engine_args(model, ple="/m/P.gguf", ctx=8192)
        self.assertEqual(value(args, "--kv"), "int8")                                                  # nothing named: int8 (the engine's own would be fp16)
        self.assertEqual(args.count("--kv"), 1)
        for kv in ("fp16", "k8v4", "q4_0", "fp8", "int8"):
            self.assertEqual(value(F.engine_args("/m/Qwen4-35B-A3B-Ultra.strata", ple="/m/P.gguf", ctx=8192, kv=kv), "--kv"), kv)
        self.assertEqual(value(F.engine_args(model, ple="/m/P.gguf", ctx=8192, kv="k8v8"), "--kv"), "int8")
        self.assertEqual(F.strata_kv_args("k8v4", "Balanced"), ["--kv", "k8v4"])
        self.assertEqual(F.strata_kv_args(None, "Balanced"), ["--kv", "int8"])
        self.assertEqual(value(setup.qwen4_engine_args("C:/m/Qwen4-35B-A3B-Balanced.strata", "C:/m/P.gguf", None, None, 65536, kv="k8v4"), "--kv"), "k8v4")
        self.assertEqual(value(setup.qwen4_engine_args("C:/m/Qwen4-35B-A3B-Balanced.strata", "C:/m/P.gguf", None, None, 65536), "--kv"), "int8")      # the engine's own default is fp16: Strata passes int8
        with mock.patch.dict(F.KV_READY, NO_FP8):
            self.assertEqual(value(F.engine_args(model, ple="/m/P.gguf", ctx=8192, kv="fp8"), "--kv"), "int8")      # fp8 off: never forwarded

    def test_the_strata_argv_has_no_kv_for_a_host_that_lacks_it(self):
        with mock.patch.dict(F.KV_READY, STRATA_LACKS_KV):
            for kv in (None, "int8", "fp16"):
                self.assertNotIn("--kv", F.engine_args("/m/Qwen4-35B-A3B-Compact.strata", ple="/m/P.gguf", ctx=8192, kv=kv))
            self.assertEqual(F.strata_kv_args("int8", "Compact"), [])
            self.assertNotIn("--kv", setup.qwen4_engine_args("C:/m/Qwen4-35B-A3B-Balanced.strata", "C:/m/P.gguf", None, None, 65536, kv="int8"))

    def test_setup_writes_the_gguf_format(self):
        gguf = F.gguf_engine_args("C:/m/trunk40.gguf", "C:/m/s2.gguf", ctx=65536)
        self.assertEqual(value(gguf, "--kv"), "int8")

    def test_serve_passes_kv_to_the_standalone_host(self):
        cfg = {"exe": F.exe_reference("Compact"), "arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact",
               "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/P.gguf", "--max-ctx", "8192", "--kv", "int8"]}
        with contextlib.redirect_stdout(io.StringIO()):
            args = qwen4_kind.strata_engine_args(cfg, None)
            self.assertEqual(value(args, "--kv"), "int8")
            self.assertEqual(value(args, "--max-ctx"), "8192")
            for word, want in (("q4_0", "q4_0"), ("k8v4", "k8v4"), ("fp8", "fp8"), ("fp16", "fp16"), ("k8v8", "int8")):
                odd = {**cfg, "args": cfg["args"][:-1] + [word]}
                self.assertEqual(value(qwen4_kind.strata_engine_args(odd, None), "--kv"), want, word)     # a word the host does not take: the default
        out = io.StringIO()
        with mock.patch.dict(F.KV_READY, STRATA_LACKS_KV), contextlib.redirect_stdout(out):
            args = qwen4_kind.strata_engine_args(cfg, None)
        self.assertNotIn("--kv", args, "an engine package without the fix: the formats are switched off")
        self.assertIn("--kv", out.getvalue())                                                           # said once, never passed
        self.assertEqual(value(args, "--max-ctx"), "8192")

    def test_the_serve_table_names_the_flag(self):
        self.assertEqual(F.STRATA_SERVE_FLAGS["--kv"], 1)
        self.assertIn("--kv", F.STRATA_SERVE_GATED)
        self.assertNotIn("--kv", F.STRATA_SERVE_IGNORED)


class StepDown(unittest.TestCase):
    """int8 -> k8v4 -> q4_0 while the context does not fit; fp8 never; fp16 only on request; the person's word is kept."""

    def setUp(self):
        patcher = mock.patch.object(QF, "strata_below_floor", return_value=False)                       # the memory rule only: the floor of the standalone host is its own line
        patcher.start()
        self.addCleanup(patcher.stop)

    def sweep(self, build, ram, ctx, **kw):
        """kv_step_down over cards from 4 to 48 GiB: [(vram, format, stepped)]."""
        return [(v / 4, *QF.kv_step_down(build, ctx, v / 4, ram, kv="int8", ready=FIVE, **kw)) for v in range(16, 193)]

    def test_the_order_is_one_list(self):
        self.assertEqual(QF.KV_STEP_ORDER, ("int8", "k8v4", "q4_0"))
        self.assertNotIn("fp8", QF.KV_STEP_ORDER)
        self.assertNotIn("fp16", QF.KV_STEP_ORDER)

    def check_order(self, rows):
        formats = [r[1] for r in rows]
        runs = [formats[0]] + [f for prev, f in zip(formats, formats[1:]) if f != prev]
        if runs[:2] == ["int8", "q4_0"]:                       # a card with too little memory for anything: the wanted one stays (the .strata builds on NVIDIA stream from RAM and the drive: no such card in the sweep)
            runs = runs[1:]
        self.assertEqual(runs, ["q4_0", "k8v4", "int8"], "from a small card to a roomy one: q4_0, k8v4, int8")
        for vram, kv, stepped in rows:
            self.assertEqual(stepped, kv in ("k8v4", "q4_0"), (vram, kv))
            self.assertNotIn(kv, ("fp8", "fp16"), "never automatic")

    def test_strata_builds_step_down_in_order(self):
        for build, ram in (("Compact", 20.0), ("Balanced", 28.0)):
            with self.subTest(build=build):
                self.check_order(self.sweep(build, ram, 262144, unified=False))

    def test_the_gguf_build_steps_down_int8_to_q4_0_and_skips_k8v4(self):
        """Q4-KV: on the GGUF engine k8v4 decodes at 25.8 tok/s at 128K with the streamed K/V (58-64 for the others), so its step-down is int8 -> q4_0; the .strata builds keep int8 -> k8v4 -> q4_0."""
        self.assertEqual(QF.KV_STEP_ORDER_GGUF, ("int8", "q4_0"))
        self.assertEqual(QF.KV_STEP_ORDER, ("int8", "k8v4", "q4_0"))
        for build in F.GGUF_BUILDS:
            self.assertEqual(QF.kv_step_order(build), ("int8", "q4_0"), build)
        for build in F.BUILDS:
            self.assertEqual(QF.kv_step_order(build), ("int8", "k8v4", "q4_0"), build)
        with mock.patch.object(QF, "kv_fits", side_effect=lambda build, ctx, v, r, word, **kw: word == "q4_0"):
            self.assertEqual(QF.kv_step_down(GGUF, 262144, 12.0, 30.0, kv="int8", ready=FIVE), ("q4_0", True))
        with mock.patch.object(QF, "kv_fits", side_effect=lambda build, ctx, v, r, word, **kw: word in ("k8v4", "q4_0")):
            self.assertEqual(QF.kv_step_down(GGUF, 262144, 12.0, 30.0, kv="int8", ready=FIVE), ("q4_0", True), "k8v4 would fit but is skipped on a GGUF build")
            self.assertEqual(QF.kv_step_down("Compact", 262144, 12.0, 30.0, kv="int8", ready=FIVE), ("k8v4", True), "a .strata build takes k8v4 first")
        self.assertEqual(QF.kv_step_down(GGUF, 262144, 12.0, 30.0, kv="k8v4", chosen=True, ready=FIVE), ("k8v4", False), "k8v4 stays pickable")
        rows = self.sweep(GGUF, 30.0, 262144, mtp=True)
        self.assertNotIn("k8v4", [r[1] for r in rows])
        self.assertEqual({r[1] for r in rows} - {"int8", "q4_0"}, set())
        for vram, kv, stepped in rows:
            self.assertEqual(stepped, kv == "q4_0", (vram, kv))

    def test_a_context_that_fits_keeps_the_default(self):
        self.assertEqual(QF.kv_step_down("Balanced", 32768, 24.0, 64.0, kv="int8", ready=FIVE), ("int8", False))
        self.assertEqual(QF.kv_step_down(GGUF, 131072, 24.0, 64.0, kv="int8", ready=FIVE), ("int8", False))
        self.assertEqual(QF.kv_step_down("Balanced", 32768, 24.0, 64.0), ("int8", False))              # nothing named: the build's default, int8 on both

    def test_nothing_fits_keeps_the_wanted_format(self):
        self.assertEqual(QF.kv_step_down("Ultra", 262144, 4.0, 8.0, kv="int8", ready=FIVE), ("int8", False))     # a smaller cache cannot save a build that is too big

    def test_the_persons_word_is_never_changed(self):
        for kv in FIVE:
            self.assertEqual(QF.kv_step_down("Compact", 262144, 8.0, 12.0, kv=kv, chosen=True, ready=FIVE), (kv, False), kv)

    def test_fp8_and_fp16_wanted_are_not_stepped(self):
        for kv in ("fp16", "fp8"):
            self.assertEqual(QF.kv_step_down("Compact", 262144, 8.0, 12.0, kv=kv, ready=FIVE), (kv, False), kv)

    def test_a_format_the_engine_does_not_take_is_skipped(self):
        rows = [QF.kv_step_down("Compact", 262144, v / 4, 20.0, kv="int8", ready=["int8", "fp16", "q4_0"]) for v in range(16, 193)]       # k8v4 not ready
        self.assertNotIn("k8v4", [r[0] for r in rows])
        self.assertIn("q4_0", [r[0] for r in rows])

    def test_the_default_ready_list_is_the_engines(self):
        for build in ("Compact", GGUF):
            results = [QF.kv_step_down(build, 262144, v / 4, 30.0 if build == GGUF else 20.0) for v in range(16, 193)]
            self.assertTrue(any(stepped for _, stepped in results), build)
            self.assertTrue(all(kv in ("int8", "k8v4", "q4_0") for kv, _ in results), f"{build}: never fp8, never fp16")
        with mock.patch.dict(F.KV_READY, STRATA_LACKS_KV):
            self.assertEqual(QF.kv_step_down("Compact", 262144, 11.0, 20.0), ("fp16", False))             # a host without the formats: only fp16, and fp16 is never stepped
        with mock.patch.dict(F.KV_READY, {("gguf", "k8v4"): False, ("gguf", "q4_0"): False}):
            self.assertEqual(QF.kv_step_down(GGUF, 262144, 13.0, 30.0), ("int8", False))               # nothing smaller is ready: the wanted one stays

    def test_the_step_note(self):
        self.assertEqual(QF.kv_step_note("Compact", "int8", "k8v4", 262144),
                         "The conversation memory (K/V cache) is k8v4 instead of int8 so that 256K tokens fit in this PC's memory.")

    def test_advise_and_rows_use_it(self):
        tight = next(v / 4 for v in range(16, 193) if QF.kv_step_down("Compact", 262144, v / 4, 20.0)[1])
        auto = QF.advise(tight, 20.0, ctx=262144, build="Compact", mtp=False, kv_auto=True)
        self.assertTrue(auto["kv_stepped"])
        self.assertIn(auto["kv"], ("k8v4", "q4_0"))
        self.assertNotEqual(auto["mode"], "short")
        named = QF.advise(tight, 20.0, ctx=262144, build="Compact", mtp=False, kv="int8")                          # the person's word is not changed
        self.assertEqual((named["kv"], named["kv_stepped"]), ("int8", False))
        self.assertGreater(named["vram_need_gib"], auto["vram_need_gib"])
        row = next(r for r in QF.rows(tight, 20.0, ctx=262144, kv_auto=True) if r["build"] == "Compact")
        self.assertIn(row["kv"], ("k8v4", "q4_0"))
        self.assertNotIn("kv", QF.rows(tight, 20.0, ctx=262144)[0])                                    # without kv_auto the rows are what they were
        plain = QF.advise(24.0, 64.0, ctx=32768, build="Balanced", kv_auto=True)
        self.assertEqual((plain["kv"], plain["kv_stepped"]), ("int8", False))
        self.assertEqual(QF.advise(24.0, 64.0, ctx=32768, build="Balanced")["kv"], None)                  # a caller that names nothing and asks for nothing is unchanged
        with mock.patch.dict(F.KV_READY, STRATA_LACKS_KV):
            off = QF.advise(24.0, 64.0, ctx=32768, build="Balanced", kv_auto=True)
            self.assertEqual((off["kv"], off["kv_stepped"]), ("fp16", False))                              # a host without the formats: fp16 as before

    def test_the_gguf_plan_is_one_rule(self):
        for v, r, kv in ((24.0, 64.0, "int8"), (12.0, 32.0, "k8v4"), (8.0, 20.0, "q4_0"), (24.0, 16.0, "fp16")):
            need, ram_need, mode = QF.gguf_plan(v, r, ctx=131072, mtp=True, kv=kv)
            adv = setup.qwen4_gguf_advise(v, r, ctx=131072, mtp=True, vision=False, kv=kv)
            self.assertEqual(adv["mode"], mode, (v, r, kv))
            self.assertEqual((adv["vram_need_gib"], adv["ram_need_gib"]), (round(need, 2), round(ram_need, 2)))


class Launcher(unittest.TestCase):
    GGUF_CFG = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "backend": "cuda", "port": 8095,
                "args": ["--native", "C:/m/trunk40.gguf", "--max-context", "65536", "--kv", "k8v4"]}
    STRATA_CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact", "backend": "cuda", "port": 8095,
                  "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/P.gguf", "--max-ctx", "65536"]}

    def apply(self, cfg, **kw):
        return R.apply_choices(cfg, S.LaunchSettings(family=FAM, **kw))["args"]

    def test_the_installed_format_stays_unless_the_launch_names_one(self):
        self.assertEqual(value(self.apply(self.GGUF_CFG), "--kv"), "k8v4")                                 # setup stepped it down for the context: kept
        self.assertEqual(value(self.apply(self.GGUF_CFG, kv="int8"), "--kv"), "int8")
        self.assertEqual(value(self.apply(self.GGUF_CFG, kv="fp8"), "--kv"), "fp8")                        # named, and ready on an NVIDIA card
        bare = {**self.GGUF_CFG, "args": ["--native", "C:/m/trunk40.gguf", "--max-context", "65536"]}
        self.assertEqual(value(self.apply(bare), "--kv"), "int8")                                          # nothing written, nothing named: the default
        amd = {**self.GGUF_CFG, "backend": "hip"}
        self.assertEqual(value(self.apply(amd, kv="fp8"), "--kv"), "int8")                                 # fp8 is NVIDIA first: this card is told so and gets the default
        self.assertEqual(value(self.apply(amd), "--kv"), "k8v4")                                           # naming nothing keeps what setup wrote

    def test_a_strata_build_gets_kv_like_the_gguf_build(self):
        self.assertEqual(value(self.apply(self.STRATA_CFG), "--kv"), "int8")                               # the engine's own default is fp16: int8 is written
        self.assertEqual(value(self.apply(self.STRATA_CFG, kv="q4_0"), "--kv"), "q4_0")
        self.assertEqual(value(self.apply(self.STRATA_CFG, kv="fp8"), "--kv"), "fp8")
        self.assertEqual(value(self.apply(self.STRATA_CFG, kv="fp16"), "--kv"), "fp16")                    # fp16 only when asked
        installed = {**self.STRATA_CFG, "args": self.STRATA_CFG["args"] + ["--kv", "k8v4"]}
        self.assertEqual(value(self.apply(installed), "--kv"), "k8v4")                                     # stepped down at setup: kept
        self.assertEqual(self.apply(installed).count("--kv"), 1)
        with mock.patch.dict(F.KV_READY, STRATA_LACKS_KV):
            self.assertNotIn("--kv", self.apply(self.STRATA_CFG))
            self.assertNotIn("--kv", self.apply(self.STRATA_CFG, kv="q4_0"))
            self.assertNotIn("--kv", self.apply(installed), "an old --kv a host without the formats would crash on is removed")

    def test_the_gguf_check_numbers_are_the_one_rule(self):
        notices = S._check_qwen4_gguf(S.LaunchSettings(family=FAM, model=GGUF, context=262144), vram_gb=11.0, ram_gb=48.0, unified=False, vendor="nvidia", cards=[])
        self.assertIsInstance(notices, list)
        short = S._check_qwen4_gguf(S.LaunchSettings(family=FAM, model=GGUF, context=262144), vram_gb=4.0, ram_gb=8.0, unified=False, vendor="nvidia", cards=[])
        self.assertFalse(any("needs about" in n.text for n in short))                      # 0.2.26.1: no fit paragraph (the numbers are qwen4_fit.gguf_plan's, tested there)


if __name__ == "__main__":
    unittest.main()
