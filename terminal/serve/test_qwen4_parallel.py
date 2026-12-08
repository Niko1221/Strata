"""Parallel requests on Qwen4-35B-A3B's .strata builds (strata-q4-lite --parallel N), 0.2.27: the engine takes the flag, the default is Q4-CORE's measured rule (N0 = clamp(1 + floor((V - W - 0.625) / S(C)), 1, 16)),
the fit numbers, the serve gate (not ready: nothing in the argv; ready: `--parallel N`, the default when nobody chose; Loop on: one request), the catalog row and the Inkling / Hy4 / Flash-Next behaviour that must not change.

    python -m pytest serve/test_qwen4_parallel.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import server  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402
from strata_control import qwen4_fit as T  # noqa: E402

EXE = "C:/engine/shapes/q4_lite/strata-q4-lite.exe"
CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda",
       "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--max-ctx", "32768"]}


def ready(on: bool):
    return mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"parallel": on})


class Tables(unittest.TestCase):
    def test_choices_max_and_the_ready_flag(self):
        self.assertEqual(F.PARALLEL_CHOICES, (1, 2, 4, 8, 16, 32, 64))
        self.assertEqual(F.PARALLEL_MAX, 64)
        self.assertEqual(F.PARALLEL_DEFAULT_CAP, 16)
        self.assertIs(F.STRATA_BUILD_FLAG_READY["parallel"], False)                # OFF for the released engines (strata-q4-lite 0.1.74 exits 2 on --parallel): the Control switches it on by the installed engine's version
        self.assertEqual(F.ENGINE_FEATURE_MIN["parallel"], "0.1.75")
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.74"):
            self.assertFalse(F.strata_parallel_ready())
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.75"):
            self.assertTrue(F.strata_parallel_ready())
        self.assertIn("--parallel", F.STRATA_SERVE_FLAGS)
        self.assertNotIn("--batch", F.STRATA_SERVE_IGNORED)                         # an alias of --parallel now, no longer ignored

    def test_the_default_follows_the_measured_rule(self):
        """Q4-CORE's table (A6000, int8 K/V): Balanced 24 GB 9 at 8K and 4 at 32K, Compact 24 GB 16 (the cap), Compact 12 GB 3, Ultra 24 GB 1, every 48 GB card 16."""
        d = F.parallel_default
        self.assertEqual(d("Balanced", 24, 8192), 9)
        self.assertEqual(d("Balanced", 24, 32768), 4)
        self.assertEqual(d("Compact", 24, 32768), 16)
        self.assertEqual(d("Compact", 12, 4096), 3)
        self.assertEqual(d("Ultra", 24, 8192), 1)
        self.assertEqual(d("Ultra", 24, 32768), 1)
        for build in F.BUILDS:
            for ctx in (8192, 32768):
                self.assertEqual(d(build, 48, ctx), 16, (build, ctx))
                self.assertEqual(d(build, 96, ctx), 16, (build, ctx))
        for build in F.BUILDS:                                                     # never below 1, never above the cap, fewer slots on a bigger context, more on a bigger card
            for vram in (0, 6, 8, 12, 16, 24, 32, 48):
                for ctx in (8192, 32768, 131072, 1048576):
                    self.assertTrue(1 <= d(build, vram, ctx) <= 16, (build, vram, ctx))
        self.assertGreaterEqual(d("Balanced", 24, 8192), d("Balanced", 24, 32768))
        self.assertGreaterEqual(d("Balanced", 48, 32768), d("Balanced", 24, 32768))
        self.assertEqual(d("Compact", None, 32768), 1)                              # an unknown card: one request
        self.assertEqual(d("UD-Q4_K_XL", 24, 32768), 1)                             # not a .strata build

    def test_the_card_free_after_the_trunk(self):
        self.assertAlmostEqual(F.parallel_free_gib(12), 9.0)
        self.assertAlmostEqual(F.parallel_free_gib(24), 20.5)
        self.assertAlmostEqual(F.parallel_free_gib(48), 43.6)
        self.assertLess(F.parallel_free_gib(16), F.parallel_free_gib(24))
        self.assertGreater(F.parallel_free_gib(96), F.parallel_free_gib(48))
        self.assertEqual(F.parallel_free_gib(0), 0.0)

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"parallel": True})                 # an engine that takes the flag (the released ones do not)
    def test_parallel_for_is_the_rule_where_the_engine_runs_slots(self):
        self.assertEqual(F.parallel_for("Compact", 24, 32768, False), 16)
        self.assertEqual(F.parallel_for("Compact", 24, 32768, True), 1)             # Loop on: one request at a time
        self.assertEqual(F.parallel_for("UD-Q4_K_XL", 24, 32768, False), 1)         # the GGUF build never gets slots
        self.assertEqual(F.parallel_for("Compact", 24, 32768, False, backend="metal"), 1)
        self.assertEqual(F.parallel_for("Compact", 24, 32768, False, backend="hip"), 1)    # an AMD card is not measured
        with ready(False):
            self.assertEqual(F.parallel_for("Compact", 24, 32768, False), 1)

    def test_a_person_asking_for_more_is_told_once(self):
        self.assertIsNone(F.parallel_note("Compact", 4, 24, 32768))                 # within the default: nothing to say
        self.assertIsNone(F.parallel_note("Compact", 1, 24, 32768))
        self.assertIsNone(F.parallel_note("Compact", 16, 24, 32768))
        self.assertIn("each reply gets slower", F.parallel_note("Compact", 32, 24, 32768))
        self.assertNotIn("experts move to RAM", F.parallel_note("Compact", 32, 48, 32768) or "")
        self.assertIn("experts move to RAM", F.parallel_note("Balanced", 12, 24, 32768))     # 18.2 GiB of experts and twelve slots do not fit a 24 GB card
        self.assertIn("each reply gets slower", F.parallel_note("Balanced", 12, 24, 32768))

    def test_the_card_total_from_nvidia_smi(self):
        self.assertAlmostEqual(F.card_vram_gib(None, models=["12288 MiB"]), 12.0)
        self.assertAlmostEqual(F.card_vram_gib(1, models=["24576 MiB", "49140 MiB"]), 49140 / 1024)
        self.assertIsNone(F.card_vram_gib(None, models=[]))
        self.assertIsNone(F.card_vram_gib(None, models=["[N/A]"]))

    def test_offered_only_for_a_strata_build_on_the_standalone_host_when_ready(self):
        with ready(False):
            self.assertFalse(F.parallel_offered("Compact", "cuda"))
        with ready(True):
            self.assertTrue(F.parallel_offered("Compact", "cuda"))
            self.assertTrue(F.parallel_offered("Ultra", "hip"))
            self.assertFalse(F.parallel_offered("Compact", "metal"))
            self.assertFalse(F.parallel_offered("UD-Q4_K_XL", "cuda"))

    def test_parallel_args(self):
        with ready(False):
            self.assertEqual(F.parallel_args(4, "Compact", "cuda"), [])              # not ready
        with ready(True):
            self.assertEqual(F.parallel_args(4, "Compact", "cuda"), ["--parallel", "4"])
            self.assertEqual(F.parallel_args(64, "Compact", "cuda"), ["--parallel", "64"])
            self.assertEqual(F.parallel_args(99, "Compact", "cuda"), ["--parallel", "64"])
            self.assertEqual(F.parallel_args(1, "Compact", "cuda"), [])
            self.assertEqual(F.parallel_args(4, "Compact", "cuda", loop_on=True), [])
            self.assertEqual(F.parallel_args("x", "Compact", "cuda"), [])


class DraftingFlagsReachTheEngine(unittest.TestCase):
    """strata_engine_args() filters the run config's args through STRATA_SERVE_FLAGS and leaves out anything absent from it.  The engine's drafting / prompt-lookup options are real flags of
    `strata-q4-lite --serve` (q4_main.cpp's option loop) but were missing from that set, so every one of them was left out of the start and the option had no effect.

    The arity is pinned against the engine's own source, not against the table: `--spec-eager` and `--spec-host` are switches (`o.spec_eager = true`) and take NO value, so a table that declares them
    1 would swallow the argument after them -- a wrong argv the engine would then reject.  The version gate is pinned too: an engine older than the flag exits 2 on an unknown option.
    """

    DRAFTING = ["--lookup", "1", "--lookup-max-t", "12"]

    def _cfg(self, extra=None):
        cfg = dict(CFG)
        cfg["args"] = list(CFG["args"]) + list(extra or [])
        return cfg

    def test_the_drafting_flags_are_in_the_serve_table(self):
        for flag in ("--lookup", "--lookup-max-t", "--lookup-cons", "--num-draft",
                     "--mtp-tail", "--mtp-vocab", "--mtp-conf", "--spec-eager", "--spec-host"):
            self.assertIn(flag, F.STRATA_SERVE_FLAGS, f"{flag} would be left out of the start")
            self.assertIn(flag, F.STRATA_SERVE_GATED, f"{flag} must be gated: an older engine exits 2 on it")

    def test_the_arity_is_the_engines(self):
        """The switches take no value; the rest take one.  A switch declared 1 eats the next argument."""
        self.assertEqual(F.STRATA_SERVE_FLAGS["--spec-eager"], 0)
        self.assertEqual(F.STRATA_SERVE_FLAGS["--spec-host"], 0)
        for flag in ("--lookup", "--lookup-max-t", "--lookup-cons", "--num-draft", "--mtp-tail", "--mtp-vocab", "--mtp-conf"):
            self.assertEqual(F.STRATA_SERVE_FLAGS[flag], 1, flag)

    def test_the_version_gate_follows_the_engine_that_first_parses_the_flag(self):
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.74"):
            self.assertTrue(F.drafting_flag_ready("--mtp-vocab"))
            self.assertTrue(F.drafting_flag_ready("--spec-eager"))
            self.assertFalse(F.drafting_flag_ready("--lookup"))                 # 0.1.74 has no --lookup: it would exit 2
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.77"):
            for flag in F.STRATA_DRAFTING_FLAGS:
                self.assertTrue(F.drafting_flag_ready(flag), flag)
        with mock.patch.object(F, "installed_engine_version", lambda components=None: None):
            self.assertFalse(F.drafting_flag_ready("--lookup"))                 # unknown engine: nothing passed
        self.assertFalse(F.drafting_flag_ready("--not-a-flag"))

    def test_lookup_survives_into_the_engine_argv(self):
        from serve import qwen4_kind
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.77"):
            out = qwen4_kind.strata_engine_args(self._cfg(self.DRAFTING), announce=False)
        self.assertIn("--lookup", out)
        self.assertEqual(out[out.index("--lookup") + 1], "1")
        self.assertIn("--lookup-max-t", out)
        self.assertEqual(out[out.index("--lookup-max-t") + 1], "12")

    def test_a_switch_does_not_eat_the_flag_after_it(self):
        """--spec-eager takes no value: the --lookup after it must still arrive as a flag of its own."""
        from serve import qwen4_kind
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.77"):
            out = qwen4_kind.strata_engine_args(self._cfg(["--spec-eager", "--lookup", "1"]), announce=False)
        self.assertIn("--spec-eager", out)
        self.assertIn("--lookup", out)
        self.assertEqual(out[out.index("--lookup") + 1], "1")

    def test_an_older_engine_never_gets_the_flag(self):
        """0.1.74 has no --lookup: passing it would end the start with exit 2, so the flag is left out."""
        from serve import qwen4_kind
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.74"):
            out = qwen4_kind.strata_engine_args(self._cfg(self.DRAFTING), announce=False)
        self.assertNotIn("--lookup", out)
        self.assertNotIn("--lookup-max-t", out)


class Fit(unittest.TestCase):
    def test_a_slot_costs_the_state_and_its_own_kv(self):
        self.assertEqual(T.PARALLEL_SLOT_GDN_BYTES, 30 * 32 * 128 * 128 * 4)
        self.assertAlmostEqual(T.PARALLEL_SLOT_GDN_BYTES / (1 << 20), 60.0)
        self.assertAlmostEqual(T.parallel_slot_gib(32768, "int8"), T.kv_gib(32768, 1, "int8"))
        self.assertAlmostEqual(T.kv_gib(32768, 4, "int8"), 4 * T.kv_gib(32768, 1, "int8"))

    def test_fits_and_max_never_below_one_and_grow_with_the_card(self):
        self.assertTrue(T.parallel_fits("Compact", 24, 64, 32768, 1))
        small = T.max_parallel("Ultra", 8, 16, 131072)
        big = T.max_parallel("Compact", 48, 128, 32768)
        self.assertGreaterEqual(small, 1)
        self.assertLessEqual(small, big)
        self.assertGreaterEqual(big, 8)
        for n in (1, 2, 4, 8):
            self.assertIn(T.parallel_fits("Balanced", 24, 64, 32768, n, kv="int8"), (True, False))        # warn-only: a no is an answer, never an error

    def test_fewer_slots_always_fit_when_more_do(self):
        for build, vram, ram, ctx in (("Compact", 12, 32, 32768), ("Balanced", 24, 64, 131072), ("Ultra", 32, 64, 32768), ("Ultra", 8, 16, 32768)):
            ok = [n for n in (1, 2, 4, 8) if T.parallel_fits(build, vram, ram, ctx, n)]
            self.assertEqual(ok, [n for n in (1, 2, 4, 8) if n <= max(ok)], (build, vram, ok))


class Serve(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(F, "card_vram_gib", return_value=None)         # this computer's card is not the test's: an unknown card is one request (the default tests set their own)
        patcher.start()
        self.addCleanup(patcher.stop)

    def args(self, cfg):
        with mock.patch("builtins.print"):
            return server.engine_args(cfg, EXE, announce=True)

    def test_not_ready_nothing_reaches_the_engine(self):
        with ready(False):
            for extra in ({"parallel": 4}, {"args": [*CFG["args"], "--parallel", "4"]}, {"args": [*CFG["args"], "--batch", "4", "--slots", "4"]}):
                args = self.args({**CFG, **extra})
                for flag in F.PARALLEL_FLAGS:
                    self.assertNotIn(flag, args)

    def test_nobody_chose_the_measured_default_for_this_card_and_context(self):
        with ready(True), mock.patch.object(F, "card_vram_gib", return_value=24.0), mock.patch("builtins.print") as said:
            args = server.engine_args(CFG, EXE, announce=True)                     # Compact on a 24 GB card at 32K: 16
            self.assertEqual(args[-2:], ["--parallel", "16"])
            self.assertIn("16 requests at once", " ".join(str(c) for c in said.call_args_list))
            big = {**CFG, "args": [*CFG["args"][:-1], "131072"]}                    # 128K context: fewer
            self.assertLess(int(server.engine_args(big, EXE, announce=False)[-1]), 16)
        with ready(True), mock.patch.object(F, "card_vram_gib", return_value=24.0):
            ultra = {**CFG, "model_name": "qwen4-35b-a3b-ultra", "args": ["--model", "C:/m/Qwen4-35B-A3B-Ultra.strata", "--ple-gguf", "C:/m/P.gguf", "--max-ctx", "8192"]}
            self.assertNotIn("--parallel", server.engine_args(ultra, EXE, announce=False))      # Ultra on 24 GB: one request
            self.assertEqual(server.engine_args({**CFG, "parallel": 1}, EXE, announce=False).count("--parallel"), 0)    # an explicit 1 stays one
            self.assertEqual(server.engine_args({**CFG, "parallel": 4}, EXE, announce=False)[-2:], ["--parallel", "4"])
            self.assertNotIn("--parallel", server.engine_args({**CFG, "backend": "hip"}, EXE, announce=False))     # AMD: not measured, one request unless asked
        with ready(True), mock.patch.object(F, "card_vram_gib", return_value=24.0), mock.patch("builtins.print") as said:
            server.engine_args({**CFG, "parallel": 32}, EXE, announce=True)
            self.assertIn("each reply gets slower", " ".join(str(c) for c in said.call_args_list))

    def test_ready_the_config_number_or_an_explicit_flag_becomes_one_parallel(self):
        with ready(True):
            self.assertEqual(self.args({**CFG, "parallel": 4})[-2:], ["--parallel", "4"])
            args = self.args({**CFG, "args": [*CFG["args"], "--batch", "2"]})
            self.assertEqual(args.count("--parallel"), 1)
            self.assertEqual(args[args.index("--parallel") + 1], "2")
            self.assertNotIn("--batch", args)
            self.assertNotIn("--parallel", self.args({**CFG, "parallel": 1}))
            self.assertNotIn("--parallel", self.args(CFG))                           # no card read here (patched): one request

    def test_ready_loop_on_is_one_request(self):
        with ready(True), mock.patch.dict(F.LOOP_READY, {k: True for k in F.LOOP_READY}), tempfile_file() as loop:
            args = self.args({**CFG, "parallel": 4, "qwen4_loop": loop})
            self.assertIn("--loop-adapter", args)
            self.assertNotIn("--parallel", args)

    def test_the_gguf_build_never_gets_parallel(self):
        gguf = {**CFG, "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "args": ["--native", "C:/m/trunk40.gguf", "--ple-gguf", "C:/m/shard2.gguf"], "parallel": 4}
        with ready(True), mock.patch("builtins.print"):
            args = server.engine_args(gguf, "C:/engine/shapes/q4_lite/strata.exe", announce=False)
        self.assertNotIn("--parallel", args)


class tempfile_file:
    def __enter__(self):
        import tempfile
        self.d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        p = Path(self.d.name) / "Qwen4-35B-A3B-Loop.safetensors"
        p.write_bytes(b"x")
        return str(p)

    def __exit__(self, *_):
        self.d.cleanup()


class MockEngine(unittest.TestCase):
    def info(self, *args, env=None):
        import os
        import subprocess
        e = {**os.environ, **(env or {})}
        out = subprocess.run([sys.executable, str(TERMINAL / "tools" / "q4s_mock_engine.py"), "--serve", "--model", "C:/m/Qwen4-35B-A3B-Compact.strata", *args],
                             input="", capture_output=True, text=True, timeout=30, env=e).stdout
        return next(line for line in out.splitlines() if line.startswith("INFO "))

    def test_the_mock_takes_parallel_and_says_batch_slots(self):
        self.assertIn("batch_slots=2", self.info("--parallel", "2"))
        self.assertIn("batch_slots=4", self.info("--batch", "4"))
        self.assertNotIn("batch_slots", self.info())
        self.assertIn("batch_slots=2", self.info("--parallel", "4", env={"Q4S_MOCK_SLOTS": "2"}))          # asked 4, runs 2
        self.assertNotIn("batch_slots", self.info("--parallel", "4", "--loop-adapter", "C:/m/L"))           # Loop on: one slot


class CatalogRow(unittest.TestCase):
    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"parallel": True})                 # an engine that takes the flag (the released ones do not)
    def test_the_row_fields(self):
        sys.path.insert(0, str(TERMINAL / "tools"))
        import strata_mcp as M
        cards = [{"vendor": "nvidia", "vram_gb": 24.0, "arch": "86", "usable": True}]
        s = M.Strata(TERMINAL)
        row = s.qwen4_fit_row("Compact", 32.0, cards)
        self.assertEqual((row["parallel_ready"], row["parallel_choices"], row["parallel_max"]), (True, [1, 2, 4, 8, 16, 32, 64], 64))
        self.assertEqual(row["parallel_default"], F.parallel_for("Compact", 24.0, 131072, False, backend="cuda"))    # the rule for this card at the default context
        row = s.qwen4_fit_row("Compact", 32.0, cards, ctx=32768)
        self.assertEqual(row["parallel_default"], 16)
        row = s.qwen4_fit_row("Balanced", 64.0, cards, ctx=8192)
        self.assertEqual(row["parallel_default"], 9)
        with ready(False):
            self.assertFalse(s.qwen4_fit_row("Compact", 32.0, cards)["parallel_ready"])
        self.assertFalse(s.qwen4_fit_row("UD-Q4_K_XL", 64.0, cards)["parallel_ready"])      # the GGUF build is not on the standalone host


if __name__ == "__main__":
    unittest.main()
