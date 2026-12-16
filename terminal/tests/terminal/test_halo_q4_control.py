"""Stage 1 Control/launcher tests for Strix Halo (`gfx1151`) Qwen4 under `STRATA_HALO_Q4=1`.

Proves both halves of AGENT-RULES-GPU rule 1:
1. With `STRATA_HALO_Q4` unset — and on every non-Strix-Halo card even when `STRATA_HALO_Q4=1` — every argument list,
   parallel decision, flag table, and written expert profile is byte-identical to base.
2. With `STRATA_HALO_Q4=1` on a HIP Strix Halo (`gfx1151` integrated), calibrated STRP v1, `--parallel`, `--ple-io`,
   `--mtp-screen`, and GGUF `--prefill auto` activate cleanly, and `STRATA_HALO_Q4` / `STRATA_HALO_Q4_EXACT` pass
   through to the engine child environment.
"""
from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import engine_component as EC
from strata_control import qwen4_family as F
from serve import qwen4_kind as K
from serve import server as S


def _expected_uniform_bytes(n_layer: int = 40, n_expert: int = 256) -> bytes:
    ranked = [(l, e) for e in range(n_expert) for l in range(n_layer)]
    table = [[-1] * n_expert for _ in range(n_layer)]
    for slot, (l, e) in enumerate(ranked):
        table[l][e] = slot
    buf = bytearray(b"STRP" + struct.pack("<5I", 1, n_layer, n_expert, len(ranked), len(ranked)))
    for l, e in ranked:
        buf += struct.pack("<HH", l, e)
    for l in range(n_layer):
        buf += struct.pack("<%di" % n_expert, *table[l])
    return bytes(buf)


def _on_strix_halo(env_val: str | None = "1", *, vram_gb: float = 96.0):
    """Context manager stack simulating a single-GPU HIP Strix Halo (`gfx1151`) machine."""
    env_patch = {} if env_val is None else {F.HALO_Q4_ENV: env_val}
    clean_env = {k: v for k, v in os.environ.items() if k != F.HALO_Q4_ENV}
    clean_env.update(env_patch)
    return (
        mock.patch.dict(os.environ, clean_env, clear=True),
        mock.patch.object(EC, "detect_backend", return_value=("hip", "test")),
        mock.patch.object(EC, "hip_archs_present", return_value=["gfx1151"]),
        mock.patch.object(F, "_strix_halo_vram_gib", return_value=vram_gb),
        mock.patch.object(F, "_strix_halo_cards_ok", return_value=True),   # an 8060S (the 8050S case is tested below)
        mock.patch.object(F, "installed_engine_version", return_value="0.1.74"),
    )


def _enter_all(patches):
    F.halo_cache_clear()
    for p in patches:
        p.start()


def _exit_all(patches):
    for p in reversed(patches):
        p.stop()
    F.halo_cache_clear()


class HaloQ4OffAndNonStrixIdenticalTests(unittest.TestCase):
    """When `STRATA_HALO_Q4` is unset, or on any non-Strix card even when set, everything is byte-identical to base."""

    def _assert_base_behavior(self, backend: str | None, *, archs: list[str] | None = None, env_val: str | None = None):
        clean_env = {k: v for k, v in os.environ.items() if k != F.HALO_Q4_ENV}
        if env_val is not None:
            clean_env[F.HALO_Q4_ENV] = env_val
        det_be = (backend or "cuda")
        F.halo_cache_clear()
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(EC, "detect_backend", return_value=(det_be, "test")),
            mock.patch.object(EC, "hip_archs_present", return_value=archs if archs is not None else []),
            mock.patch.object(EC, "hip_archs_from_pci", return_value=archs if archs is not None else []),
            mock.patch.object(F, "installed_engine_version", return_value="0.1.74"),
        ):
            self.assertFalse(F.halo_q4_active(backend))
            self.assertIs(F.STRATA_BUILD_FLAG_READY["parallel"], False)
            self.assertFalse(F.strata_parallel_ready(backend))
            main_cuda = (backend or "cuda") == "cuda"          # one engine (owner 2026-12-14): a tier on NVIDIA is on the main route, whose several-requests choice is its own (never Halo's, never --parallel)
            self.assertEqual(F.parallel_offered("Ultra", backend), main_cuda)
            self.assertEqual(F.parallel_for("Ultra", 96.0, 32768, False, backend=backend), F.MAIN_PARALLEL_MAX if main_cuda else 1)
            self.assertEqual(F.parallel_args(32, "Ultra", backend), [])
            self.assertNotIn("--ple-io", F.STRATA_SERVE_FLAGS)
            self.assertNotIn("--mtp-screen", F.STRATA_SERVE_FLAGS)
            self.assertIn("--ple-io", F.STRATA_SERVE_IGNORED)

            gguf_args = F.gguf_engine_args("/m/trunk40.gguf", "/m/shard2.gguf", pack="/p", profile="/m/prof.bin", ctx=32768, backend=backend)
            # base: NVIDIA under Linux reads its prompt with the engine's own chunk rule (--prefill auto), everything else in 4096-token chunks
            nv_linux = (backend or "cuda") == "cuda" and sys.platform.startswith("linux")
            self.assertEqual(gguf_args[gguf_args.index("--prefill") + 1], "auto" if nv_linux else "4096")
            self.assertEqual(F.gguf_run_args(backend), F.NV_LINUX_GGUF_RUN_ARGS if nv_linux else F.GGUF_RUN_ARGS)

            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / F.GGUF_PROFILE_FILE
                F.write_uniform_profile(p)
                self.assertEqual(p.read_bytes(), _expected_uniform_bytes())

            # strata_engine_args drops --ple-io (quietly), --mtp-screen, and --parallel identically to base
            cfg = {
                "exe": F.exe_reference("Ultra", backend or "cuda"),
                "arch": F.ARCH,
                "model_name": "qwen4-35b-a3b-ultra",
                "backend": backend or "cuda",
                "args": ["--model", "/m/Qwen4-35B-A3B-Ultra.strata", "--ple-gguf", "/m/ple.gguf", "--max-ctx", "32768",
                         "--ple-io", "mmap", "--mtp-screen", "--parallel", "32"],
            }
            out = K.strata_engine_args(cfg, announce=False)
            self.assertNotIn("--ple-io", out)
            self.assertNotIn("--mtp-screen", out)
            self.assertNotIn("--parallel", out)

    def test_unset_on_strix_halo_is_byte_identical_to_base(self):
        self._assert_base_behavior("hip", archs=["gfx1151"], env_val=None)

    def test_zero_on_strix_halo_is_byte_identical_to_base(self):
        self._assert_base_behavior("hip", archs=["gfx1151"], env_val="0")

    def test_set_on_non_strix_cards_is_byte_identical_to_base(self):
        for backend, archs in (
            ("cuda", []),
            (None, []),
            ("hip", ["gfx1201"]),            # Radeon AI PRO R9700 (RDNA4)
            ("hip", ["gfx1100"]),            # RX 7900 XTX (RDNA3 discrete)
            ("hip", ["gfx1030"]),            # RX 6000 (RDNA2)
            ("hip", ["gfx1103"]),            # Radeon 780M (non-Halo APU)
            ("hip", ["gfx1150"]),            # Strix Point (non-Halo APU)
            ("hip", ["gfx1151", "gfx1201"]), # Multi-GPU discrete + Strix Halo
            ("metal", []),
            ("sycl", []),
        ):
            with self.subTest(backend=backend, archs=archs):
                self._assert_base_behavior(backend, archs=archs, env_val="1")

    def test_unset_does_not_probe_hardware(self):
        clean_env = {k: v for k, v in os.environ.items() if k != F.HALO_Q4_ENV}
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(EC, "hip_archs_present", side_effect=AssertionError("must not probe when unset")),
            mock.patch.object(EC, "detect_backend", side_effect=AssertionError("must not probe when unset")),
        ):
            self.assertFalse(F.halo_q4_active("hip"))
            self.assertFalse(F.halo_q4_active())
            self.assertEqual(F.gguf_run_args("hip"), F.GGUF_RUN_ARGS)
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / F.GGUF_PROFILE_FILE
                F.write_uniform_profile(p)
                self.assertEqual(p.read_bytes(), _expected_uniform_bytes())


class HaloQ4ActiveOnStrixHaloTests(unittest.TestCase):
    """With `STRATA_HALO_Q4=1` on HIP Strix Halo (`gfx1151`), all Stage 1 Control features activate cleanly."""

    def setUp(self):
        self._patches = _on_strix_halo("1", vram_gb=96.0)
        _enter_all(self._patches)

    def tearDown(self):
        _exit_all(self._patches)

    def test_calibrated_strp_written_from_bundled_bin(self):
        bundled = F.CALIBRATED_PROFILE_FILE.read_bytes()
        self.assertEqual(len(bundled), 81_944)
        self.assertNotEqual(bundled, _expected_uniform_bytes())
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / F.GGUF_PROFILE_FILE
            F.write_uniform_profile(p)
            got = p.read_bytes()
        self.assertEqual(got, bundled)

    def test_calibrated_strp_falls_back_to_uniform_when_bin_absent_or_corrupt(self):
        uniform = _expected_uniform_bytes()
        with tempfile.TemporaryDirectory() as td:
            out_missing = Path(td) / "out_missing.bin"
            F.write_uniform_profile(out_missing, calibrated_path=Path(td) / "does-not-exist.bin")
            self.assertEqual(out_missing.read_bytes(), uniform)

            bad = Path(td) / "bad.bin"
            bad.write_bytes(b"NOPE" + b"\x00" * 100)
            out_bad = Path(td) / "out_bad.bin"
            F.write_uniform_profile(out_bad, calibrated_path=bad)
            self.assertEqual(out_bad.read_bytes(), uniform)

    def test_calibrated_strp_skips_non_cuda_or_non_40x256_dims(self):
        with tempfile.TemporaryDirectory() as td:
            p_cuda = Path(td) / "cuda.bin"
            F.write_uniform_profile(p_cuda, backend="cuda")
            self.assertEqual(p_cuda.read_bytes(), _expected_uniform_bytes())

            p_small = Path(td) / "small.bin"
            F.write_uniform_profile(p_small, n_layer=4, n_expert=8)
            self.assertEqual(p_small.read_bytes(), _expected_uniform_bytes(4, 8))

    def test_parallel_unblocked_for_strata_tiers_on_hip_only(self):
        # Dict literal stays False so app/host tests remain pinned
        self.assertIs(F.STRATA_BUILD_FLAG_READY["parallel"], False)
        self.assertTrue(F.strata_parallel_ready("hip"))
        self.assertFalse(F.strata_parallel_ready("cuda"))
        self.assertFalse(F.strata_parallel_ready())

        for tier in F.BUILDS:
            self.assertTrue(F.parallel_offered(tier, "hip"), tier)
            self.assertTrue(F.parallel_offered(tier, "cuda"), tier)          # NVIDIA: the main route's batch slots (owner 2026-12-14, one engine); the standalone host's --parallel stays Halo's (strata_parallel_ready("cuda") is False above)
            self.assertFalse(F.parallel_offered(tier, "metal"), tier)
        for gguf in F.GGUF_BUILDS:
            self.assertFalse(F.parallel_offered(gguf, "hip"), gguf)
            self.assertEqual(F.parallel_for(gguf, 96.0, 32768, False, backend="hip"), 1, gguf)

        # REVIEW-STRIX M8: the released one request on an AMD card, also with the switch on (a 128K multi-slot start was never shown); a person's --parallel N below still goes through
        for vram in (96.0, None, 16.0):
            self.assertEqual(F.parallel_for("Ultra", vram, 32768, False, backend="hip"), 1)
        self.assertEqual(F.parallel_for("Compact", 96.0, 32768, False, backend="hip"), 1)
        self.assertEqual(F.parallel_for("Ultra", 96.0, 32768, True, backend="hip"), 1)   # Loop on = 1 slot

        self.assertEqual(F.parallel_args(32, "Ultra", "hip"), ["--parallel", "32"])
        self.assertEqual(F.parallel_args(64, "Ultra", "hip"), ["--parallel", "64"])
        self.assertEqual(F.parallel_args(128, "Ultra", "hip"), ["--parallel", "64"])
        self.assertEqual(F.parallel_args(32, "Ultra", "hip", loop_on=True), [])

    def test_serve_flags_allow_ple_io_mtp_screen_and_parallel(self):
        self.assertEqual(F.STRATA_SERVE_FLAGS["--ple-io"], 1)
        self.assertEqual(F.STRATA_SERVE_FLAGS["--mtp-screen"], 0)
        self.assertNotIn("--ple-io", F.STRATA_SERVE_IGNORED)
        self.assertIn("--threads", F.STRATA_SERVE_IGNORED)   # other ignored flags stay ignored

        cfg = {
            "exe": F.exe_reference("Ultra", "hip"),
            "arch": F.ARCH,
            "model_name": "qwen4-35b-a3b-ultra",
            "backend": "hip",
            "args": ["--model", "/m/Qwen4-35B-A3B-Ultra.strata", "--ple-gguf", "/m/ple.gguf", "--max-ctx", "32768",
                     "--ple-io", "mmap", "--mtp-screen", "--parallel", "64"],
        }
        out = K.strata_engine_args(cfg, announce=False)
        self.assertIn("--ple-io", out)
        self.assertEqual(out[out.index("--ple-io") + 1], "mmap")
        self.assertIn("--mtp-screen", out)
        # --mtp-screen has arity 0 and must not swallow the following flag
        self.assertIn("--parallel", out)
        self.assertEqual(out[out.index("--parallel") + 1], "64")

        # Without explicit --parallel the start asks for the released one request (no --parallel flag at all)
        cfg_auto = dict(cfg, args=["--model", "/m/Qwen4-35B-A3B-Ultra.strata", "--ple-gguf", "/m/ple.gguf", "--max-ctx", "32768"])
        out_auto = K.strata_engine_args(cfg_auto, announce=False)
        self.assertTrue("--parallel" not in out_auto or out_auto[out_auto.index("--parallel") + 1] == "1")

    def test_gguf_run_args_uses_prefill_auto_on_nvidia_linux(self):
        self.assertEqual(F.NV_LINUX_GGUF_RUN_ARGS[F.NV_LINUX_GGUF_RUN_ARGS.index("--prefill") + 1], "auto")
        # the same flags as the base list apart from the chunk
        i = F.GGUF_RUN_ARGS.index("--prefill") + 1
        self.assertEqual(F.NV_LINUX_GGUF_RUN_ARGS, F.GGUF_RUN_ARGS[:i] + ["auto"] + F.GGUF_RUN_ARGS[i + 1:])
        clean_env = {k: v for k, v in os.environ.items() if k != F.HALO_Q4_ENV}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            for plat, want in (("linux", F.NV_LINUX_GGUF_RUN_ARGS), ("win32", F.GGUF_RUN_ARGS), ("darwin", F.GGUF_RUN_ARGS)):
                with self.subTest(platform=plat), mock.patch.object(F.sys, "platform", plat):
                    self.assertEqual(F.gguf_run_args("cuda"), want)

    def test_gguf_run_args_uses_prefill_auto_on_hip_strix_halo_only(self):
        self.assertEqual(F.GGUF_RUN_ARGS[F.GGUF_RUN_ARGS.index("--prefill") + 1], "4096")   # constant untouched
        hip_args = F.gguf_engine_args("/m/trunk40.gguf", "/m/shard2.gguf", pack="/p", profile="/m/prof.bin", ctx=32768, backend="hip")
        self.assertEqual(hip_args[hip_args.index("--prefill") + 1], "auto")

        for other in ("cuda", None, "metal", "sycl"):
            args = F.gguf_engine_args("/m/trunk40.gguf", "/m/shard2.gguf", pack="/p", profile="/m/prof.bin", ctx=32768, backend=other)
            # NVIDIA under Linux takes the engine's own chunk rule (test_gguf_run_args_uses_prefill_auto_on_nvidia_linux)
            nv_linux = (other or "cuda") == "cuda" and sys.platform.startswith("linux")
            self.assertEqual(args[args.index("--prefill") + 1], "auto" if nv_linux else "4096", other)

    def test_child_env_passes_halo_env_vars_through(self):
        with mock.patch.dict(os.environ, {"STRATA_HALO_Q4": "1", "STRATA_HALO_Q4_EXACT": "1"}):
            env = S.child_env({"backend": "hip", "args": []})
        self.assertEqual(env.get("STRATA_HALO_Q4"), "1")
        self.assertEqual(env.get("STRATA_HALO_Q4_EXACT"), "1")


class HaloQ4CardGuardMatchesTheEngineTests(unittest.TestCase):
    """REVIEW-STRIX M8: the Control's guard accepts what the engine accepts (Radeon 8060S, 40 CUs / 20 WGPs) and nothing else: an 8050S (gfx1151, 32 CUs / 16 WGPs) gets no Halo argv."""

    def _probe(self, *, adapters=None, cards=None, nt=True):
        clean_env = {k: v for k, v in os.environ.items() if k != F.HALO_Q4_ENV}
        clean_env[F.HALO_Q4_ENV] = "1"
        F.halo_cache_clear()
        return (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(EC, "detect_backend", return_value=("hip", "test")),
            mock.patch.object(EC, "hip_archs_present", return_value=["gfx1151"]),
            mock.patch.object(EC, "windows_display_adapters", return_value=adapters or []),
            mock.patch.object(EC, "hip_cards_present", return_value=cards or []),
            mock.patch.object(F, "_on_windows", return_value=nt),
            mock.patch.object(F, "installed_engine_version", return_value="0.1.74"),
        )

    def _active(self, **kw):
        ps = self._probe(**kw)
        for p in ps:
            p.start()
        try:
            return F.halo_q4_active(), F.is_strix_halo(), F.strata_parallel_ready("hip"), F.gguf_run_args("hip")
        finally:
            for p in reversed(ps):
                p.stop()
            F.halo_cache_clear()

    def test_windows_8060s_matches_and_8050s_8040s_get_nothing(self):
        a8060 = [{"vendor": "1002", "device": 0x1586, "name": "AMD Radeon(TM) 8060S Graphics", "vram_gb": 96.0}]
        act, strix, ready, run_args = self._active(adapters=a8060)
        self.assertTrue(act and strix and ready)
        self.assertEqual(run_args, F.HALO_GGUF_RUN_ARGS)
        for name in ("AMD Radeon(TM) 8050S Graphics", "AMD Radeon(TM) 8040S Graphics", ""):
            with self.subTest(name=name):
                act, strix, ready, run_args = self._active(adapters=[{"vendor": "1002", "device": 0x1586, "name": name, "vram_gb": 32.0}])
                self.assertFalse(act or strix or ready)
                self.assertEqual(run_args, F.GGUF_RUN_ARGS)

    def test_linux_cu_count_decides(self):
        for cus, want in ((40, True), (20, True), (32, False), (16, False), (0, False)):
            with self.subTest(cus=cus):
                act, strix, ready, run_args = self._active(nt=False, cards=[{"index": 0, "arch": "gfx1151", "vram_gb": 64.0, "cus": cus}])
                self.assertEqual((act, strix, ready), (want, want, want))
                self.assertEqual(run_args, F.HALO_GGUF_RUN_ARGS if want else F.GGUF_RUN_ARGS)

    def test_the_engines_truthiness_rule(self):
        for v, want in (("1", True), ("true", True), ("TRUE", True), ("on", True), ("2", True), ("0", False), ("false", False), ("Off", False), ("no", False), ("", False), (None, False)):
            with self.subTest(value=v):
                self.assertEqual(F.halo_q4_env_on({} if v is None else {F.HALO_Q4_ENV: v}), want)

    def test_active_answer_is_cached_per_value_of_the_variable(self):
        calls = []
        ps = self._probe(adapters=[{"vendor": "1002", "device": 0x1586, "name": "AMD Radeon(TM) 8060S Graphics", "vram_gb": 96.0}])
        for p in ps:
            p.start()
        try:
            with mock.patch.object(F, "is_strix_halo", side_effect=lambda *a, **k: calls.append(1) or True):
                for _ in range(20):
                    self.assertTrue(F.halo_q4_active())
            self.assertEqual(len(calls), 1)
        finally:
            for p in reversed(ps):
                p.stop()
            F.halo_cache_clear()


class ExactDefaultEnvTests(unittest.TestCase):
    """The .strata builds run the engine's EXACT form by default on a matched Strix Halo and on a gfx1100 (owner 2026-12-07): the Control puts the switches into the engine's environment,
    only with an engine >= 0.1.76, only for HIP, and a name of the person's (process or config, =0 too) leaves the pair alone."""

    STRATA_CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-ultra", "backend": "hip",
                  "args": ["--model", "/m/Qwen4-35B-A3B-Ultra.strata", "--ple-gguf", "/m/ple.gguf", "--max-ctx", "32768"]}

    def _env(self, archs, *, cards_ok=True, version="0.1.76", backend="hip", have=None):
        F.halo_cache_clear()
        with (mock.patch.object(EC, "hip_archs_present", return_value=list(archs)),
              mock.patch.object(EC, "hip_archs_from_pci", return_value=list(archs)),
              mock.patch.object(F, "installed_engine_version", return_value=version),
              mock.patch.object(F, "_strix_halo_cards_ok", return_value=cards_ok)):
            return F.exact_default_env(backend, env=have if have is not None else {})

    def test_card_to_env_mapping(self):
        halo, rdna = F.HALO_EXACT_ENV, F.RDNA23_EXACT_ENV
        self.assertEqual(halo, {"STRATA_HALO_Q4": "1", "STRATA_HALO_Q4_EXACT": "1"})
        self.assertEqual(rdna, {"STRATA_RDNA23": "1", "STRATA_RDNA23_EXACT": "1"})
        self.assertEqual(self._env(["gfx1151"]), halo)                       # a matched Strix Halo (8060S)
        self.assertEqual(self._env(["gfx1100"]), rdna)                       # RX 7900 XT / XTX / GRE
        for arch in ("gfx1101", "gfx1102", "gfx1103", "gfx1031", "gfx1030", "gfx1200", "gfx1201", "gfx1150"):
            with self.subTest(arch=arch):
                self.assertEqual(self._env([arch]), {})                        # RX 7800 / 7700 / 7600, RDNA2, RDNA4, other APUs: unmeasured
        self.assertEqual(self._env(["gfx1151"], cards_ok=False), {})         # an 8050S / 8040S, or a card the Control cannot read
        self.assertEqual(self._env(["gfx1100", "gfx1201"]), {})            # a mixed set of cards
        self.assertEqual(self._env(["gfx1151", "gfx1100"]), {})
        self.assertEqual(self._env([]), {})
        for backend in ("cuda", "metal", "sycl", None, ""):
            with self.subTest(backend=backend):
                self.assertEqual(self._env(["gfx1151"], backend=backend), {})

    def test_only_with_an_engine_of_0_1_76_or_newer(self):
        for version in (None, "0.1.74", "0.1.75", "0.1.75.2"):
            with self.subTest(version=version):
                self.assertEqual(self._env(["gfx1151"], version=version), {})
                self.assertEqual(self._env(["gfx1100"], version=version), {})
        for version in ("0.1.76", "0.1.76.1", "0.1.77"):
            with self.subTest(version=version):
                self.assertEqual(self._env(["gfx1100"], version=version), F.RDNA23_EXACT_ENV)

    def test_a_value_of_the_persons_wins_including_zero(self):
        for have in ({"STRATA_HALO_Q4": "0"}, {"STRATA_HALO_Q4": "1"}, {"STRATA_HALO_Q4_EXACT": "0"}, {"STRATA_HALO_Q4": ""}):
            with self.subTest(have=have):
                self.assertEqual(self._env(["gfx1151"], have=have), {})      # "STRATA_HALO_Q4=1" alone is the FAST form on purpose: no EXACT is added to it
        for have in ({"STRATA_RDNA23": "0"}, {"STRATA_RDNA23": "1"}, {"STRATA_RDNA23_EXACT": "0"}):
            with self.subTest(have=have):
                self.assertEqual(self._env(["gfx1100"], have=have), {})
        self.assertEqual(self._env(["gfx1100"], have={"STRATA_HALO_Q4": "0"}), F.RDNA23_EXACT_ENV)   # the other card's names do not count

    def _child_env(self, cfg, archs, *, process_env=None, version="0.1.76"):
        F.halo_cache_clear()
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("STRATA_HALO", "STRATA_RDNA23"))}
        clean.update(process_env or {})
        with (mock.patch.dict(os.environ, clean, clear=True),
              mock.patch.object(EC, "hip_archs_present", return_value=list(archs)),
              mock.patch.object(EC, "hip_archs_from_pci", return_value=list(archs)),
              mock.patch.object(F, "installed_engine_version", return_value=version),
              mock.patch.object(F, "_strix_halo_cards_ok", return_value=True)):
            return S.child_env(cfg)

    def test_a_strata_build_start_carries_the_env(self):
        env = self._child_env(dict(self.STRATA_CFG), ["gfx1151"])
        self.assertEqual((env.get("STRATA_HALO_Q4"), env.get("STRATA_HALO_Q4_EXACT")), ("1", "1"))
        self.assertNotIn("STRATA_RDNA23", env)
        env = self._child_env(dict(self.STRATA_CFG), ["gfx1100"])
        self.assertEqual((env.get("STRATA_RDNA23"), env.get("STRATA_RDNA23_EXACT")), ("1", "1"))
        self.assertNotIn("STRATA_HALO_Q4", env)
        for archs in (["gfx1101"], ["gfx1031"], ["gfx1201"]):
            env = self._child_env(dict(self.STRATA_CFG), archs)
            self.assertFalse([k for k in env if k.startswith(("STRATA_HALO_Q4", "STRATA_RDNA23"))], archs)
        self.assertNotIn("STRATA_HALO_Q4", self._child_env(dict(self.STRATA_CFG), ["gfx1151"], version="0.1.75"))

    def test_the_persons_value_in_the_config_or_the_shell_wins(self):
        cfg = dict(self.STRATA_CFG, env={"STRATA_HALO_Q4": "0"})
        env = self._child_env(cfg, ["gfx1151"])
        self.assertEqual(env["STRATA_HALO_Q4"], "0")
        self.assertNotIn("STRATA_HALO_Q4_EXACT", env)
        env = self._child_env(dict(self.STRATA_CFG), ["gfx1151"], process_env={"STRATA_HALO_Q4": "0"})
        self.assertEqual(env["STRATA_HALO_Q4"], "0")
        self.assertNotIn("STRATA_HALO_Q4_EXACT", env)
        env = self._child_env(dict(self.STRATA_CFG), ["gfx1100"], process_env={"STRATA_RDNA23": "0"})
        self.assertEqual(env["STRATA_RDNA23"], "0")
        self.assertNotIn("STRATA_RDNA23_EXACT", env)

    def test_the_gguf_build_gets_nothing(self):
        gguf = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "backend": "hip",
                "args": ["--model", "/m/trunk40-UD-Q4_K_XL.gguf", "--ple-gguf", "/m/shard2.gguf"]}
        for archs in (["gfx1151"], ["gfx1100"]):
            env = self._child_env(dict(gguf), archs)
            self.assertFalse([k for k in env if k.startswith(("STRATA_HALO_Q4", "STRATA_RDNA23"))], archs)


if __name__ == "__main__":
    unittest.main()
