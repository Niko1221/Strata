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
        mock.patch.object(F, "installed_engine_version", return_value="0.1.74"),
    )


def _enter_all(patches):
    for p in patches:
        p.start()


def _exit_all(patches):
    for p in reversed(patches):
        p.stop()


class HaloQ4OffAndNonStrixIdenticalTests(unittest.TestCase):
    """When `STRATA_HALO_Q4` is unset, or on any non-Strix card even when set, everything is byte-identical to base."""

    def _assert_base_behavior(self, backend: str | None, *, archs: list[str] | None = None, env_val: str | None = None):
        clean_env = {k: v for k, v in os.environ.items() if k != F.HALO_Q4_ENV}
        if env_val is not None:
            clean_env[F.HALO_Q4_ENV] = env_val
        det_be = (backend or "cuda")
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
            self.assertFalse(F.parallel_offered("Ultra", backend))
            self.assertEqual(F.parallel_for("Ultra", 96.0, 32768, False, backend=backend), 1)
            self.assertEqual(F.parallel_args(32, "Ultra", backend), [])
            self.assertNotIn("--ple-io", F.STRATA_SERVE_FLAGS)
            self.assertNotIn("--mtp-screen", F.STRATA_SERVE_FLAGS)
            self.assertIn("--ple-io", F.STRATA_SERVE_IGNORED)

            gguf_args = F.gguf_engine_args("/m/trunk40.gguf", "/m/shard2.gguf", pack="/p", profile="/m/prof.bin", ctx=32768, backend=backend)
            self.assertEqual(gguf_args[gguf_args.index("--prefill") + 1], "4096")
            self.assertEqual(F.gguf_run_args(backend), F.GGUF_RUN_ARGS)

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
            self.assertFalse(F.parallel_offered(tier, "cuda"), tier)
            self.assertFalse(F.parallel_offered(tier, "metal"), tier)
        for gguf in F.GGUF_BUILDS:
            self.assertFalse(F.parallel_offered(gguf, "hip"), gguf)
            self.assertEqual(F.parallel_for(gguf, 96.0, 32768, False, backend="hip"), 1, gguf)

        # Measured rule applies on Strix Halo HIP; explicit vram_gib or auto-detected 96 GiB -> 16 (cap)
        self.assertEqual(F.parallel_for("Ultra", 96.0, 32768, False, backend="hip"), 16)
        self.assertEqual(F.parallel_for("Ultra", None, 32768, False, backend="hip"), 16)
        self.assertEqual(F.parallel_for("Compact", 16.0, 32768, False, backend="hip"), F.parallel_default("Compact", 16.0, 32768))
        self.assertEqual(F.parallel_for("Ultra", 16.0, 32768, False, backend="hip"), 1)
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

        # Without explicit --parallel, _with_parallel picks the Strix Halo default (16 for 96 GiB Ultra @ 32K)
        cfg_auto = dict(cfg, args=["--model", "/m/Qwen4-35B-A3B-Ultra.strata", "--ple-gguf", "/m/ple.gguf", "--max-ctx", "32768"])
        out_auto = K.strata_engine_args(cfg_auto, announce=False)
        self.assertEqual(out_auto[out_auto.index("--parallel") + 1], "16")

    def test_gguf_run_args_uses_prefill_auto_on_hip_strix_halo_only(self):
        self.assertEqual(F.GGUF_RUN_ARGS[F.GGUF_RUN_ARGS.index("--prefill") + 1], "4096")   # constant untouched
        hip_args = F.gguf_engine_args("/m/trunk40.gguf", "/m/shard2.gguf", pack="/p", profile="/m/prof.bin", ctx=32768, backend="hip")
        self.assertEqual(hip_args[hip_args.index("--prefill") + 1], "auto")

        for other in ("cuda", None, "metal", "sycl"):
            args = F.gguf_engine_args("/m/trunk40.gguf", "/m/shard2.gguf", pack="/p", profile="/m/prof.bin", ctx=32768, backend=other)
            self.assertEqual(args[args.index("--prefill") + 1], "4096", other)

    def test_child_env_passes_halo_env_vars_through(self):
        with mock.patch.dict(os.environ, {"STRATA_HALO_Q4": "1", "STRATA_HALO_Q4_EXACT": "1"}):
            env = S.child_env({"backend": "hip", "args": []})
        self.assertEqual(env.get("STRATA_HALO_Q4"), "1")
        self.assertEqual(env.get("STRATA_HALO_Q4_EXACT"), "1")


if __name__ == "__main__":
    unittest.main()
