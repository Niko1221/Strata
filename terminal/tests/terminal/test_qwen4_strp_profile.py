"""Unit tests for calibrated STRP v1 GGUF expert-profile publication and migration (PR 1)."""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from strata_cli.launch import adopt
from strata_control import qwen4_family as F


class Qwen4StrpProfileTests(unittest.TestCase):
    def test_fresh_cuda_writes_calibrated_atomically(self):
        bundled = F.CALIBRATED_PROFILE_FILE.read_bytes()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / F.GGUF_PROFILE_FILE
            status = F.ensure_gguf_profile(out, backend="cuda")
            self.assertEqual(status, "calibrated")
            self.assertEqual(out.read_bytes(), bundled)
            self.assertFalse(out.with_name(out.name + ".part").exists())

    def test_migrates_known_uniform_profile_on_cuda(self):
        bundled = F.CALIBRATED_PROFILE_FILE.read_bytes()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / F.GGUF_PROFILE_FILE
            F.write_uniform_profile(out, backend="cuda")
            self.assertTrue(F.is_uniform_profile_file(out))
            self.assertEqual(hashlib.sha256(out.read_bytes()).hexdigest(), F.UNIFORM_PROFILE_40X256_SHA256)

            status = F.ensure_gguf_profile(out, backend="cuda")
            self.assertEqual(status, "migrated")
            self.assertEqual(out.read_bytes(), bundled)
            self.assertFalse(F.is_uniform_profile_file(out))

            # Second call is a no-op preserving the already-calibrated file.
            self.assertEqual(F.ensure_gguf_profile(out, backend="cuda"), "existing")

    def test_preserves_custom_ranks_on_cuda(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / F.GGUF_PROFILE_FILE
            custom = bytearray(F._uniform_profile_bytes())
            # Flip one non-header byte so it represents a custom / learned profile.
            custom[-1] ^= 0x01
            out.write_bytes(bytes(custom))
            self.assertFalse(F.is_uniform_profile_file(out))

            status = F.ensure_gguf_profile(out, backend="cuda")
            self.assertEqual(status, "existing")
            self.assertEqual(out.read_bytes(), bytes(custom))

    def test_missing_or_corrupt_calibrated_falls_back_to_uniform(self):
        uniform = F._uniform_profile_bytes()
        with tempfile.TemporaryDirectory() as td:
            out_missing = Path(td) / "missing.bin"
            status = F.ensure_gguf_profile(out_missing, backend="cuda", calibrated_path=Path(td) / "absent.bin")
            self.assertEqual(status, "uniform")
            self.assertEqual(out_missing.read_bytes(), uniform)

            corrupt = Path(td) / "corrupt.bin"
            corrupt.write_bytes(b"BAD!" + b"\x00" * 64)
            out_corrupt = Path(td) / "corrupt_out.bin"
            status = F.ensure_gguf_profile(out_corrupt, backend="cuda", calibrated_path=corrupt)
            self.assertEqual(status, "uniform")
            self.assertEqual(out_corrupt.read_bytes(), uniform)

            # Existing uniform file is untouched if calibrated source is unavailable.
            status = F.ensure_gguf_profile(out_missing, backend="cuda", calibrated_path=corrupt)
            self.assertEqual(status, "existing")
            self.assertEqual(out_missing.read_bytes(), uniform)

    def test_non_cuda_backends_preserve_existing_behavior(self):
        bundled = F.CALIBRATED_PROFILE_FILE.read_bytes()
        uniform = F._uniform_profile_bytes()
        with tempfile.TemporaryDirectory() as td:
            # SYCL writes calibrated when absent AND migrates stock uniform profile (U1 / #11100) while preserving custom profiles
            p_sycl = Path(td) / "sycl.bin"
            self.assertEqual(F.ensure_gguf_profile(p_sycl, backend="sycl"), "calibrated")
            self.assertEqual(p_sycl.read_bytes(), bundled)
            p_sycl_uni = Path(td) / "sycl_uni.bin"
            p_sycl_uni.write_bytes(uniform)
            self.assertEqual(F.ensure_gguf_profile(p_sycl_uni, backend="sycl"), "migrated")
            self.assertEqual(p_sycl_uni.read_bytes(), bundled)
            self.assertEqual(F.ensure_gguf_profile(p_sycl_uni, backend="sycl"), "existing")
            custom_sycl = bytearray(uniform)
            custom_sycl[-1] ^= 0x5A
            p_sycl_custom = Path(td) / "sycl_custom.bin"
            p_sycl_custom.write_bytes(bytes(custom_sycl))
            self.assertEqual(F.ensure_gguf_profile(p_sycl_custom, backend="sycl"), "existing")
            self.assertEqual(p_sycl_custom.read_bytes(), bytes(custom_sycl))

            # HIP without STRATA_HALO_Q4 writes uniform and does NOT migrate an existing uniform file
            p_hip = Path(td) / "hip.bin"
            self.assertEqual(F.ensure_gguf_profile(p_hip, backend="hip", env={}), "uniform")
            self.assertEqual(p_hip.read_bytes(), uniform)
            self.assertEqual(F.ensure_gguf_profile(p_hip, backend="hip", env={}), "existing")
            self.assertEqual(p_hip.read_bytes(), uniform)

            # Metal writes uniform when absent and never mutates existing files
            p_metal = Path(td) / "metal.bin"
            self.assertEqual(F.ensure_gguf_profile(p_metal, backend="metal"), "uniform")
            self.assertEqual(p_metal.read_bytes(), uniform)

    def test_adopt_gguf_publishes_and_migrates_calibrated_profile(self):
        bundled = F.CALIBRATED_PROFILE_FILE.read_bytes()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            folder = root / "model"
            folder.mkdir()
            (folder / F.gguf_trunk_view("UD-Q4_K_XL")).write_bytes(b"trunk")
            (folder / F.gguf_files("UD-Q4_K_XL")["shard2"][0]).write_bytes(b"ple")
            tok = data_dir / "packs" / (F.TAG + "UD-Q4_K_XL").lower() / "tokenizer"
            tok.mkdir(parents=True)
            (tok / "vocab.json").write_text("{}", encoding="utf-8")

            kw = dict(
                family="qwen4-35b-a3b",
                model="UD-Q4_K_XL",
                model_dir=folder,
                data_dir=data_dir,
                src=HERE,
                context=32768,
                kv="int8",
                model_name=F.model_key("UD-Q4_K_XL"),
                family_def={},
                log=root / "run.log",
                backend="cuda",
                vram_gb=8.0,
                ram_gb=64.0,
            )

            # 1) Fresh adopt on CUDA writes calibrated profile.
            cfg, problems = adopt.plan(**kw)
            self.assertEqual(problems, [])
            self.assertIsNotNone(cfg)
            prof = folder / F.GGUF_PROFILE_FILE
            self.assertTrue(prof.is_file())
            self.assertEqual(prof.read_bytes(), bundled)

            # 2) Existing stock uniform profile is migrated in place on adopt.
            F.write_uniform_profile(prof, backend="cuda")
            self.assertTrue(F.is_uniform_profile_file(prof))
            cfg2, problems2 = adopt.plan(**kw)
            self.assertEqual(problems2, [])
            self.assertIsNotNone(cfg2)
            self.assertEqual(prof.read_bytes(), bundled)

            # 3) Custom profile is preserved untouched on adopt.
            custom = bytearray(F._uniform_profile_bytes())
            custom[-1] ^= 0xFF
            prof.write_bytes(bytes(custom))
            cfg3, problems3 = adopt.plan(**kw)
            self.assertEqual(problems3, [])
            self.assertIsNotNone(cfg3)
            self.assertEqual(prof.read_bytes(), bytes(custom))

            # 4) Read-only failure while migrating an existing file still keeps --expert-profile.
            F.write_uniform_profile(prof, backend="cuda")
            with mock.patch.object(F, "ensure_gguf_profile", side_effect=OSError("read-only")):
                cfg4, problems4 = adopt.plan(**kw)
            self.assertEqual(problems4, [])
            self.assertIn("--expert-profile", cfg4["args"])


class Qwen4StrpOffSwitchTests(unittest.TestCase):
    """STRATA_QWEN4_STRP_PROFILE=0 (owner, 2026-12-16: PR 1 "on by default, with an off switch") and the Windows in-place-replace guard."""

    def test_the_switch_reads_the_environment_and_the_env_argument(self):
        self.assertTrue(F.strp_profile_on({}))
        self.assertTrue(F.strp_profile_on({"STRATA_QWEN4_STRP_PROFILE": "1"}))
        self.assertTrue(F.strp_profile_on({"STRATA_QWEN4_STRP_PROFILE": ""}))
        for off in ("0", "off", "OFF", "false", "No", " 0 "):
            self.assertFalse(F.strp_profile_on({"STRATA_QWEN4_STRP_PROFILE": off}), off)
        with mock.patch.dict(os.environ, {"STRATA_QWEN4_STRP_PROFILE": "0"}):
            self.assertFalse(F.strp_profile_on())
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_QWEN4_STRP_PROFILE", None)
            self.assertTrue(F.strp_profile_on())

    def test_off_fresh_install_writes_the_uniform_profile(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sub" / F.GGUF_PROFILE_FILE
            status = F.ensure_gguf_profile(out, backend="cuda", env={"STRATA_QWEN4_STRP_PROFILE": "0"})
            self.assertEqual(status, "uniform")
            self.assertEqual(hashlib.sha256(out.read_bytes()).hexdigest(), F.UNIFORM_PROFILE_40X256_SHA256)
            self.assertFalse(out.with_name(out.name + ".part").exists())

    def test_off_does_not_migrate_a_uniform_profile(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / F.GGUF_PROFILE_FILE
            F.write_uniform_profile(out, backend="cuda")
            before = out.read_bytes()
            self.assertEqual(F.ensure_gguf_profile(out, backend="cuda", env={"STRATA_QWEN4_STRP_PROFILE": "0"}), "existing")
            self.assertEqual(out.read_bytes(), before)

    def test_off_keeps_an_already_published_calibrated_profile(self):
        bundled = F.CALIBRATED_PROFILE_FILE.read_bytes()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / F.GGUF_PROFILE_FILE
            self.assertEqual(F.ensure_gguf_profile(out, backend="cuda"), "calibrated")           # on: published
            self.assertEqual(F.ensure_gguf_profile(out, backend="cuda", env={"STRATA_QWEN4_STRP_PROFILE": "0"}), "existing")
            self.assertEqual(out.read_bytes(), bundled)                                          # off afterwards: not reverted, not touched

    def test_off_reads_the_process_environment_by_default(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"STRATA_QWEN4_STRP_PROFILE": "off"}):
            out = Path(td) / F.GGUF_PROFILE_FILE
            self.assertEqual(F.ensure_gguf_profile(out, backend="cuda"), "uniform")
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"STRATA_QWEN4_STRP_PROFILE": "1"}):
            out = Path(td) / F.GGUF_PROFILE_FILE
            self.assertEqual(F.ensure_gguf_profile(out, backend="cuda"), "calibrated")

    def test_off_leaves_the_other_backends_alone(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / F.GGUF_PROFILE_FILE
            F.ensure_gguf_profile(out, backend="sycl", env={"STRATA_QWEN4_STRP_PROFILE": "0"})
            self.assertEqual(out.read_bytes(), F.CALIBRATED_PROFILE_FILE.read_bytes())          # SYCL keeps its own calibrated profile: the switch is for the CUDA GGUF install

    def test_a_locked_file_keeps_the_uniform_profile_instead_of_stopping_setup(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / F.GGUF_PROFILE_FILE
            F.write_uniform_profile(out, backend="cuda")
            before = out.read_bytes()
            real_replace = os.replace

            def locked(src, dst):
                if str(dst) == str(out):
                    raise PermissionError(13, "The process cannot access the file because it is being used by another process")
                return real_replace(src, dst)

            with mock.patch("os.replace", side_effect=locked):
                status = F.ensure_gguf_profile(out, backend="cuda")
            self.assertEqual(status, "existing")
            self.assertEqual(out.read_bytes(), before)                                           # the running engine's profile is intact
            self.assertFalse(out.with_name(out.name + ".part").exists())                         # no half-published copy left behind
            self.assertEqual(F.ensure_gguf_profile(out, backend="cuda"), "migrated")             # the next setup, with the file free, migrates

    def test_a_failing_fresh_publish_still_raises(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / F.GGUF_PROFILE_FILE
            with mock.patch("os.replace", side_effect=PermissionError(13, "denied")):
                with self.assertRaises(PermissionError):
                    F.ensure_gguf_profile(out, backend="cuda")                                   # nothing to keep: setup reports it as before


if __name__ == "__main__":
    unittest.main()
