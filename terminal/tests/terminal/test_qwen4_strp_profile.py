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
            # SYCL writes calibrated when absent (same as write_uniform_profile(backend="sycl"))
            p_sycl = Path(td) / "sycl.bin"
            self.assertEqual(F.ensure_gguf_profile(p_sycl, backend="sycl"), "calibrated")
            self.assertEqual(p_sycl.read_bytes(), bundled)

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


if __name__ == "__main__":
    unittest.main()
