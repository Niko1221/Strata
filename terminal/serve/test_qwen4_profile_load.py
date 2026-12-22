"""The saved CUDA GGUF run config receives the calibrated expert profile at Load."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from serve.server import refresh_qwen4_gguf_profile
from strata_control import qwen4_family as family


class LoadProfileTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name).resolve()
        self.profile = folder / family.GGUF_PROFILE_FILE
        self.cfg = {
            "cwd": str(folder), "arch": family.ARCH, "model_name": family.model_key("UD-Q4_K_XL"),
            "args": ["--native", str(folder / "trunk.gguf"), "--ple-gguf", str(folder / "ple.gguf"),
                     "--expert-profile", str(self.profile)],
        }
        family.write_uniform_profile(self.profile, env={family.STRP_PROFILE_ENV: "0"})

    def test_existing_uniform_profile_is_migrated(self):
        self.assertTrue(family.is_uniform_profile_file(self.profile))
        refresh_qwen4_gguf_profile(self.cfg, {})
        self.assertEqual(self.profile.read_bytes(), family.load_calibrated_profile())

    def test_missing_managed_profile_is_published(self):
        self.profile.unlink()
        refresh_qwen4_gguf_profile(self.cfg, {})
        self.assertEqual(self.profile.read_bytes(), family.load_calibrated_profile())

    def test_off_switch_preserves_uniform_profile(self):
        refresh_qwen4_gguf_profile(self.cfg, {family.STRP_PROFILE_ENV: "0"})
        self.assertTrue(family.is_uniform_profile_file(self.profile))

    def test_custom_content_is_preserved(self):
        self.profile.write_bytes(b"the person's measured expert ranks")
        refresh_qwen4_gguf_profile(self.cfg, {})
        self.assertEqual(self.profile.read_bytes(), b"the person's measured expert ranks")

    def test_explicit_profile_override_is_preserved_even_if_uniform(self):
        self.cfg["user_args"] = ["--expert-profile", str(self.profile)]
        refresh_qwen4_gguf_profile(self.cfg, {})
        self.assertTrue(family.is_uniform_profile_file(self.profile))

    def test_profile_outside_managed_path_is_left_alone(self):
        self.cfg["args"][:2] = ["--native", str(self.profile.parent / "other" / "trunk.gguf")]
        refresh_qwen4_gguf_profile(self.cfg, {})
        self.assertTrue(family.is_uniform_profile_file(self.profile))

    def test_non_cuda_and_other_builds_are_unchanged(self):
        for backend in ("hip", "sycl", "metal"):
            with self.subTest(backend=backend):
                refresh_qwen4_gguf_profile({**self.cfg, "backend": backend}, {})
                self.assertTrue(family.is_uniform_profile_file(self.profile))
        refresh_qwen4_gguf_profile({**self.cfg, "model_name": family.model_key("Compact")}, {})
        self.assertTrue(family.is_uniform_profile_file(self.profile))

    def test_io_error_does_not_prevent_startup(self):
        with mock.patch.object(family, "ensure_gguf_profile", side_effect=PermissionError):
            refresh_qwen4_gguf_profile(self.cfg, {})
        self.assertTrue(family.is_uniform_profile_file(self.profile))
