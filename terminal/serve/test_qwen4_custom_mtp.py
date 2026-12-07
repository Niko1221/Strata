"""Custom install identity must not disable its already prepared MTP runtime."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind, server
from strata_control import custom_models, drafting, qwen4_family


class CustomMTP(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.runtime = self.root / "mtp-rt"
        self.runtime.mkdir()
        # Presence-only sidecar admission; these are not model weights.
        (self.runtime / "dense.bin").write_bytes(b"present")
        self.trunk = self.root / "trunk40.gguf"
        self.trunk.write_bytes(b"present")

    def config(self, build="UD-IQ3_XXS", backend="cuda"):
        label = "gsq-rco-iq3_xxs"
        return {"arch": qwen4_family.ARCH,
                "exe": "component:strata-q4-lite", "backend": backend,
                "model_name": custom_models.model_alias(qwen4_family.FAMILY, label),
                "args": ["--native", str(self.trunk), "--spec", "2", "--max-context", "1048576"],
                "drafting": "off", "qwen4_mtp": str(self.runtime),
                "qwen4_mtp_mode": "on", "qwen4_mtp_spec": 4,
                **custom_models.run_fields(label, qwen4_family.FAMILY, build, 0, self.root)}

    def args(self, cfg):
        # Only the host inventory is a fixture. The real server, family resolver,
        # directory checks and argument construction execute unchanged.
        arch = 80 if cfg.get("backend") == "cuda" else "gfx1100"
        with mock.patch.object(drafting, "hardware_for", return_value=(cfg.get("backend"), [arch])):
            return server.engine_args(cfg, announce=False)

    def test_existing_custom_gguf_configs_match_official_mtp_arguments(self):
        for backend in ("cuda", "hip"):
            for build in qwen4_family.GGUF_BUILDS:
                with self.subTest(backend=backend, build=build):
                    custom = self.config(build, backend)
                    unchanged = copy.deepcopy(custom)
                    official = {k: v for k, v in custom.items()
                                if k not in {"custom", "display_name", "base_family", "base_model", "custom_bytes", "custom_source"}}
                    official["model_name"] = qwen4_family.model_key(build)
                    actual = self.args(custom)
                    self.assertIn("--mtp", actual)
                    self.assertEqual(actual, self.args(official))
                    self.assertEqual(actual[actual.index("--mtp") + 1], str(self.runtime))
                    self.assertEqual(actual[actual.index("--spec") + 1], "4")
                    self.assertEqual(actual.count("--spec"), 1)
                    self.assertEqual(custom, unchanged)

    def test_missing_dense_remains_optional(self):
        (self.runtime / "dense.bin").unlink()
        self.assertNotIn("--mtp", self.args(self.config()))

    def test_explicit_mtp_off_remains_authoritative(self):
        for change in ({"qwen4_mtp_mode": "off"}, {"mtp": False}):
            with self.subTest(change=change):
                args = self.args({**self.config(), **change})
                self.assertNotIn("--mtp", args)
                self.assertNotIn("--spec-min-p", args)

    def test_missing_custom_marker_is_not_an_identity_override(self):
        cfg = self.config()
        cfg.pop("custom")
        self.assertNotIn("--mtp", self.args(cfg))

    def test_wrong_family_is_not_an_identity_override(self):
        cfg = self.config()
        cfg["base_family"] = "qwen"
        self.assertNotIn("--mtp", self.args(cfg))

    def test_unknown_base_build_is_not_guessed_from_the_label(self):
        cfg = self.config("not-a-published-build")
        cfg["model_name"] = "qwen4-35b-a3b-custom-ultra-ud-iq3_xxs"
        self.assertNotIn("--mtp", self.args(cfg))

    def test_known_official_identity_keeps_precedence(self):
        cfg = self.config("Compact")
        cfg["model_name"] = qwen4_family.model_key("UD-Q4_K_XL")
        self.assertIn("--mtp", self.args(cfg))

    def test_custom_strata_identity_uses_its_existing_base_fields(self):
        cfg = self.config("Compact")
        cfg["args"] = ["--model", str(self.root / "arbitrary-custom.strata")]
        self.assertTrue(qwen4_kind.is_strata_build(cfg))


if __name__ == "__main__":
    unittest.main()
