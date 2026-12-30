"""Wave-0 P0 regression tests for v0.2.48: #12528 (api_key preservation), #11968 (ROCm 7.14.1), #12070 (Mac NemoChonk metal planner)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

import setup  # noqa: E402
from strata_cli.launch import runner, settings as launch_settings  # noqa: E402
from strata_control import cfg_paths, profiles, runtime  # noqa: E402


class TestP0SecurityApiKey12528(unittest.TestCase):
    def test_carry_over_preserves_manual_api_key(self):
        old = {"api_key": "sk-manual-secret-42", "args": ["--ctx", "131072"]}
        new = {"args": ["--ctx", "131072"]}
        kept = setup.carry_over(old, new)
        self.assertEqual(new.get("api_key"), "sk-manual-secret-42")
        self.assertIn("api_key", kept)

        new_blank = {"api_key": "", "args": ["--ctx", "131072"]}
        setup.carry_over(old, new_blank)
        self.assertEqual(new_blank.get("api_key"), "sk-manual-secret-42")

        new_explicit_none = {"api_key": "none", "args": ["--ctx", "131072"]}
        setup.carry_over(old, new_explicit_none)
        self.assertEqual(new_explicit_none.get("api_key"), "none")

    def test_derive_config_preserves_manual_api_key_unless_no_key(self):
        base = {"exe": "component:strata-engine", "tokenizer": "/tok", "args": [], "api_key": "sk-manual-secret-42"}
        cfg = runner.derive_config(base, launch_settings.LaunchSettings(access="local"), bool_flags=frozenset())
        self.assertEqual(cfg.get("api_key"), "sk-manual-secret-42")

        cfg_no_key = runner.derive_config(base, launch_settings.LaunchSettings(access="local", no_key=True), bool_flags=frozenset())
        self.assertNotIn("api_key", cfg_no_key)

        cfg_override = runner.derive_config(base, launch_settings.LaunchSettings(access="local", api_key="sk-new"), bool_flags=frozenset())
        self.assertEqual(cfg_override.get("api_key"), "sk-new")

    def test_cfg_paths_never_rewrites_api_key(self):
        cfg = {"api_key": "/opt/strata/components/control/0.1.90/secret", "args": []}
        resolved, found, lost = cfg_paths.resolve_config(cfg)
        self.assertEqual(resolved["api_key"], cfg["api_key"])
        self.assertEqual(found, [])
        self.assertEqual(lost, [])

    def test_runtime_start_fails_closed_if_api_key_cleared(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "strata-test.json"
            src.write_text(json.dumps({"exe": "e", "tokenizer": "t", "args": [], "api_key": "sk-secret"}), encoding="utf-8")
            self.assertEqual(runtime._nonempty_api_key(src), "sk-secret")
            runtime._assert_api_key_intact(src, "sk-secret")
            # Simulate a buggy pre-start rewrite blanking api_key
            src.write_text(json.dumps({"exe": "e", "tokenizer": "t", "args": [], "api_key": ""}), encoding="utf-8")
            with self.assertRaises(profiles.ProfileError) as ctx:
                runtime._assert_api_key_intact(src, "sk-secret")
            self.assertEqual(ctx.exception.exit_code, 6)
            self.assertIn("api_key", str(ctx.exception))


class TestP0Rocm11968AndMacPlanner12070(unittest.TestCase):
    def test_rocm_default_is_7_14_1(self):
        self.assertEqual(setup.ROCM_VERSION_DEFAULT, "7.14.1")

    def test_mac_nemochonk_planner_uses_metal_backend(self):
        s = launch_settings.LaunchSettings(family="nemochonk", model="gsq-rco-iq3_xxs", context=4096, vision="off", drafting="off")
        notices = launch_settings.check_nemochonk(
            s, vram_gb=32.0, ram_gb=32.0, unified=True, vendor="apple",
            cards=[{"vendor": "apple", "vram_gb": 32.0, "unified_gb": 32.0, "usable": True}],
        )
        texts = " ".join(f"{n.text} {getattr(n, 'hint', '')} {getattr(n, 'why', '')}" for n in notices).lower()
        # Metal treats spill as not fitting on 32 GB Mac (not "It runs, slowly" SSD offload from CUDA planner).
        self.assertNotIn("it runs, slowly", texts)
        self.assertTrue("does not fit" in texts or "would stop" in texts or "more memory" in texts, texts)


if __name__ == "__main__":
    unittest.main()
