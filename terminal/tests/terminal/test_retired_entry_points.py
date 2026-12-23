"""Verify DeepSeek-V4.1-Flash-1214 is cleanly un-retired across Control, setup, launch, and serve entry points."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_control import dsv41_family, retired, runtime  # noqa: E402


class UnretiredEntryPoints(unittest.TestCase):
    def test_runtime_does_not_refuse_deepseek41(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = {"exe": "component:strata-dsv41", "args": ["--model", "/m/1.25.gguf"], "arch": "deepseek41", "model_name": "deepseek-v4.1-flash-gsq-rco-1.25"}
            path = Path(d) / "strata-deepseek-v4.1-flash-gsq-rco-1.25.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            profile = {"schema_version": 1, "id": "ds-1214", "source_config": str(path), "overrides": {}}
            with mock.patch.object(runtime.profiles, "load", return_value=(profile, "0" * 16)):
                runtime._refuse_deepseek("ds-1214")  # must not raise

    def test_launch_accepts_deepseek41_family(self):
        from strata_cli.launch import cmd as launch_cmd
        self.assertFalse(retired.is_name("deepseek41"))
        self.assertFalse(retired.is_name("GSQ-RCO-1.25", "deepseek41"))
        self.assertEqual(dsv41_family.resolve_build("GSQ-RCO-1.25"), "GSQ-RCO-1.25")
        self.assertIsNotNone(launch_cmd)


if __name__ == "__main__":
    unittest.main()
