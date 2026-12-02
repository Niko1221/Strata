"""Hakua retains its dedicated DeepSeek route after the upstream retirement.

The upstream retirement-entry assertions do not apply to that fork feature.
Keep the admission, context limits and dedicated engine selection exercised here.
Additional actual-child admission coverage is in serve/test_native_family.py.
"""
from __future__ import annotations

import unittest
from unittest import mock

import setup
from serve import frontend, server
from strata_cli.launch import runner, settings
from strata_control import dsv41_context, engine_component


class ForkDeepSeekEntryPoints(unittest.TestCase):
    def test_model_remains_in_the_fork_multi_file_catalog(self):
        family = setup.MULTI_FILE_FAMILIES["deepseek41"]
        self.assertTrue(family["models"])
        self.assertEqual(family["tag"], "deepseek-v4.1-flash-")

    def test_launch_uses_the_dedicated_engine_route(self):
        launch = runner.Runner.__new__(runner.Runner)
        launch.s = settings.LaunchSettings(family="deepseek41", model="IST-DAS-2.00bpw")
        launch._catalog = mock.Mock()
        launch.catalog.strata.multi_family.return_value = setup.MULTI_FILE_FAMILIES["deepseek41"]
        launch.warn_wsl_amd = mock.Mock()
        launch.emit = mock.Mock()
        with mock.patch.object(engine_component, "status", side_effect=AssertionError("Qwen component used")):
            launch.ensure_engine()
        self.assertIn("own engine package", launch.emit.call_args.args[1])

    def test_deepseek_tokenizer_selects_its_own_api_family(self):
        self.assertEqual(server.arch_from_tokenizer(None, "deepseek3"), "deepseek41")
        self.assertEqual(server.default_model_name({"arch": "deepseek41"}), "deepseek-v4.1-flash")
        self.assertEqual(server.arch_from_tokenizer("qwen35moe", "deepseek3"), "qwen35moe")

    def test_model_context_limits_still_refuse_impossible_sizes(self):
        self.assertEqual(dsv41_context.problem(131072, 262144), "")
        self.assertTrue(dsv41_context.problem(262145, 262144))
        self.assertTrue(dsv41_context.problem(1048577))

    def test_deepseek_numeric_effort_survives_official_hy4_api(self):
        try:
            frontend.use_family("deepseek41")
            self.assertEqual(frontend.effort_kwargs(100), {"reasoning_effort": 100})
            with self.assertRaises(ValueError):
                frontend.effort_kwargs(101)
            frontend.use_family("hy4-flash")
            self.assertEqual(frontend.effort_kwargs("none"), {"reasoning_effort": "no_think"})
        finally:
            frontend.use_family(None)
