"""#7507: `strata launch --list-presets` and `--plan` read Inkling-2-Mini presets as native builds, as the guided TUI row does."""

from __future__ import annotations

import unittest

from strata_cli.launch import settings as S, store
from tests.terminal.launch_support import Home, run_cli


class InklingPresetTuningWordTests(unittest.TestCase):
    def setUp(self) -> None:
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        store.save(S.LaunchSettings(family="inkling-2-mini", model="SQ-15", context=131072, vision="on"), "Inkling Daily")

    def test_list_presets_says_built_in_not_not_tuned(self) -> None:
        code, out, err = run_cli(["launch", "--list-presets"])
        self.assertEqual(code, 0, err)
        row = next(line for line in out.splitlines() if line.startswith("Inkling Daily"))
        self.assertIn("built-in", row)
        self.assertNotIn("not tuned", row)

    def test_plan_says_tuning_built_in(self) -> None:
        code, out, err = run_cli(["launch", "--plan", "--preset", "Inkling Daily"])
        self.assertEqual(code, 0, err)
        self.assertIn("tuning    built-in", out)


if __name__ == "__main__":
    unittest.main()
