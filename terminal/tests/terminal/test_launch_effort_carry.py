"""#8146: the thinking level the desktop app saves in the installed config is not replaced by the level the last start ran with.

`strata launch` carries the thinking level from the previous launch copy (so a bare launch keeps an earlier `--effort off`). The desktop app writes the level into the
installed (base) config instead, so that carry put the old level back at every start. The launch copy now records what the installed config said when it was made:
an installed config that says something else is the newer choice.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_cli.launch import runner as R    # noqa: E402


def base(effort="high"):
    return {"exe": "component:strata-engine", "args": ["--ctx", "65536"], "port": 8095, "effort": effort}


class EffortCarry(unittest.TestCase):
    def test_a_bare_launch_keeps_the_level_an_earlier_launch_ran_with(self):
        prev = {**base("high"), "effort": "off", R.EFFORT_BASE_KEY: {"effort": "high"}}      # `--effort off` was given earlier; the installed config still says high
        cfg = base("high")
        R.carry_settings(cfg, prev, effort_asked=False, base=base("high"))
        self.assertEqual(cfg["effort"], "off")

    def test_a_level_saved_in_the_installed_config_since_then_wins(self):
        prev = {**base("high"), R.EFFORT_BASE_KEY: {"effort": "high"}}
        cfg = base("xhigh")                                  # the app saved X-High in the installed config
        R.carry_settings(cfg, prev, effort_asked=False, base=base("xhigh"))
        self.assertEqual(cfg["effort"], "xhigh")

    def test_a_launch_copy_without_a_record_behaves_as_before(self):
        prev = {**base("high"), "effort": "low"}
        cfg = base("xhigh")
        R.carry_settings(cfg, prev, effort_asked=False, base=base("xhigh"))
        self.assertEqual(cfg["effort"], "low")

    def test_an_explicit_level_on_the_command_line_is_not_touched_by_the_carry(self):
        prev = {**base("high"), "effort": "low", R.EFFORT_BASE_KEY: {"effort": "high"}}
        cfg = base("high")
        cfg["effort"] = "xhigh"
        R.carry_settings(cfg, prev, effort_asked=True, base=base("high"))
        self.assertEqual(cfg["effort"], "xhigh")

    def test_the_other_settings_are_still_carried(self):
        prev = {**base("high"), "idle_unload_s": 90, R.EFFORT_BASE_KEY: {"effort": "high"}}
        cfg = base("xhigh")
        R.carry_settings(cfg, prev, effort_asked=False, base=base("xhigh"))
        self.assertEqual(cfg["idle_unload_s"], 90)
        self.assertEqual(cfg["effort"], "xhigh")

    def test_the_derived_copy_records_the_installed_level_and_a_second_start_keeps_the_saved_one(self):
        from strata_cli.launch import settings as L
        from strata_control import tune_knobs
        first = R.derive_config(base("high"), L.LaunchSettings(), bool_flags=tune_knobs.BOOL_FLAGS)
        self.assertEqual(first[R.EFFORT_BASE_KEY], {"effort": "high"})
        second = R.derive_config(base("xhigh"), L.LaunchSettings(), bool_flags=tune_knobs.BOOL_FLAGS, prev=first)
        self.assertEqual(second["effort"], "xhigh")
        self.assertEqual(second[R.EFFORT_BASE_KEY], {"effort": "xhigh"})
        third = R.derive_config(base("xhigh"), L.LaunchSettings(), bool_flags=tune_knobs.BOOL_FLAGS, prev=second)
        self.assertEqual(third["effort"], "xhigh")
        # no level in the installed config: no record
        bare = R.derive_config({"exe": "x", "args": [], "port": 8095}, L.LaunchSettings(), bool_flags=tune_knobs.BOOL_FLAGS)
        self.assertNotIn(R.EFFORT_BASE_KEY, bare)


if __name__ == "__main__":
    unittest.main()
