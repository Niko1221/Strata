"""(#8489) A profile value a person set by hand (`strata profile set NAME parallel=1`, the control app, an edit) is never overwritten by a launch.

A launch used to replace the profile's overrides as a set (host, port, parallel from the launch's own choice): `parallel=1` set by hand was back at
16 after the next launch, and `max_queue` was dropped. The profile now records which overrides were set by hand (`hand_set`); a launch keeps those and says in
one line what it would have used and how to change it. Values a launch wrote itself are still updated by later launches, and a profile made before the marker
existed has none, so nothing changes for it until the person sets a value.

    python -m pytest tests/terminal/test_profile_hand_set_8489.py
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest import mock

from strata_cli.launch import settings as S
from strata_cli.launch.runner import Runner
from strata_control import profiles
from strata_control import qwen4_family as F
from tests.terminal.launch_support import Home, catalog
from tests.terminal.test_qwen4_parallel_backend import CFG, HW_NVIDIA, ready
import serve.server  # noqa: F401


class HandSetSurvivesLaunch(unittest.TestCase):
    def setUp(self):
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        for patch in (mock.patch.object(Runner, "intel_chosen", lambda self: False), ready()):
            patch.start()
            self.addCleanup(patch.stop)
        self.cfg = Path(self.home.base) / "cfg.json"
        self.cfg.write_text(json.dumps(CFG), encoding="utf-8")
        self.lines = []

    def launch(self, *, port=8080, parallel=None):
        s = S.LaunchSettings(family="qwen4-35b-a3b", model="Compact", context=32768, tune="skip", parallel=parallel, port=port)
        r = Runner(s, catalog=catalog(HW_NVIDIA), emit=self.lines.append)
        with mock.patch("strata_cli.launch.runner.engine_backend", lambda: "cuda"):
            r.ensure_profile(self.cfg)
        return r, profiles.load(r.profile)[0]

    def said(self):
        return [ev.text for ev in self.lines if "Keeping your saved" in ev.text]

    def test_a_launch_alone_writes_what_it_chooses_and_marks_nothing(self):
        _, prof = self.launch()
        self.assertGreater(prof["overrides"]["parallel"], 1, "the card runs more than one request: the test would prove nothing otherwise")
        self.assertNotIn("hand_set", prof)
        self.assertEqual(self.said(), [])

    def test_parallel_set_by_hand_stays_through_the_next_launch_and_a_line_says_so(self):
        r, prof = self.launch()
        launch_wrote = prof["overrides"]["parallel"]
        profiles.set_values(r.profile, ["parallel=1"])
        _, prof = self.launch()
        self.assertEqual(prof["overrides"]["parallel"], 1)
        self.assertEqual(prof["hand_set"], ["parallel"])
        [line] = self.said()
        self.assertIn(f"parallel=1", line)
        self.assertIn(f"would have used parallel={launch_wrote}", line)
        self.assertIn(f"strata profile set {r.profile} parallel=<value>", line)

    def test_a_hand_set_value_equal_to_the_launchs_choice_says_nothing(self):
        r, prof = self.launch()
        profiles.set_values(r.profile, [f"parallel={prof['overrides']['parallel']}"])
        self.lines.clear()
        _, prof = self.launch()
        self.assertEqual(prof["hand_set"], ["parallel"])
        self.assertEqual(self.said(), [])

    def test_values_the_launch_wrote_are_still_updated_beside_a_hand_set_one(self):
        r, _ = self.launch(port=8080)
        profiles.set_values(r.profile, ["parallel=1", "max_queue=7"])
        _, prof = self.launch(port=8091)
        self.assertEqual(prof["overrides"]["port"], 8091, "the port was written by a launch: a later launch may change it")
        self.assertEqual((prof["overrides"]["parallel"], prof["overrides"]["max_queue"]), (1, 7))
        self.assertEqual(prof["hand_set"], ["max_queue", "parallel"])

    def test_a_port_set_by_hand_wins_over_the_launchs_port(self):
        r, _ = self.launch(port=8080)
        profiles.set_values(r.profile, ["port=9000"])
        _, prof = self.launch(port=8091)
        self.assertEqual(prof["overrides"]["port"], 9000)
        [line] = self.said()
        self.assertIn("port=9000", line)
        self.assertIn("port=8091", line)

    def test_a_profile_from_before_the_marker_is_treated_as_written_by_a_launch(self):
        r, prof = self.launch()
        old = {k: v for k, v in prof.items() if k != "hand_set"}
        old["overrides"] = {**old["overrides"], "parallel": 3}
        profiles.save(r.profile, old, expected_revision=profiles.load(r.profile)[1])
        _, prof = self.launch()
        self.assertEqual(prof["overrides"]["parallel"], profiles.load(r.profile)[0]["overrides"]["parallel"])
        self.assertNotEqual(prof["overrides"]["parallel"], 3, "no marker: the launch's number replaces it, as before")
        self.assertEqual(self.said(), [])

    def test_taking_a_value_away_lets_a_launch_write_it_again(self):
        r, _ = self.launch()
        profiles.set_values(r.profile, ["parallel=1"])
        cur, rev = profiles.load(r.profile)
        proposed = profiles.with_hand_set(cur, {**cur, "overrides": {k: v for k, v in cur["overrides"].items() if k != "parallel"}})
        profiles.save(r.profile, proposed, expected_revision=rev)
        self.assertNotIn("hand_set", profiles.load(r.profile)[0])
        _, prof = self.launch()
        self.assertGreater(prof["overrides"]["parallel"], 1)


class MarkerFormat(unittest.TestCase):
    def test_the_marker_is_checked_and_optional(self):
        base = {"schema_version": 1, "id": "p", "source_config": str(Path("/").resolve() / "x.json"), "overrides": {"parallel": 2}}
        profiles.validate_profile(base)
        profiles.validate_profile({**base, "hand_set": ["parallel"]})
        for bad in ("parallel", ["nope"], ["parallel", "parallel"], [3]):
            with self.assertRaises(profiles.ProfileError, msg=str(bad)):
                profiles.validate_profile({**base, "hand_set": bad})
        self.assertEqual(profiles.hand_set_keys({**base, "hand_set": ["parallel", "port"]}), ["parallel"], "a marked key that is not in the overrides does not count")
        self.assertEqual(profiles.hand_set_keys(base), [])


if __name__ == "__main__":
    unittest.main()
