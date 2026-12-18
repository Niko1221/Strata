"""#10202: "unknown argument: --drafting" kept coming back after the person fixed the setting.

A preset saves the advanced settings (--set) of the launch that saved it and puts them back at every start from it. The Docker image starts with
`--preset NAME --save-preset NAME --set ...` from STRATA_SET, so a name taken out of STRATA_SET (a wrong `drafting=DFlash2`) stayed in the preset on the
volume and reached the engine again. `--clear-set` drops the preset's saved values before this command's own --set values are put on, and
`--save-preset` writes the preset again without them."""
from __future__ import annotations

import json
import unittest
from unittest import mock

from strata_cli.launch import settings as S, store
from strata_cli.launch.catalog import Catalog
from strata_cli.launch.runner import Result, Runner
from tests.terminal.launch_support import HW_12, Home, run_cli

FAKE = Result(profile="launch-docker", urls=["http://127.0.0.1:8080"], key=None, tune_word=None, notices=[], config="/x")


class ClearSet(unittest.TestCase):
    def setUp(self):
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        p = mock.patch.object(Catalog, "hardware", lambda self, fresh=False: dict(HW_12, disk_free_gb=500.0))
        p.start()
        self.addCleanup(p.stop)
        r = mock.patch.object(Runner, "run", autospec=True, return_value=FAKE)
        self.run_mock = r.start()
        self.addCleanup(r.stop)

    def start(self, *flags):
        code, out, err = run_cli(["launch", "--no-tui", *flags])
        self.assertEqual(code, 0, err or out)

    def saved(self) -> dict:
        return dict(store.load("docker").extra)

    def started_with(self) -> dict:
        """The settings the launch handed to the runner on the last start."""
        return dict(self.run_mock.call_args[0][0].s.extra)

    def test_the_old_behaviour_a_saved_name_comes_back_without_the_flag(self):
        self.start("--model", "q2_0", "--set", "drafting=DFlash2", "--set", "prefill=8192", "--save-preset", "docker")
        self.assertEqual(self.saved(), {"--drafting": "DFlash2", "--prefill": "8192"})
        self.start("--preset", "docker", "--save-preset", "docker", "--set", "prefill=8192")          # the fixed command line leaves the name out
        self.assertEqual(self.saved(), {"--drafting": "DFlash2", "--prefill": "8192"}, "without --clear-set the saved value is still there (a preset keeps what it saved)")

    def test_clear_set_drops_the_saved_names_from_this_start_and_from_the_saved_preset(self):
        self.start("--model", "q2_0", "--set", "drafting=DFlash2", "--set", "prefill=8192", "--save-preset", "docker")
        self.start("--preset", "docker", "--clear-set", "--save-preset", "docker", "--set", "prefill=8192", "--set", "spec=2")
        self.assertEqual(self.started_with(), {"--prefill": "8192", "--spec": "2"}, "the engine is never handed --drafting again")
        self.assertEqual(self.saved(), {"--prefill": "8192", "--spec": "2"}, "and the next start from the preset does not either")
        self.start("--preset", "docker")                                                              # a later plain start from the preset
        self.assertNotIn("--drafting", self.started_with())

    def test_clear_set_with_no_set_values_empties_the_list(self):
        self.start("--model", "q2_0", "--set", "drafting=DFlash2", "--save-preset", "docker")
        self.start("--preset", "docker", "--clear-set", "--save-preset", "docker")
        self.assertEqual(self.saved(), {})

    def test_clear_set_leaves_the_other_choices_of_the_preset_alone(self):
        self.start("--model", "q2_0", "--context", "64k", "--access", "lan", "--set", "drafting=DFlash2", "--save-preset", "docker")
        self.start("--preset", "docker", "--clear-set", "--save-preset", "docker")
        s = store.load("docker")
        self.assertEqual((s.model.lower(), s.access, s.context), ("q2_0", "lan", 65536))
        self.assertEqual(s.extra, {})

    def test_clear_set_keeps_what_other_flags_saved_in_the_same_table(self):
        """The release review: `extra` also holds --pool-cores, Inkling's --draft and the like. The Docker entry point passes --clear-set at every start, so only the
        names that came from --set may go."""
        self.start("--model", "q2_0", "--pool-cores", "2,4", "--draft", "off", "--cpu-coexec", "2", "--set", "drafting=DFlash2", "--set", "STRATA_PIN_BY_NEED=1",
                   "--save-preset", "docker")
        saved = self.saved()
        self.assertEqual(saved["--pool-cores"], "2,4")
        self.assertEqual(saved["--draft"], "off")
        self.assertEqual(sorted(store.load("docker").set_keys), ["--drafting", "STRATA_PIN_BY_NEED"])
        self.start("--preset", "docker", "--clear-set", "--save-preset", "docker", "--set", "prefill=8192")
        kept = self.saved()
        self.assertEqual(kept, {"--pool-cores": "2,4", "--draft": "off", "--cpu-coexec": "2", "--prefill": "8192"})
        self.assertEqual(self.started_with(), kept, "the engine still gets them, and no longer gets --drafting")
        self.assertEqual(store.load("docker").set_keys, ["--prefill"])
        self.start("--preset", "docker", "--clear-set", "--save-preset", "docker")           # STRATA_SET is empty now
        self.assertEqual(self.saved(), {"--pool-cores": "2,4", "--draft": "off", "--cpu-coexec": "2"})

    def test_a_preset_saved_before_the_names_were_recorded_is_cleared_by_the_legacy_rule(self):
        self.start("--model", "q2_0", "--pool-cores", "2,4", "--draft", "off", "--set", "drafting=DFlash2", "--save-preset", "docker")
        path = store._path("docker")
        data = json.loads(path.read_text(encoding="utf-8"))
        data.pop("set_keys")                                                                   # what an earlier Strata wrote
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIsNone(store.load("docker").set_keys)
        self.start("--preset", "docker", "--clear-set", "--save-preset", "docker", "--set", "prefill=8192")
        self.assertEqual(self.saved(), {"--pool-cores": "2,4", "--draft": "off", "--prefill": "8192"}, "the stale --drafting goes, the other flags' values stay")
        self.assertEqual(store.load("docker").set_keys, ["--prefill"])

    def test_the_flag_is_in_the_help(self):
        code, out, _ = run_cli(["launch", "--help"])
        self.assertIn("--clear-set", out)


if __name__ == "__main__":
    unittest.main()
