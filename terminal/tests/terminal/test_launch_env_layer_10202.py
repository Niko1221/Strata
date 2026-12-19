"""#10202: "unknown argument: --drafting" kept coming back after the person fixed the setting.

A preset saves the advanced settings (--set) of the launch that saved it and puts them back at every start. The Docker image starts with
`--preset NAME --save-preset NAME` and STRATA_SET, so a name taken out of STRATA_SET stayed in the preset on the volume and reached the engine again.

STRATA_SET now goes to `--env-set`: a layer of its own in the preset (`env_extra`) that is REPLACED whole at every start and merged over the table when the server is
built. The table (`extra`: flags, the Advanced screen, `--set`, Del-'off') is never touched by it, so nothing a person saved can be lost, and a stale value an older image
wrote into the table is taken out by name with `--unset`."""
from __future__ import annotations

import json
import unittest
from unittest import mock

from strata_cli.launch import settings as S, store
from strata_cli.launch.catalog import Catalog
from strata_cli.launch.runner import Result, Runner, derive_config
from strata_control import drafting, tune_knobs
from tests.terminal.launch_support import HW_12, Home, run_cli

FAKE = Result(profile="launch-docker", urls=["http://127.0.0.1:8080"], key=None, tune_word=None, notices=[], config="/x")


class EnvLayer(unittest.TestCase):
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
        return out + err

    def saved(self) -> S.LaunchSettings:
        return store.load("docker")

    def started_with(self) -> dict:
        return dict(self.run_mock.call_args[0][0].s.effective_extra)

    def made_preset(self):
        """A preset holding what flags saved (--pool-cores, Inkling's --draft off, --cpu-coexec) and a --set value."""
        self.start("--model", "q2_0", "--pool-cores", "2,4", "--draft", "off", "--cpu-coexec", "2", "--set", "prefill=4096", "--save-preset", "docker")

    def test_env_set_replaces_the_layer_whole_and_never_touches_the_table(self):
        self.made_preset()
        table = dict(self.saved().extra)
        self.assertEqual(table, {"--pool-cores": "2,4", "--draft": "off", "--cpu-coexec": "2", "--prefill": "4096"})
        self.start("--preset", "docker", "--save-preset", "docker", "--env-set", "drafting=DFlash2 spec=2")
        self.assertEqual(self.saved().env_extra, {"--drafting": "DFlash2", "--spec": "2"})
        self.assertEqual(self.saved().extra, table, "the table is exactly as it was")
        self.assertEqual(self.started_with(), {**table, "--drafting": "DFlash2", "--spec": "2"})
        # the wrong name is fixed out of STRATA_SET: it is gone at the next start (#10202)
        self.start("--preset", "docker", "--save-preset", "docker", "--env-set", "spec=2")
        self.assertEqual(self.saved().env_extra, {"--spec": "2"})
        self.assertNotIn("--drafting", self.started_with())
        # STRATA_SET removed altogether: an empty text clears the layer
        self.start("--preset", "docker", "--save-preset", "docker", "--env-set", "")
        self.assertEqual(self.saved().env_extra, {})
        self.assertEqual(self.saved().extra, table)
        self.assertEqual(self.started_with(), table)

    def test_without_env_set_the_layer_is_left_as_it_was(self):
        self.made_preset()
        self.start("--preset", "docker", "--save-preset", "docker", "--env-set", "spec=2")
        self.start("--preset", "docker", "--save-preset", "docker", "--set", "kv=int8")          # a Terminal start that says nothing about the environment
        self.assertEqual(self.saved().env_extra, {"--spec": "2"})
        self.assertEqual(self.saved().extra["--kv"], "int8")

    def test_the_environment_wins_over_the_table_at_run_time_only(self):
        self.made_preset()
        self.start("--preset", "docker", "--save-preset", "docker", "--env-set", "prefill=8192")
        self.assertEqual(self.started_with()["--prefill"], "8192")
        self.assertEqual(self.saved().extra["--prefill"], "4096", "the preset's own value is still there under it")
        self.start("--preset", "docker", "--save-preset", "docker", "--env-set", "")
        self.assertEqual(self.started_with()["--prefill"], "4096", "and back when STRATA_SET lets go of the name")

    def test_the_merged_values_reach_the_engine_arguments(self):
        base = {"exe": "component:strata-engine", "model_name": "qwen3.8-flash-next-iq3_s", "port": 8080, "args": ["--serve", "--pack", "x", "--prefill", "auto"]}
        s = S.LaunchSettings(extra={"--prefill": "4096"}, env_extra={"--prefill": "8192", "--spec": "2"})
        with mock.patch.object(drafting, "detect_hardware", return_value=("cuda", ["sm_120"])):
            cfg = derive_config(json.loads(json.dumps(base)), s, bool_flags=tune_knobs.BOOL_FLAGS, prev=None)
        args = cfg["args"]
        self.assertEqual(args[args.index("--prefill") + 1], "8192")
        self.assertEqual(args[args.index("--spec") + 1], "2")

    def test_the_environment_layer_is_part_of_the_servers_choices_and_the_old_presets_load(self):
        a = S.LaunchSettings(extra={"--pool-cores": "2"}, env_extra={"--spec": "2"})
        b = S.LaunchSettings(extra={"--pool-cores": "2"}, env_extra={})
        ra, rb = Runner.__new__(Runner), Runner.__new__(Runner)
        ra.s, rb.s = a, b
        self.assertNotEqual(ra.choices(), rb.choices(), "a changed environment layer is a changed server")
        self.assertEqual(S.LaunchSettings.from_dict({"extra": {"--pool-cores": "2"}}).env_extra, {}, "a preset saved before the layer existed")

    def test_unset_removes_named_settings_from_the_table_and_says_which(self):
        self.made_preset()
        self.start("--preset", "docker", "--save-preset", "docker", "--set", "drafting=DFlash2")          # what the 0.2.34 entry point left on the volume
        before = self.run_mock.call_count
        out = self.start("--preset", "docker", "--unset", "drafting,--cpu-coexec,nothing-here")
        self.assertIn("Removed from the preset 'docker': --drafting=DFlash2, --cpu-coexec=2", out)
        self.assertIn("Nothing was started", out)
        self.assertEqual(self.run_mock.call_count, before, "nothing was started")
        self.assertEqual(self.saved().extra, {"--pool-cores": "2,4", "--draft": "off", "--prefill": "4096"}, "only the named ones went")
        out = self.start("--preset", "docker", "--unset", "drafting")
        self.assertIn("has no advanced setting called --drafting", out)
        code, text, err = run_cli(["launch", "--no-tui", "--unset", "drafting"])
        self.assertEqual(code, 2)
        self.assertIn("--preset", err)

    def test_unset_leaves_the_environment_layer_alone(self):
        self.made_preset()
        self.start("--preset", "docker", "--save-preset", "docker", "--env-set", "drafting=DFlash2")
        self.start("--preset", "docker", "--unset", "drafting")
        self.assertEqual(self.saved().env_extra, {"--drafting": "DFlash2"}, "STRATA_SET owns it")

    def test_the_flags_are_in_the_help(self):
        code, out, _ = run_cli(["launch", "--help"])
        self.assertIn("--env-set", out)
        self.assertIn("--unset", out)


if __name__ == "__main__":
    unittest.main()
