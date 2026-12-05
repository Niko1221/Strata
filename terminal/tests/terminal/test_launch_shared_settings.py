import argparse
import unittest
from unittest import mock

from strata_cli.launch import cmd
from strata_cli.launch import settings as S
from strata_cli import cli as C


class Catalog:
    def resolve(self, name, family=None):
        return "qwen", str(name)


def args(**overrides):
    values = dict(preset=None, model=None, model_path=None, family=None, port=None, api_key=None,
                  api_key_env=None, no_api_key=False, force=False, plan=False)
    values.update(overrides)
    return argparse.Namespace(**values)


class SharedLaunchTest(unittest.TestCase):
    def test_explicit_model_and_port_beat_shared_values(self):
        s = S.LaunchSettings()
        a = args(model="q2_0", port=9090)
        cmd.apply_shared_defaults(s, a, Catalog(), {"last_model": "iq3_xxs", "port": 18500})
        self.assertEqual((s.family, s.model), ("qwen", "q2_0"))
        self.assertEqual(s.port, 9090)

    def test_shared_last_model_and_port_fill_unset_choices(self):
        s = S.LaunchSettings()
        cmd.apply_shared_defaults(s, args(), Catalog(), {"last_model": "q2_0", "port": 18500})
        self.assertEqual((s.family, s.model), ("qwen", "q2_0"))
        self.assertEqual(s.port, 18500)

    def test_preset_and_model_path_keep_their_own_choices(self):
        s = S.LaunchSettings(model="iq3_xxs")
        cmd.apply_shared_defaults(s, args(preset="mine"), Catalog(), {"last_model": "q2_0", "port": 18500})
        self.assertEqual(s.model, "iq3_xxs")
        s2 = S.LaunchSettings()
        cmd.apply_shared_defaults(s2, args(model_path="/models/x.gguf"), Catalog(), {"last_model": "q2_0", "port": 18500})
        self.assertIsNone(s2.model)

    def test_a_bare_preset_still_gets_the_missing_shared_values(self):
        s = S.LaunchSettings()
        cmd.apply_shared_defaults(s, args(preset="mine"), Catalog(), {"last_model": "q2_0", "port": 18500, "api_key": "sk-shared"})
        self.assertEqual(s.model, "q2_0")
        self.assertEqual(s.port, 18500)
        self.assertEqual(s.api_key, "sk-shared")

    def test_shared_api_key_is_used_only_when_no_key_flag_wins(self):
        s = S.LaunchSettings()
        cmd.apply_shared_defaults(s, args(), Catalog(), {"api_key": "sk-shared"})
        self.assertEqual(s.api_key, "sk-shared")
        s2 = S.LaunchSettings()
        cmd.apply_shared_defaults(s2, args(api_key="sk-flag"), Catalog(), {"api_key": "sk-shared"})
        self.assertIsNone(s2.api_key)

    def test_pause_refuses_unless_force_or_plan(self):
        self.assertTrue(cmd.pause_refusal(args(), {"pause_serving": True}))
        self.assertFalse(cmd.pause_refusal(args(force=True), {"pause_serving": True}))
        self.assertFalse(cmd.pause_refusal(args(plan=True), {"pause_serving": True}))
        self.assertFalse(cmd.pause_refusal(args(), {"pause_serving": False}))

    def test_shared_key_is_available_to_show_key_without_writing(self):
        with mock.patch("strata_control.shared.read", return_value={"serving": {"api_key": "sk-shared"}}) as read:
            self.assertEqual(cmd.shared_api_key(), "sk-shared")
            read.assert_called_once()
            self.assertEqual(cmd.shared_api_key(), "sk-shared")

    def test_plan_does_not_import_or_write_settings(self):
        with mock.patch("strata_cli.cli._run", return_value=0), \
             mock.patch("strata_control.shared.import_existing") as imported:
            C.main(["launch", "--plan"])
        imported.assert_not_called()

    def test_plan_does_not_decide_the_startup_link(self):
        with mock.patch("strata_cli.cli._run", return_value=0), \
             mock.patch("strata_control.shared.ensure_startup_link") as ensured, \
             mock.patch("strata_control.shared.import_existing") as imported:
            C.main(["launch", "--plan"])
        ensured.assert_not_called()
        imported.assert_not_called()

    def test_a_writing_command_decides_the_startup_link_once(self):
        with mock.patch("strata_cli.cli._run", return_value=0), \
             mock.patch("strata_control.shared.ensure_startup_link") as ensured:
            C.main(["launch"])
        ensured.assert_called_once_with()




if __name__ == "__main__":
    unittest.main()
