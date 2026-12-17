"""The settings epoch (strata_control/state_epoch.py): a run config planned by an older Strata is told apart, said (strata_models, setup --update) and never rewritten behind the person's back."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TERMINAL))
sys.path.insert(1, str(TERMINAL / "tools"))

import setup  # noqa: E402
import strata_mcp as M  # noqa: E402
from strata_control import state_epoch  # noqa: E402

ARGS = ["--native", "m.gguf", "--prefill", "2048", "--max-context", "65536"]


class Status(unittest.TestCase):

    def test_a_config_without_an_epoch_is_old_and_one_setup_wrote_now_is_not(self):
        old = {"args": list(ARGS), "args_written": list(ARGS)}
        self.assertTrue(state_epoch.is_stale(old))
        self.assertFalse(state_epoch.is_stale(state_epoch.stamp(dict(old))))
        self.assertFalse(state_epoch.is_stale({}), "no config, nothing to say")

    def test_untouched_args_can_be_refreshed_hand_edited_ones_are_left_to_the_person(self):
        clean = state_epoch.status({"args": list(ARGS), "args_written": list(ARGS)})
        self.assertEqual((clean["stale"], clean["refresh"]), (True, True))
        edited = state_epoch.status({"args": [*ARGS, "--spec", "2"], "args_written": list(ARGS)})
        self.assertEqual((edited["stale"], edited["refresh"]), (True, False))
        self.assertIn("models reset", edited["why"])
        legacy = state_epoch.status({"args": list(ARGS)})                    # an older Strata wrote no copy to compare with
        self.assertEqual((legacy["stale"], legacy["refresh"]), (True, False))


class Reported(unittest.TestCase):

    def test_strata_models_says_which_installs_were_planned_by_an_older_strata(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = {"exe": sys.executable, "args": list(ARGS), "args_written": list(ARGS), "port": 8080, "model_name": "m"}
            (root / "strata-m.json").write_text(json.dumps(cfg), encoding="utf-8")
            s = M.Strata(root, TERMINAL)
            desc = s.describe_config(s.configs()[0])
            self.assertEqual(desc["settings_epoch"]["stale"], True)
            self.assertEqual(desc["settings_epoch"]["refresh"], True)
            (root / "strata-m.json").write_text(json.dumps(state_epoch.stamp(cfg)), encoding="utf-8")
            self.assertEqual(s.describe_config(s.configs()[0])["settings_epoch"]["stale"], False)

    def test_the_update_says_it_for_an_old_config_and_stays_silent_for_a_current_one(self):
        import argparse
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = {"exe": "component:strata-engine", "args": list(ARGS), "args_written": list(ARGS), "port": 8080, "model_name": "old-model"}
            new = state_epoch.stamp({**old, "model_name": "new-model"})
            paths = []
            for tag, cfg in (("old", old), ("new", new)):
                p = root / f"strata-{tag}.json"
                p.write_text(json.dumps(cfg), encoding="utf-8")
                paths.append(p)
            said = []
            with mock.patch.object(setup, "pip_install"), mock.patch.object(setup, "update_installed_engine"), mock.patch.object(setup, "model_config", return_value=True), \
                    mock.patch.object(setup, "refresh_shared_draft_vocab"), mock.patch.object(setup, "inkling_dflash2_for_config"), mock.patch.object(setup, "own_path_config", return_value=False), \
                    mock.patch.object(setup, "upgrade_config", side_effect=lambda p, c: c), mock.patch.object(setup, "config_engine_version", return_value=(0, 1, 74)), \
                    mock.patch.object(setup, "say", lambda *a, **k: None), mock.patch.object(setup, "ok", lambda m="", *a: said.append("ok " + str(m))), \
                    mock.patch.object(setup, "warn", lambda m="", *a: said.append("warn " + str(m))):
                setup.update_install(paths, argparse.Namespace(prebuilt=None, build=False))
            self.assertTrue(any(s.startswith("warn old-model: ") and "older Strata" in s and "models reset old" in s for s in said), said)
            self.assertIn("ok new-model: up to date", said)

    def test_setup_stamps_every_config_it_writes(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-m.json"
            with mock.patch.object(setup, "say", lambda *a, **k: None), mock.patch.object(setup, "ok", lambda *a, **k: None):
                setup.write_setup_config(path, {"exe": "component:strata-engine", "args": list(ARGS), "port": 8080, "model_name": "m"}, None, [])
            written = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(written["state_epoch"], state_epoch.CURRENT)
            self.assertFalse(state_epoch.is_stale(written))
            # a setup run again over an older config re-stamps it and keeps what the person added
            old = {**written, "state_epoch": 0, "user_args": ["--spec", "2"]}
            path.write_text(json.dumps(old), encoding="utf-8")
            with mock.patch.object(setup, "say", lambda *a, **k: None), mock.patch.object(setup, "ok", lambda *a, **k: None):
                setup.write_setup_config(path, {"exe": "component:strata-engine", "args": list(ARGS), "port": 8080, "model_name": "m"}, None, [])
            again = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(again["state_epoch"], state_epoch.CURRENT)
            self.assertEqual(again["user_args"], ["--spec", "2"])


if __name__ == "__main__":
    unittest.main()
