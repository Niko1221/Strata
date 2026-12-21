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
        self.assertEqual(state_epoch.CURRENT, 2)
        old = {"args": list(ARGS), "args_written": list(ARGS)}
        epoch1 = {**old, "state_epoch": 1}
        self.assertTrue(state_epoch.is_stale(old))
        self.assertTrue(state_epoch.is_stale(epoch1))
        self.assertTrue(state_epoch.needs_auto_refresh(old))
        self.assertTrue(state_epoch.needs_auto_refresh(epoch1))
        self.assertFalse(state_epoch.is_stale(state_epoch.stamp(dict(old))))
        self.assertFalse(state_epoch.needs_auto_refresh(state_epoch.stamp(dict(old))))
        self.assertFalse(state_epoch.is_stale({}), "no config, nothing to say")

    def test_untouched_args_can_be_refreshed_hand_edited_ones_are_left_to_the_person(self):
        clean = state_epoch.status({"args": list(ARGS), "args_written": list(ARGS), "state_epoch": 1})
        self.assertEqual((clean["stale"], clean["refresh"]), (True, True))
        self.assertTrue(state_epoch.needs_auto_refresh({"args": list(ARGS), "args_written": list(ARGS), "state_epoch": 1}))
        edited = state_epoch.status({"args": [*ARGS, "--spec", "2"], "args_written": list(ARGS), "state_epoch": 1})
        self.assertEqual((edited["stale"], edited["refresh"]), (True, False))
        self.assertFalse(state_epoch.needs_auto_refresh({"args": [*ARGS, "--spec", "2"], "args_written": list(ARGS), "state_epoch": 1}))
        self.assertIn("models reset", edited["why"])
        legacy = state_epoch.status({"args": list(ARGS)})                    # an older Strata wrote no copy to compare with
        self.assertEqual((legacy["stale"], legacy["refresh"]), (True, False))
        self.assertFalse(state_epoch.needs_auto_refresh({"args": list(ARGS)}))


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

    def test_untouched_stale_config_refreshes_with_zero_downloads_and_hand_edited_stays_untouched(self):
        import argparse
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            clean_args = ["--native", "m.gguf", "--max-context", "65536", "--kv", "int8"]
            untouched_cfg = {
                "exe": "component:strata-engine",
                "args": list(clean_args),
                "args_written": list(clean_args),
                "user_args": ["--spec", "3"],
                "vision": {"mmproj": "mm.gguf", "gpu": True},
                "port": 8080,
                "model_name": "Qwen IQ3_S",
                "state_epoch": 1,
            }
            edited_cfg = {
                **untouched_cfg,
                "args": [*clean_args, "--custom-hand-flag"],
                "model_name": "Edited Model",
            }
            p_clean = root / "strata-iq3_s.json"
            p_edit = root / "strata-edited.json"
            p_clean.write_text(json.dumps(untouched_cfg), encoding="utf-8")
            p_edit.write_text(json.dumps(edited_cfg), encoding="utf-8")

            seen_cmds = []

            def fake_subproc(cmd, **kw):
                seen_cmds.append((cmd, kw.get("env", {})))
                # Simulate setup.py writing refreshed config via write_setup_config (preserving user_args, vision, context)
                with mock.patch.object(setup, "say", lambda *a, **k: None), mock.patch.object(setup, "ok", lambda *a, **k: None):
                    setup.write_setup_config(
                        p_clean,
                        {
                            "exe": "component:strata-engine",
                            "args": ["--native", "m.gguf", "--max-context", "65536", "--kv", "int8", "--prefill", "auto"],
                            "vision": {"mmproj": "mm.gguf", "gpu": True},
                            "port": 8080,
                            "model_name": "Qwen IQ3_S",
                        },
                        None,
                        [],
                    )
                return mock.Mock(returncode=0)

            said = []
            with mock.patch.object(setup, "pip_install"), mock.patch.object(setup, "update_installed_engine"), \
                    mock.patch.object(setup, "model_config", return_value=True), \
                    mock.patch.object(setup, "refresh_shared_draft_vocab"), mock.patch.object(setup, "inkling_dflash2_for_config"), \
                    mock.patch.object(setup, "own_path_config", return_value=False), \
                    mock.patch.object(setup, "upgrade_config", side_effect=lambda p, c: c), \
                    mock.patch.object(setup, "config_engine_version", return_value=(0, 2, 37)), \
                    mock.patch.object(setup.subprocess, "run", side_effect=fake_subproc), \
                    mock.patch.object(setup, "say", lambda *a, **k: None), \
                    mock.patch.object(setup, "ok", lambda m="", *a: said.append("ok " + str(m))), \
                    mock.patch.object(setup, "warn", lambda m="", *a: said.append("warn " + str(m))):
                setup.update_install([p_clean, p_edit], argparse.Namespace(prebuilt=None, build=False))

            # 1. Untouched stale config auto-refreshed with STRATA_NO_ACQUIRE=1 (0 downloads), preserving user_args, context & vision
            self.assertEqual(len(seen_cmds), 1)
            cmd, env = seen_cmds[0]
            self.assertEqual(env.get(setup.acquisition.ENV), "1")
            self.assertIn("--context", cmd)
            self.assertEqual(cmd[cmd.index("--context") + 1], "65536")
            self.assertIn("--vision", cmd)
            self.assertEqual(cmd[cmd.index("--vision") + 1], "gpu")
            refreshed = json.loads(p_clean.read_text(encoding="utf-8"))
            self.assertEqual(refreshed["state_epoch"], state_epoch.CURRENT)
            self.assertEqual(refreshed["user_args"], ["--spec", "3"])
            self.assertIn("--spec", refreshed["args"])
            self.assertEqual(refreshed["vision"], {"mmproj": "mm.gguf", "gpu": True})
            self.assertTrue(any("refreshed to current defaults" in s for s in said), said)

            # 2. Hand-edited stale config was NEVER touched and still received the stale-settings warning
            self.assertEqual(json.loads(p_edit.read_text(encoding="utf-8")), edited_cfg)
            self.assertTrue(any(s.startswith("warn Edited Model: ") and "changed by hand" in s for s in said), said)


if __name__ == "__main__":
    unittest.main()
