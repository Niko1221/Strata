"""`strata models reset` / the MCP tool strata_reset_model (strata_control/model_reset.py): one model back to the current defaults, the files stay."""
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

from strata_control import model_reset, presets, profiles  # noqa: E402
from tests.terminal.launch_support import Home, run_cli  # noqa: E402


class FakeSetup:
    """The three things model_reset asks setup.py for."""
    SETUP_KEYS = frozenset({"exe", "args", "cwd", "tokenizer", "model_name", "log", "lib_dirs", "port", "backend", "env", "gpu", "host", "api_key", "vision", "args_written"})
    SETUP_ENV = frozenset({"STRATA_RESIDENT_PIN", "STRATA_ROUTE_TAIL_SKIP"})

    def __init__(self, calibration=None):
        self.store = {"calibration": dict(calibration or {})}

    def hardware_key(self, cfg):
        return "rtx|12GB|cpu|64GB|" + str(cfg.get("model_name"))

    def load_settings(self):
        return json.loads(json.dumps(self.store))

    def save_settings(self, s):
        self.store = json.loads(json.dumps(s))


class FakePresets:
    def __init__(self, rows):
        self.rows, self.deleted = rows, []

    def list_presets(self):
        return list(self.rows)

    def delete(self, ref):
        self.deleted.append(ref)


class FakeProfiles:
    def __init__(self, rows):
        self.rows = rows

    def list_profiles(self):
        return list(self.rows)


def make_install(root: Path, tag="qwen3.8-flash-next-iq3_s"):
    cfg = {"exe": "C:/old/engine/strata.exe", "args": ["--pack", "p", "--native", "m.gguf", "--max-context", "65536", "--prefill", "2048"], "port": 8080,
           "model_name": tag, "env": {"STRATA_RESIDENT_PIN": "0", "STRATA_OLD_SWITCH": "1"}, "user_args": [["--spec", "2"]], "ui_resource_baseline": {"reserve": 4096},
           "parallel": 4, "q4_loop": "on"}
    path = root / f"strata-{tag}.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    for suffix in (".log", ".json.bak", ".sh", ".shared-settings.json"):
        (root / f"strata-{tag}{suffix}").write_text("x", encoding="utf-8")
    weights = root / "models"
    weights.mkdir()
    (weights / "m.gguf").write_bytes(b"weights")
    (root / "packs").mkdir()
    (root / "packs" / "native_experts.txt").write_text("pack", encoding="utf-8")
    return path, cfg


class Plan(unittest.TestCase):

    def test_the_plan_names_what_an_update_never_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path, _cfg = make_install(root)
            plan = model_reset.plan(path, setup_module=FakeSetup())
            was = plan["was"]
            self.assertEqual(was["env"], {"STRATA_OLD_SWITCH": "1"})              # setup's own entries are not "extra"
            self.assertIn("ui_resource_baseline", was["app_captured"])
            self.assertEqual(was["expert_settings"], {"parallel": 4, "q4_loop": "on"})
            self.assertEqual(was["engine_path"], "C:/old/engine/strata.exe")
            self.assertTrue(was["user_args"])
            self.assertEqual(len(plan["remove"]), 5)                              # the config, log, .bak, start script, Chat settings
            self.assertTrue(path.is_file(), "a plan removes nothing")


class StartScripts(unittest.TestCase):

    def test_the_start_scripts_setup_wrote_go_with_the_config(self):
        """setup.write_run_script writes run-<model>.bat / .sh next to the config; a reset left them behind, pointing at the removed config (APP-QA's RC rehearsal)."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tag = "Qwen4-35B-A3B-Compact"
            path, _cfg = make_install(root, tag)
            scripts = [root / f"run-{tag.lower()}.bat", root / f"run-{tag.lower()}.sh"]
            for s in scripts:
                s.write_text("start", encoding="utf-8")
            other = root / "run-another-model.bat"
            other.write_text("start", encoding="utf-8")
            plan = model_reset.plan(path, setup_module=FakeSetup())
            for s in scripts:
                self.assertIn(str(s), plan["remove"])
            self.assertNotIn(str(other), plan["remove"], "another model's start script stays")
            result = model_reset.apply(path, setup_module=FakeSetup())
            self.assertEqual(result["failed"], [])
            for s in scripts:
                self.assertFalse(s.exists(), s.name)
            self.assertTrue(other.exists())


class ThinkingLevel(unittest.TestCase):
    """The thinking level (effort, thinking, ui_thinking_written) and `strata launch`'s carry-over: after a reset the model must not come back with the level it ran with before."""

    def test_a_reset_forgets_the_thinking_level_the_launch_configs_carry(self):
        from serve import qwen4_kind
        from strata_cli.launch import runner, settings as S
        from strata_control import qwen4_family as F
        with tempfile.TemporaryDirectory() as d:
            root, launch = Path(d), Path(d) / "launch"
            launch.mkdir()
            path, cfg = make_install(root, "Qwen4-35B-A3B-Compact")
            cfg.update({"arch": "qwen4exp_q4_lite", "exe": "component:strata-q4-lite/strata-q4-lite", **F.effort_keys("high")})
            path.write_text(json.dumps(cfg), encoding="utf-8")
            off = runner.derive_config(cfg, S.LaunchSettings(family="qwen4-35b-a3b", effort="off"), bool_flags=frozenset())
            self.assertEqual(qwen4_kind.effort_default(off), "none")
            (launch / "compact-32k.json").write_text(json.dumps({**off, "reasoning_effort": "none"}), encoding="utf-8")
            (launch / "compact-32k.choices.json").write_text(json.dumps({"effort": "off"}), encoding="utf-8")
            other = {"model_name": "another-model", **F.effort_keys("off")}
            (launch / "another-32k.json").write_text(json.dumps(other), encoding="utf-8")
            # before the reset a bare launch carries the Off
            bare = runner.derive_config(cfg, S.LaunchSettings(family="qwen4-35b-a3b"), bool_flags=frozenset(), prev=off)
            self.assertEqual(qwen4_kind.effort_default(bare), "none")
            result = model_reset.apply(path, setup_module=FakeSetup(), launch_dir=launch)
            self.assertIn("thinking level in launch/compact-32k.json", result["removed"])
            left = json.loads((launch / "compact-32k.json").read_text(encoding="utf-8"))
            for key in model_reset.LAUNCH_THINKING_KEYS:
                self.assertNotIn(key, left, key)
            self.assertEqual(left["model_name"], cfg["model_name"])
            self.assertEqual(json.loads((launch / "another-32k.json").read_text(encoding="utf-8")), other, "another model's launch config is not touched")
            self.assertEqual(json.loads((launch / "compact-32k.choices.json").read_text(encoding="utf-8")), {"effort": "off"})
            # the fresh install (setup writes the pair with its marker) + a bare launch from the cleaned launch config: the level of the install, not the old Off
            fresh = {**cfg, **F.effort_keys(F.DEFAULT_EFFORT)}
            again = runner.derive_config(fresh, S.LaunchSettings(family="qwen4-35b-a3b"), bool_flags=frozenset(), prev=left)
            self.assertEqual(qwen4_kind.effort_default(again), F.DEFAULT_EFFORT)
            self.assertEqual((again["effort"], again["thinking"], again[F.THINKING_WRITTEN_KEY]), (F.DEFAULT_EFFORT, "on", "on"))

    def test_a_reset_without_a_launch_folder_changes_nothing_there(self):
        with tempfile.TemporaryDirectory() as d:
            path, _cfg = make_install(Path(d))
            result = model_reset.apply(path, setup_module=FakeSetup())
            self.assertEqual(result["failed"], [])
            self.assertEqual(model_reset.forget_launch_thinking("x", None), [])
            self.assertEqual(model_reset.forget_launch_thinking("x", Path(d) / "nope"), [])


class Apply(unittest.TestCase):

    def test_a_reset_keeps_a_copy_removes_the_settings_and_leaves_every_model_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path, cfg = make_install(root)
            setup = FakeSetup({"rtx|12GB|cpu|64GB|" + cfg["model_name"]: {"settings": {"--spec": "2"}}, "other|key": {"settings": {}}})
            pres = FakePresets([{"id": "p1", "name": "mine", "choices": {"model": cfg["model_name"]}}, {"id": "p2", "name": "elsewhere", "choices": {"model": "another"}}])
            result = model_reset.apply(path, setup_module=setup, presets_module=pres, profiles_module=FakeProfiles([{"name": "work", "source_config": str(path)}]))
            self.assertFalse(path.exists())
            self.assertFalse((root / f"strata-{cfg['model_name']}.shared-settings.json").exists())
            backup = Path(result["backup"])
            self.assertEqual(json.loads(backup.read_text(encoding="utf-8")), cfg, "the old run config is kept whole")
            self.assertEqual(pres.deleted, ["p1"], "only this model's presets")
            self.assertEqual(list(setup.store["calibration"]), ["other|key"], "only this model's saved tuning")
            self.assertEqual(result["profiles_kept"], ["work"])
            self.assertEqual((root / "models" / "m.gguf").read_bytes(), b"weights")
            self.assertTrue((root / "packs" / "native_experts.txt").is_file())
            self.assertEqual(result["failed"], [])

    def test_nothing_is_removed_when_the_copy_cannot_be_made(self):
        with tempfile.TemporaryDirectory() as d:
            path, _cfg = make_install(Path(d))
            with mock.patch.object(Path, "write_bytes", side_effect=OSError(13, "denied")):
                with self.assertRaises(OSError):
                    model_reset.apply(path, setup_module=FakeSetup())
            self.assertTrue(path.exists())


class Cli(unittest.TestCase):

    def setUp(self):
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)

    def run_reset(self, *extra):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        path, cfg = make_install(root)
        fake = FakeSetup()
        with mock.patch("strata_control.models.inspect", return_value={"model": {"source_config": str(path)}}), \
                mock.patch("strata_cli.ram_budget_move._load_setup", return_value=fake):
            code, out, err = run_cli(["models", "reset", cfg["model_name"], "--install-dir", str(root), *extra])
        return code, out, err, path

    def test_without_yes_it_only_says_what_would_go(self):
        code, out, err, path = self.run_reset()
        self.assertEqual(code, 0, err)
        self.assertIn("--yes", out)
        self.assertIn("STRATA_OLD_SWITCH", out)
        self.assertTrue(path.exists())

    def test_with_yes_the_run_config_goes_and_the_json_says_so(self):
        code, out, err, path = self.run_reset("--yes", "--output", "json")
        self.assertEqual(code, 0, err or out)
        self.assertFalse(path.exists())
        data = json.loads(out)
        self.assertTrue(data["applied"])
        self.assertTrue(Path(data["result"]["backup"]).is_file())


class Tool(unittest.TestCase):

    def test_the_mcp_tool_is_listed_and_plans_first(self):
        import strata_mcp as M
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path, cfg = make_install(root)
            s = M.Strata(root, TERMINAL)
            real = s.setup_module()
            fake = FakeSetup()
            t = M.Tools(s)
            self.assertIn("strata_reset_model", [x["name"] for x in t.defs()])
            with mock.patch.object(real, "hardware_key", fake.hardware_key), mock.patch.object(real, "load_settings", fake.load_settings), \
                    mock.patch.object(real, "save_settings", fake.save_settings):
                out = t.call("strata_reset_model", {"model": cfg["model_name"]})
                self.assertIn("confirm=true", out["summary"])
                self.assertTrue(path.exists())
                out = t.call("strata_reset_model", {"model": cfg["model_name"], "confirm": True})
            self.assertFalse(path.exists())
            self.assertTrue(Path(out["result"]["backup"]).is_file())


if __name__ == "__main__":
    unittest.main()
