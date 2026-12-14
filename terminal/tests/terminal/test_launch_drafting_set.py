"""Launcher drafting is a config setting, even when supplied through --set."""
import json
import unittest
from unittest.mock import patch

from serve import server
from strata_cli.cli import parser
from strata_cli.launch import cmd, runner, settings, store
from tests.terminal.launch_support import Home, catalog


def launch_settings(*args):
    return cmd.settings_from_args(parser().parse_args(["launch", "--no-tui", *args]))[0]


class DraftingOverrides(unittest.TestCase):
    def test_set_drafting_does_not_reach_the_native_engine(self):
        for supplied, mode in (([], "dflash2"), (["--drafting", "mtp"], "mtp")):
            with self.subTest(supplied=supplied), Home():
                s = launch_settings("--set", "drafting=DFlAsH2", "--set", "expert-cache=4096", *supplied)
                base = {
                    "backend": "hip", "arch": "qwen35moe",
                    "model_name": "qwen3.8-flash-next-unsloth-ud-q4_k_xl",
                    "args": ["--native", "/m/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"],
                }
                cfg = runner.derive_config(base, s, bool_flags=frozenset())
                self.assertEqual(cfg.get("drafting"), mode)
                self.assertNotIn("--drafting", cfg.get("user_args") or [])
                with (
                    patch.object(server.drafting, "hardware_for", return_value=("hip", ["gfx1100"])),
                    patch.object(server, "drafting_vram_mib", return_value=24576),
                ):
                    engine = server.engine_args(cfg, announce=False)
                self.assertNotIn("--drafting", engine)
                self.assertEqual(engine[engine.index("--expert-cache") + 1], "4096")

    def test_saved_advanced_drafting_is_moved_to_the_choice(self):
        for preset_mode, expected in ((None, "dflash2"), ("off", "off")):
            with self.subTest(preset_mode=preset_mode), Home():
                store.save(settings.LaunchSettings(drafting=preset_mode, extra={"--drafting": "dflash2"}), "docker")
                s = launch_settings("--preset", "docker")
                self.assertEqual(s.drafting, expected)
                self.assertNotIn("--drafting", s.extra)

    def test_a_saved_raw_drafting_flag_does_not_reach_the_engine(self):
        native_args = ["--native", "/m/model.gguf", "--spec", "4"]
        for origin, flag in (("installed_args", ["--drafting", "off"]),
                             ("installed_user_args", ["--drafting=off"]),
                             ("previous_user_args", ["--drafting", "off"]),
                             ("previous_edit", ["--drafting=off"])):
            with self.subTest(origin=origin), Home() as home:
                base = {"backend": "hip", "arch": "qwen35moe", "args": list(native_args),
                        "model_name": "qwen3.8-flash-next-unsloth-ud-q4_k_xl"}
                launch = runner.Runner(launch_settings("--drafting", "dflash2"), catalog=catalog())
                saved = flag + ["--expert-cache", "3072"]
                if origin == "installed_args":
                    base["args"] += saved
                elif origin == "installed_user_args":
                    base["user_args"] = saved
                else:
                    previous = {**base, "args_derived": list(native_args), "args_written": list(native_args)}
                    if origin == "previous_edit":
                        previous["args"] = native_args + saved
                    else:
                        previous["user_args"] = saved
                    runner.write_private(runner.launch_dir() / f"{launch.name}.json", previous)
                base_path = home.base / "installed.json"
                runner.write_private(base_path, base)
                with patch.object(runner, "cards_for_launch", return_value=[0]):
                    cfg = json.loads(launch.build_config(base_path).read_text())
                self.assertEqual(cfg["drafting"], "dflash2")
                with (
                    patch.object(server.drafting, "hardware_for", return_value=("hip", ["gfx1100"])),
                    patch.object(server, "drafting_vram_mib", return_value=24576),
                ):
                    engine = server.engine_args(cfg, announce=False)
                for argv in (cfg["args"], cfg.get("user_args", []), engine):
                    self.assertNotIn("--drafting", [arg.split("=", 1)[0] for arg in argv])
                self.assertEqual(engine[engine.index("--expert-cache") + 1], "3072")

    def test_invalid_fallback_makes_a_launcher_error(self):
        with Home(), self.assertRaisesRegex(ValueError, "bogus.*drafting setting"):
            launch_settings("--set", "drafting=bogus")

    def test_a_typed_choice_takes_precedence_over_the_fallback(self):
        with Home():
            s = launch_settings("--set", "drafting=bogus", "--drafting", "auto")
            self.assertEqual(s.drafting, "auto")
            self.assertNotIn("--drafting", s.extra)
