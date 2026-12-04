"""Ling-3.2-Air expert skip, the app's side (0.2.26, owner decision 2026-12-03: Off by default, Medium = --skip-tau 0.05, offered in the app next to the draft layer).
The app writes the choice in the form the Terminal already uses, so the two are one setting.  What these tests pin (the node side is app/host/tests/ling32-skip.test.mjs, same shapes):
  * a config the app wrote for Medium (the pair in "args" and in "user_args") starts with exactly one pair, from serve's own merge (strata_control/user_args.py);
  * the Terminal reads it back unchanged (nothing set: kept), `--expert-skip off` takes the pair out of "args" AND "user_args" (or the next start would put it back), `--expert-skip medium` leaves one pair;
  * a config the Terminal wrote for Medium (the pair in "args" only) is what the app calls Medium, and the app's Off removes it;
  * Medium where the Terminal does not offer it (the Mac's engine; derive_config's expert_skip_ok False) leaves the app's choice alone: "changes nothing here" must not turn it off;
  * the default: no choice anywhere, the same args as before.
Offline: nothing runs but Python."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from strata_cli.launch import runner as R  # noqa: E402
from strata_cli.launch import settings as S  # noqa: E402
from strata_control import ling32_fit, tune_knobs, user_args  # noqa: E402

ARGS = ["--model", "C:/m/Ling-3.2-Air-SQ-96.strata", "--ctx", "32768", "--chunk", "2048", "--tc", "16", "--tc-moe", "128", "--graph", "--mla-kernel", "simt",
        "--vision", "C:/m/Ling-3.2-Air-Vision.strata"]
BASE = {"exe": "component:strata-ling32", "arch": "ling32", "model_name": "ling-3.2-air-sq-96", "port": 8095, "drafting": "off", "thinking": "off", "args": list(ARGS)}
PAIR = ["--skip-tau", "0.05"]
# what the app host writes for Medium (app/host/server/ling32.mjs ling32WithSkip): the pair appended to "args", the same pair in "user_args", and the copy of what it wrote
APP_MEDIUM = {**BASE, "args": [*ARGS, *PAIR], "user_args": list(PAIR), "args_written": [*ARGS, *PAIR]}


def derive(base, ok=True, **kw):
    return R.derive_config(base, S.LaunchSettings(family="ling-3.2-air", port=8123, **kw), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log", expert_skip_ok=ok)


def started_argv(cfg):
    """The engine args serve starts with: "args" with the person's "user_args" over them."""
    return user_args.merge([str(a) for a in cfg["args"]], cfg["user_args"]) if cfg.get("user_args") else [str(a) for a in cfg["args"]]


class AppChoice(unittest.TestCase):
    def test_the_level_is_the_terminals(self):
        self.assertEqual(ling32_fit.SKIP_TAU_MEDIUM, 0.05)
        self.assertEqual(PAIR, ["--skip-tau", f"{ling32_fit.SKIP_TAU_MEDIUM:g}"])
        self.assertEqual(ling32_fit.skip_tau_args("medium", "cuda", 23.5, "B", "linux"), PAIR)

    def test_the_app_config_starts_with_one_pair(self):
        argv = started_argv(APP_MEDIUM)
        self.assertEqual(argv.count("--skip-tau"), 1)
        self.assertEqual(argv[argv.index("--skip-tau") + 1], "0.05")
        self.assertEqual(argv[:len(ARGS)], ARGS)

    def test_default_is_unchanged(self):
        self.assertEqual(started_argv(BASE), ARGS)
        for kw in ({}, {"expert_skip": None}):
            cfg = derive(BASE, **kw)
            self.assertNotIn("--skip-tau", cfg["args"])
            self.assertNotIn("user_args", cfg)
            self.assertEqual(cfg["args"][:len(ARGS)], ARGS)

    def test_the_terminal_keeps_the_apps_choice_when_it_says_nothing(self):
        cfg = derive(APP_MEDIUM)
        self.assertEqual(started_argv(cfg).count("--skip-tau"), 1)
        self.assertEqual(cfg["user_args"], PAIR)

    def test_terminal_off_takes_the_app_choice_out_everywhere(self):
        cfg = derive(APP_MEDIUM, expert_skip="off")
        self.assertNotIn("--skip-tau", cfg["args"])
        self.assertNotIn("user_args", cfg)
        self.assertNotIn("--skip-tau", started_argv(cfg), "the next start must not put it back")

    def test_terminal_medium_leaves_one_pair(self):
        cfg = derive(APP_MEDIUM, expert_skip="medium")
        self.assertEqual(started_argv(cfg).count("--skip-tau"), 1)
        hand = {**APP_MEDIUM, "args": [*ARGS, "--skip-tau", "0.08"], "user_args": ["--skip-tau", "0.08"], "args_written": [*ARGS, "--skip-tau", "0.08"]}
        argv = started_argv(derive(hand, expert_skip="medium"))
        self.assertEqual(argv.count("--skip-tau"), 1)
        self.assertEqual(argv[argv.index("--skip-tau") + 1], "0.05", "Medium replaces a value written by hand")

    def test_medium_where_it_is_not_offered_leaves_the_apps_choice(self):
        cfg = derive(APP_MEDIUM, ok=False, expert_skip="medium")
        self.assertEqual(cfg["user_args"], PAIR)
        self.assertEqual(started_argv(cfg).count("--skip-tau"), 1)

    def test_the_terminals_pair_is_what_the_app_calls_medium(self):
        cfg = derive(BASE, expert_skip="medium")
        self.assertEqual(cfg["args"][cfg["args"].index("--skip-tau"):][:2], PAIR)
        self.assertEqual(cfg["user_args"], PAIR)                 # a launch's explicit option is written to "user_args" too (arg_layers.py): the same two places the app writes; the app reads either as Medium (ling32SkipChoice)
        self.assertEqual(started_argv(cfg).count("--skip-tau"), 1)

    def test_other_user_options_stay(self):
        base = {**APP_MEDIUM, "user_args": ["--vram-reserve-mib", "1024", *PAIR], "args": [*ARGS, "--vram-reserve-mib", "1024", *PAIR]}
        off = derive(base, expert_skip="off")
        self.assertEqual(off["user_args"], ["--vram-reserve-mib", "1024"])
        self.assertIn("--vram-reserve-mib", started_argv(off))
        self.assertNotIn("--skip-tau", started_argv(off))


if __name__ == "__main__":
    unittest.main()
