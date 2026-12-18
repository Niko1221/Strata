"""X2 release blocker (Strix, 2026-12-17): `strata serve --config <saved strata-q4-lite config>` stopped at once with "the one-time move to the main engine did not
work" and no move ran.  The CLI plans every start through strata_cli.cli._launch_plan, whose engine_args refuses a config that still needs the move; the move
itself was only in serve/server.py main, which that path never reached.  Now _launch_plan moves first (cli._move_saved_q4lite -> qwen4_kind.move_before_start).

Each CLI entry point that plans a start, with the move's real write (qwen4_move.write_config: the config whole, the earlier file as .bak):
- `strata serve --config X` (the in-process serve, and its --plan);
- `strata runtime start --profile NAME` and the other profile commands (strata_control/runtime.py plans through _launch_plan);
- `strata launch` and the TUI's start: strata_cli/launch/runner.py moves in Runner.move_saved_tier right after the model step, before any argv is built
  (tests/terminal/test_launch_move_saved_tier.py); the TUI's command preview never raises.
For each: the config moves once, a .bak is written, a second start does not move again, and the engine argv is the main `strata`'s (--pack).
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_cli import cli, route_move_cmd  # noqa: E402
from strata_control import profiles, qwen4_family as F, qwen4_move  # noqa: E402
from serve import qwen4_kind as K  # noqa: E402


def saved_q4lite(folder: Path, backend: str = "hip") -> dict:
    """A run config 0.2.33 wrote for strata-q4-lite (Compact)."""
    return {"exe": F.q4lite_exe_reference(), "arch": F.ARCH, "model_name": F.model_key("Compact"), "backend": backend, "port": 8095,
            "tokenizer": str(folder / "tokenizer"),
            "args": ["--model", str(folder / F.MODEL_FILES["Compact"]), "--ple-gguf", str(folder / F.PLE_FILES["Q4"]), "--max-ctx", "131072", "--kv", "int8"]}


def moved(cfg: dict, folder: Path) -> dict:
    """What the move writes: the main route's config (`strata --pack ...`), every other key kept."""
    mp = F.main_paths(folder, "Compact")
    out = dict(cfg)
    out["exe"] = F.exe_reference("Compact", cfg.get("backend"), env={})
    out["args"] = F.main_engine_args(mp, folder / F.PLE_FILES["Q4"], ctx=131072, kv="int8", vision=False, build="Compact", backend=cfg.get("backend"))
    out["tokenizer"] = str(mp["pack"] / "tokenizer")
    return out


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.path = self.folder / "strata-qwen4-35b-a3b-compact.json"
        self.cfg = saved_q4lite(self.folder)
        self.path.write_text(json.dumps(self.cfg, indent=2), encoding="utf-8")
        self.moves = []

        def run_move(path, on_event):
            self.moves.append(Path(path))
            on_event({"event": "line", "text": "converting"})
            qwen4_move.write_config(path, moved(json.loads(Path(path).read_text(encoding="utf-8")), self.folder))   # the move's own write (.bak first)
            return {"needed": True, "moved": True, "failed": False}
        p = mock.patch.object(route_move_cmd, "run_move", side_effect=run_move)
        p.start()
        self.addCleanup(p.stop)

    def check_moved(self, plan):
        self.assertEqual(self.moves, [self.path])
        self.assertTrue(Path(str(self.path) + ".bak").is_file())
        self.assertEqual(json.loads(Path(str(self.path) + ".bak").read_text(encoding="utf-8"))["exe"], F.q4lite_exe_reference())   # the earlier file, as it was
        now = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertFalse(K.needs_move_before_start(now))
        self.assertEqual(F.program_of(now["exe"]), F.GGUF_PROGRAM)
        self.assertEqual(F.program_of(plan["engine_exe"]), F.GGUF_PROGRAM)
        self.assertIn("--pack", plan["engine_argv"])
        self.assertNotIn("--model", plan["engine_argv"])
        self.assertTrue(any("Preparing the model for the faster engine" in n for n in plan["notes"]), plan["notes"])


class StrataServe(Base):
    """`strata serve --config X` plans through _launch_plan before it starts the server in this process."""

    def test_the_plan_moves_once_and_plans_the_main_engine(self):
        plan, server_args = cli._launch_plan(str(self.path))
        self.check_moved(plan)
        self.assertEqual(server_args[server_args.index("--config") + 1], str(self.path.resolve()))
        plan2, _ = cli._launch_plan(str(self.path))                                           # the second start: nothing to move
        self.assertEqual(self.moves, [self.path])
        self.assertIn("--pack", plan2["engine_argv"])
        self.assertFalse(any("Preparing the model" in n for n in plan2["notes"]))

    def test_the_command_line_serve_plan(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli.main(["serve", "--config", str(self.path), "--plan", "--output", "json"])
        self.assertEqual(rc, 0, out.getvalue())
        plan = json.loads(out.getvalue())["plan"]                                              # stdout stays the machine output: the move's lines are in the notes
        self.check_moved(plan)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["serve", "--config", str(self.path), "--plan", "--output", "json"]), 0)
        self.assertEqual(self.moves, [self.path])

    def serve_plan(self, output):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["serve", "--config", str(self.path), "--plan", "--output", output])
        self.assertEqual(rc, 0, out.getvalue() + err.getvalue())
        return out.getvalue(), err.getvalue()

    def test_text_mode_says_the_move_before_the_work_and_when_it_is_done(self):
        """X3 Strix recheck: `strata serve` in text mode said nothing during the ~2 minutes of the move.  The lines are printed as they happen, the
        preparing line before the conversion starts."""
        real = route_move_cmd.run_move.side_effect
        err = io.StringIO()
        say_at_work = []

        def run_move(path, on_event):
            say_at_work.append(err.getvalue())                                                 # what the person had seen when the conversion began
            return real(path, on_event)
        with mock.patch.object(route_move_cmd, "run_move", side_effect=run_move), contextlib.redirect_stderr(err), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["serve", "--config", str(self.path), "--plan", "--output", "human"]), 0)
        self.assertEqual(len(say_at_work), 1)
        self.assertIn("Preparing the model for the faster engine", say_at_work[0])            # said BEFORE the conversion
        self.assertIn("moved to the main engine", err.getvalue())                             # and when it is done
        _, err2 = self.serve_plan("human")
        self.assertNotIn("Preparing the model", err2)                                         # the second start: nothing moved, nothing said

    def test_machine_output_keeps_stdout_for_json_and_says_the_move_on_stderr(self):
        out, err = self.serve_plan("json")
        plan = json.loads(out)["plan"]                                                        # stdout is the JSON alone
        self.assertIn("Preparing the model for the faster engine", err)
        self.assertTrue(any("Preparing the model for the faster engine" in n for n in plan["notes"]))   # and the plan still carries it

    def test_a_move_that_does_not_happen_stops_with_its_line_and_changes_nothing(self):
        before = self.path.read_bytes()
        with mock.patch.object(route_move_cmd, "run_move", return_value={"needed": True, "moved": False, "failed": True, "note": "Free 9 GB on C:."}):
            with self.assertRaises(SystemExit) as stop:
                cli._launch_plan(str(self.path))
        self.assertIn("Free 9 GB on C:.", str(stop.exception.code))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(Path(str(self.path) + ".bak").exists())


class RuntimeStartProfile(Base):
    """`strata runtime start --profile NAME` (and profile validate / doctor / bench): a saved profile names the config; the plan is the same _launch_plan."""

    def test_a_profile_name_moves_its_source_config_once(self):
        profile = {"id": "compact", "source_config": str(self.path), "overrides": {}}
        with mock.patch.object(profiles, "load", return_value=(profile, "r1")):
            plan, _ = cli._launch_plan("compact")
            self.check_moved(plan)
            self.assertEqual(plan["profile"], "compact")
            cli._launch_plan("compact")
        self.assertEqual(self.moves, [self.path])

    def test_runtime_plans_every_start_through_the_cli_plan(self):
        src = (TERMINAL / "strata_control" / "runtime.py").read_text(encoding="utf-8")
        self.assertGreaterEqual(src.count("_launch_plan("), 2)
        self.assertNotIn("engine_args(", src)                                                 # no argv of its own that could run before the move


class LaunchAndTui(unittest.TestCase):
    """`strata launch` and the TUI start: the launch moves in Runner.move_saved_tier before any argv (its own tests); the TUI's command preview is only text."""

    def test_the_launch_moves_right_after_the_model_step(self):
        src = (TERMINAL / "strata_cli" / "launch" / "runner.py").read_text(encoding="utf-8")
        self.assertIn("self.move_saved_tier(base)", src)
        self.assertNotIn("serve.server import engine_args", src)
        self.assertTrue((TERMINAL / "tests" / "terminal" / "test_launch_move_saved_tier.py").is_file())

    def test_the_tui_preview_never_raises_for_an_unmoved_config(self):
        src = (TERMINAL / "strata_cli" / "launch" / "app.py").read_text(encoding="utf-8")
        body = src[src.index("def _engine_command("):src.index("class LaunchApp(")]
        self.assertIn("except Exception", body)                                                # an unmoved config shows the runtime line; the start itself moves


if __name__ == "__main__":
    unittest.main()
