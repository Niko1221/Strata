"""#10016 (0.2.34): `strata launch` of a saved Qwen4 .strata preset that still names strata-q4-lite moves it to the main engine before the start (runner.Runner.move_saved_tier), the same one-time
move as `strata update` / a Load / `strata models move-to-main`.  No package holds strata-q4-lite any more, so a move that does not happen stops the launch with its line, never "needs a newer engine".

    python -m pytest tests/terminal/test_launch_move_saved_tier.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_cli import route_move_cmd  # noqa: E402
from strata_cli.launch import runner as R  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402


def saved(backend="hip", parallel=4) -> dict:
    return {"exe": F.q4lite_exe_reference(), "arch": F.ARCH, "model_name": F.model_key("Balanced"), "backend": backend, "parallel": parallel,
            "args": ["--model", "C:/m/Qwen4-35B-A3B-Balanced.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--max-ctx", "131072"]}


class MoveSavedTier(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "strata-qwen4-35b-a3b-balanced.json"
        self.events = []
        self.runner = SimpleNamespace(s=SimpleNamespace(family=F.FAMILY, model="Balanced"), emit=lambda stage, text, *a, **k: self.events.append(text))

    def write(self, cfg):
        self.path.write_text(json.dumps(cfg), encoding="utf-8")

    def test_a_saved_q4_lite_preset_is_moved_before_the_start(self):
        for backend in ("hip", "cuda"):
            cfg = saved(backend)
            self.write(cfg)
            calls = []

            def run_move(path, on_event, cfg=cfg):
                calls.append(Path(path))
                self.write({**cfg, "exe": "component:strata-q4-lite", "args": ["--pack", "/d/main/balanced/pack", "--native", "/d/main/balanced/Balanced.gguf"]})
                return {"needed": True, "moved": True}
            with mock.patch.object(route_move_cmd, "run_move", side_effect=run_move):
                R.Runner.move_saved_tier(self.runner, self.path)
            self.assertEqual(calls, [self.path], backend)
            self.assertEqual(F.program_of(json.loads(self.path.read_text(encoding="utf-8"))["exe"]), F.GGUF_PROGRAM)
            self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["parallel"], 4)
            self.assertTrue(any("Preparing the model for the faster engine" in e for e in self.events), self.events)

    def test_a_move_that_does_not_happen_stops_the_launch_with_its_line(self):
        self.write(saved())
        before = self.path.read_bytes()
        with mock.patch.object(route_move_cmd, "run_move", return_value={"needed": True, "moved": False, "failed": True, "note": "Free 10 GB on D:."}):
            with self.assertRaises(R.LaunchError) as cm:
                R.Runner.move_saved_tier(self.runner, self.path)
        self.assertIn("strata-q4-lite", cm.exception.text)
        self.assertIn("Free 10 GB on D:.", cm.exception.text)
        self.assertNotIn("needs a newer engine", str(cm.exception))
        self.assertEqual(self.path.read_bytes(), before)

    def test_everything_else_is_left_alone(self):
        def boom(*_a, **_k):
            raise AssertionError("no move")
        with mock.patch.object(route_move_cmd, "run_move", side_effect=boom):
            for cfg in ({**saved(), "exe": "component:strata-q4-lite", "args": ["--pack", "/p", "--native", "/d/main/balanced/Balanced.gguf"]},     # already on the main route
                        {**saved(), "backend": "metal"},
                        {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "args": ["--native", "x.gguf"]}):
                self.write(cfg)
                R.Runner.move_saved_tier(self.runner, self.path)
            R.Runner.move_saved_tier(SimpleNamespace(s=SimpleNamespace(family="qwen3.8-flash-next", model="Q2_0"), emit=lambda *a, **k: None), self.path)
            R.Runner.move_saved_tier(self.runner, None)

    def test_the_launch_calls_it_right_after_the_model_step(self):
        src = (TERMINAL / "strata_cli" / "launch" / "runner.py").read_text(encoding="utf-8")
        i = src.index("            base = self.ensure_model()\n", src.index("    def run(self, *, start: bool = True) -> Result:"))
        self.assertIn("self.move_saved_tier(base)", src[i:i + 400])


if __name__ == "__main__":
    unittest.main()
