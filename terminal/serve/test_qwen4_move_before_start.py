"""0.2.34 (owner 2026-12-16): no engine package holds strata-q4-lite, so a saved Qwen4 run config that still names it is MOVED to the main engine when it is served (the same one-time move as
`strata update`, a Load or `strata models move-to-main`), and never started on strata-q4-lite.  serve/qwen4_kind.move_before_start does it; serve/server.main calls it before anything else reads the config.

    python -m pytest serve/test_qwen4_move_before_start.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind as K  # noqa: E402
from serve import server  # noqa: E402
from serve.server_parts import engines  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402


def saved_q4lite(folder: Path, backend="hip", parallel=4) -> dict:
    """A run config written for strata-q4-lite by 0.2.33 (an AMD card of no gated class, or several requests at once), with several requests asked."""
    return {"exe": F.q4lite_exe_reference(), "arch": F.ARCH, "model_name": F.model_key("Compact"), "backend": backend, "parallel": parallel, "port": 8080,
            "args": ["--model", str(folder / F.MODEL_FILES["Compact"]), "--ple-gguf", str(folder / F.PLE_FILES["Q4"]), "--max-ctx", "131072", "--kv", "int8"]}


def moved(cfg: dict, folder: Path) -> dict:
    """What the move writes: the main route's config, the person's other keys kept ("parallel" included)."""
    mp = F.main_paths(folder, "Compact")
    out = dict(cfg)
    out["exe"] = F.exe_reference("Compact", cfg.get("backend"), env={})
    out["args"] = F.main_engine_args(mp, folder / F.PLE_FILES["Q4"], ctx=131072, kv="int8", vision=False, build="Compact", backend=cfg.get("backend"))
    return out


class MoveBeforeStart(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.path = self.folder / "strata-qwen4-35b-a3b-compact.json"
        self.said = []

    def write(self, cfg):
        self.path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def test_an_unmoved_amd_config_with_several_requests_is_moved_and_starts_on_main_with_its_slots(self):
        for backend in ("hip", "cuda"):
            cfg = saved_q4lite(self.folder, backend=backend, parallel=4)
            self.write(cfg)
            self.assertTrue(K.needs_move_before_start(cfg), backend)
            calls = []

            def run_move(path, on_event, cfg=cfg):
                calls.append(Path(path))
                on_event({"event": "line", "text": "converting"})
                self.write(moved(cfg, self.folder))
                return {"needed": True, "moved": True, "failed": False}
            new = K.move_before_start(self.path, cfg, run_move=run_move, say=self.said.append)
            self.assertEqual(calls, [self.path], backend)
            self.assertTrue(F.is_main_converted_config(new), backend)
            self.assertFalse(K.needs_move_before_start(new), backend)
            self.assertEqual(new["parallel"], 4, backend)                                                  # the several-requests choice travels
            self.assertEqual(F.program_of(new["exe"]), F.GGUF_PROGRAM, backend)
            self.assertEqual(engines.parallel_args(new, list(new["args"])), ["--batch", "4"], backend)    # the main route's slots, never --parallel of the standalone host
            self.assertTrue(any("Preparing the model for the faster engine" in s for s in self.said), self.said)

    def test_a_move_that_does_not_happen_ends_the_start_and_never_starts_q4_lite(self):
        cfg = saved_q4lite(self.folder)
        self.write(cfg)
        before = self.path.read_bytes()
        with self.assertRaises(SystemExit) as cm:
            K.move_before_start(self.path, cfg, run_move=lambda p, e: {"needed": True, "moved": False, "failed": True, "note": "Free 9 GB on C:."}, say=self.said.append)
        self.assertIn("strata-q4-lite", str(cm.exception))
        self.assertIn("Free 9 GB on C:.", str(cm.exception))
        self.assertEqual(self.path.read_bytes(), before)
        with self.assertRaises(SystemExit):                                                                  # a move that says moved but leaves the old config
            K.move_before_start(self.path, cfg, run_move=lambda p, e: {"moved": True}, say=self.said.append)
        with self.assertRaises(SystemExit):                                                                  # no file to move
            K.move_before_start(None, cfg, run_move=lambda p, e: {"moved": True}, say=self.said.append)

    def test_every_other_config_is_left_alone(self):
        def run_move(*_a):
            raise AssertionError("no move")
        main_cfg = moved(saved_q4lite(self.folder), self.folder)
        gguf = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "args": ["--native", "x.gguf"]}
        other = {"exe": "component:strata-engine", "model_name": "qwen3.8-flash-next-q2_0", "args": ["--native", "y.gguf"]}
        mac = saved_q4lite(self.folder, backend="metal")
        for cfg in (main_cfg, gguf, other, mac):
            self.assertFalse(K.needs_move_before_start(cfg), cfg.get("model_name"))
            self.assertIs(K.move_before_start(self.path, cfg, run_move=run_move), cfg)

    def test_the_engine_arguments_of_an_unmoved_config_never_start_q4_lite(self):
        cfg = saved_q4lite(self.folder)
        with self.assertRaises(SystemExit) as cm:
            server.engine_args(cfg, "C:/e/strata-q4-lite.exe", announce=False)
        self.assertIn("move-to-main", str(cm.exception))

    def test_serve_main_moves_before_it_reads_the_config(self):
        src = (TERMINAL / "serve" / "server.py").read_text(encoding="utf-8")
        i = src.index("cfg = parse_config_text(config_bytes.decode(\"utf-8-sig\"), a.config) if a.config else {}")
        j = src.index("split_joined_args(cfg)", i)
        between = src[i:j]
        self.assertIn("qwen4_kind.needs_move_before_start(cfg)", between)
        self.assertIn("qwen4_kind.move_before_start(a.config, cfg)", between)
        self.assertIn("config_bytes = Path(a.config).read_bytes()", between)                                # the rest of the start (and the launch attestation) reads the moved file


if __name__ == "__main__":
    unittest.main()
