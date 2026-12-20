"""0.2.34 (RC-0234, owner rule 2026-12-17): the app's "Leave room for my work" sent strata-q4-lite's `--vram-reserve 2048` for a .strata tier on CUDA / HIP from 0.2.28, and the one-time move
to the main engine carries it as a hand-set option.  The main `strata` takes only `--vram-reserve-mib` (engine/src/program/generate.cpp) and ends a start on `--vram-reserve` with
"unknown argument" (0.1.83, checked on the owner PC).  Serve leaves it out of every Qwen4 start on the program `strata`, says so once, and keeps everything else, also a `--vram-reserve-mib`.

    python -m pytest serve/test_qwen4_stale_vram_reserve.py
"""
import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import qwen4_kind, server

ROOT = Path(__file__).resolve().parents[2]


class StaleVramReserve(unittest.TestCase):
    def config(self, d: Path, extra=(), user=None):
        gguf = d / "qwen4-35b-a3b" / "main" / "compact" / "Qwen4-35B-A3B-Compact.gguf"
        gguf.parent.mkdir(parents=True)
        gguf.write_bytes(b"GGUF")
        pack = d / "packs" / "qwen4-35b-a3b-compact"
        pack.mkdir(parents=True)
        base = ["--pack", str(pack), "--native", str(gguf), "--kv-grow", "--spec", "2", "--max-context", "32768"]
        cfg = {"arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda", "exe": "component:strata",
               "args": base + list(extra), "args_written": base, "cwd": str(d)}
        if user:
            cfg["user_args"] = list(user)
        return cfg

    def start(self, cfg, announce=True):
        out = io.StringIO()
        with mock.patch.object(server.drafting, "detect_hardware", return_value=("cuda", ["sm_120"])), contextlib.redirect_stdout(out):
            argv = server.engine_args(cfg, None, announce=announce)
        return argv, out.getvalue()

    def test_the_flag_from_the_args_and_from_user_args_is_left_out_once_said(self):
        for where in ("args", "user_args"):
            with self.subTest(where=where), tempfile.TemporaryDirectory() as td:
                flag = ["--vram-reserve", "2048"]
                cfg = self.config(Path(td), flag if where == "args" else (), flag if where == "user_args" else None)
                argv, said = self.start(cfg)
                self.assertNotIn("--vram-reserve", argv)
                self.assertNotIn("2048", argv)
                self.assertIn("--native", argv)
                self.assertIn("--kv-grow", argv)
                self.assertEqual(said.count(qwen4_kind.STALE_VRAM_RESERVE_NOTE), 1)

    def test_the_main_engines_own_reserve_flag_stays(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self.config(Path(td), ["--vram-reserve-mib", "1536"])
            argv, said = self.start(cfg)
            self.assertEqual(argv[argv.index("--vram-reserve-mib") + 1], "1536")
            self.assertNotIn(qwen4_kind.STALE_VRAM_RESERVE_NOTE, said)

    def test_no_note_without_the_flag_or_when_not_announcing(self):
        with tempfile.TemporaryDirectory() as td:
            _, said = self.start(self.config(Path(td)))
            self.assertNotIn(qwen4_kind.STALE_VRAM_RESERVE_NOTE, said)
        with tempfile.TemporaryDirectory() as td:
            argv, said = self.start(self.config(Path(td), ["--vram-reserve", "2048"]), announce=False)
            self.assertNotIn("--vram-reserve", argv)
            self.assertNotIn(qwen4_kind.STALE_VRAM_RESERVE_NOTE, said)

    def test_the_engines_own_table(self):
        """The main `strata`'s argument parser: --vram-reserve-mib is a flag, --vram-reserve is not (so serve must never pass it)."""
        src = (ROOT / "engine" / "src" / "program" / "generate.cpp").read_text(encoding="utf-8", errors="replace")
        flags = set(re.findall(r'\ba == "(--[a-z0-9-]+)"', src))
        self.assertIn("--vram-reserve-mib", flags)
        self.assertNotIn(qwen4_kind.STALE_VRAM_RESERVE_FLAG, flags)


if __name__ == "__main__":
    unittest.main()
