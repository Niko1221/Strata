"""QA0234 GHV-N-9766: strata-q4-lite's `--max-ctx N` and the main `strata` (every Qwen4 build runs on it since 0.2.34).  The main engine takes `--max-context N` and exits 2 with
"unknown argument: --max-ctx" (engine/src/program/generate.cpp; also checked by running the 0.1.84 engine: `--serve --max-ctx 4096` exit 2, `--max-context 4096` passes the parser).

- the launch's command preview (runner.apply_choices) put `--max-ctx N` for any build it could not name (a custom GGUF build) and for every .strata tier: now `--max-context`;
- serve turns a `--max-ctx` left in a saved config into `--max-context` at the start of a Qwen4 build on the program `strata` (and drops it when `--max-context` is there too).

    python -m pytest serve/test_qwen4_stale_max_ctx.py
"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import qwen4_kind, server

ROOT = Path(__file__).resolve().parents[2]


class ServeAtStart(unittest.TestCase):
    def config(self, d: Path, base_ctx):
        gguf = d / "qwen4-35b-a3b" / "main" / "compact" / "Qwen4-35B-A3B-Compact.gguf"
        gguf.parent.mkdir(parents=True)
        gguf.write_bytes(b"GGUF")
        pack = d / "packs" / "qwen4-35b-a3b-compact"
        pack.mkdir(parents=True)
        base = ["--pack", str(pack), "--native", str(gguf), "--kv-grow", "--spec", "2", *base_ctx]
        return {"arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda", "exe": "component:strata",
                "args": base, "args_written": base, "cwd": str(d)}

    def start(self, cfg):
        with mock.patch.object(server.drafting, "detect_hardware", return_value=("cuda", ["sm_120"])), contextlib.redirect_stdout(io.StringIO()):
            return server.engine_args(cfg, None, announce=False)

    def test_max_ctx_becomes_max_context(self):
        with tempfile.TemporaryDirectory() as td:
            argv = self.start(self.config(Path(td), ["--max-ctx", "32768"]))
            self.assertNotIn("--max-ctx", argv)
            self.assertEqual(argv[argv.index("--max-context") + 1], "32768")

    def test_both_flags_keep_the_main_engines_one(self):
        with tempfile.TemporaryDirectory() as td:
            argv = self.start(self.config(Path(td), ["--max-context", "65536", "--max-ctx", "32768"]))
            self.assertNotIn("--max-ctx", argv)
            self.assertNotIn("32768", argv)
            self.assertEqual(argv[argv.index("--max-context") + 1], "65536")

    def test_the_right_flag_is_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            argv = self.start(self.config(Path(td), ["--max-context", "131072"]))
            self.assertEqual(argv.count("--max-context"), 1)
            self.assertEqual(argv[argv.index("--max-context") + 1], "131072")

    def test_the_engines_own_table(self):
        src = (ROOT / "engine" / "src" / "program" / "generate.cpp").read_text(encoding="utf-8", errors="replace")
        self.assertIn('a == "--max-context"', src)
        self.assertNotIn('a == "--max-ctx"', src)


class Preview(unittest.TestCase):
    def settings(self, ctx):
        from strata_cli.launch import settings as S
        s = S.LaunchSettings(family="qwen4-35b-a3b", model="UD-Q4_K_XL")
        s.context = ctx
        s.vision = "on"
        return s

    def custom(self, ctx_flag="--max-context"):
        return {"arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-custom-mine", "custom": True, "base_model": "UD-Q4_K_XL", "exe": "component:strata-q4-lite",
                "backend": "cuda", "args": ["--native", "/m/mine.gguf", ctx_flag, "131072", "--spec", "2"]}

    def test_a_custom_gguf_build_gets_max_context(self):
        from strata_cli.launch import runner
        got = runner.apply_choices(self.custom(), self.settings(262144))["args"]
        self.assertNotIn("--max-ctx", got)
        self.assertEqual(got[got.index("--max-context") + 1], "262144")
        self.assertEqual(got.count("--max-context"), 1)

    def test_a_tier_config_on_the_main_route_gets_max_context_too(self):
        from strata_cli.launch import runner
        cfg = {"arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "exe": "component:strata-engine", "backend": "cuda",
               "args": ["--native", "/m/Qwen4-35B-A3B-Compact.gguf", "--max-context", "32768"]}
        got = runner.apply_choices(cfg, self.settings(65536))["args"]
        self.assertNotIn("--max-ctx", got)
        self.assertEqual(got[got.index("--max-context") + 1], "65536")

    def test_a_saved_config_that_spells_it_the_old_way_keeps_its_spelling(self):
        from strata_cli.launch import runner
        got = runner.apply_choices(self.custom("--max-ctx"), self.settings(65536))["args"]
        self.assertEqual(got.count("--max-ctx"), 1)
        self.assertNotIn("--max-context", got)


if __name__ == "__main__":
    unittest.main()
