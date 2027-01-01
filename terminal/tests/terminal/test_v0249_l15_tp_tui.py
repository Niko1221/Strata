"""L15 (v0.2.49) G-01 + L5 #12392 regression tests:
- Explicit `--tp auto|on|off|2|1` CLI option, `flags_text()`, and per-engine flag translation (`strata-glimmer` -> auto|1|0, Qwen4/NemoChonk/Flash-Next -> auto|2|1)
- `#12392`: `--set tp=1` / `--set tp=auto` in `params.known_flags()` emits ZERO false "Did you mean --mtp?" warning
- `/metrics` normalizes `tp_active=True, tp=2` (both `muse_engine` `tp=1` and `qwen4`/`nemochonk` `tp=2`)
- TUI Overview (`strata_cli.overview`) displays `[TP=2]` status badge when `tp_active=True` and omits it when inactive
"""

from __future__ import annotations

import argparse
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from rich.console import Console

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402
from strata_cli import overview  # noqa: E402
from strata_cli.launch import cmd as launch_cmd, params as launch_params, runner as launch_runner, settings as S  # noqa: E402


class TestTpTuiG01(unittest.TestCase):
    def _parse(self, argv: list[str]):
        root = argparse.ArgumentParser(prog="strata")
        sp = root.add_subparsers(dest="cmd")
        launch_cmd.add_parsers(sp)
        ns = root.parse_args(["launch", *argv])
        return launch_cmd.settings_from_args(ns, catalog=None)

    def test_cli_accepts_tp_modes_and_normalizes(self):
        for raw, want in (("auto", "auto"), ("on", "on"), ("2", "on"), ("off", "off"), ("1", "off"), ("0", "off")):
            s, notes = self._parse(["--tp", raw])
            self.assertEqual(s.tp, want, raw)
            self.assertEqual(notes, [])
            self.assertIn(f"--tp {want}", S.flags_text(s))

    def test_12392_set_tp_emits_no_false_mtp_warning(self):
        self.assertIn("--tp", launch_params.known_flags())
        self.assertIsNone(launch_params.check_name("--tp", launch_params.known_flags()))
        s, notes = self._parse(["--set", "tp=1"])
        self.assertEqual(s.extra.get("--tp"), "1")
        self.assertEqual(notes, [], f"Unexpected warning for --set tp=1: {notes}")

    def test_per_engine_tp_translation_in_derive_config(self):
        # Muse-Glimmer takes --tp auto|1|0
        gl_base = {"exe": "component:strata-glimmer", "arch": "muse-glimmer", "args": ["--model", "m.gguf"]}
        for tp_opt, expected in (("auto", "auto"), ("on", "1"), ("off", "0")):
            out = launch_runner.derive_config(gl_base, S.LaunchSettings(family="glimmer", tp=tp_opt), bool_flags=frozenset())
            self.assertEqual(out["args"][out["args"].index("--tp") + 1], expected, tp_opt)

        # Qwen4 takes --tp auto|2|1
        q4_base = {"exe": "component:strata-engine", "arch": "qwen4exp_q4_lite", "args": ["--native", "m.gguf"]}
        for tp_opt, expected in (("auto", "auto"), ("on", "2"), ("off", "1")):
            out = launch_runner.derive_config(q4_base, S.LaunchSettings(family="qwen4-35b-a3b", tp=tp_opt), bool_flags=frozenset())
            self.assertEqual(out["args"][out["args"].index("--tp") + 1], expected, tp_opt)

        # NemoChonk with --tp on strips auto --peer-device/--peer-pool and writes --tp 2
        nc_base = {"exe": "component:strata-nemochonk", "arch": "nemochonk", "args": ["--model", "m.strata", "--peer-device", "1", "--peer-pool"]}
        out_nc = launch_runner.derive_config(nc_base, S.LaunchSettings(family="nemochonk", tp="on"), bool_flags=frozenset())
        self.assertEqual(out_nc["args"][out_nc["args"].index("--tp") + 1], "2")
        self.assertNotIn("--peer-device", out_nc["args"])
        self.assertNotIn("--peer-pool", out_nc["args"])

    def test_metrics_and_overview_tp2_badge(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")

        # Muse-Glimmer emits info["tp"] = "1" when TP=2 is active
        eng_muse = MockEngine(tok, "hi", max_context=4096)
        eng_muse.muse_engine = True
        eng_muse.info = {"tp": "1"}
        svc_muse = Service(eng_muse, tok, tpl, model_name="muse-glimmer")
        m_muse = svc_muse.metrics()
        self.assertTrue(m_muse["engine"]["tp_active"])
        self.assertEqual(m_muse["engine"]["tp"], 2)

        # Qwen4 / NemoChonk emits info["tp"] = "2" when TP=2 is active, "1" when off
        eng_q4 = MockEngine(tok, "hi", max_context=4096)
        eng_q4.info = {"tp": "2"}
        svc_q4 = Service(eng_q4, tok, tpl, model_name="qwen4")
        m_q4 = svc_q4.metrics()
        self.assertTrue(m_q4["engine"]["tp_active"])
        self.assertEqual(m_q4["engine"]["tp"], 2)

        # Overview renders [TP=2] when active, omits it when inactive
        built_on = overview.build(m_q4)
        self.assertTrue(built_on["tp_active"])
        buf_on = io.StringIO()
        Console(file=buf_on, width=110, force_terminal=False).print(overview.render(built_on, width=110, height=30, connection="127.0.0.1:8080"))
        self.assertIn("[TP=2]", buf_on.getvalue())

        eng_q4.info = {"tp": "1"}
        m_off = svc_q4.metrics()
        self.assertFalse(m_off["engine"]["tp_active"])
        built_off = overview.build(m_off)
        self.assertFalse(built_off["tp_active"])
        buf_off = io.StringIO()
        Console(file=buf_off, width=110, force_terminal=False).print(overview.render(built_off, width=110, height=30, connection="127.0.0.1:8080"))
        self.assertNotIn("[TP=2]", buf_off.getvalue())


if __name__ == "__main__":
    unittest.main()
