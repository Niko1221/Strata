"""The MTP sidecar through serve (L32-MTP: the upstream model's multi-token-prediction layer as the drafter, `--mtp FILE --spec mtp --spec-adaptive`, INFO `spec=mtp`):

- the run config's `ling32_mtp` (a path) becomes the engine's flags at the start, only when the file is there and the engine says `mtp=1`; the flags are NOT in the config's arguments (Control would
  read `--mtp <folder>` as Flash-Next's draft layer);
- `/metrics` (`engine.ling32.mtp`) and `/v1/status` say that MTP is on, the last request's acceptance, tokens per verify and K, and the totals of drafts accepted / offered;
- an engine without the capability, or a missing file, starts without it, with one log line; a request is answered either way.

The engine is tools/ling32_mock_engine.py (it knows `--mtp`, `--spec mtp`, `spec=mtp`, the STAT keys and the DONE draft counts).

    python -m pytest serve/test_ling32_mtp.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import ling32_kind  # noqa: E402
from serve.test_ling32_serve_e2e import Harness, ROLE_END, get_json, post_json  # noqa: E402

REPLY = "Hello there." + ROLE_END
MTP_ENV = {"LING32_MOCK_CAPS": "mtp=1", "LING32_MOCK_MTP": "accept=0.87 tok_per_verify=1.9 k=2 drafts=30/40"}


def sidecar(td: Path) -> Path:
    p = td / "Ling-3.2-Air-MTP.strata"
    p.write_bytes(b"STRATA\x00\x01" + b"\x00" * 64)
    return p


def mtp_harness(td, **kw):
    td = Path(td)
    return Harness(td, [REPLY] * 4, env={**MTP_ENV, **kw.pop("env", {})}, cfg_extra={"ling32_mtp": str(sidecar(td)), **kw.pop("cfg_extra", {})}, **kw)


class ServeWithMtp(unittest.TestCase):
    def test_the_sidecar_makes_the_engine_start_with_spec_mtp(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, mtp_harness(td) as h:
            st = get_json(h.base + "/v1/status")["ling32"]
            self.assertEqual(st["spec"], "mtp")
            self.assertTrue(st["mtp"]["on"])
            r = post_json(f"{h.base}/v1/chat/completions", {"model": "ling-3.2-air", "max_tokens": 32, "messages": [{"role": "user", "content": "Say hi"}]})
            self.assertEqual(r["choices"][0]["message"]["content"], "Hello there.")

    def test_acceptance_tokens_per_verify_and_k_are_in_the_stats(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, mtp_harness(td) as h:
            for _ in range(2):
                post_json(f"{h.base}/v1/chat/completions", {"max_tokens": 32, "messages": [{"role": "user", "content": "Say hi"}]})
            for view in (get_json(h.base + "/v1/status")["ling32"], get_json(h.base + "/metrics")["engine"]["ling32"]):
                m = view["mtp"]
                self.assertEqual((m["on"], m["acceptance"], m["tokens_per_verify"], m["k"]), (True, 0.87, 1.9, 2.0))
                self.assertEqual((m["drafts_accepted_total"], m["drafts_offered_total"]), (60, 80))          # two requests: 30 of 40 each
                self.assertEqual(m["acceptance_total"], 0.75)
                self.assertEqual(view["last_request"]["spec_accept"], 0.87)
                self.assertEqual(view["last_request"]["tokens_per_verify"], 1.9)

    def test_the_prometheus_counters_carry_the_drafts(self):
        import urllib.request
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, mtp_harness(td) as h:
            post_json(f"{h.base}/v1/chat/completions", {"max_tokens": 32, "messages": [{"role": "user", "content": "x"}]})
            with urllib.request.urlopen(h.base + "/metrics/prometheus", timeout=10) as r:
                text = r.read().decode("utf-8")
            self.assertIn("strata:drafts_accepted_total 30", text.replace("{}", ""))

    def test_the_spec_block_ceiling_of_the_config_reaches_the_engine(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, mtp_harness(td, cfg_extra={"ling32_spec_block": 2}) as h:
            self.assertEqual(get_json(h.base + "/v1/status")["ling32"]["spec"], "mtp")

    def test_without_the_config_key_there_is_no_mtp(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, Harness(Path(td), [REPLY], env=MTP_ENV) as h:
            st = get_json(h.base + "/v1/status")["ling32"]
            self.assertEqual(st["spec"], "off")
            self.assertFalse(st["mtp"]["on"])
            self.assertIsNone(st["mtp"]["acceptance_total"])


class WithoutThePieces(unittest.TestCase):
    def test_an_engine_that_cannot_take_the_sidecar_starts_without_it(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, mtp_harness(td, env={"LING32_MOCK_CAPS": ""}) as h:
            st = get_json(h.base + "/v1/status")["ling32"]
            self.assertEqual(st["spec"], "off")
            r = post_json(f"{h.base}/v1/chat/completions", {"max_tokens": 32, "messages": [{"role": "user", "content": "x"}]})
            self.assertEqual(r["choices"][0]["message"]["content"], "Hello there.")

    def test_a_missing_file_starts_without_it(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            h = mtp_harness(td, cfg_extra={"ling32_mtp": str(Path(td) / "gone" / "Ling-3.2-Air-MTP.strata")})
            with h:
                self.assertEqual(get_json(h.base + "/v1/status")["ling32"]["spec"], "off")


class EngineArgs(unittest.TestCase):
    def setUp(self):
        import os
        self._probes = dict(ling32_kind._PROBES)
        ling32_kind._PROBES.clear()
        self._env = dict(os.environ)

    def tearDown(self):
        import os
        ling32_kind._PROBES.clear()
        ling32_kind._PROBES.update(self._probes)
        os.environ.clear()
        os.environ.update(self._env)

    def exe(self, td: Path):
        import os
        mock = TERMINAL / "tools" / "ling32_mock_engine.py"
        exe = td / ("strata-ling32.bat" if os.name == "nt" else "strata-ling32")
        exe.write_text(f'@echo off\r\n"{sys.executable}" "{mock}" %*\r\n' if os.name == "nt" else f'#!/bin/sh\nexec "{sys.executable}" "{mock}" "$@"\n', encoding="utf-8")
        exe.chmod(0o755)
        return str(exe)

    def cfg(self, td: Path, **extra):
        model = td / "Ling-3.2-Air-SQ-96.strata"
        model.write_bytes(b"STRATA\x00\x01")
        return {"arch": "ling32", "args": ["--model", str(model), "--ctx", "8192", "--tier", "hybrid"], "ling32_mtp": str(sidecar(td)), **extra}

    def test_the_flags_are_made_from_the_config_key_in_a_fixed_order(self):
        import os
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            os.environ["LING32_MOCK_CAPS"] = "mtp=1"
            cfg = self.cfg(Path(td), ling32_spec_block=3)
            args = ling32_kind.engine_args(cfg, self.exe(Path(td)), announce=False)
            at = args.index("--mtp")
            self.assertEqual(args[at:], ["--mtp", cfg["ling32_mtp"], "--spec", "mtp", "--spec-adaptive", "--spec-block", "3"])
            self.assertEqual(args[:6], cfg["args"])                                              # the person's and the launcher's arguments first, untouched
            self.assertNotIn("--mtp", cfg["args"])                                               # and the config itself never holds the flag

    def test_every_backend_gets_the_same_mtp_flags_when_the_engine_says_mtp_1(self):
        import os
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            os.environ["LING32_MOCK_CAPS"] = ""                                       # an engine that says "no MTP" to the probe: no flags, on Metal too
            cfg = self.cfg(Path(td), backend="metal")
            self.assertNotIn("--mtp", ling32_kind.engine_args(cfg, self.exe(Path(td)), announce=False))
            os.environ["LING32_MOCK_CAPS"] = "mtp=1"
            args = ling32_kind.engine_args(cfg, self.exe(Path(td)), announce=False)
            self.assertEqual(args[args.index("--mtp"):], ["--mtp", cfg["ling32_mtp"], "--spec", "mtp", "--spec-adaptive"])
            cfg2 = self.cfg(Path(td), backend="hip")
            os.environ["LING32_MOCK_CAPS"] = "mtp=1"
            args2 = ling32_kind.engine_args(cfg2, self.exe(Path(td)), announce=False)
            self.assertEqual(args2[args2.index("--mtp"):], ["--mtp", cfg2["ling32_mtp"], "--spec", "mtp", "--spec-adaptive"])

    def test_the_capability_is_mtp_1_in_the_info_line(self):
        self.assertTrue(ling32_kind.has_mtp({"mtp": "1"}))
        self.assertFalse(ling32_kind.has_mtp({"drafter": "none"}))
        self.assertFalse(ling32_kind.has_mtp({"mtp": "0"}))
        self.assertFalse(ling32_kind.has_mtp(None))

    def test_a_spec_the_person_wrote_is_theirs(self):
        import os
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            os.environ["LING32_MOCK_CAPS"] = "mtp=1"
            cfg = self.cfg(Path(td))
            cfg["args"] += ["--spec", "mtp"]
            args = ling32_kind.engine_args(cfg, self.exe(Path(td)), announce=False)
            self.assertEqual(args.count("--spec"), 1)
            self.assertNotIn("--mtp", args)

    def test_stats_view_without_an_engine_is_safe(self):
        v = ling32_kind.stats_view(None, None, None)
        self.assertEqual(v["mtp"], {"on": False, "acceptance": None, "tokens_per_verify": None, "k": None, "drafts_accepted_total": 0, "drafts_offered_total": 0, "acceptance_total": None})

    def test_the_stat_line_with_spec_keys(self):
        got = ling32_kind.parse_stat("STAT prefetch_hit=0 decode_tps=61.5 spec_accept=0.87 tok_per_verify=1.9 spec_k=3")
        self.assertEqual((got["spec_accept"], got["tok_per_verify"], got["spec_k"]), (0.87, 1.9, 3.0))


if __name__ == "__main__":
    unittest.main()
