"""Regression tests for engine-death and engine-start secret redaction.

_record_engine_death() stored the STRATA_* switch values and argv of the engine in
record['switches'] and the death log without redaction; StrataEngine's "engine
started" log wrote its argv verbatim. Secret env switches (STRATA_API_KEY,
STRATA_TELEMETRY_KEY, STRATA_OWNER_ATTEST_KEY) and secret argv values
(--api-key/--telemetry-key, Bearer tokens) must become [REDACTED], while
segment-safe matching keeps non-secret switches (--max-tokens, --draft-tokens,
--tokenizer, --tail-role-token, --turn-token, --draft-costs-key, --no-api-key)
visible. STRATA_* env switches stay ahead of argv so a long model path cannot
clip them before the 480-character limit.
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
TERMINAL = REPO / "terminal"
for _p in (str(TERMINAL), str(TERMINAL / "tools"), str(REPO / "tools" / "release_grid")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serve import server  # noqa: E402

DSV41_EXE = "/opt/strata/engine/strata-dsv41"


class TestEngineDeathKeyRedaction(unittest.TestCase):
    SECRETS = (
        "SUPER_SECRET_123",
        "SUPER_SECRET_456",
        "TEL_SECRET_789",
        "TEL_SECRET_000",
        "ENV_API_SECRET_111",
        "ENV_TEL_SECRET_222",
        "ENV_ATTEST_SECRET_333",
        "BEARER_SECRET_444",
    )

    def _service(self):
        argv = [
            "--model", "/models/e.gguf",
            "--engram", "/models/e.gguf",
            "--dspark-gguf", "/models/d.gguf",
            "--parallel", "8",
            "--gpus", "0",
            "--api-key", "SUPER_SECRET_123",
            "--api-key=SUPER_SECRET_456",
            "--telemetry-key", "TEL_SECRET_789",
            "--telemetry-key=TEL_SECRET_000",
            "Bearer", "BEARER_SECRET_444",
        ]
        env = {
            "STRATA_API_KEY": "ENV_API_SECRET_111",
            "STRATA_TELEMETRY_KEY": "ENV_TEL_SECRET_222",
            "STRATA_OWNER_ATTEST_KEY": "ENV_ATTEST_SECRET_333",
            "STRATA_R9700_Q4_EXACT": "1",
            "PATH": "/usr/bin",
            "UNRELATED_SECRET": "not-a-switch",
        }
        svc = server.Service.__new__(server.Service)
        svc.engine = SimpleNamespace(
            proc=SimpleNamespace(pid=4321),
            info={"version": "2027.01"},
            exe=DSV41_EXE,
            model_path="/models/e.gguf",
            last_err="ERR some fault",
            starting=False,
            spawn=(DSV41_EXE, argv, "/cwd", "/var/log/strata.log", env, False, None),
        )
        return svc

    def test_record_switches_and_death_log_redact_all_secret_values(self):
        svc = self._service()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            count = svc._record_engine_death(2)
        log = buf.getvalue()
        record = svc._last_death_record
        switches = record["switches"]
        self.assertEqual(count, 1)
        self.assertTrue(log.startswith("[strata] engine-death: "))
        self.assertIn("switches=", log)
        for secret in self.SECRETS:
            self.assertNotIn(secret, switches, f"secret leaked into record['switches']: {secret}")
            self.assertNotIn(secret, log, f"secret leaked into engine-death log: {secret}")
        self.assertIn("[REDACTED]", switches)
        self.assertIn("[REDACTED]", log)
        for kept in ("--parallel", "--engram", "--dspark-gguf", "--gpus", "/models/d.gguf",
                     "STRATA_R9700_Q4_EXACT=1"):
            self.assertIn(kept, switches, f"non-secret switch missing from record['switches']: {kept}")
        self.assertIn("--parallel", log)
        self.assertIn("--dspark-gguf", log)
        self.assertIn("STRATA_R9700_Q4_EXACT=1", log)
        self.assertIn("--api-key", switches)
        self.assertIn("--api-key=[REDACTED]", switches)
        self.assertIn("--telemetry-key", switches)
        self.assertIn("--telemetry-key=[REDACTED]", switches)
        self.assertIn("STRATA_API_KEY=[REDACTED]", switches)
        self.assertIn("STRATA_TELEMETRY_KEY=[REDACTED]", switches)
        self.assertIn("STRATA_OWNER_ATTEST_KEY=[REDACTED]", switches)
        self.assertIn("Bearer [REDACTED]", switches)

    def test_non_secret_flags_are_not_redacted_and_no_api_key_does_not_swallow_next(self):
        args = [
            "--max-tokens", "4096",
            "--draft-tokens", "8",
            "--tokenizer", "/m/tok.json",
            "--export-tokenizer", "/m/tok.json",
            "--draft-costs-key", "k1",
            "--tail-role-token", "<|end|>",
            "--turn-token", "t1",
            "--conversation-cache-min-tokens", "4",
            "--fit-max-tokens",
            "--no-api-key",
            "--parallel", "8",
        ]
        out = server.redact_secret_argv(args)
        self.assertEqual(out, args)
        self.assertIn("--parallel", out)
        self.assertIn("8", out)
        self.assertIn("--max-tokens", out)
        self.assertIn("4096", out)
        self.assertIn("--draft-costs-key", out)
        self.assertIn("k1", out)
        self.assertIn("--no-api-key", out)

    def test_secret_switch_segments_match_only_real_secrets(self):
        for name in ("--api-key", "--api-key-x", "STRATA_API_KEY", "--telemetry-key",
                     "STRATA_TELEMETRY_KEY", "STRATA_OWNER_ATTEST_KEY", "--auth-token",
                     "--hf-token", "--token", "--secret-key"):
            self.assertTrue(server._is_secret_switch(name), name)
        for name in ("--max-tokens", "--min-tokens", "--draft-tokens", "--fit-max-tokens",
                     "--conversation-cache-min-tokens", "--tokenizer", "--export-tokenizer",
                     "--tail-role-token", "--turn-token", "--draft-costs-key", "--no-api-key",
                     "--parallel", "--engram", "--dspark-gguf"):
            self.assertFalse(server._is_secret_switch(name), name)

    def test_bearer_forms_are_redacted(self):
        args = [
            "Bearer", "BEARER_SECRET_444",
            "Authorization: Bearer BEARER_SECRET_555",
            "[REDACTED]", "Authorization: Bearer BEARER_SECRET_666",
            "--api-key", "SECRET_777",
            "--telemetry-key=SECRET_888",
            "--parallel", "8",
        ]
        out = server.redact_secret_argv(args)
        joined = " ".join(out)
        for secret in ("BEARER_SECRET_444", "BEARER_SECRET_555", "BEARER_SECRET_666",
                       "SECRET_777", "SECRET_888"):
            self.assertNotIn(secret, joined)
        self.assertIn("Bearer [REDACTED]", joined)
        self.assertIn("[REDACTED]", joined)
        self.assertEqual(out[-2:], ["--parallel", "8"])
        self.assertIn("Authorization: [REDACTED]", joined)

    def test_redacted_switches_long_argv_preserves_env_switches_before_truncation(self):
        long_args = [
            "--model", "/models/" + "m" * 550 + ".gguf",
            "--parallel", "8",
            "--api-key", "LONG_SECRET_999",
        ]
        env = {
            "STRATA_API_KEY": "ENV_API_SECRET_111",
            "STRATA_OWNER_ATTEST_KEY": "ENV_ATTEST_SECRET_333",
            "STRATA_R9700_Q4_EXACT": "1",
            "STRATA_TELEMETRY_KEY": "ENV_TEL_SECRET_222",
        }
        self.assertGreater(len(" ".join(long_args)), 500)
        out = server.redacted_switches(long_args, env)
        self.assertEqual(len(out), 480, "long argv should truncate at 480")
        self.assertTrue(out.startswith("STRATA_API_KEY=[REDACTED] "))
        for kept in ("STRATA_OWNER_ATTEST_KEY=[REDACTED]", "STRATA_R9700_Q4_EXACT=1",
                     "STRATA_TELEMETRY_KEY=[REDACTED]"):
            self.assertIn(kept, out)
        for secret in ("ENV_API_SECRET_111", "ENV_ATTEST_SECRET_333", "ENV_TEL_SECRET_222", "LONG_SECRET_999"):
            self.assertNotIn(secret, out)

    def test_engine_start_log_redacts_secret_argv(self):
        args = [
            "--parallel", "8",
            "--engram", "/models/e.gguf",
            "--api-key", "START_SECRET_123",
            "--api-key=START_SECRET_456",
            "--telemetry-key", "START_TEL_789",
            "--telemetry-key=START_TEL_000",
        ]

        class FakeProc:
            def __init__(self):
                self.stdout = ["READY 4096 stop\n"]
                self.stdin = None
                self.returncode = 0
                self.pid = 4321

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

        with tempfile.TemporaryDirectory() as d:
            log_path = str(Path(d) / "engine.log")
            fake = FakeProc()
            with mock.patch.object(server, "popen", return_value=fake), \
                    mock.patch.object(server, "end_leftover_engines", lambda *a, **kw: None), \
                    mock.patch.object(server.oomd_pacer, "make_room", lambda *a, **kw: None), \
                    mock.patch.object(server.oomd_pacer, "start", lambda *a, **kw: None):
                server.StrataEngine(DSV41_EXE, args, log=log_path)
            text = Path(log_path).read_text(encoding="utf-8")
        self.assertIn("engine started:", text)
        for kept in ("--parallel", "--engram", "--api-key=[REDACTED]", "--telemetry-key=[REDACTED]",
                     "--api-key [REDACTED]", "--telemetry-key [REDACTED]"):
            self.assertIn(kept, text)
        for secret in ("START_SECRET_123", "START_SECRET_456", "START_TEL_789", "START_TEL_000"):
            self.assertNotIn(secret, text)


if __name__ == "__main__":
    unittest.main()
