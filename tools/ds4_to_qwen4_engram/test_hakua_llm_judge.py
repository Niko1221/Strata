"""Unit and integration tests for hakua_llm_judge.py (zero GPU; mock HTTP judge server)."""
from __future__ import annotations

import http.server
import json
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import hakua_llm_judge as judge


SAMPLE_EVENT = {
    "type": "engram_contradiction",
    "suffix_hash": 4361147584507015941,
    "order": 3,
    "old_token": 42,
    "new_token": 99,
    "old_provenance_id": 100,
    "new_provenance_id": 9001,
    "old_weight": 10.59,
    "new_weight": 11.18,
}

GOOD_VERDICT = {
    "verdict": "ACCEPT_NEW",
    "score": 0.91,
    "false_belief_detected": True,
    "reason": "New provenance is newer and corrects the stale belief.",
}


class _MockJudgeHandler(http.server.BaseHTTPRequestHandler):
    """Routes by URL prefix: /malformed, /error, /garbage, /slow, anything else is good."""

    server: "_MockJudgeServer"

    def log_message(self, *_args) -> None:  # keep test output quiet
        pass

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.requests.append(
            {"path": self.path, "authorization": self.headers.get("Authorization"), "body": body}
        )
        try:
            if self.path.startswith("/slow/"):
                time.sleep(3.0)
            if self.path.startswith("/error/"):
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": "mock internal error"}')
                return
            if self.path.startswith("/garbage/"):
                payload = b'{"not_choices": true}'
            else:
                content = (
                    "I think maybe ACCEPT_NEW? Not sure."
                    if self.path.startswith("/malformed/")
                    else json.dumps(GOOD_VERDICT)
                )
                payload = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (ConnectionError, OSError):
            pass  # client timed out and closed the socket


class _MockJudgeServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    requests: list


class TestHakuaLlmJudge(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = _MockJudgeServer(("127.0.0.1", 0), _MockJudgeHandler)
        cls.server.requests = []
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def base_url(self, kind: str = "") -> str:
        return f"http://127.0.0.1:{self.port}/{kind}"

    def test_accept_new_clean_json(self) -> None:
        raw = json.dumps({
            "verdict": "ACCEPT_NEW",
            "score": 0.96,
            "false_belief_detected": True,
            "reason": "Newer user correction supersedes outdated office badge color.",
        })
        res = judge.arbitrate_contradiction(
            SAMPLE_EVENT,
            context_text="The badge for office 042 is",
            old_text="green",
            new_text="red",
            llm_fn=lambda _: raw,
        )
        self.assertEqual(res.verdict, "ACCEPT_NEW")
        self.assertAlmostEqual(res.score, 0.96)
        self.assertTrue(res.false_belief_detected)
        self.assertFalse(res.fallback_used)
        cmd = res.to_cpp_command(SAMPLE_EVENT["suffix_hash"], SAMPLE_EVENT["order"])
        self.assertEqual(cmd["verdict"], "ACCEPT_NEW")
        self.assertEqual(cmd["confidence"], 0.96)

    def test_keep_old_with_think_tags_and_fences(self) -> None:
        raw = (
            " thinkingThe new candidate came from a hypothetical prompt, so keep old.</think>\n"
            "```json\n"
            '{"verdict": "keep_old", "score": 0.88, "false_belief_detected": true, "reason": "Hypothetical input rejected."}\n'
            "```"
        )
        res = judge.parse_judge_response(raw)
        self.assertEqual(res.verdict, "KEEP_OLD")
        self.assertAlmostEqual(res.score, 0.88)
        self.assertTrue(res.false_belief_detected)
        self.assertFalse(res.fallback_used)

    def test_malformed_json_fails_closed_to_quarantine(self) -> None:
        res = judge.parse_judge_response("I think maybe ACCEPT_NEW? Not sure.")
        self.assertEqual(res.verdict, "QUARANTINE")
        self.assertEqual(res.score, 0.0)
        self.assertTrue(res.fallback_used)

    def test_out_of_range_score_fails_closed(self) -> None:
        raw = json.dumps({
            "verdict": "ACCEPT_NEW",
            "score": 1.5,
            "false_belief_detected": False,
            "reason": "Invalid score",
        })
        res = judge.parse_judge_response(raw)
        self.assertEqual(res.verdict, "QUARANTINE")
        self.assertTrue(res.fallback_used)

    def test_transport_error_fails_closed(self) -> None:
        def boom(_):
            raise TimeoutError("local server busy")

        res = judge.arbitrate_contradiction(SAMPLE_EVENT, llm_fn=boom)
        self.assertEqual(res.verdict, "QUARANTINE")
        self.assertTrue(res.fallback_used)
        self.assertIn("transport error", res.reason)

    def test_http_good_verdict(self) -> None:
        res = judge.arbitrate_contradiction(
            SAMPLE_EVENT,
            base_url=self.base_url(),
            model="mock-judge",
            api_key="test-key",
            timeout_s=10,
        )
        self.assertEqual(res.verdict, "ACCEPT_NEW")
        self.assertAlmostEqual(res.score, 0.91)
        self.assertTrue(res.false_belief_detected)
        self.assertFalse(res.fallback_used)
        req = self.server.requests[-1]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["authorization"], "Bearer test-key")
        self.assertEqual(req["body"]["model"], "mock-judge")
        self.assertEqual(req["body"]["messages"][0]["role"], "system")

    def test_http_malformed_answer_fails_closed(self) -> None:
        res = judge.arbitrate_contradiction(SAMPLE_EVENT, base_url=self.base_url("malformed"), timeout_s=10)
        self.assertEqual(res.verdict, "QUARANTINE")
        self.assertTrue(res.fallback_used)

    def test_http_500_fails_closed(self) -> None:
        res = judge.arbitrate_contradiction(SAMPLE_EVENT, base_url=self.base_url("error"), timeout_s=10)
        self.assertEqual(res.verdict, "QUARANTINE")
        self.assertTrue(res.fallback_used)
        self.assertIn("transport error", res.reason)

    def test_http_bad_envelope_fails_closed(self) -> None:
        res = judge.arbitrate_contradiction(SAMPLE_EVENT, base_url=self.base_url("garbage"), timeout_s=10)
        self.assertEqual(res.verdict, "QUARANTINE")
        self.assertTrue(res.fallback_used)

    def test_http_timeout_fails_closed(self) -> None:
        started = time.monotonic()
        res = judge.arbitrate_contradiction(SAMPLE_EVENT, base_url=self.base_url("slow"), timeout_s=0.3)
        elapsed = time.monotonic() - started
        self.assertEqual(res.verdict, "QUARANTINE")
        self.assertTrue(res.fallback_used)
        self.assertLess(elapsed, 2.5)

    def test_base_url_env_and_verdict_aliases(self) -> None:
        with mock.patch.dict(os.environ, {"STRATA_JUDGE_BASE_URL": "http://judge.local:9000"}):
            self.assertEqual(
                judge.resolve_chat_completions_url(), "http://judge.local:9000/v1/chat/completions"
            )
        with mock.patch.dict(os.environ, {"STRATA_JUDGE_BASE_URL": "http://judge.local:9000/v1"}):
            self.assertEqual(
                judge.resolve_chat_completions_url(), "http://judge.local:9000/v1/chat/completions"
            )
        self.assertEqual(judge.resolve_chat_completions_url(base_url="http://x:1/"), "http://x:1/v1/chat/completions")
        self.assertEqual(
            judge.parse_judge_response(json.dumps({"verdict": "ACCEPT_OLD", "score": 0.7})).verdict, "KEEP_OLD"
        )
        self.assertEqual(
            judge.parse_judge_response(json.dumps({"verdict": "REJECT", "score": 0.0})).verdict, "QUARANTINE"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
