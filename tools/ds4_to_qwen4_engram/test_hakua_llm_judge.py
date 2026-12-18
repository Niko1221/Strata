"""Unit and integration tests for hakua_llm_judge.py (zero GPU / zero network)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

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


class TestHakuaLlmJudge(unittest.TestCase):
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
            "<think>The new candidate came from a hypothetical prompt, so keep old.</think>\n"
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
