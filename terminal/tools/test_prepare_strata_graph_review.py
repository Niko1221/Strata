import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_strata_graph_review as R


def sample_case():
    prompt = "Investigate this trace path."
    return {
        "id": "case-one",
        "prompt": prompt,
        "literals": ["src/main.rs"],
        "rubric": ["use only returned evidence"],
    }


def sample_record(case, mode="fixed_context", status="completed"):
    result = {
        "model": "strata/test",
        "answer": "The graph returned one anchor.",
        "tool_events": [],
        "verification": {"status": "flagged", "flags": [{"code": "unsupported_path_resolution"}]},
    }
    if mode != "no_context":
        snapshot = json.dumps({
            "schema": "strata-repository-context-tool-result.v1",
            "traversal": {"nodes": [{"id": "anchor-1"}]},
            "archive_complete": False,
        }, separators=(",", ":"))
        result["tool_events"] = [{
            "tool": "repository_context",
            "context_snapshot": snapshot,
            "context_sha256": hashlib.sha256(snapshot.encode()).hexdigest(),
        }]
    return {
        "case_id": case["id"],
        "mode": mode,
        "status": status,
        "timestamp_utc": "2026-12-08T23:00:00+00:00",
        "prompt_sha256": hashlib.sha256(case["prompt"].encode()).hexdigest(),
        "result": result,
    }


class BlindedReviewTests(unittest.TestCase):
    def test_packets_hide_mode_and_model_but_key_preserves_mapping(self):
        case = sample_case()
        records = [
            sample_record(case, "no_context"),
            sample_record(case, "fixed_context"),
            sample_record(case, "adaptive"),
        ]
        records[0]["rubric"] = ["rubric captured at run time"]
        # Make result identities distinct as they would be in separate runs.
        records[1]["timestamp_utc"] = "2026-12-08T23:01:00+00:00"
        records[2]["timestamp_utc"] = "2026-12-08T23:02:00+00:00"
        packets, key, summary = R.build_packets(records, [case])
        self.assertEqual(summary["input_rows"], 3)
        self.assertEqual(summary["review_packets"], 3)
        self.assertEqual(summary["held_rows"], 0)
        self.assertIn("not guaranteed reviewer blindness", summary["blinding_note"])
        self.assertEqual(len({p["blind_id"] for p in packets}), 3)
        self.assertEqual({k["condition"] for k in key}, {"no_context", "fixed_context", "adaptive"})
        for packet in packets:
            self.assertNotIn("mode", packet)
            self.assertNotIn("condition", packet)
            self.assertNotIn("model", packet)
            self.assertEqual(packet["prompt"], case["prompt"])
        no_context = next(p for p, k in zip(packets, key) if k["condition"] == "no_context")
        fixed = next(p for p, k in zip(packets, key) if k["condition"] == "fixed_context")
        self.assertEqual(no_context["evidence_snapshots"], [])
        self.assertEqual(no_context["deterministic_verifier"]["status"], "flagged")
        self.assertEqual(no_context["rubric"], ["rubric captured at run time"])
        self.assertEqual(fixed["rubric"], case["rubric"])
        self.assertEqual(len(fixed["evidence_snapshots"]), 1)

    def test_held_runs_are_excluded_from_review(self):
        case = sample_case()
        packets, key, summary = R.build_packets(
            [sample_record(case, "fixed_context", status="held")], [case]
        )
        self.assertEqual(packets, [])
        self.assertEqual(key, [])
        self.assertEqual(summary["held_rows"], 1)

    def test_context_snapshot_digest_is_verified(self):
        case = sample_case()
        row = sample_record(case)
        row["result"]["tool_events"][0]["context_sha256"] = "0" * 64
        with self.assertRaisesRegex(R.ReviewExportError, "digest mismatch"):
            R.build_packets([row], [case])

    def test_review_exporter_reaudits_legacy_row_without_verifier(self):
        case = {
            "id": "fixture", "prompt": "Investigate src/main.rs",
            "literals": ["src/main.rs"], "rubric": ["Do not overclaim"],
        }
        record = sample_record(case, "no_context")
        record["result"]["answer"] = "src/main.rs is a resolved exact path-scope candidate observed."
        record["result"].pop("verification", None)
        packets, _, _ = R.build_packets([record], [case])
        verification = packets[0]["deterministic_verifier"]
        self.assertEqual(verification["status"], "flagged")
        self.assertIn(
            "unsupported_path_resolution",
            {flag["code"] for flag in verification["flags"]},
        )

    def test_prompt_hash_mismatch_is_rejected(self):
        case = sample_case()
        row = sample_record(case)
        row["prompt_sha256"] = "f" * 64
        with self.assertRaisesRegex(R.ReviewExportError, "prompt hash mismatch"):
            R.build_packets([row], [case])

    def test_context_snapshot_must_be_expected_redacted_schema(self):
        case = sample_case()
        row = sample_record(case)
        snapshot = json.dumps({"schema": "unexpected"})
        row["result"]["tool_events"][0]["context_snapshot"] = snapshot
        row["result"]["tool_events"][0]["context_sha256"] = hashlib.sha256(snapshot.encode()).hexdigest()
        with self.assertRaisesRegex(R.ReviewExportError, "unexpected context snapshot schema"):
            R.build_packets([row], [case])


if __name__ == "__main__":
    unittest.main()
