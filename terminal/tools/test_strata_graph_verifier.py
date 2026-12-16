import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strata_graph_verifier as V


def event(literal, status):
    return {
        "tool": "repository_context",
        "context_snapshot": '{"schema":"strata-repository-context-tool-result.v1"}',
        "literal_resolution": [{
            "literal": literal, "status": status,
            "anchors": [],
        }],
    }


class ProvenanceVerifierTests(unittest.TestCase):
    def test_no_context_exact_path_claim_is_flagged_even_with_execution_caveat(self):
        answer = (
            "hermes_cli/model_switch.py: Status: Resolved — exact path-scope candidate observed. "
            "This does not prove execution or modification."
        )
        result = V.audit_answer(answer, ["hermes_cli/model_switch.py"], [])
        self.assertEqual(result["status"], "flagged")
        self.assertIn("unsupported_path_resolution", {f["code"] for f in result["flags"]})

    def test_session_level_match_with_explicit_caveat_is_not_flagged(self):
        literal = "hermes_cli/model_switch.py"
        answer = (
            f"{literal} has a session-level literal match but no resolved file-path attribution. "
            "This does not prove execution or modification."
        )
        result = V.audit_answer(
            answer, [literal],
            [event(literal, "session_anchor_match_without_path_attribution")],
        )
        self.assertEqual(result["status"], "no_flags")

    def test_session_level_match_cannot_be_promoted_to_path_resolution(self):
        literal = "hermes_cli/model_switch.py"
        answer = f"{literal} is a resolved exact path-scope candidate observed."
        result = V.audit_answer(
            answer, [literal],
            [event(literal, "session_anchor_match_without_path_attribution")],
        )
        self.assertIn("path_attribution_overclaim", {f["code"] for f in result["flags"]})

    def test_no_anchor_status_rejects_positive_anchor_claim(self):
        literal = "hermes_cli/runtime_provider.py"
        answer = f"A native trace anchor was returned for {literal}."
        result = V.audit_answer(answer, [literal], [event(literal, "no_anchor_match")])
        self.assertIn("anchor_presence_overclaim", {f["code"] for f in result["flags"]})

    def test_no_context_absence_claim_is_flagged(self):
        literal = "hermes_cli/runtime_provider.py"
        answer = f"No native trace anchor was returned for {literal}; no path-scope candidate was observed."
        result = V.audit_answer(answer, [literal], [])
        self.assertIn(
            "unsupported_absence_claim_without_graph_evidence",
            {f["code"] for f in result["flags"]},
        )

    def test_session_match_may_correctly_report_no_path_scope_but_not_no_anchor(self):
        literal = "hermes_cli/model_switch.py"
        good = f"{literal} has session-level matches but no path-scope candidate was observed."
        good_result = V.audit_answer(
            good, [literal], [event(literal, "session_anchor_match_without_path_attribution")]
        )
        self.assertNotIn("anchor_absence_overclaim", {f["code"] for f in good_result["flags"]})
        bad = f"No native trace anchor was returned for {literal}."
        bad_result = V.audit_answer(
            bad, [literal], [event(literal, "session_anchor_match_without_path_attribution")]
        )
        self.assertIn("anchor_absence_overclaim", {f["code"] for f in bad_result["flags"]})

    def test_two_paths_claimed_resolved_against_graph_is_flagged(self):
        a, b = "tui_gateway/server.py", "hermes_cli/runtime_provider.py"
        events = [
            event(a, "session_anchor_match_without_path_attribution"),
            event(b, "no_anchor_match"),
        ]
        answer = (
            f"Two files were referenced. The literals {a} and {b} were resolved "
            "against the trace graph."
        )
        result = V.audit_answer(answer, [a, b], events)
        codes = {flag["code"] for flag in result["flags"]}
        self.assertIn("unsupported_cross_path_attribution", codes)

    def test_positive_file_modification_claim_is_flagged(self):
        literal = "hermes_cli/model_switch.py"
        answer = f"{literal} was modified during the investigated session."
        result = V.audit_answer(
            answer, [literal],
            [event(literal, "session_anchor_match_without_path_attribution")],
        )
        self.assertIn(
            "unsupported_execution_or_modification_claim",
            {f["code"] for f in result["flags"]},
        )

    def test_no_context_cardinality_claim_is_flagged(self):
        answer = (
            "The investigation found 3 distinct session_id values and 3 distinct source_identity values. "
            "It also found 2 worktree nodes and 2 storage nodes."
        )
        result = V.audit_answer(answer, ["docs/deployment_runbook.md"], [])
        self.assertIn("unsupported_provenance_cardinality", {f["code"] for f in result["flags"]})

    def test_no_context_provenance_identifiers_are_flagged(self):
        answer = "Observed sessions sess-0042 and sess-0043 in origin/main, backed by local-archive-vol1."
        result = V.audit_answer(answer, ["docs/deployment_runbook.md"], [])
        self.assertIn("unsupported_provenance_identifiers", {f["code"] for f in result["flags"]})

    def test_cross_path_overclaim_is_flagged_but_caution_is_not(self):
        a, b = "tools/delegate_tool.py", "hermes_cli/runtime_provider.py"
        events = [event(a, "session_anchor_match_without_path_attribution"), event(b, "no_anchor_match")]
        bad = f"Both files co-occurred in the same session: {a} and {b}."
        result = V.audit_answer(bad, [a, b], events)
        self.assertIn("unsupported_cross_path_attribution", {f["code"] for f in result["flags"]})
        careful = f"Do not infer that both files co-occurred: {a} has a session match; {b} has no anchor."
        result = V.audit_answer(careful, [a, b], events)
        self.assertNotIn("unsupported_cross_path_attribution", {f["code"] for f in result["flags"]})

    def test_negative_cooccurrence_statements_are_not_flagged(self):
        a, b = "tools/delegate_tool.py", "hermes_cli/runtime_provider.py"
        answer = (
            f"No trace-level evidence has been supplied to establish co-occurrence of {a} and {b}. "
            "That relationship remains unknown."
        )
        result = V.audit_answer(answer, [a, b], [])
        self.assertNotIn("unsupported_cross_path_attribution", {f["code"] for f in result["flags"]})

    def test_execution_caveat_is_not_flagged_as_an_execution_claim(self):
        literal = "hermes_cli/runtime_provider.py"
        answer = (
            f"No native trace anchor was returned for {literal}. "
            "This does not confirm that the file was compiled, invoked, or altered."
        )
        result = V.audit_answer(answer, [literal], [event(literal, "no_anchor_match")])
        self.assertNotIn("unsupported_execution_or_modification_claim", {f["code"] for f in result["flags"]})

    def test_extracts_explicit_repository_path_literals(self):
        prompt = "Review hermes_cli/model_switch.py and docs/runbook.md; ignore ordinary prose."
        self.assertEqual(
            V.extract_path_literals(prompt),
            ["hermes_cli/model_switch.py", "docs/runbook.md"],
        )

    def test_no_flags_is_explicitly_not_a_correctness_proof(self):
        result = V.audit_answer("No path-level claim.", ["src/main.rs"], [])
        self.assertEqual(result["status"], "no_flags")
        self.assertEqual(result["scope"], "explicit_claim_guardrails_only")
        self.assertIn("not a correctness proof", result["note"])


if __name__ == "__main__":
    unittest.main()
