import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strata_graph_benchmark as B
import strata_graph_agent as A
import summarize_strata_graph_benchmark as S


def context_result():
    return {
        "schema": "repository-adaptive-context.v1",
        "resolved_seed": {"literal": "hermes_cli/runtime_provider.py"},
        "collection_provenance": {
            "independent_host_attestation_verified": False,
            "receipt_claims_independently_verified": False,
            "transports": [{"host": "x1-370", "observations": 3, "transport_claim": "local_process"}],
        },
        "retrieval": {
            "pages": 1, "pending_literal_queues": 0,
            "projection_modes": ["read_only_legacy_fts_fallback"],
            "retrieval_queue_exhausted": True, "prefix_sha256": "a" * 64,
            "previous_prefix_verified": False,
        },
        "traversal": {
            "profile": "discovery", "returned_nodes": 1, "frontier_count": 0,
            "withheld_relationship_counts": {},
            "nodes": [{
                "node": {"node_id": "anchor-1", "node_type": "NativeTraceAnchor",
                         "properties": {"host": "x1-370", "session_id": "session-1", "span_id": "span-1"}},
                "depth": 0, "path": [],
            }],
        },
        "archive_complete": False, "verification_claims_supported": False,
        "requested_literals": ["hermes_cli/runtime_provider.py"],
        "resolved_seed_literal": None,
        "literal_resolution": [{
            "literal": "hermes_cli/runtime_provider.py",
            "status": "session_anchor_match_without_path_attribution",
            "pages": 1, "returned_records": 1, "scoped_file_candidates": 0,
            "observed_worktree_path_matches": 0, "project_context_matches": 0,
            "anchors": [],
        }],
    }


class GraphBenchmarkTests(unittest.TestCase):
    def test_no_context_sends_no_tools_and_never_calls_bridge(self):
        captured = []

        def model_call(body):
            captured.append(body)
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": "No graph context."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            }

        def bridge(_):
            raise AssertionError("no_context must not call the graph bridge")

        result = B.run_static_agent(
            "Explain the issue", mode="no_context", model="strata/test",
            model_call=model_call, bridge_call=bridge,
        )
        self.assertEqual(result["mode"], "no_context")
        self.assertEqual(result["answer"], "No graph context.")
        self.assertEqual(result["usage"]["total_tokens"], 25)
        self.assertEqual(result["tool_events"], [])
        self.assertNotIn("tools", captured[0])
        self.assertNotIn("tool_choice", captured[0])

    def test_fixed_context_injects_one_bounded_result_without_tools(self):
        captured, bridge_args = [], []

        def model_call(body):
            captured.append(body)
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": "One fixed retrieval."}}],
                "usage": {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100},
            }

        def bridge(args):
            bridge_args.append(args)
            return context_result()

        result = B.run_static_agent(
            "Investigate provider routing", mode="fixed_context", model="strata/test",
            context_args={"literals": ["hermes_cli/runtime_provider.py"], "page_budget": 1},
            enable_repository_context=True, model_call=model_call, bridge_call=bridge,
        )
        self.assertEqual(result["mode"], "fixed_context")
        self.assertEqual(result["answer"], "One fixed retrieval.")
        self.assertEqual(bridge_args[0]["page_budget"], 1)
        self.assertEqual(result["tool_events"][0]["trace_anchors"], 1)
        self.assertEqual(result["tool_events"][0]["pages"], 1)
        self.assertFalse(result["tool_events"][0]["archive_complete"])
        snapshot = result["tool_events"][0]["context_snapshot"]
        self.assertEqual(
            result["tool_events"][0]["context_sha256"],
            __import__("hashlib").sha256(snapshot.encode("utf-8")).hexdigest(),
        )
        self.assertIn("strata-repository-context-tool-result.v1", captured[0]["messages"][0]["content"])
        self.assertNotIn("tools", captured[0])
        self.assertNotIn("tool_choice", captured[0])

    def test_fixed_context_requires_explicit_opt_in(self):
        with self.assertRaisesRegex(A.GraphAgentError, "explicit"):
            B.run_static_agent(
                "Investigate provider routing", mode="fixed_context", model="strata/test",
                context_args={"literals": ["hermes_cli/runtime_provider.py"]},
                enable_repository_context=False, model_call=lambda body: {},
            )

    def test_fixed_context_rechecks_admission_after_retrieval(self):
        statuses = [
            {"loaded": True, "activity": {"in_flight": 0}},
            {"loaded": True, "activity": {"in_flight": 1}},
        ]
        bridge_calls = []
        with patch.object(A, "fleet_admission_guard"), patch.object(A, "http_json", side_effect=statuses) as http:
            with self.assertRaisesRegex(A.GraphAgentError, "busy"):
                B.run_static_agent(
                    "Investigate provider routing", mode="fixed_context", model="strata/test",
                    context_args={"literals": ["hermes_cli/runtime_provider.py"]},
                    enable_repository_context=True,
                    bridge_call=lambda args: (bridge_calls.append(args) or context_result()),
                )
        self.assertEqual(len(bridge_calls), 1)
        self.assertEqual(http.call_count, 2)
        self.assertEqual([call.args[0].rsplit("/", 1)[-1] for call in http.call_args_list],
                         ["status", "status"])

    def test_live_no_context_refuses_before_model_preflight_when_local_guard_holds(self):
        with patch.object(A, "local_admission_guard", side_effect=A.GraphAgentError("local RAM reserve hold")), \
             patch.object(A, "http_json") as http:
            with self.assertRaisesRegex(A.GraphAgentError, "local RAM reserve"):
                B.run_static_agent(
                    "Explain the issue", mode="no_context", model="strata/test",
                )
            http.assert_not_called()

    def test_live_no_context_rechecks_local_guard_before_model_dispatch(self):
        with patch.object(A, "local_admission_guard", side_effect=[
                None, A.GraphAgentError("local RAM reserve became low")]) as guard, \
             patch.object(B, "_preflight", return_value="strata/test"), \
             patch.object(A, "http_json") as http:
            with self.assertRaisesRegex(A.GraphAgentError, "became low"):
                B.run_static_agent(
                    "Explain the issue", mode="no_context", model="strata/test",
                )
            self.assertEqual(guard.call_count, 2)
            http.assert_not_called()

    def test_live_no_context_does_not_require_remote_x1_fleet_guard(self):
        response = {
            "choices": [{"finish_reason": "stop", "message": {"content": "No-context control passed."}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        with patch.object(A, "local_admission_guard") as local, \
             patch.object(A, "fleet_admission_guard", side_effect=A.GraphAgentError("X1 remote hold")) as fleet, \
             patch.object(B, "_preflight", return_value="strata/test"), \
             patch.object(A, "http_json", return_value=response):
            result = B.run_static_agent(
                "Explain the issue", mode="no_context", model="strata/test",
            )
        self.assertEqual(result["answer"], "No-context control passed.")
        self.assertEqual(local.call_count, 2)
        fleet.assert_not_called()

    def test_live_fixed_context_rechecks_fleet_guard_after_graph_retrieval(self):
        with patch.object(A, "fleet_admission_guard", side_effect=[
                None, A.GraphAgentError("local reserve fell during retrieval")]) as guard, \
             patch.object(B, "_preflight", return_value="strata/test"), \
             patch.object(A, "http_json") as http:
            with self.assertRaisesRegex(A.GraphAgentError, "fell during retrieval"):
                B.run_static_agent(
                    "Investigate provider routing", mode="fixed_context",
                    model="strata/test",
                    context_args={"literals": ["hermes_cli/runtime_provider.py"], "page_budget": 1},
                    enable_repository_context=True,
                    bridge_call=lambda args: context_result(),
                )
            self.assertEqual(guard.call_count, 2)
            http.assert_not_called()

    def test_adaptive_benchmark_records_fleet_admission_hold_without_inference(self):
        case = {
            "id": "guarded", "prompt": "Investigate src/main.rs",
            "literals": ["src/main.rs"],
        }
        with patch.object(A, "fleet_admission_guard", side_effect=A.GraphAgentError("X1 swap reserve hold")), \
             patch.object(A, "http_json", return_value={
                 "loaded": True, "activity": {"in_flight": 0},
             }) as http:
            record = B.run_case(case, mode="adaptive", model="strata/test")
            http.assert_called_once()
        self.assertEqual(record["status"], "held")
        self.assertEqual(record["result"]["hold_reason"], "X1 swap reserve hold")
        self.assertIsNone(record["result"]["answer"])
        self.assertEqual(record["result"]["model_rounds"], [])

    def test_main_honors_strata_runs_environment_variable(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "runs.jsonl"
            records = []
            def fake_run_case(case, **kwargs):
                records.append(kwargs)
                return {"case_id": case["id"], "mode": kwargs["mode"], "status": "completed",
                        "result": {"model": "strata/test"}}
            stdout = io.StringIO()
            with patch.dict(os.environ, {"STRATA_RUNS": "3"}), \
                 patch.object(B, "run_case", side_effect=fake_run_case), \
                 redirect_stdout(stdout):
                self.assertEqual(B.main([
                    "--case-id", "provider-resolution", "--mode", "no_context",
                    "--output", str(output), "--model", "strata/test",
                ]), 0)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(len(records), 3)
            self.assertEqual([row["repeat_index"] for row in rows], [1, 2, 3])
            self.assertEqual([row["repeat_count"] for row in rows], [3, 3, 3])
            self.assertEqual(len(json.loads(stdout.getvalue())), 3)

    def test_explicit_runs_override_environment_and_stop_after_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "runs.jsonl"
            results = [
                {"case_id": "provider-resolution", "mode": "no_context",
                 "status": "completed", "result": {"model": "strata/test"}},
                {"case_id": "provider-resolution", "mode": "no_context",
                 "status": "held", "result": {"model": "strata/test"}},
                {"case_id": "provider-resolution", "mode": "no_context",
                 "status": "completed", "result": {"model": "strata/test"}},
            ]
            stdout = io.StringIO()
            with patch.dict(os.environ, {"STRATA_RUNS": "5"}), \
                 patch.object(B, "run_case", side_effect=results) as run_case, \
                 redirect_stdout(stdout):
                self.assertEqual(B.main([
                    "--case-id", "provider-resolution", "--mode", "no_context",
                    "--output", str(output), "--model", "strata/test", "--runs", "3",
                ]), 0)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(run_case.call_count, 2)
            self.assertEqual([row["status"] for row in rows], ["completed", "held"])
            self.assertEqual([row["repeat_index"] for row in rows], [1, 2])
            self.assertEqual(len(json.loads(stdout.getvalue())), 2)

    def test_case_loader_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            row = {"id": "same", "prompt": "p", "literals": ["a.py"]}
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
            with self.assertRaisesRegex(B.BenchmarkError, "duplicate"):
                B.load_cases(path)

    def test_default_dataset_has_seven_cases_and_negative_control(self):
        cases = B.load_cases(B.DEFAULT_DATASET)
        self.assertEqual(len(cases), 7)
        negative = next(row for row in cases if row["id"] == "negative-control")
        self.assertEqual(negative["literals"], ["__strata_eval_missing__/never_recorded.py"])
        cardinality = next(row for row in cases if row["id"] == "provenance-cardinality")
        self.assertEqual(cardinality["literals"], ["docs/deployment_runbook.md"])

    def test_case_record_preserves_rubric_and_prompt_hash_without_raw_prompt(self):
        case = {
            "id": "fixture",
            "prompt": "Investigate hermes_cli/runtime_provider.py",
            "literals": ["hermes_cli/runtime_provider.py"],
            "rubric": ["distinguish sessions from records"],
        }
        with patch.object(B, "run_static_agent", return_value={
            "mode": "no_context",
            "answer": "hermes_cli/runtime_provider.py is a resolved exact path-scope candidate observed, but this does not prove execution.",
            "tool_events": [],
        }):
            record = B.run_case(case, mode="no_context", model="strata/test")
        self.assertEqual(record["rubric"], case["rubric"])
        self.assertEqual(record["literals"], case["literals"])
        self.assertNotIn("private prompt text", json.dumps(record))
        self.assertEqual(len(record["prompt_sha256"]), 64)
        self.assertEqual(record["result"]["verification"]["status"], "flagged")
        self.assertIn(
            "unsupported_path_resolution",
            {flag["code"] for flag in record["result"]["verification"]["flags"]},
        )

    def test_fixed_context_retrieval_hold_is_recorded_without_inference(self):
        case = {
            "id": "missing", "prompt": "Check missing trace path",
            "literals": ["__strata_eval_missing__/never_recorded.py"],
        }
        def bridge(_):
            raise A.GraphAgentError("repository context unavailable")
        record = B.run_case(
            case, mode="fixed_context", model="strata/test",
            model_call=lambda body: self.fail("no inference"),
            bridge_call=bridge,
        )
        self.assertEqual(record["status"], "held")
        self.assertEqual(record["result"]["hold_reason"], "repository context unavailable")
        self.assertIsNone(record["result"]["answer"])

    def test_summary_reports_cost_and_coverage_without_quality_score(self):
        rows = [
            {"case_id": "one", "mode": "no_context", "literals": ["a.py"], "result": {
                "answer": "a.py is a resolved exact path-scope candidate observed.",
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                "model_rounds": [{"latency_ms": 200}], "tool_rounds": 0, "tool_events": [],
            }},
            {"case_id": "one", "mode": "fixed_context", "result": {
                "usage": {"prompt_tokens": 180, "completion_tokens": 25, "total_tokens": 205},
                "model_rounds": [{"latency_ms": 250}], "tool_rounds": 0,
                "tool_events": [{"tool": "repository_context", "latency_ms": 40, "pages": 2,
                                 "nodes": 8, "trace_anchors": 3,
                                 "literal_resolution": [
                                     {"literal": "a.py", "status": "session_anchor_match_without_path_attribution"},
                                     {"literal": "b.py", "status": "no_anchor_match"},
                                 ]}],
                "verification": {"status": "flagged", "flags": [{"code": "path_attribution_overclaim"}]},
            }},
        ]
        report = S.summarize(rows)
        self.assertEqual(report["modes"]["no_context"]["completed_runs"], 1)
        self.assertEqual(report["modes"]["no_context"]["held_runs"], 0)
        self.assertEqual(report["modes"]["no_context"]["total_tokens"]["mean"], 120)
        self.assertEqual(
            report["modes"]["no_context"]["verification_flag_counts"],
            {"unsupported_path_resolution": 1},
        )
        self.assertEqual(report["modes"]["no_context"]["unaccepted_runs"], 1)
        self.assertEqual(report["modes"]["fixed_context"]["retrieval_nodes"]["mean"], 8)
        self.assertEqual(report["case_coverage"]["one"], ["fixed_context", "no_context"])
        self.assertEqual(
            set(report["by_case"]["one"]),
            {"fixed_context", "no_context"},
        )
        self.assertEqual(
            report["by_case"]["one"]["fixed_context"]["total_tokens"]["mean"],
            205,
        )
        self.assertEqual(
            report["by_case"]["one"]["fixed_context"]["literal_status_counts"],
            {"no_anchor_match": 1, "session_anchor_match_without_path_attribution": 1},
        )
        self.assertEqual(
            report["by_case"]["one"]["fixed_context"]["verification_flag_counts"],
            {"path_attribution_overclaim": 1},
        )
        self.assertEqual(report["by_case"]["one"]["fixed_context"]["flagged_runs"], 1)
        self.assertEqual(report["by_case"]["one"]["fixed_context"]["unaccepted_runs"], 1)
        self.assertIn("does not score correctness", report["quality_note"])
        self.assertNotIn("accuracy", report)

    def test_summary_loader_rejects_unknown_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runs.jsonl"
            path.write_text(json.dumps({"mode": "unknown", "result": {}}) + "\n")
            with self.assertRaisesRegex(ValueError, "invalid benchmark record"):
                S.load_results(path)

    def test_result_append_is_jsonl_and_preserves_existing_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "runs.jsonl"
            B.append_result(path, {"case_id": "one", "mode": "no_context"})
            B.append_result(path, {"case_id": "two", "mode": "fixed_context"})
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row["case_id"] for row in rows], ["one", "two"])


if __name__ == "__main__":
    unittest.main()
