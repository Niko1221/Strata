"""CPU-only tests for Strata's explicit graph-context tool loop."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
import strata_graph_agent as A


def graph_result():
    return {
        "schema": "repository-adaptive-context.v1", "resolved_seed": "anchor-1",
        "requested_literals": ["src/main.rs"],
        "resolved_seed_literal": "src/main.rs",
        "literal_resolution": [{
            "literal": "src/main.rs", "status": "scoped_file_candidate_observed",
            "pages": 1, "returned_records": 1, "scoped_file_candidates": 1,
            "observed_worktree_path_matches": 1, "project_context_matches": 0,
            "anchors": [{
                "session_id": "s1", "span_id": "p:1", "trace_anchor_node_id": "anchor-1",
                "anchor_state": "OBSERVED_PATH_MATCH", "file_scope_state": "SCOPED_CANDIDATE",
                "path_attribution": "observed_worktree_path_match",
                "relative_path": "src/main.rs", "worktree": "/repo",
            }],
        }],
        "collection_provenance": {"independent_host_attestation_verified": False,
                                  "receipt_claims_independently_verified": False,
                                  "transports": [{"host": "x1-370", "observations": 3,
                                                  "transport_claim": "local_process"}]},
        "retrieval": {"pages": 2, "pending_literal_queues": 0, "retrieval_queue_exhausted": True,
                      "prefix_sha256": "a" * 64, "previous_prefix_verified": False,
                      "projection_modes": ["read_only_legacy_fts_fallback"]},
        "traversal": {"profile": "discovery", "returned_nodes": 2, "frontier_count": 0,
            "withheld_relationship_counts": {"OBSERVED_HEAD": 1},
            "nodes": [
                {"node": {"node_id": "anchor-1", "node_type": "NativeTraceAnchor",
                          "properties": {"host": "x1-370", "session_id": "s1", "span_id": "p:1"}},
                 "depth": 0, "path": []},
                {"node": {"node_id": "worktree-1", "node_type": "ObservedGitWorktree",
                          "properties": {"host": "x1-370", "worktree": "/repo", "head": "a" * 40}},
                 "depth": 1, "path": [{"edge": {"relationship": "RECORDED_SESSION_PROJECT_MATCHES_OBSERVED_WORKTREE"},
                     "evidence_class": "project_context_hint", "traversed_from": "anchor-1", "traversed_to": "worktree-1"}]},
            ]},
        "archive_complete": False, "verification_claims_supported": False,
    }


def no_anchor_result():
    result = graph_result()
    result["resolved_seed"] = None
    result["retrieval_status"] = "no_native_trace_anchor"
    result["requested_literals"] = ["hermes_cli/runtime_provider.py"]
    result["resolved_seed_literal"] = None
    result["literal_resolution"] = [{
        "literal": "hermes_cli/runtime_provider.py", "status": "no_native_trace_anchor",
        "pages": None, "returned_records": None, "scoped_file_candidates": 0,
        "observed_worktree_path_matches": 0, "project_context_matches": 0, "anchors": [],
    }]
    result["note"] = "No native trace anchor was available; this does not prove the archive is empty."
    result["retrieval"] = {
        "pages": None, "pending_literal_queues": None, "projection_modes": [],
        "retrieval_queue_exhausted": False, "prefix_sha256": None,
        "previous_prefix_verified": False,
    }
    result["traversal"]["returned_nodes"] = 0
    result["traversal"]["frontier_count"] = 0
    result["traversal"]["nodes"] = []
    return result


class GraphAgentTests(unittest.TestCase):
    def test_tool_args_are_bounded_and_reject_traversal(self):
        self.assertEqual(A.validate_tool_args({"literals": ["src/main.rs"]})["page_budget"], 4)
        for args in ({"literals": ["../secret.rs"]}, {"literals": ["src//main.rs"]},
                     {"literals": ["src/main.rs"], "node_limit": 65},
                     {"literals": ["src/main.rs"], "extra": "ignored"},
                     {"literals": ["src/main.rs", "src/main.rs"]}):
            with self.subTest(args=args), self.assertRaises(A.GraphAgentError):
                A.validate_tool_args(args)

    def test_only_loopback_api_is_allowed(self):
        self.assertEqual(A.validate_local_base("http://127.0.0.1:1234"), "http://127.0.0.1:1234")
        for url in ("http://192.168.1.2:1234", "https://127.0.0.1:1234", "http://user@127.0.0.1:1234"):
            with self.subTest(url=url), self.assertRaises(A.GraphAgentError):
                A.validate_local_base(url)

    def test_compact_result_contains_discovery_not_verification_claims(self):
        value = json.loads(A.compact_context(graph_result()))
        self.assertEqual(value["traversal"]["returned_nodes"], 2)
        self.assertEqual(value["retrieval"]["projection_modes"], ["read_only_legacy_fts_fallback"])
        self.assertFalse(value["collection_provenance"]["independent_host_attestation_verified"])
        self.assertEqual(value["collection_provenance"]["transports"][0]["host"], "x1-370")
        self.assertEqual(value["traversal"]["nodes"][1]["properties"]["worktree"], "/repo")
        self.assertEqual(value["resolved_seed_literal"], "src/main.rs")
        self.assertEqual(value["literal_resolution"][0]["status"], "scoped_file_candidate_observed")
        self.assertEqual(value["literal_resolution"][0]["anchors"][0]["relative_path"], "src/main.rs")
        self.assertIn("does not resolve a file path", value["literal_resolution_note"])
        self.assertFalse(value["verification_claims_supported"])
        self.assertFalse(value["archive_complete"])
        self.assertNotIn("body", json.dumps(value))

    def test_model_tool_call_executes_bridge_then_returns_final_answer(self):
        replies = [
            {"usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
             "choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "call-1", "type": "function",
                    "function": {"name": "repository_context", "arguments": json.dumps({"literals": ["src/main.rs"]})}
                }]
            }}]},
            {"usage": {"prompt_tokens": 180, "completion_tokens": 30, "total_tokens": 210},
             "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Found trace context."}}]},
        ]
        requests, bridge_args = [], []
        def model_call(body):
            requests.append(body)
            return replies.pop(0)
        def bridge(args):
            bridge_args.append(args)
            return graph_result()
        result = A.run_agent("Investigate src/main.rs", enable_repository_context=True,
                             model="strata/test", model_call=model_call, bridge_call=bridge)
        self.assertEqual(result["answer"], "Found trace context.")
        self.assertEqual(result["tool_rounds"], 1)
        self.assertEqual(result["usage"], {"prompt_tokens": 280, "completion_tokens": 50, "total_tokens": 330})
        self.assertEqual(result["model_rounds"][0]["usage"]["prompt_tokens"], 100)
        self.assertEqual(result["tool_events"][0]["tool"], "repository_context")
        self.assertEqual(result["tool_events"][0]["literals"], ["src/main.rs"])
        self.assertEqual(result["tool_events"][0]["pages"], 2)
        self.assertEqual(result["tool_events"][0]["trace_anchors"], 1)
        self.assertFalse(result["tool_events"][0]["archive_complete"])
        snapshot = result["tool_events"][0]["context_snapshot"]
        self.assertEqual(
            result["tool_events"][0]["context_sha256"],
            __import__("hashlib").sha256(snapshot.encode("utf-8")).hexdigest(),
        )
        self.assertIn("strata-repository-context-tool-result.v1", snapshot)
        self.assertEqual(bridge_args[0]["literals"], ["src/main.rs"])
        self.assertEqual(requests[0]["tools"][0]["function"]["name"], "repository_context")
        tool_messages = [m for m in requests[1]["messages"] if m.get("role") == "tool"]
        self.assertEqual(tool_messages[0]["tool_call_id"], "call-1")
        self.assertIn("strata-repository-context-tool-result.v1", tool_messages[0]["content"])

    def test_agent_verifier_holds_path_attribution_overclaim(self):
        replies = [
            {"choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "verify-call", "type": "function",
                    "function": {"name": "repository_context",
                                 "arguments": json.dumps({"literals": ["src/main.rs"]})}
                }]
            }}]},
            {"choices": [{"finish_reason": "stop", "message": {
                "role": "assistant",
                "content": "src/main.rs is a resolved exact path-scope candidate observed."
            }}]},
        ]
        evidence = graph_result()
        evidence["requested_literals"] = ["src/main.rs"]
        evidence["resolved_seed_literal"] = "src/main.rs"
        evidence["literal_resolution"] = [{
            "literal": "src/main.rs",
            "status": "session_anchor_match_without_path_attribution",
            "pages": 1, "returned_records": 1, "scoped_file_candidates": 0,
            "observed_worktree_path_matches": 0, "project_context_matches": 1,
            "anchors": [{
                "session_id": "s1", "span_id": "p:1",
                "trace_anchor_node_id": "anchor-1",
                "anchor_state": "UNRESOLVED_SCOPE",
                "file_scope_state": "UNRESOLVED_SCOPE",
                "path_attribution": "not_established",
            }],
        }]
        result = A.run_agent(
            "Investigate src/main.rs",
            enable_repository_context=True, model="strata/test",
            model_call=lambda body: replies.pop(0),
            bridge_call=lambda args: evidence,
        )
        self.assertFalse(result["answer_accepted"])
        self.assertEqual(result["verification"]["status"], "flagged")
        self.assertIn(
            "path_attribution_overclaim",
            {flag["code"] for flag in result["verification"]["flags"]},
        )

    def test_no_native_trace_anchor_is_delivered_as_explicit_incomplete_evidence(self):
        value = json.loads(A.compact_context(no_anchor_result()))
        self.assertEqual(value["retrieval_status"], "no_native_trace_anchor")
        self.assertEqual(value["requested_literals"], ["hermes_cli/runtime_provider.py"])
        self.assertEqual(value["literal_resolution"][0]["status"], "no_native_trace_anchor")
        self.assertIsNone(value["resolved_seed_literal"])
        self.assertIsNone(value["resolved_seed"])
        self.assertIsNone(value["retrieval"]["pages"])
        self.assertEqual(value["traversal"]["returned_nodes"], 0)
        self.assertIn("does not prove", value["retrieval_note"])
        self.assertFalse(value["archive_complete"])
        self.assertFalse(value["verification_claims_supported"])

    def test_agent_records_no_anchor_status_in_tool_event(self):
        replies = [
            {"choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "no-anchor-call", "type": "function",
                    "function": {"name": "repository_context",
                                 "arguments": json.dumps({"literals": ["hermes_cli/runtime_provider.py"]})}
                }]
            }}]},
            {"choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": "No native trace anchor was found."
            }}]},
        ]
        result = A.run_agent(
            "Investigate hermes_cli/runtime_provider.py",
            enable_repository_context=True, model="strata/test",
            model_call=lambda body: replies.pop(0),
            bridge_call=lambda args: no_anchor_result(),
        )
        self.assertEqual(result["answer"], "No native trace anchor was found.")
        self.assertEqual(result["tool_events"][0]["retrieval_status"], "no_native_trace_anchor")
        self.assertEqual(result["tool_events"][0]["nodes"], 0)
        self.assertFalse(result["tool_events"][0]["archive_complete"])

    def test_live_api_preflight_refuses_busy_or_unknown_activity(self):
        def status(*args, **kwargs):
            return {"loaded": True, "activity": {"in_flight": 2}}
        with patch.object(A, "http_json", status):
            with self.assertRaisesRegex(A.GraphAgentError, "busy"):
                A.run_agent("Investigate src/main.rs", enable_repository_context=True,
                            model="strata/test", bridge_call=lambda args: graph_result())
        def unknown(*args, **kwargs):
            return {"loaded": True, "activity": {}}
        with patch.object(A, "http_json", unknown):
            with self.assertRaisesRegex(A.GraphAgentError, "busy"):
                A.run_agent("Investigate src/main.rs", enable_repository_context=True,
                            model="strata/test", bridge_call=lambda args: graph_result())

    def test_agent_translates_local_resource_admission_hold_to_graph_agent_error(self):
        with patch.object(A.resource_admission, "local_guard",
                          side_effect=A.resource_admission.AdmissionError("local reserve hold")):
            with self.assertRaisesRegex(A.GraphAgentError, "local reserve"):
                A.local_admission_guard()

    def test_agent_translates_resource_admission_hold_to_graph_agent_error(self):
        with patch.object(A.resource_admission, "guard",
                          side_effect=A.resource_admission.AdmissionError("local reserve hold")):
            with self.assertRaisesRegex(A.GraphAgentError, "local reserve"):
                A.fleet_admission_guard()

    def test_live_agent_fleet_guard_holds_before_first_model_request(self):
        calls = []
        def http_json(url, body=None, timeout=10.0):
            calls.append(url)
            if url.endswith("/v1/status"):
                return {"loaded": True, "activity": {"in_flight": 0}}
            raise AssertionError("model dispatch must be blocked before this request")
        with patch.object(A, "fleet_admission_guard", side_effect=A.GraphAgentError("local reserve hold")), \
             patch.object(A, "http_json", side_effect=http_json):
            with self.assertRaisesRegex(A.GraphAgentError, "local reserve"):
                A.run_agent(
                    "Investigate src/main.rs", enable_repository_context=True,
                    model="strata/test", bridge_call=lambda args: graph_result(),
                )
        self.assertEqual(calls, ["http://127.0.0.1:1234/v1/status"])

    def test_live_agent_fleet_guard_rechecks_before_every_adaptive_model_round(self):
        calls = {"status": 0, "models": 0, "completion": 0, "bridge": 0}
        def http_json(url, body=None, timeout=10.0):
            if url.endswith("/v1/status"):
                calls["status"] += 1
                return {"loaded": True, "activity": {"in_flight": 0}}
            if url.endswith("/v1/models"):
                calls["models"] += 1
                return {"data": [{"id": "strata/test"}]}
            if url.endswith("/v1/chat/completions"):
                calls["completion"] += 1
                return {"choices": [{"finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": None, "tool_calls": [{
                        "id": "guarded-adaptive-call", "type": "function",
                        "function": {"name": "repository_context",
                                     "arguments": json.dumps({"literals": ["src/main.rs"]})}
                    }]
                }}]}
            raise AssertionError(url)
        def bridge(args):
            calls["bridge"] += 1
            return graph_result()
        with patch.object(A, "fleet_admission_guard", side_effect=[
                None, A.GraphAgentError("local reserve fell below floor")]), \
             patch.object(A, "http_json", side_effect=http_json):
            with self.assertRaisesRegex(A.GraphAgentError, "fell below floor"):
                A.run_agent(
                    "Investigate src/main.rs", enable_repository_context=True,
                    model="strata/test", bridge_call=bridge,
                )
        self.assertEqual(calls["completion"], 1)
        self.assertEqual(calls["bridge"], 1)

    def test_adaptive_agent_rechecks_admission_before_second_model_round(self):
        calls = {"status": 0, "models": 0, "completion": 0, "bridge": 0}

        def http_json(url, body=None, timeout=10.0):
            if url.endswith("/v1/status"):
                calls["status"] += 1
                inflight = 1 if calls["status"] == 3 else 0
                return {"loaded": True, "activity": {"in_flight": inflight}}
            if url.endswith("/v1/models"):
                calls["models"] += 1
                return {"data": [{"id": "strata/test"}]}
            if url.endswith("/v1/chat/completions"):
                calls["completion"] += 1
                return {"choices": [{"finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": None, "tool_calls": [{
                        "id": "adaptive-call", "type": "function",
                        "function": {"name": "repository_context",
                                     "arguments": json.dumps({"literals": ["src/main.rs"]})}
                    }]
                }}]}
            raise AssertionError(url)

        def bridge(args):
            calls["bridge"] += 1
            return graph_result()

        with patch.object(A, "fleet_admission_guard"), patch.object(A, "http_json", side_effect=http_json):
            with self.assertRaisesRegex(A.GraphAgentError, "became busy"):
                A.run_agent(
                    "Investigate src/main.rs",
                    enable_repository_context=True,
                    model="strata/test",
                    bridge_call=bridge,
                )
        self.assertEqual(calls, {"status": 3, "models": 1, "completion": 1, "bridge": 1})

    def test_real_http_wire_round_trip_uses_status_models_and_chat_endpoints(self):
        requests = []
        replies = [
            {"choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "http-call-1", "type": "function",
                    "function": {"name": "repository_context", "arguments": json.dumps({"literals": ["src/main.rs"]})}
                }]
            }}]},
            {"choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": "HTTP wire round trip passed."
            }}]},
        ]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send_json(self, value):
                raw = json.dumps(value).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/v1/status":
                    self.send_json({"loaded": True, "activity": {"in_flight": 0}})
                elif self.path == "/v1/models":
                    self.send_json({"data": [{"id": "strata/test-http"}]})
                else:
                    self.send_error(404)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, body))
                if self.path != "/v1/chat/completions" or not replies:
                    self.send_error(404)
                    return
                self.send_json(replies.pop(0))

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.object(A, "fleet_admission_guard"):
                result = A.run_agent(
                    "Investigate src/main.rs",
                    base_url=f"http://127.0.0.1:{server.server_address[1]}",
                    enable_repository_context=True,
                    bridge_call=lambda args: graph_result(),
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        self.assertEqual(result["answer"], "HTTP wire round trip passed.")
        self.assertEqual(result["model"], "strata/test-http")
        self.assertEqual(result["tool_rounds"], 1)
        self.assertEqual([path for path, _ in requests], ["/v1/chat/completions"] * 2)
        self.assertEqual(requests[0][1]["tool_choice"], "auto")
        self.assertFalse(requests[0][1]["parallel_tool_calls"])
        tool_messages = [m for m in requests[1][1]["messages"] if m.get("role") == "tool"]
        self.assertEqual(tool_messages[0]["tool_call_id"], "http-call-1")
        self.assertIn("strata-repository-context-tool-result.v1", tool_messages[0]["content"])

    def test_real_http_wire_preflight_blocks_busy_endpoint_before_completion(self):
        paths = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                paths.append(self.path)
                raw = json.dumps({"loaded": True, "activity": {"in_flight": 1}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                paths.append(self.path)
                self.send_error(500)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with self.assertRaisesRegex(A.GraphAgentError, "busy"):
                A.run_agent(
                    "Investigate src/main.rs",
                    base_url=f"http://127.0.0.1:{server.server_address[1]}",
                    enable_repository_context=True,
                    bridge_call=lambda args: graph_result(),
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        self.assertEqual(paths, ["/v1/status"])

    def test_context_tool_requires_explicit_opt_in(self):
        with self.assertRaises(A.GraphAgentError):
            A.run_agent("hello", enable_repository_context=False, model="strata/test",
                        model_call=lambda body: {})

    def test_multiple_tool_calls_are_not_executed_in_parallel(self):
        replies = [
            {"choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "function": {"name": "repository_context", "arguments": '{"literals":["a.rs"]}'}},
                    {"id": "c2", "function": {"name": "repository_context", "arguments": '{"literals":["b.rs"]}'}},
                ]
            }}]},
            {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Parallel calls were not run."}}]},
        ]
        ran = []
        def bridge(args):
            ran.append(args)
            return graph_result()
        result = A.run_agent("check two paths", enable_repository_context=True, model="strata/test",
                             model_call=lambda body: replies.pop(0), bridge_call=bridge)
        self.assertEqual(ran, [])
        self.assertEqual(result["answer"], "Parallel calls were not run.")

    def test_bridge_uses_pinned_host_key_and_never_shell(self):
        seen = {}
        class Done:
            returncode = 0
            stdout = json.dumps(graph_result()).encode()
        def fake_run(command, **kwargs):
            seen["command"] = command
            seen["kwargs"] = kwargs
            return Done()
        with patch.object(A.subprocess, "run", fake_run):
            A.call_repository_bridge({"literals": ["src/main.rs"]})
        command = seen["command"]
        self.assertIn("StrictHostKeyChecking=yes", command)
        self.assertIn("HostKeyAlias=x1-370", command)
        self.assertNotIn("shell", seen["kwargs"])
        payload = json.loads(seen["kwargs"]["input"])
        self.assertEqual(payload["authorization"], A.AUTH)
        self.assertEqual(payload["literals"], ["src/main.rs"])


if __name__ == "__main__":
    unittest.main()
