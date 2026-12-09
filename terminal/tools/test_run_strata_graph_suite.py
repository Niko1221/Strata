from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_strata_graph_suite as S
import strata_graph_agent as A


class SuiteRunnerTests(unittest.TestCase):
    def test_schedule_rotates_arm_order_and_skips_completed_pairs(self):
        cases = [{"id": f"case-{i}"} for i in range(3)]
        schedule = S.build_schedule(
            cases,
            modes=("no_context", "fixed_context", "adaptive"),
            completed={("case-0", "no_context"), ("case-1", "fixed_context")},
        )
        self.assertEqual(schedule[:2], [("case-0", "fixed_context"), ("case-0", "adaptive")])
        self.assertEqual(
            schedule[2:5],
            [("case-1", "adaptive"), ("case-1", "no_context"), ("case-2", "adaptive")],
        )

    def test_wait_for_idle_checks_model_identity(self):
        replies = [
            {"loaded": True, "activity": {"in_flight": 0}},
            {"data": [{"id": "strata/test"}]},
        ]
        calls = []
        def status_call(url, timeout=5):
            calls.append(url)
            return replies.pop(0)
        S.wait_for_idle("http://127.0.0.1:1234", "strata/test",
                        max_wait=1, poll_interval=0, status_call=status_call)
        self.assertEqual(calls, [
            "http://127.0.0.1:1234/v1/status",
            "http://127.0.0.1:1234/v1/models",
        ])

    def test_wait_for_idle_waits_for_other_benchmark_process_even_between_requests(self):
        replies = [
            {"loaded": True, "activity": {"in_flight": 0}},
            {"data": [{"id": "strata/test"}]},
            {"loaded": True, "activity": {"in_flight": 0}},
            {"data": [{"id": "strata/test"}]},
        ]
        process_states = [["4088341:strata_bench.py"], []]
        S.wait_for_idle(
            "http://127.0.0.1:1234", "strata/test",
            max_wait=1, poll_interval=0,
            status_call=lambda url, timeout=5: replies.pop(0),
            process_probe=lambda target_port: process_states.pop(0),
            sleep=lambda _: None,
        )
        self.assertEqual(replies, [])
        self.assertEqual(process_states, [])

    def test_external_benchmark_process_detection_uses_proc_cmdline(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "4088341"
            proc.mkdir()
            (proc / "cmdline").write_bytes(
                b"python3\\0terminal/tools/strata_bench.py\\0--url\\0http://127.0.0.1:1234\\0"
            )
            self.assertEqual(
                S.external_benchmark_processes(None, Path(tmp)),
                ["4088341:strata_bench.py"],
            )

    def test_external_server_on_other_port_blocks_qualified_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "4129256"
            proc.mkdir()
            (proc / "cmdline").write_bytes(
                b"python3\\0/home/scott/git/strata/terminal/serve/server.py\\0"
                b"--engine\\0strata\\0--port\\019184\\0"
            )
            self.assertEqual(
                S.external_benchmark_processes(1234, Path(tmp)),
                ["4129256:strata-server(port=19184)"],
            )
            self.assertEqual(S.external_benchmark_processes(19184, Path(tmp)), [])

    def test_wait_for_idle_waits_for_api_to_return_after_engine_cutover(self):
        replies = [
            A.GraphAgentError("Strata API request failed: connection refused"),
            {"loaded": True, "activity": {"in_flight": 0}},
            {"data": [{"id": "strata/test"}]},
        ]
        def status_call(url, timeout=5):
            value = replies.pop(0)
            if isinstance(value, Exception):
                raise value
            return value
        S.wait_for_idle(
            "http://127.0.0.1:1234", "strata/test",
            max_wait=1, poll_interval=0,
            status_call=status_call,
            process_probe=lambda target_port: [],
            sleep=lambda _: None,
        )
        self.assertEqual(replies, [])

    def test_wait_for_idle_rejects_wrong_model(self):
        replies = [
            {"loaded": True, "activity": {"in_flight": 0}},
            {"data": [{"id": "strata/other"}]},
        ]
        with self.assertRaisesRegex(S.SuiteError, "identity"):
            S.wait_for_idle(
                "http://127.0.0.1:1234", "strata/test",
                max_wait=1, poll_interval=0,
                status_call=lambda url, timeout=5: replies.pop(0),
            )

    def test_completed_pairs_only_skip_completed_matching_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            path.write_text(
                '{"case_id":"a","mode":"no_context","status":"completed","result":{"model":"strata/test"}}\n'
                '{"case_id":"a","mode":"fixed_context","status":"held","result":{"model":"strata/test"}}\n'
                '{"case_id":"b","mode":"adaptive","status":"completed","result":{"model":"strata/other"}}\n'
            )
            self.assertEqual(S.completed_pairs(path, "strata/test"), {("a", "no_context")})


if __name__ == "__main__":
    unittest.main()
