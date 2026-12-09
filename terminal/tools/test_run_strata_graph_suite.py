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

    def test_suite_fails_fast_on_resource_admission_hold(self):
        import json
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "cases.jsonl"
            dataset.write_text(json.dumps({
                "id": "one", "prompt": "p", "literals": ["a.py"],
            }) + "\n")
            calls = []
            def process_run(command, **kwargs):
                calls.append(command)
                return SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({
                        "case_id": "one", "mode": "no_context", "status": "held",
                        "result": {
                            "model": None,
                            "hold_reason": "local inference host RAM reserve low",
                        },
                    }),
                    stderr="",
                )
            replies = [
                {"loaded": True, "activity": {"in_flight": 0}},
                {"data": [{"id": "strata/test"}]},
            ]
            with self.assertRaisesRegex(S.SuiteError, "blocked by resource admission"):
                S.run_suite(
                    dataset=dataset, output=root / "results.jsonl",
                    base_url="http://127.0.0.1:19184", model="strata/test",
                    modes=("no_context",), status_call=lambda url, timeout=5: replies.pop(0),
                    process_probe=lambda target_port: [],
                    process_run=process_run, sleep=lambda _: self.fail("resource holds are not retried"),
                    max_attempts=3,
                )
            self.assertEqual(len(calls), 1)

    def test_suite_fails_fast_on_remote_fleet_admission_hold(self):
        import json
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "cases.jsonl"
            dataset.write_text(json.dumps({
                "id": "one", "prompt": "p", "literals": ["a.py"],
            }) + "\n")
            calls = []
            def process_run(command, **kwargs):
                calls.append(command)
                return SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({
                        "case_id": "one", "mode": "fixed_context", "status": "held",
                        "result": {
                            "model": None,
                            "hold_reason": "x1-370 fleet pressure guard held",
                        },
                    }),
                    stderr="",
                )
            replies = [
                {"loaded": True, "activity": {"in_flight": 0}},
                {"data": [{"id": "strata/test"}]},
            ]
            with self.assertRaisesRegex(S.SuiteError, "blocked by resource admission"):
                S.run_suite(
                    dataset=dataset, output=root / "results.jsonl",
                    base_url="http://127.0.0.1:19184", model="strata/test",
                    modes=("fixed_context",), status_call=lambda url, timeout=5: replies.pop(0),
                    process_probe=lambda target_port: [],
                    process_run=process_run, sleep=lambda _: self.fail("remote holds are not retried"),
                    max_attempts=3,
                )
            self.assertEqual(len(calls), 1)

    def test_suite_pins_single_run_for_each_child_benchmark(self):
        import json
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "cases.jsonl"
            dataset.write_text(json.dumps({
                "id": "one", "prompt": "p", "literals": ["a.py"],
            }) + "\n")
            commands = []
            def process_run(command, **kwargs):
                commands.append(command)
                return SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({
                        "case_id": "one", "mode": "no_context", "status": "completed",
                        "result": {"model": "strata/test", "usage": {}, "model_rounds": []},
                    }),
                    stderr="",
                )
            replies = [
                {"loaded": True, "activity": {"in_flight": 0}},
                {"data": [{"id": "strata/test"}]},
            ]
            S.run_suite(
                dataset=dataset, output=root / "results.jsonl",
                base_url="http://127.0.0.1:19184", model="strata/test",
                modes=("no_context",), status_call=lambda url, timeout=5: replies.pop(0),
                process_probe=lambda target_port: [],
                process_run=process_run, sleep=lambda _: None,
            )
            self.assertIn("--runs", commands[0])
            self.assertEqual(commands[0][commands[0].index("--runs") + 1], "1")

    def test_wait_for_idle_checks_model_identity(self):
        replies = [
            {"loaded": True, "activity": {"in_flight": 0}},
            {"data": [{"id": "strata/test"}]},
        ]
        calls = []
        def status_call(url, timeout=5):
            calls.append(url)
            return replies.pop(0)
        S.wait_for_idle(
            "http://127.0.0.1:1234", "strata/test",
            max_wait=1, poll_interval=0, status_call=status_call,
            process_probe=lambda target_port: [],
        )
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
            (proc / "comm").write_text("python3\n")
            (proc / "cmdline").write_bytes(
                b"python3\0terminal/tools/strata_bench.py\0--url\0http://127.0.0.1:1234\0"
            )
            self.assertEqual(
                S.external_benchmark_processes(None, Path(tmp)),
                ["4088341:strata_bench.py"],
            )

    def test_external_graph_benchmark_process_detection_uses_proc_cmdline(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "4129257"
            proc.mkdir()
            (proc / "comm").write_text("python3\n")
            (proc / "cmdline").write_bytes(
                b"python3\0/home/scott/git/strata/terminal/tools/strata_graph_benchmark.py\0"
                b"--case-id\0mcp-tooling\0"
            )
            self.assertEqual(
                S.external_benchmark_processes(1234, Path(tmp)),
                ["4129257:strata_graph_benchmark.py"],
            )

    def test_external_benchmark_shell_wrapper_is_detected_between_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "4129258"
            proc.mkdir()
            (proc / "comm").write_text("bash\n")
            (proc / "cmdline").write_bytes(
                b"/bin/bash\0-c\0for case in a b; do python3 terminal/tools/strata_graph_benchmark.py; done\0"
            )
            self.assertEqual(
                S.external_benchmark_processes(1234, Path(tmp)),
                ["4129258:strata_graph_benchmark.py"],
            )

    def test_benchmark_parent_wrapper_is_not_treated_as_competitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            current = root / "5000"
            parent = root / "4999"
            current.mkdir()
            parent.mkdir()
            (current / "stat").write_text("5000 (python3) S 4999 5000 5000 0 -1 0\n")
            (parent / "stat").write_text("4999 (bash) S 1 4999 4999 0 -1 0\n")
            (parent / "comm").write_text("bash\n")
            (parent / "cmdline").write_bytes(
                b"/bin/bash\0-c\0python3 terminal/tools/strata_graph_benchmark.py\0"
            )
            with patch.object(S.os, "getpid", return_value=5000):
                self.assertEqual(S.external_benchmark_processes(1234, root), [])

    def test_external_server_on_other_port_blocks_qualified_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "4129256"
            proc.mkdir()
            (proc / "comm").write_text("python3\n")
            (proc / "cmdline").write_bytes(
                b"python3\0/home/scott/git/strata/terminal/serve/server.py\0"
                b"--engine\0strata\0--port\0" b"19184\0"
            )
            self.assertEqual(
                S.external_benchmark_processes(1234, Path(tmp)),
                ["4129256:strata-server(port=19184)"],
            )
            self.assertEqual(S.external_benchmark_processes(19184, Path(tmp)), [])

    def test_wait_for_idle_waits_for_graph_benchmark_runner(self):
        replies = [
            {"loaded": True, "activity": {"in_flight": 0}},
            {"data": [{"id": "strata/test"}]},
            {"loaded": True, "activity": {"in_flight": 0}},
            {"data": [{"id": "strata/test"}]},
        ]
        process_states = [["4129257:strata_graph_benchmark.py"], []]
        S.wait_for_idle(
            "http://127.0.0.1:1234", "strata/test",
            max_wait=1, poll_interval=0,
            status_call=lambda url, timeout=5: replies.pop(0),
            process_probe=lambda target_port: process_states.pop(0),
            sleep=lambda _: None,
        )
        self.assertEqual(replies, [])
        self.assertEqual(process_states, [])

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
