from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("q36_divergence_trace", ROOT / "tools" / "q36_divergence_trace.py")
trace = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trace)


def record(sequence=0, stage="input", **changes):
    value = {
        "schema": 1,
        "sequence": sequence,
        "layer": 0,
        "stage": stage,
        "status": "ok",
        "reason": "",
        "p0": 0,
        "T": 8,
        "route": 2,
        "hash": "0000000000000001",
        "row": 7,
        "sample_scope": "last64",
    }
    value.update(changes)
    return value


def canonical(route=2):
    return [record(index, stage, route=route) for index, stage in enumerate(trace.CANONICAL_STAGES)]


class ComparatorTests(unittest.TestCase):
    def test_parity_ignores_route_metadata(self):
        self.assertEqual(trace.compare_records(canonical(2), canonical(0))["verdict"], "pass")

    def test_parity_ignores_layout_metadata(self):
        baseline = canonical(2)
        candidate = canonical(0)
        for record in baseline:
            record["layout"] = "i8"
        for record in candidate:
            record["layout"] = "fused"
        self.assertEqual(trace.compare_records(baseline, candidate)["verdict"], "pass")

    def test_hash_mismatch_is_fatal(self):
        candidate = canonical(0)
        candidate[2]["hash"] = "0000000000000002"
        self.assertEqual(trace.compare_records(canonical(2), candidate)["verdict"], "numerical_mismatch")

    def test_float_mismatch_is_fatal(self):
        baseline = canonical(2)
        candidate = canonical(0)
        baseline[0]["floats"] = [1.0, 2.0]
        candidate[0]["floats"] = [1.0, 3.0]
        self.assertEqual(trace.compare_records(baseline, candidate)["verdict"], "numerical_mismatch")

    def test_unavailable_transition_is_diagnostic(self):
        available = record()
        unavailable = record(status="unavailable", reason="route_not_fused_or_i8", hash=None)
        unavailable.pop("row")
        unavailable.pop("sample_scope")
        self.assertEqual(trace.compare_record(unavailable, available)["kind"], "availability_difference")
        self.assertEqual(trace.compare_record(available, unavailable)["kind"], "availability_difference")
        self.assertIsNone(trace.compare_record(unavailable, dict(unavailable)))

    def test_missing_extra_and_out_of_order(self):
        baseline = canonical(2)
        self.assertEqual(trace.compare_records(baseline, baseline[:-1])["verdict"], "incomplete")
        self.assertEqual(trace.compare_records(baseline, baseline + [baseline[-1]])["verdict"], "schema_order_mismatch")
        swapped = list(baseline)
        swapped[1], swapped[2] = swapped[2], swapped[1]
        self.assertEqual(trace.compare_records(baseline, swapped)["verdict"], "schema_order_mismatch")

    def test_partial_line_is_not_a_record(self):
        complete = (trace.JSON_PREFIX + '{"schema":1}\n').encode()
        data = complete + (trace.JSON_PREFIX + '{"schema":').encode()
        records, tail, errors = trace.decode_records(data)
        self.assertEqual(len(records), 1)
        self.assertTrue(tail)
        self.assertEqual(errors, [])

    def test_partial_tail_blocks_pass(self):
        self.assertTrue(trace.baseline_incomplete({"partial_tail": '{"schema":'}))
        self.assertEqual(trace.apply_partial_tail({"verdict": "pass"}, '{"schema":')["verdict"], "incomplete")
        self.assertEqual(trace.apply_partial_tail({"verdict": "pass"}, "")["verdict"], "pass")

    def test_clean_exit_without_canonical_sequence_is_incomplete(self):
        self.assertEqual(trace.compare_records(canonical(2), [record()])["verdict"], "incomplete")

    def test_sabotage_control(self):
        baseline = canonical(2)
        candidate = canonical(0)
        candidate[0]["hash"] = "0000000000000002"
        normal = trace.compare_records(baseline, candidate)
        sabotaged = trace.compare_records(baseline, candidate, ignore_hash=True)
        self.assertEqual(normal["verdict"], "numerical_mismatch")
        self.assertEqual(sabotaged["verdict"], "pass")
        self.assertNotEqual(normal["verdict"], sabotaged["verdict"])


class ProcessTests(unittest.TestCase):
    def test_early_stop_kills_dummy_tree_without_orphan(self):
        child_file = ROOT / "tools" / ".q36-divergence-test-child.pid"
        child_file.unlink(missing_ok=True)
        code = ("import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
                "open(sys.argv[1],'w').write(str(p.pid)); time.sleep(60)")
        process = subprocess.Popen([sys.executable, "-c", code, str(child_file)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   **trace.dummy_process_kwargs())
        try:
            deadline = time.monotonic() + 5
            child_pid = 0
            while time.monotonic() < deadline:
                if child_file.exists():
                    child_pid = int(child_file.read_text(encoding="ascii").strip() or "0")
                    break
                time.sleep(0.05)
            self.assertGreater(child_pid, 0)
            self.assertEqual(trace.stop_process_tree(process), [])
            self.assertFalse(trace.pid_alive(child_pid))
        finally:
            try:
                if process.poll() is None:
                    trace.stop_process_tree(process)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
                child_file.unlink(missing_ok=True)

    def test_self_test(self):
        self.assertEqual(trace.self_test(), 0)

    def test_descendant_malformed_output_fails_closed(self):
        with mock.patch.object(trace.os, "name", "nt"), mock.patch.object(
            trace, "run_process_inventory", return_value="warning\n"
        ):
            with self.assertRaises(RuntimeError):
                trace.descendant_pids(123)

    def test_descendant_missing_root_fails_closed(self):
        with mock.patch.object(trace.os, "name", "nt"), mock.patch.object(
            trace, "run_process_inventory", return_value="456 123\n"
        ):
            with self.assertRaises(RuntimeError):
                trace.descendant_pids(999)

    def test_posix_dummy_uses_new_session(self):
        with mock.patch.object(trace.os, "name", "posix"):
            self.assertEqual(trace.dummy_process_kwargs(), {"start_new_session": True})

    def test_posix_nonleader_does_not_kill_group(self):
        process = SimpleNamespace(pid=123, poll=lambda: None, terminate=mock.Mock(), wait=mock.Mock())
        with mock.patch.object(trace.os, "name", "posix"), mock.patch.object(
            trace, "descendant_pids", return_value=[456]
        ), mock.patch.object(trace.os, "getpgid", return_value=999, create=True), mock.patch.object(
            trace.os, "killpg", create=True
        ) as killpg, mock.patch.object(trace.os, "kill"), mock.patch.object(trace, "pid_alive", return_value=False):
            self.assertEqual(trace.stop_process_tree(process), [])
            killpg.assert_not_called()
            process.terminate.assert_called_once()

    def test_config_uses_trace_and_expected_routes(self):
        baseline = trace.make_config(ROOT / "a.exe", ROOT / "m.gguf", ROOT / "tok", ROOT / "base.log",
                                     "default", 4096, 512, [], False, cli_flag=False)
        candidate = trace.make_config(ROOT / "b.exe", ROOT / "m.gguf", ROOT / "tok", ROOT / "cand.log",
                                      "fused", 4096, 512, [], True)
        self.assertEqual(baseline["env"]["STRATA_Q36_ROUTE_SELECTOR"], "default")
        self.assertEqual(candidate["env"]["STRATA_Q36_ROUTE_SELECTOR"], "fused")
        self.assertNotIn("--trace-divergence", baseline["args"])
        self.assertIn("--trace-divergence", candidate["args"])
        self.assertEqual(baseline["env"]["STRATA_Q36_DIVERGENCE_TRACE"], "1")
        self.assertEqual(baseline["env"]["STRATA_PF_FUSED_I8_PARITY"], "1")
        self.assertEqual(candidate["env"]["STRATA_PF_FUSED_I8_PARITY"], "1")
        self.assertEqual(baseline["env"]["STRATA_PF_FUSED_I8_DP4A"], "0")
        self.assertEqual(candidate["env"]["STRATA_PF_FUSED_I8_DP4A"], "0")

    def test_tasklist_none_stdout_fails_closed(self):
        with mock.patch.object(trace.os, "name", "nt"), mock.patch.object(
            trace.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=None)
        ):
            with self.assertRaises(RuntimeError):
                trace.pid_alive(123)

    def test_tasklist_empty_stdout_fails_closed(self):
        with mock.patch.object(trace.os, "name", "nt"), mock.patch.object(
            trace.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="")
        ):
            with self.assertRaises(RuntimeError):
                trace.pid_alive(123)

    def test_tasklist_nonzero_returncode_fails_closed(self):
        with mock.patch.object(trace.os, "name", "nt"), mock.patch.object(
            trace.subprocess, "run", return_value=SimpleNamespace(returncode=1, stdout="")
        ):
            with self.assertRaises(RuntimeError):
                trace.pid_alive(123)

    def test_descendant_inventory_decode_error_fails_closed(self):
        with mock.patch.object(trace.os, "name", "nt"), mock.patch.object(
            trace.subprocess, "run", side_effect=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid")
        ):
            with self.assertRaises(RuntimeError):
                trace.descendant_pids(123)


if __name__ == "__main__":
    unittest.main()
