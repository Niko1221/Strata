"""Tests for the opt-in GPU occupancy guard. No model or NVIDIA GPU required.

    python terminal/tools/test_gpu_busy_guard.py
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_busy_guard as guard  # noqa: E402


ROWS_IDLE = "0, 4, 49140\n1, 4, 49140\n"
ROWS_BUSY = "0, 46000, 49140\n1, 46000, 49140\n"


def command(stdout: str, returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(["nvidia-smi"], returncode, stdout=stdout, stderr="")


class GuardTests(unittest.TestCase):
    def run_guard(self, rows: str, *extra: str, returncode: int = 0) -> tuple[int, str, str]:
        out, err = StringIO(), StringIO()
        with mock.patch.object(guard.shutil, "which", return_value="/fake/nvidia-smi"), \
                mock.patch.object(guard.subprocess, "run", return_value=command(rows, returncode)), \
                mock.patch.dict(os.environ, {}, clear=True), redirect_stdout(out), redirect_stderr(err):
            code = guard.main(list(extra))
        return code, out.getvalue(), err.getvalue()

    def test_one_busy_card_refuses_with_single_card_policy(self):
        code, _out, err = self.run_guard("0, 46000, 49140\n", "--min-gpus", "1")
        self.assertEqual(code, 1, err)
        self.assertIn("1/1 GPUs", err)

    def test_default_requires_four_busy_cards(self):
        code, _out, err = self.run_guard(ROWS_BUSY)
        self.assertEqual(code, 0, err)

    def test_all_required_cards_must_be_busy(self):
        code, _out, err = self.run_guard(ROWS_IDLE + "2, 46000, 49140\n", "--min-gpus", "2")
        self.assertEqual(code, 0, err)

    def test_four_busy_cards_match_the_local_use_case(self):
        rows = "0, 46000, 49140\n1, 46000, 49140\n2, 46000, 49140\n3, 46000, 49140\n"
        code, _out, err = self.run_guard(rows, "--min-gpus", "4", "--min-percent", "90")
        self.assertEqual(code, 1, err)
        self.assertIn("4/4 GPUs", err)

    def test_idle_cards_allow_the_load(self):
        code, _out, err = self.run_guard(ROWS_IDLE, "--min-gpus", "4", "--min-percent", "90")
        self.assertEqual(code, 0, err)

    def test_environment_overrides(self):
        out, err = StringIO(), StringIO()
        env = {"STRATA_GPU_GUARD_MIN_GPUS": "2", "STRATA_GPU_GUARD_MIN_PERCENT": "80",
               "STRATA_GPU_GUARD_QUERY": "/custom/nvidia-smi"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(guard.subprocess, "run", return_value=command("0, 8500, 10000\n1, 9000, 10000\n")) as run, \
                redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(guard.main([]), 1)
        self.assertEqual(run.call_args.args[0][0], "/custom/nvidia-smi")

    def test_exact_threshold_is_busy(self):
        self.assertFalse(guard.decision([(0, 90, 100)], 1, 90)[0])
        self.assertTrue(guard.decision([(0, 89, 100)], 1, 90)[0])

    def test_bad_output_refuses(self):
        for rows in ("", "0, 4\n", "0, nope, 49140\n", "0, 4, 0\n",
                     "0, 4, 49140\n0, 5, 49140\n"):
            with self.subTest(rows=rows):
                code, _out, err = self.run_guard(rows)
                self.assertEqual(code, 1, err)
                self.assertIn("refusing the model load", err)

    def test_failed_query_refuses(self):
        code, _out, err = self.run_guard("", returncode=7)
        self.assertEqual(code, 1, err)
        self.assertIn("exited with code 7", err)

    def test_missing_query_refuses(self):
        with mock.patch.object(guard.shutil, "which", return_value=None):
            with self.assertRaisesRegex(ValueError, "not installed"):
                guard.read_cards(None)

    def test_query_timeout_refuses(self):
        with mock.patch.object(guard.subprocess, "run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 10)):
            with self.assertRaisesRegex(ValueError, "cannot inspect"):
                guard.read_cards("/fake/nvidia-smi")

    def test_nonzero_query_refuses(self):
        with mock.patch.object(guard.shutil, "which", return_value="/fake/nvidia-smi"), \
                mock.patch.object(guard.subprocess, "run", return_value=command("", 7)):
            with self.assertRaisesRegex(ValueError, "exited with code 7"):
                guard.read_cards(None)

    def test_large_output_refuses(self):
        with mock.patch.object(guard.shutil, "which", return_value="/fake/nvidia-smi"), \
                mock.patch.object(guard.subprocess, "run", return_value=command(" " * (guard.OUTPUT_LIMIT + 1))):
            with self.assertRaisesRegex(ValueError, "size limit"):
                guard.read_cards(None)

    def test_bad_arguments_are_rejected(self):
        for args in (("--min-gpus", "0"), ("--min-percent", "0"), ("--min-percent", "101")):
            with self.subTest(args=args), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    self.run_guard(ROWS_IDLE, *args)
                self.assertEqual(raised.exception.code, 2)

    @unittest.skipIf(os.name == "nt", "the fake executable is a POSIX shell script")
    def test_command_line_process(self):
        with tempfile.TemporaryDirectory() as directory:
            query = Path(directory) / "nvidia-smi"
            query.write_text("#!/bin/sh\nprintf '%s' '" + ROWS_BUSY + "'\n", encoding="utf-8")
            query.chmod(0o755)
            result = subprocess.run(
                [sys.executable, "-I", str(Path(guard.__file__)), "--query", str(query), "--min-gpus", "1"],
                capture_output=True, text=True, timeout=10,
            )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("keeping the model asleep", result.stderr)


if __name__ == "__main__":
    unittest.main()
