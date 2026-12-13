"""Synthetic CPU tests for exact replay, privacy and the strict exit status."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
from io import StringIO
import json
import math
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("audit", Path(__file__).with_name("audit_stop_controls.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def row(*values):
    blob = struct.pack(f"<{len(values)}f", *values)
    with patch.object(audit, "WIDTH", len(values)):
        return dict(blob=blob, rank=audit.rank(blob))


class AuditTests(unittest.TestCase):
    def test_signed_zero_and_subnormals(self):
        unit = 2.0**-149
        self.assertEqual(audit.scalar(-unit), -1)
        self.assertEqual(audit.scalar(2**127), 2**276)
        metric = audit.compare(row(3 * unit, -0.0), row(3 * unit, 0.0))
        self.assertEqual(metric["different_words"], 1)
        self.assertEqual(metric["different_values"], 0)
        self.assertIsNone(metric["worst_index"])
        self.assertTrue(metric["actual"]["gap_gt_2err"])

    def test_exact_threshold_and_boundary(self):
        high = 2.0**127
        tiny = 2.0**-149
        # The exact gap is greater than high by one subnormal unit.
        yes = audit.compare(row(high, -tiny), row(high / 2, -tiny))
        self.assertEqual(yes["actual"]["gap"], high)
        self.assertTrue(yes["actual"]["gap_gt_2err"])
        self.assertFalse(yes["reference"]["gap_gt_2err"])
        tie = audit.compare(row(2, 0), row(1, 1))
        self.assertFalse(tie["actual"]["gap_gt_2err"])
        self.assertEqual(tie["reference"]["gap"], 0)
        self.assertEqual(tie["reference"]["runner_up"], 1)
        self.assertFalse(audit.compare(row(2, 1), row(1, 2))["argmax_equal"])

    def test_invalid_vectors(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                row(value, 0)
        with self.assertRaises(ValueError):
            audit.rank(b"")

    def test_comparisons(self):
        cases = list(audit.pairs())
        self.assertEqual(len(cases), len(set(cases)))
        self.assertEqual(sum(a == b for a, _, b, _ in cases), 6)
        self.assertEqual(Counter(audit.PHASE[x] for _, x, _, _ in cases), dict(baseline=9, boundary=9, branch=3, cap=3, continuation=3))

    def test_only_aggregate_fields_are_counted(self):
        item = dict(
            fields=dict(gdn=True, kv=True, ple=False, pooled=True, other="private"),
            private="private",
            output_equal=True,
            winner_equal=True,
            bits_equal=True,
            numeric_equal=True,
            both_strict_gaps=True,
            four_fingerprints_equal=False,
        )
        totals = audit.count([item, item])
        self.assertNotIn("private", json.dumps(totals))
        self.assertEqual(totals["fingerprint_matches"]["ple"], 0)
        self.assertEqual(totals["output_equal"], 2)
        self.assertEqual(totals["four_fingerprints_equal"], 0)

    def test_failure_stays_a_failure(self):
        captured = StringIO()
        with TemporaryDirectory() as work, redirect_stdout(captured), redirect_stderr(captured):
            output = Path(work) / "result.json"
            args = ["audit", "--results", work, "--output", str(output)]
            with patch.object(sys, "argv", args), patch.object(audit, "audit", return_value={"strict_parity": False}):
                self.assertEqual(audit.main(), 1)
                self.assertEqual(audit.main(), 2)  # exclusive creation
                args[-2] = "--verify"
                self.assertEqual(audit.main(), 1)
                output.write_bytes(b"changed")
                self.assertEqual(audit.main(), 2)
            with patch.object(sys, "argv", args), patch.object(audit, "audit", side_effect=ValueError("private")):
                self.assertEqual(audit.main(), 2)
        self.assertNotIn("private", captured.getvalue())


if __name__ == "__main__":
    unittest.main()
