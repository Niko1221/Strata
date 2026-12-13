"""Regression cases for paired Strata logit files."""

import hashlib
from fractions import Fraction
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

import audit_logits as audit


def f32(*values):
    return struct.pack("<%df" % len(values), *values)


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref, self.app, self.ids, self.other = [
            Path(tmp.name) / name for name in ("ref", "app", "a.ids", "b.ids")
        ]
        self.ref.write_bytes(f32(-2, 3, 0))
        self.app.write_bytes(f32(-2, 4, 0))
        self.ids.write_bytes(b"1, 0\r\n")
        self.other.write_bytes(b"1 0")

    def check(self, vocab=3, mode="first"):
        return audit.compare(self.ref, self.app, self.ids, self.other, vocab, mode)

    def test_cli_and_exact_units(self):
        proc = subprocess.run([
            sys.executable, "-B", "-S", "-X", "utf8", audit.__file__, self.ref, self.app,
            "--vocab", "3", "--reference-ids", self.ids, "--approximate-ids", self.other,
        ], capture_output=True, text=True, check=True)
        result = json.loads(proc.stdout)
        self.assertEqual(result["scope"], "retrospective_only")
        self.assertEqual(result["input_ids_sha256"],
                         hashlib.sha256(struct.pack("<II", 1, 0)).hexdigest())
        row = result["last"]
        self.assertEqual(row["reference"]["winner"], 1)
        self.assertEqual(row["reference"]["margin_units"], str(3 << 149))
        self.assertEqual(row["approximate"]["margin_units"], str(4 << 149))
        self.assertEqual(row["linf_units"], str(1 << 149))
        self.assertEqual(row["linf_display"], "1")
        self.assertEqual(row["approximate"]["margin_display"], "4")
        self.assertEqual(row["result"], "strict_gap")

    def test_exact_random_rows_against_rationals(self):
        rng = random.Random(1773)
        for _ in range(128):
            pair = [struct.pack("<8I", *(rng.randrange(0x7f800000) | rng.getrandbits(1) << 31
                                         for _ in range(8))) for _ in range(2)]
            self.ref.write_bytes(pair[0])
            self.app.write_bytes(pair[1])
            result = self.check(vocab=8)["last"]
            rows = [[Fraction(x) for x in struct.unpack("<8f", data)] for data in pair]
            error = max(abs(a - b) for a, b in zip(*rows))
            self.assertEqual(int(result["linf_units"]), error * (1 << 149))
            for name, row in zip(("reference", "approximate"), rows):
                x, y = sorted(row, reverse=True)[:2]
                self.assertEqual(int(result[name]["margin_units"]), (x - y) * (1 << 149))
                self.assertEqual(result[name]["winner"], row.index(x) if x > y else None)
            self.assertEqual(result["approx_gap_gt_twice_linf"], x - y > 2 * error)

    def test_equality_is_not_strict(self):
        self.ref.write_bytes(f32(3, 0, -1))
        self.app.write_bytes(f32(2, 0, -1))
        row = self.check()["last"]
        self.assertFalse(row["approx_gap_gt_twice_linf"])
        self.assertEqual(row["result"], "observed_only")

    def test_ties_on_either_side(self):
        for file in (self.ref, self.app):
            before = file.read_bytes()
            file.write_bytes(f32(-0.0, 0.0, -1))
            row = self.check()["last"]
            self.assertEqual(row["result"], "tie")
            tied = row["reference" if file == self.ref else "approximate"]
            self.assertIsNone(tied["winner"])
            self.assertEqual(tied["margin_units"], "0")
            file.write_bytes(before)

    def test_factor_two_tight_tie_and_flip(self):
        self.app.write_bytes(f32(1, -1, -3))
        self.ref.write_bytes(f32(0, 0, -3))
        self.assertEqual(self.check()["last"]["result"], "tie")
        self.ref.write_bytes(f32(-1, 0, -3))
        self.assertEqual(self.check()["last"]["result"], "different")

    def test_subnormals_and_cancellation_across_binades(self):
        # Difference 2^127 - (-2^-149) cannot be retained by float64.
        self.ref.write_bytes(struct.pack("<III", 0x7f000000, 1, 0))
        self.app.write_bytes(struct.pack("<III", 0x80000001, 1, 0))
        row = self.check()["last"]
        self.assertEqual(row["linf_units"], str((1 << 276) + 1))
        self.assertEqual(row["reference"]["margin_units"], str((1 << 276) - 1))
        self.assertEqual(row["approximate"]["margin_units"], "1")

    def test_nonfinite_or_malformed(self):
        for bad in (b"", b"x" * 11, b"x" * 13,
                    *(f32(1, 0, x) for x in (float("nan"), float("inf"), -float("inf")))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.app.write_bytes(bad)
                self.check()

    def test_ambiguous_or_impossible_inputs(self):
        for ids in (b"", b"0,1", b"1,,0", b"1,-1", b"1,3", b"1,", b"1.0", b"1, 0x0"):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.other.write_bytes(ids)
                self.check()
        self.other.write_bytes(self.ids.read_bytes())
        for n in (0, 1, 2, 4, 2**31):
            with self.subTest(n=n), self.assertRaises(ValueError):
                self.check(vocab=n)
        with self.assertRaises(ValueError):
            audit.compare(self.ref, self.ref, self.ids, self.other, 3, "first")

    def test_explicit_legacy_header(self):
        hdr = struct.pack("<ii", 3, 2)
        self.ref.write_bytes(hdr + f32(0, 1, 2, 4, 2, 1))
        self.app.write_bytes(hdr + f32(1, 0, 0, 4, 2, 1))
        report = self.check(mode="dump")
        self.assertEqual(report["counts"]["different"], 1)
        self.assertEqual(report["counts"]["strict_gap"], 1)
        self.assertEqual(report["last"]["result"], "strict_gap")
        for header in (b"", struct.pack("<ii", 2, 3), struct.pack("<ii", 3, 2**31-1),
                       struct.pack("<ii", 3, -1)):
            self.app.write_bytes(header + f32(1, 0, 0, 4, 2, 1))
            with self.assertRaises(ValueError):
                self.check(mode="dump")
