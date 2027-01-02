"""#6030 + Wave 4 independent 8-control verification for tools/logits_dump.py (LOGS and LGB1).

Verifies:
  - Legacy #6030 LOGS 24-byte header parsing and truncation/foreign-magic refusal.
  - All 8 independent numerical controls across LOGS and LGB1, under both NumPy and
    pure-Python paths, and via CLI exit codes (0=pass, 1=contract fail, 2=invalid):
      1. Identical FP32 tensors
      2. 1-ULP perturbation preserving argmax
      3. Signed-zero (+0.0 vs -0.0) distinction (fails bitwise, passes ulp --max-ulp 0)
      4. Argmax reversal (incl. lowest-token-ID tie break and header-argmax mismatch)
      5. Non-finite values (qNaN, sNaN, +Inf, -Inf, paired NaN==NaN) -> exit 2
      6. Truncated record headers, truncated payloads, trailing corrupt bytes -> exit 2
      7. Position, ordinal, T, n_vocab, negative header, and cross-format mismatch -> exit 2
      8. Duplicate/missing slots -> exit 2; reordered slots -> canonical (slot, ordinal) match

    python3 -m pytest terminal/tools/test_logits_dump.py -q
"""
import array
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logits_dump  # noqa: E402


def f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def write_dump(path, recs):
    """recs: (T, n_vocab, position, flat list of floats) per record, as verify.cpp writes them."""
    with open(path, "wb") as f:
        for k, (t, n, pos, vals) in enumerate(recs):
            f.write(struct.pack("<iiiiq", 0x53474F4C, t, n, k, pos))
            array.array("f", vals).tofile(f)


def write_logs_u32(path, recs):
    """recs: (rec_id, T, n_vocab, position, flat list of uint32 words)."""
    with open(path, "wb") as f:
        for rec_id, t, n, pos, words in recs:
            f.write(logits_dump.HEADER.pack(logits_dump.MAGIC, t, n, rec_id, pos))
            f.write(struct.pack(f"<{len(words)}I", *words))
    return path


def write_lgb1_u32(path, recs):
    """recs: (slot, ordinal, position, token, list of uint32 words)."""
    with open(path, "wb") as f:
        for slot, ordinal, pos, tok, words in recs:
            f.write(logits_dump.LGB1_HEADER.pack(logits_dump.LGB1_MAGIC, slot, ordinal, pos, tok, len(words)))
            f.write(struct.pack(f"<{len(words)}I", *words))
    return path


def run_cli(*args):
    return subprocess.run(
        [sys.executable, logits_dump.__file__, *args],
        capture_output=True,
        text=True,
    )


class LogitsDump(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "dump.bin")

    def tearDown(self):
        self.tmp.cleanup()

    def _p(self, name):
        return os.path.join(self.tmp.name, name)

    def test_records_and_rows_come_back_as_written(self):
        r0 = [0.0] * 8 + [1.5, -2.0, 7.25, 0.0, 0.0, 3.0, 0.0, -1.0]   # T=2: the first row all zero
        write_dump(self.path, [(2, 8, 100, r0), (1, 8, 102, [float(i) for i in range(8)])])
        got = list(logits_dump.records(self.path))
        self.assertEqual([(rec, t, n, pos) for rec, t, n, pos, _ in got], [(0, 2, 8, 100), (1, 1, 8, 102)])
        self.assertEqual([list(r) for r in got[0][4]], [r0[:8], r0[8:]])
        s = logits_dump.row_stats(got[0][4][1])
        self.assertEqual(s["top5"][0], (2, 7.25))
        self.assertEqual(s["nonzero"], 5)
        s0 = logits_dump.row_stats(got[0][4][0])
        self.assertEqual((s0["nonzero"], s0["max_abs"]), (0, 0.0))            # an all-zero head output stays visible as one

    def test_a_flat_float_read_takes_the_header_for_logits(self):
        write_dump(self.path, [(1, 8, 0, [0.0] * 8)])
        flat = array.array("f")
        with open(self.path, "rb") as f:
            flat.fromfile(f, os.path.getsize(self.path) // 4)
        self.assertEqual(flat[0], 856028872704.0)                             # the magic, as #6030 saw it
        rec = next(logits_dump.records(self.path))
        self.assertEqual(max(abs(v) for v in rec[4][0]), 0.0)                 # the real logits: all zero

    def test_a_cut_or_foreign_file_is_refused(self):
        write_dump(self.path, [(1, 8, 0, [1.0] * 8)])
        with open(self.path, "r+b") as f:
            f.truncate(os.path.getsize(self.path) - 4)
        with self.assertRaisesRegex(ValueError, "cut short"):
            list(logits_dump.records(self.path))
        with open(self.path, "wb") as f:
            f.write(struct.pack("<iiiiq", 0x12345678, 1, 8, 0, 0) + b"\0" * 32)
        with self.assertRaisesRegex(ValueError, "not the record magic"):
            list(logits_dump.records(self.path))

    def test_the_command_line(self):
        write_dump(self.path, [(1, 8, 5, [float(i) for i in range(8)])])
        self.assertEqual(logits_dump.main([self.path]), 0)
        self.assertEqual(logits_dump.main([self.path, "--rows"]), 0)

    def test_control1_identical_tensors(self):
        words = [f32_bits(-2.5), f32_bits(4.25), f32_bits(0.0), f32_bits(1.0)]
        a = write_lgb1_u32(self._p("id_a.lgb1"), [(0, 0, 64, 1, words)])
        b = write_lgb1_u32(self._p("id_b.lgb1"), [(0, 0, 64, 1, words)])
        for extra in (["--contract", "bitwise"], ["--contract", "ulp", "--max-ulp", "0"], ["--contract", "greedy"]):
            r = run_cli(a, "--compare", b, *extra)
            self.assertEqual(r.returncode, 0, r.stderr)
            rep = json.loads(r.stdout)
            self.assertTrue(rep["bit_exact"])
            self.assertEqual(rep["max_ulp"], 0)
            self.assertEqual(rep["signed_zero_mismatches"], 0)
            self.assertTrue(rep["contract"]["passed"])

    def test_control2_one_ulp_preserving_argmax(self):
        base = [f32_bits(5.0), f32_bits(1.0), f32_bits(-1.0)]
        pert = [f32_bits(5.0), f32_bits(1.0) + 1, f32_bits(-1.0)]
        a = write_lgb1_u32(self._p("u1_a.lgb1"), [(0, 0, 64, 0, base)])
        b = write_lgb1_u32(self._p("u1_b.lgb1"), [(0, 0, 64, 0, pert)])
        r_bit = run_cli(a, "--compare", b, "--contract", "bitwise")
        self.assertEqual(r_bit.returncode, 1)
        rep_bit = json.loads(r_bit.stdout)
        self.assertFalse(rep_bit["bit_exact"])
        self.assertEqual(rep_bit["max_ulp"], 1)
        self.assertEqual(rep_bit["argmax_mismatches"], 0)

        r_u0 = run_cli(a, "--compare", b, "--contract", "ulp", "--max-ulp", "0")
        self.assertEqual(r_u0.returncode, 1)
        self.assertFalse(json.loads(r_u0.stdout)["contract"]["passed"])

        r_u1 = run_cli(a, "--compare", b, "--contract", "ulp", "--max-ulp", "1")
        self.assertEqual(r_u1.returncode, 0)
        self.assertTrue(json.loads(r_u1.stdout)["contract"]["passed"])

        r_gr = run_cli(a, "--compare", b, "--contract", "greedy")
        self.assertEqual(r_gr.returncode, 0)
        rep_gr = json.loads(r_gr.stdout)
        self.assertTrue(rep_gr["contract"]["passed"])
        self.assertEqual(rep_gr["max_ulp"], 1)  # greedy pass never hides logit drift

    def test_control3_signed_zero_distinct_between_bitwise_and_zero_ulp(self):
        a = write_lgb1_u32(self._p("sz_a.lgb1"), [(0, 0, 64, 1, [0x00000000, f32_bits(3.0)])])
        b = write_lgb1_u32(self._p("sz_b.lgb1"), [(0, 0, 64, 1, [0x80000000, f32_bits(3.0)])])
        r_bit = run_cli(a, "--compare", b, "--contract", "bitwise")
        self.assertEqual(r_bit.returncode, 1)
        rep_bit = json.loads(r_bit.stdout)
        self.assertFalse(rep_bit["bit_exact"])
        self.assertEqual(rep_bit["signed_zero_mismatches"], 1)
        self.assertEqual(rep_bit["max_ulp"], 0)
        self.assertFalse(rep_bit["contract"]["passed"])

        r_u0 = run_cli(a, "--compare", b, "--contract", "ulp", "--max-ulp", "0")
        self.assertEqual(r_u0.returncode, 0)
        rep_u0 = json.loads(r_u0.stdout)
        self.assertFalse(rep_u0["bit_exact"])
        self.assertEqual(rep_u0["signed_zero_mismatches"], 1)
        self.assertEqual(rep_u0["max_ulp"], 0)
        self.assertTrue(rep_u0["contract"]["passed"])

        r_gr = run_cli(a, "--compare", b, "--contract", "greedy")
        self.assertEqual(r_gr.returncode, 0)
        self.assertTrue(json.loads(r_gr.stdout)["contract"]["passed"])

    def test_control4_argmax_reversal_tiebreak_and_header_mismatch(self):
        # Equal top logits at 1 and 2 pick lowest ID (1); +1 ULP on token 2 flips argmax to 2.
        two = f32_bits(2.0)
        a = write_lgb1_u32(self._p("am_a.lgb1"), [(0, 0, 64, 1, [f32_bits(0.5), two, two])])
        b = write_lgb1_u32(self._p("am_b.lgb1"), [(0, 0, 64, 2, [f32_bits(0.5), two, two + 1])])
        for extra in (["--contract", "bitwise"], ["--contract", "ulp", "--max-ulp", "0"], ["--contract", "greedy"]):
            r = run_cli(a, "--compare", b, *extra)
            self.assertEqual(r.returncode, 1)
            rep = json.loads(r.stdout)
            self.assertEqual(rep["argmax_mismatches"], 1)
            self.assertEqual(rep["emitted_token_mismatches"], 1)
            self.assertFalse(rep["contract"]["passed"])

        # Header emitted token disagrees with bit-exact logits: greedy MUST fail; bitwise reports header mismatch explicitly.
        b_bad_hdr = write_lgb1_u32(self._p("am_hdr.lgb1"), [(0, 0, 64, 2, [f32_bits(0.5), two, two])])
        r_hdr_g = run_cli(a, "--compare", b_bad_hdr, "--contract", "greedy")
        self.assertEqual(r_hdr_g.returncode, 1)
        rep_hg = json.loads(r_hdr_g.stdout)
        self.assertEqual(rep_hg["header_argmax_mismatches"], 1)
        r_hdr_b = run_cli(a, "--compare", b_bad_hdr, "--contract", "bitwise")
        self.assertEqual(r_hdr_b.returncode, 0)
        rep_hb = json.loads(r_hdr_b.stdout)
        self.assertEqual(rep_hb["header_argmax_mismatches"], 1)
        self.assertEqual(rep_hb["emitted_token_mismatches"], 1)

    def test_control5_nonfinite_rejected_exit2(self):
        good = write_lgb1_u32(self._p("nf_good.lgb1"), [(0, 0, 64, 0, [f32_bits(1.0), f32_bits(0.0)])])
        for name, word in (("qnan", 0x7fc00000), ("snan", 0x7f800001), ("nqnan", 0xffc00000), ("pinf", 0x7f800000), ("ninf", 0xff800000)):
            bad = write_lgb1_u32(self._p(f"nf_{name}.lgb1"), [(0, 0, 64, 0, [word, f32_bits(0.0)])])
            for contract in ("bitwise", "ulp", "greedy"):
                self.assertEqual(run_cli(good, "--compare", bad, "--contract", contract).returncode, 2)
                # Paired NaN == NaN or Inf == Inf must NEVER pass!
                self.assertEqual(run_cli(bad, "--compare", bad, "--contract", contract).returncode, 2)

    def test_control6_truncated_and_corrupt_rejected_exit2(self):
        good = write_lgb1_u32(self._p("tr_good.lgb1"), [(0, 0, 64, 0, [f32_bits(1.0), f32_bits(0.0)])])
        with open(good, "rb") as fh:
            raw = fh.read()
        for name, blob in (
            ("trunc_hdr", raw[:10]),
            ("trunc_payload", raw[:-4]),
            ("trailing_junk", raw + b"\xde\xad\xbe"),
            ("foreign_magic", b"NOPE" + raw[4:]),
        ):
            p = self._p(f"tr_{name}.lgb1")
            with open(p, "wb") as f:
                f.write(blob)
            self.assertEqual(run_cli(good, "--compare", p, "--contract", "bitwise").returncode, 2)

    def test_control7_position_vocab_negative_and_format_mismatch_exit2(self):
        a_lgb = write_lgb1_u32(self._p("m_a.lgb1"), [(0, 0, 64, 0, [f32_bits(2.0), f32_bits(1.0)])])
        b_pos = write_lgb1_u32(self._p("m_pos.lgb1"), [(0, 0, 65, 0, [f32_bits(2.0), f32_bits(1.0)])])
        b_voc = write_lgb1_u32(self._p("m_voc.lgb1"), [(0, 0, 64, 0, [f32_bits(2.0), f32_bits(1.0), f32_bits(0.0)])])
        a_logs = write_logs_u32(self._p("m_a.logs"), [(0, 1, 2, 64, [f32_bits(2.0), f32_bits(1.0)])])
        b_neg_logs = write_logs_u32(self._p("m_neg.logs"), [(0, 1, 2, -1, [f32_bits(2.0), f32_bits(1.0)])])
        self.assertEqual(run_cli(a_lgb, "--compare", b_pos).returncode, 2)
        self.assertEqual(run_cli(a_lgb, "--compare", b_voc).returncode, 2)
        self.assertEqual(run_cli(a_lgb, "--compare", a_logs).returncode, 2)
        self.assertEqual(run_cli(a_logs, "--compare", b_neg_logs).returncode, 2)
        # Contradictory loosening flags on bitwise rejected fail-closed.
        self.assertEqual(run_cli(a_lgb, "--compare", a_lgb, "--contract", "bitwise", "--max-ulp", "1").returncode, 2)

    def test_control8_duplicate_missing_and_reordered_slots(self):
        w0 = [f32_bits(3.0), f32_bits(1.0)]
        w1 = [f32_bits(0.5), f32_bits(4.0)]
        a = write_lgb1_u32(self._p("s_a.lgb1"), [(0, 0, 64, 0, w0), (1, 0, 64, 1, w1)])
        b_reord = write_lgb1_u32(self._p("s_reord.lgb1"), [(1, 0, 64, 1, w1), (0, 0, 64, 0, w0)])
        b_dup = write_lgb1_u32(self._p("s_dup.lgb1"), [(0, 0, 64, 0, w0), (0, 0, 64, 0, w0)])
        b_miss = write_lgb1_u32(self._p("s_miss.lgb1"), [(0, 0, 64, 0, w0)])

        r_ok = run_cli(a, "--compare", b_reord, "--contract", "bitwise")
        self.assertEqual(r_ok.returncode, 0)
        self.assertTrue(json.loads(r_ok.stdout)["bit_exact"])
        self.assertEqual(run_cli(a, "--compare", b_dup).returncode, 2)
        self.assertEqual(run_cli(a, "--compare", b_miss).returncode, 2)

    def test_subnormal_and_numpy_vs_pure_python_exact_parity(self):
        x_words = [0x00000000, 0x80000001, 0x007fffff, 0x80000000, f32_bits(3.0), f32_bits(3.0)]
        y_words = [0x80000000, 0x00000001, 0x00800000, 0x00000001, f32_bits(3.0), f32_bits(3.0) + 1]
        x = array.array("f", struct.unpack(f"<{len(x_words)}f", struct.pack(f"<{len(x_words)}I", *x_words)))
        y = array.array("f", struct.unpack(f"<{len(y_words)}f", struct.pack(f"<{len(y_words)}I", *y_words)))
        py_res = logits_dump._compare_row_py(x, y, 1e-6, "subnormal")
        # max_ulp is 2 (from -0x80000001 vs +0x00000001); signed_zero is 1 (+0.0 vs -0.0)
        self.assertEqual(py_res[1], 1)
        self.assertEqual(py_res[2], 2)
        if logits_dump._np is not None:
            np_res = logits_dump._compare_row_np(x, y, 1e-6, "subnormal")
            self.assertEqual(py_res, np_res)
        # Also verify compare() yields identical JSON with _np temporarily disabled.
        a = write_lgb1_u32(self._p("np_a.lgb1"), [(0, 0, 64, 4, x_words)])
        b = write_lgb1_u32(self._p("np_b.lgb1"), [(0, 0, 64, 5, y_words)])
        rep_auto = logits_dump.compare(a, b)
        saved_np = logits_dump._np
        try:
            logits_dump._np = None
            rep_py = logits_dump.compare(a, b)
        finally:
            logits_dump._np = saved_np
        self.assertEqual(rep_auto, rep_py)


if __name__ == "__main__":
    unittest.main()
