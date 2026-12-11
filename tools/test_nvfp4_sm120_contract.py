"""Contract audit for the Blackwell sm_120 NVFP4 grouped decode bridge (PR #9314 follow-up).

Source-only, no GPU, no build. Guards the three failure modes the 2026-12 measurement pass
found live on RTX 5090 (see the audit receipts):

  1. Silent escalation: mode 2 (Hot/Cold W4A4) without allow_hot_cold must refuse and let the
     caller run the lossless W4A8 path, never fall through to full W4A4 (which changed output
     numerics on 96/288 live grouped calls with no warning).
  2. Threshold consistency: the mxf4nvf4 tiles only win from cnt ~13 up (cnt 5..8 measured at
     0.63x..0.75x of W4A8), so kTcHotMinCnt, the max_tiles divisor and the cold W4A8 fallback
     HOT_THRESH template argument in iq_kernels.cu must stay one consistent split.
  3. input_scale guard: numeric aliases "2"/"3" must go through the <stem>.input_scale check;
     only the explicit *_force aliases and set_override() bypass it.

    python -m unittest tools.test_nvfp4_sm120_contract
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CU = ROOT / "engine/src/kernels/cuda/nvfp4_decode_sm120.cu"
IQ = ROOT / "engine/src/kernels/cuda/iq_kernels.cu"
HPP = ROOT / "engine/include/strata/kernels/nvfp4_decode_sm120.hpp"
TEST = ROOT / "engine/tests/cuda/nvfp4_decode_sm120_test.cpp"


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def _impl_body(src: str) -> str:
    """The launch_grouped_impl function body, from its signature to the namespace close."""
    start = src.index("bool launch_grouped_impl(")
    end = src.index("}  // namespace", start)
    return src[start:end]


class NoSilentEscalation(unittest.TestCase):
    def test_mode2_refuses_without_hot_cold(self):
        body = _impl_body(_read(CU))
        self.assertIn("if (mode == 2 && !hot_only) {", body)
        # The refusal must come before the min_cnt choice and before any tc kernel launch.
        refuse = body.index("if (mode == 2 && !hot_only) {")
        self.assertLess(refuse, body.index("nvfp4_tc_build_tiles_kernel<<<"))
        self.assertLess(refuse, body.index("min_cnt = hot_only"))
        # And it must return false (caller falls back to the lossless W4A8 path).
        window = body[refuse:refuse + 600]
        self.assertIn("return false;", window)


class ThresholdConsistency(unittest.TestCase):
    def test_header_defines_split(self):
        hpp = _read(HPP)
        m = re.search(r"kTcHotMinCnt\s*=\s*(\d+);", hpp)
        self.assertIsNotNone(m, "kTcHotMinCnt must be defined in the header")
        self.assertEqual(int(m.group(1)), 13, "measured crossover is cnt* ~13; do not lower without new measurements")
        self.assertIn("kTcHotMaxCnt = kTcHotMinCnt - 1", hpp)

    def test_impl_uses_header_constant(self):
        body = _impl_body(_read(CU))
        self.assertIn("min_cnt = hot_only ? kTcHotMinCnt : 1", body)
        self.assertIn("cap_entries / kTcMaxTilesDiv", body)
        self.assertNotIn("cap_entries / 5", body)

    def test_tile_budget_is_a_provable_bound(self):
        """The builder drops tiles past max_tiles silently, so the budget must bound the real
        tile count: sum over hot groups of ceil(cnt/kTcBN) must fit in cap_entries / div.
        Per group: ceil(cnt/kTcBN) <= floor(cnt/div) for all cnt >= kTcHotMinCnt implies it
        (cold entries only enlarge the budget, and sum of floors <= floor of sum)."""
        cu = _read(CU)
        hpp = _read(HPP)
        bn = int(re.search(r"constexpr int kTcBN\s*=\s*(\d+);", cu).group(1))
        min_cnt = int(re.search(r"kTcHotMinCnt\s*=\s*(\d+);", hpp).group(1))
        div = int(re.search(r"kTcMaxTilesDiv\s*=\s*(\d+);", hpp).group(1))
        for cnt in range(min_cnt, 65537):
            tiles = (cnt + bn - 1) // bn
            self.assertLessEqual(
                tiles, cnt // div,
                f"tile budget invariant broken: cnt={cnt} needs {tiles} tiles but "
                f"budget floor({cnt}/{div})={cnt // div}; raise kTcMaxTilesDiv safety "
                f"or re-derive the bound before changing kTcHotMinCnt or kTcBN")

    def test_cold_fallback_threshold_matches(self):
        iq = _read(IQ)
        # The four nvfp4 cold-fallback launches (gu_fused x2, down_lds x2) must pass
        # kTcHotMaxCnt as the HOT_THRESH template argument, never a bare literal.
        launches = re.findall(r"native_(?:gu_fused|down_lds)_kernel<40, 256, true, \w+, false, ([^>]+)>", iq)
        self.assertEqual(len(launches), 4, "expected 4 nvfp4 cold-fallback launches")
        for arg in launches:
            self.assertEqual(arg.strip(), "strata::kernels::kTcHotMaxCnt")


class BridgeEntryGuard(unittest.TestCase):
    def test_bridge_requires_cap_entries_over_10_for_all_modes(self):
        """The bridge entry must gate on cap_entries > 10 for every mode. An nsys graph trace
        showed the old `|| mode() == 3` bypass ran T=1 decode (cap_entries = 8) through mxf4nvf4
        tiles at cnt=1 (0.49x of W4A8), which was ~98% of the measured sequential
        B=1 draft-off regression (-7.3%)."""
        iq = _read(IQ)
        self.assertIn("(cap_entries > 10) && nvfp4_decode_sm120_available()", iq)
        self.assertNotIn("nvfp4_decode_sm120_mode() == 3", iq)


class InputScaleGuard(unittest.TestCase):
    def test_numeric_aliases_are_checked(self):
        cu = _read(CU)
        for alias in ("2", "3"):
            pat = re.compile(r'std::strcmp\(v, "%s"\) == 0\)\s*\{\s*c\.raw_mode = \d;\s*c\.check_in_scale = true;' % alias)
            self.assertIsNotNone(pat.search(cu), f'alias "{alias}" must set check_in_scale = true')

    def test_force_aliases_bypass(self):
        cu = _read(CU)
        for alias in ("w4a4_force", "w4a4_all_force"):
            pat = re.compile(r'std::strcmp\(v, "%s"\) == 0\)\s*\{\s*c\.raw_mode = \d;\s*\}' % alias)
            m = pat.search(cu)
            self.assertIsNotNone(m, f'alias "{alias}" must keep the explicit bypass')
            self.assertNotIn("check_in_scale", m.group(0))


class TestOracleMatchesSplit(unittest.TestCase):
    def test_test_uses_header_constant(self):
        src = _read(TEST)
        self.assertIn("kTcHotMinCnt", src)
        self.assertIn("kTcHotMaxCnt", src)
        self.assertNotIn("(cnt >= 5)", src)

    def test_legacy_refusal_is_tested(self):
        src = _read(TEST)
        self.assertIn("must refuse mode 2 without allow_hot_cold", src)


if __name__ == "__main__":
    unittest.main()
