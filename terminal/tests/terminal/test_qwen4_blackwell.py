"""Blackwell cards (sm_100 / 103 / 110 / 120 / 121) run Qwen4-35B-A3B on the CUDA 13 engine only: a CUDA 12.8 build measured 28 tok/s on an RTX 5090 against 249 on CUDA 13.
The engine-pick table says it, and the q4_lite shape engine's package choice never gives such a card the CUDA 12 package (the Strata engine's own choice is untouched).

    python -m pytest tests/terminal/test_qwen4_blackwell.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import qwen4_fit as Q  # noqa: E402
from strata_control import shape_engine as SE  # noqa: E402


class EnginePick(unittest.TestCase):
    def test_blackwell_is_cuda_13_and_never_cuda_12(self):
        for cc in (100, 103, 110, 120, 121):
            row = Q.engine_pick("cuda", cc)
            self.assertEqual(row["cuda"], 13, cc)
            self.assertIs(row.get("cuda12_allowed"), False, cc)
            self.assertEqual(Q.cuda_toolkit(cc), 13, cc)
        self.assertEqual((Q.cuda_toolkit(120), Q.cuda_toolkit(121)), (13, 13))           # compute capability 12.0 (RTX 50) and 12.1 (DGX Spark)

    def test_no_row_with_an_arch_of_100_or_more_says_cuda_12(self):
        for row in Q.ENGINE_PICK:
            if row["backend"] == "cuda" and any(a >= 100 for a in row.get("arch", ())):
                self.assertEqual(row["cuda"], 13, row["key"])
                self.assertFalse(row.get("cuda12_allowed", True), row["key"])

    def test_the_older_cards_keep_their_cuda_12_rows(self):
        self.assertEqual((Q.cuda_toolkit(61), Q.cuda_toolkit(70)), (12, 12))              # Pascal and Volta: CUDA 13 has no code for them
        self.assertEqual((Q.cuda_toolkit(75), Q.cuda_toolkit(86), Q.cuda_toolkit(89)), (13, 13, 13))


class ShapeChoice(unittest.TestCase):
    def feed(self):
        pkgs = [SimpleNamespace(shape="q4_lite", backend="cuda", variant="cuda12"), SimpleNamespace(shape="q4_lite", backend="cuda", variant="cuda13"),
                SimpleNamespace(shape="q4_mid", backend="cuda", variant="cuda12")]
        return SimpleNamespace(shape_engines=pkgs)

    def pick(self, feed, shape, archs):
        seen = {}

        def fake(packages, hardware):
            seen["variants"] = [p.variant for p in packages]
            return packages[0], []
        with mock.patch("strata_control.feed.select_engine", side_effect=fake):
            return SE.choose(feed, shape, {"backend": "cuda", "cuda_archs": archs}), seen

    def test_blackwell_never_gets_the_cuda_12_package_of_q4_lite(self):
        (pkg, _), seen = self.pick(self.feed(), "q4_lite", ["sm_120"])
        self.assertEqual(seen["variants"], ["cuda13"])
        self.assertEqual(pkg.variant, "cuda13")

    def test_an_older_card_still_sees_both(self):
        _, seen = self.pick(self.feed(), "q4_lite", ["sm_89"])
        self.assertEqual(seen["variants"], ["cuda12", "cuda13"])

    def test_only_cuda_12_in_the_feed_gives_the_driver_sentence_not_the_slow_engine(self):
        feed = SimpleNamespace(shape_engines=[SimpleNamespace(shape="q4_lite", backend="cuda", variant="cuda12")])
        (pkg, reasons), seen = self.pick(feed, "q4_lite", ["sm_120"])
        self.assertIsNone(pkg)
        self.assertEqual(reasons, [SE.BLACKWELL_CUDA12_REASON])
        self.assertIn("update the NVIDIA driver", reasons[0])
        self.assertEqual(seen, {})                                                       # select_engine was not even asked

    def test_other_shapes_are_untouched(self):
        _, seen = self.pick(self.feed(), "q4_mid", ["sm_120"])
        self.assertEqual(seen["variants"], ["cuda12"])

    def test_the_card_test(self):
        self.assertTrue(SE.blackwell_card({"cuda_archs": ["sm_89", "sm_121"]}))
        self.assertFalse(SE.blackwell_card({"cuda_archs": ["sm_89", "sm_90"]}))
        self.assertFalse(SE.blackwell_card({}))


if __name__ == "__main__":
    unittest.main()
