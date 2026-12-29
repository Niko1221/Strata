"""Non-mocked `strata launch` plan/shape/download regression test across every shipped family.

Guards against stale local-only short-circuits (Hy4.1-Flash), `FILES` vs `ALL_FILES` KeyErrors
(Mistral 5 Nano GSQ-RCO GGUFs), missing `model_shape()` mappings (DeepSeek-V4.1), and private/R2
URL leaks in `terminal/data/*-sources.json`.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from strata_cli.launch import cmd as C, runner as R
from strata_cli.launch.catalog import Catalog
from tests.terminal.launch_support import HW_12, Home

TERMINAL_ROOT = Path(__file__).resolve().parents[2]


class AllFamiliesLaunchDownloadTest(unittest.TestCase):
    def test_no_private_or_r2_urls_in_sources_json(self):
        for p in sorted((TERMINAL_ROOT / "data").glob("*-sources.json")):
            data = json.loads(p.read_text(encoding="utf-8"))

            def walk(obj):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if k in ("base", "url") and isinstance(v, str):
                            low = v.lower()
                            for bad in ("r2.dev", "r2.cloudflarestorage", "instabox", "staging", "private"):
                                self.assertNotIn(bad, low, f"Forbidden URL {v!r} in {p.name}")
                        walk(v)
                elif isinstance(obj, list):
                    for x in obj:
                        walk(x)

            walk(data)

    def test_real_runner_plans_every_shipped_family_and_shorthand(self):
        cases = [
            ("nemochonk", "GSQ-RCO-IQ3_S", "GSQ-RCO-IQ3_S", "nemochonk"),
            ("nemochonk", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_XXS", "nemochonk"),
            ("nemochonk", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ2_S", "nemochonk"),
            ("nemochonk", "GSQ-RCO-IQ2_XS", "GSQ-RCO-IQ2_XS", "nemochonk"),
            ("nemochonk", "GSQ-RCO-IQ2_XXS", "GSQ-RCO-IQ2_XXS", "nemochonk"),
            ("nemochonk", "IQ3_S", "GSQ-RCO-IQ3_S", "nemochonk"),
            ("nemochonk", "IQ2_S", "GSQ-RCO-IQ2_S", "nemochonk"),
            ("nemochonk", "IQ2_XXS", "GSQ-RCO-IQ2_XXS", "nemochonk"),
            ("nemochonk", "Ultra", "Ultra", "nemochonk"),
            ("nemochonk", "Compact", "Compact", "nemochonk"),
            ("hy4-flash", "IQ2_CH", "IQ2_CH", "hy4"),
            ("hy4-flash", "IQ2_AH", "IQ2_AH", "hy4"),
            ("hy4-flash", "Q4_K_M", "Q4_K_M", "hy4"),
            ("deepseek41", "GSQ-RCO-IQ1_S", "GSQ-RCO-IQ1_S", "dsv41"),
            ("qwen4-35b-a3b", "Ultra", "Ultra", "q4_lite"),
            ("qwen4-35b-a3b", "GSQ-RCO-IQ3_S", "GSQ-RCO-IQ3_S", "q4_lite"),
            ("glimmer", "GSQ-RCO-IQ3_S", "GSQ-RCO-IQ3_S", "glimmer"),
            ("inkling-2-mini", "SQ-20", "SQ-20", "inkling2"),
            ("ling-3.2-air", "SQ-96", "SQ-96", "ling32"),
        ]
        ap = argparse.ArgumentParser()
        sp = ap.add_subparsers()
        C.add_parsers(sp)
        with Home(), tempfile.TemporaryDirectory() as td:
            cat = Catalog(src=TERMINAL_ROOT, root=Path(td), hardware=HW_12)
            for fam, raw_mod, want_mod, want_shape in cases:
                with self.subTest(family=fam, model=raw_mod):
                    a = ap.parse_args(["launch", "--family", fam, "--model", raw_mod, "--plan", "--no-tui"])
                    s, _ = C.settings_from_args(a, catalog=cat)
                    s, _ = C.apply_defaults(s, cat)
                    self.assertEqual(s.model, want_mod)
                    r = R.Runner(s, catalog=cat)
                    self.assertEqual(r.model_shape(), want_shape)
                    dl = r.download_plan()
                    self.assertGreater(dl["gb"] or 0, 5.0)
                    sargs = r.setup_args()
                    self.assertIn("--family", sargs)
                    self.assertIn("--model", sargs)
                    p = r.plan()
                    self.assertEqual(p["model"]["family"], fam)
                    self.assertEqual(p["model"]["model"], want_mod)


if __name__ == "__main__":
    unittest.main()
