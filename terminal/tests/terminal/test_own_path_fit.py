"""Qwen3.6-35B-A3B's context against the card's memory (GitHub #5715, strata_control/own_path_fit.py): the per-token figure the engine really
allocates and the formula's inputs where setup, the start and the app read them.  What the rule says about the field logs it was derived from is tested
in terminal/crates/strata-fit (own_path.rs), where it is."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import setup
from strata_control import fit_rules
from strata_control import own_path_fit as F

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT.parent / "engine" / "src" / "qwen35" / "q36_engine.cu"
Q4 = F.inputs("qwen3.6-35b-a3b", "UD-Q4_K_XL")
Q6 = F.inputs("qwen3.6-35b-a3b", "UD-Q6_K_XL")
FIGURES = fit_rules.FIGURES["own_path"]


class PerToken(unittest.TestCase):
    def test_one_session_takes_its_fp32_cache_and_the_shared_fp16_copy(self):
        fam = setup.OWN_PATH_FAMILIES["qwen36"]
        self.assertEqual(fam["kv_bytes_per_token"], 45056)                 # a session's (a parallel slot's) K / V: unchanged
        self.assertEqual(FIGURES["bytes_per_token"], fam["kv_bytes_per_token"] + 2048)
        self.assertEqual(FIGURES["bytes_per_token"], 47104)
        self.assertAlmostEqual(32768 * FIGURES["bytes_per_token"] / 2 ** 30, 1.4375)

    def test_the_figure_follows_the_engines_allocations(self):
        src = ENGINE.read_text(encoding="utf-8")
        # the session's K and V per attention layer and for the MTP block (4 calls at kvn = n_head_kv x ctx x head_dim elements)
        self.assertIn("const size_t kvn = (size_t) g.n_head_kv * ctx * g.head_dim;", src)
        self.assertEqual(len(re.findall(r"ss\.[kv]c\.push_back\(kv_alloc\(kvn, \(size_t\) g\.head_dim\)\)", src)), 4)
        # one fp16 copy of K and V at the full context
        self.assertEqual(len(re.findall(r"[kv]16 = dalloc_t<__half>\(\(size_t\) g\.n_head_kv \* ctx \* g\.head_dim\)", src)), 2)

    def test_inputs_for_the_sizes_and_nothing_for_other_models(self):
        self.assertEqual(Q4, {"bytes_per_token": 47104, "fixed_gb": round(8.55 + 1256 / 1024 + 0.07e9 / 2 ** 30, 4)})
        self.assertEqual(F.inputs("qwen3.6-35b-a3b", "Q8_0"), Q6)
        self.assertIsNone(F.inputs("qwen3.6-35b-a3b", "UD-Q2_K"))
        self.assertIsNone(F.inputs("some-feed-model", "UD-Q4_K_XL"))
        self.assertEqual(F.from_model_name("qwen3.6-35b-a3b-ud-q4_k_xl"), Q4)
        self.assertEqual(F.from_model_name("qwen3.6-35b-a3b-q8_0"), Q6)
        self.assertIsNone(F.from_model_name("qwen3.8-flash-next-iq3_s"))
        self.assertIsNone(F.from_model_name(None))
        for name in ("qwen36",):
            self.assertEqual(setup.OWN_PATH_FAMILIES[name]["name"], F.FAMILY_NAME)
            self.assertEqual(sorted(setup.OWN_PATH_FAMILIES[name]["models"]), sorted(size["model"] for size in FIGURES["families"][0]["sizes"]))


if __name__ == "__main__":
    unittest.main()
