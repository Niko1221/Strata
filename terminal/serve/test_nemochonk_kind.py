"""NemoChonk through serve (serve/nemochonk_kind.py): the engine program is the one Strata engine (`strata.exe`), so
it is recognised by the model's arch (an old `strata-nemochonk` build by its name), its start is the config's own
arguments (none of the Flash-Next flags), and a request for logprobs or a logit bias is refused with a 400 instead
of being silently ignored.  Another model's config goes through the unchanged path.

    python -m pytest serve/test_nemochonk_kind.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import nemochonk_kind as K  # noqa: E402


class _Engine:
    def __init__(self, nemochonk: bool):
        self.nemochonk_engine = nemochonk


class KindTest(unittest.TestCase):
    def test_recognised_by_arch_or_program_never_by_another(self):
        self.assertTrue(K.is_nemochonk({"arch": "nemochonk", "exe": r"H:\Strata\components\engine\strata.exe"}))
        self.assertTrue(K.is_nemochonk({"exe": r"H:\Strata\nemochonk-build\strata-nemochonk.exe"}))   # an old dedicated build
        self.assertTrue(K.is_nemochonk({"exe": "component:strata-nemochonk"}))
        self.assertTrue(K.is_nemochonk_exe("strata.exe", arch="nemochonk"))     # the one engine, for a nemochonk model
        self.assertFalse(K.is_nemochonk_exe("strata.exe"))                       # the one engine alone says nothing
        self.assertTrue(K.is_nemochonk_exe("strata-nemochonk"))
        self.assertFalse(K.is_nemochonk({"arch": "qwen4exp", "exe": r"H:\Strata\components\engine\strata.exe"}))
        self.assertFalse(K.is_nemochonk(None))

    def test_engine_args_are_the_configs_own(self):
        cfg = {"args": ["--model", "m.gguf", "--ctx", "4096"]}
        self.assertEqual(K.engine_args(cfg), ["--model", "m.gguf", "--ctx", "4096"])
        self.assertEqual(K.engine_args({**cfg, "user_args": ["--ctx", "8192"]}),
                         ["--model", "m.gguf", "--ctx", "8192"])

    def test_model_path_is_the_model_argument(self):
        self.assertEqual(str(K.model_path({"args": ["--model", "m.gguf"]})), "m.gguf")
        self.assertIsNone(K.model_path({"args": ["--other"]}))

    def test_logprobs_and_logit_bias_are_refused(self):
        with self.assertRaises(ValueError) as e:
            K.refuse(_Engine(True), {"logprobs": True})
        self.assertIn("logprobs", str(e.exception))
        with self.assertRaises(ValueError) as e:
            K.refuse(_Engine(True), {"logit_bias": {"1": 2.0}})
        self.assertIn("logit_bias", str(e.exception))
        K.refuse(_Engine(False), {"logprobs": True, "logit_bias": {"1": 2.0}})   # another engine: untouched
        K.refuse(_Engine(True), {"temperature": 0.2})                           # a plain request: untouched


if __name__ == "__main__":
    unittest.main()
