"""Muse Glimmer run configs as serve sees them (serve/muse_kind.py): detection by arch, program name or model path, the model path, and the tagged tokens that stay text.
No engine, no server."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

from serve import muse_kind as K


class DetectTest(unittest.TestCase):
    def test_arch(self):
        self.assertTrue(K.is_muse({"arch": "muse-glimmer"}))

    def test_reference_program(self):
        self.assertTrue(K.is_muse({"exe": K.REFERENCE}))

    def test_program_name(self):
        self.assertTrue(K.is_muse({"exe": "/opt/strata-muse"}))
        self.assertTrue(K.is_muse({"exe": r"C:\engines\Strata-Muse.exe"}))
        self.assertTrue(K.is_muse_exe("build/strata-muse.bin"))
        self.assertFalse(K.is_muse_exe("build/strata-muse-ref"))

    def test_other_engines(self):
        self.assertFalse(K.is_muse(None))
        self.assertFalse(K.is_muse({}))
        self.assertFalse(K.is_muse({"arch": "qwen3.5", "exe": "/opt/strata-qwen4"}))
        self.assertFalse(K.is_muse({"exe": "/opt/maya"}))


class ModelPathTest(unittest.TestCase):
    def test_model_path(self):
        cfg = {"args": ["--tier-hot", "52", "--model", "/m/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf"]}
        self.assertEqual(K.model_path(cfg), Path("/m/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf"))
        self.assertEqual(K.model_path({"args": ["--native", "/m/x.gguf"]}), Path("/m/x.gguf"))
        self.assertIsNone(K.model_path({"args": ["--model"]}))
        self.assertIsNone(K.model_path({}))

    def test_model_path_detection(self):
        self.assertTrue(K.is_muse_model_path("/m/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf"))
        self.assertTrue(K.is_muse_model_path(r"C:\models\Muse-Glimmer.gguf"))
        self.assertFalse(K.is_muse_model_path("/m/Qwen4.gguf"))
        self.assertFalse(K.is_muse_model_path("/m/muse-notes.txt"))


class FakeTokenizer:
    def __init__(self):
        self.tokens = ["<|eot|>", "<|start|>", "a", "<|message|>"]
        self.token_types = [3, 3, 1, 4]

    def encode(self, text, parse_special=False):
        return {"<|eot|>": [200008], "<|end_of_text|>": [200001]}.get(text, [])


class TokenTest(unittest.TestCase):
    def test_end_ids(self):
        self.assertEqual(K.end_ids(FakeTokenizer()), {200008, 200001})


class RefuseTest(unittest.TestCase):
    def test_logprobs_and_logit_bias_are_refused(self):
        engine = type("E", (), {"muse_engine": True})()
        for req in ({"logprobs": True}, {"logprobs": True, "top_logprobs": 2}, {"logit_bias": {"1": 2}}):
            with self.assertRaises(ValueError, msg=req):
                K.refuse(engine, req)
        K.refuse(engine, {"logprobs": False, "logit_bias": {}})
        K.refuse(type("E", (), {"muse_engine": False})(), {"logprobs": True})


class UnifiedBinaryTest(unittest.TestCase):
    def test_generic_strata_exe_is_kept_for_muse_models(self):
        # the unified strata binary runs Muse Glimmer in-process: arch is filled in, exe is not rewritten to a component
        from serve import server
        for exe in ("/opt/strata-muse", "strata", "/opt/strata", "component:strata-engine"):
            cfg = {"exe": exe, "args": ["--model", "/models/muse-glimmer-1.5-30b.gguf"]}
            server._autocorrect_shape_config(cfg)
            self.assertEqual(cfg["arch"], K.ARCH)
            self.assertEqual(cfg["exe"], exe)


if __name__ == "__main__":
    unittest.main()
