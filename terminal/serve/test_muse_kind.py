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
        self.assertFalse(K.is_muse_exe("build/strata-muse-ref.exe"))
        self.assertFalse(K.is_muse_exe(r"C:\bin\strata-glimmer-ref.exe"))

    def test_has_flag_matches_generate_cpp_arity_and_double_dash(self):
        self.assertFalse(K._has_flag(["--draft", "--glimmer", "--model", "other.gguf"], "--glimmer"))
        self.assertFalse(K._has_flag(["--image-cache-dir", "--glimmer"], "--glimmer"))
        self.assertFalse(K._has_flag(["--export-tokenizer", "m.gguf", "--glimmer"], "--glimmer"))
        self.assertFalse(K._has_flag(["--model", "x.gguf", "--", "--glimmer"], "--glimmer"))
        self.assertTrue(K._has_flag(["--export-tokenizer", "m.gguf", "out", "--glimmer"], "--glimmer"))
        self.assertTrue(K._has_flag(["--draft", "d.gguf", "--glimmer", "--model", "m.gguf"], "--glimmer"))
        self.assertFalse(K.is_muse({"exe": "strata", "args": ["--draft", "--glimmer", "--model", "other.gguf"]}))
        self.assertFalse(K.is_muse({"exe": "strata", "args": ["--model", "x.gguf", "--", "--glimmer"]}))

    def test_arity_tables_match_generate_cpp(self):
        import re
        gen_cpp = TERMINAL.parent / "engine" / "src" / "program" / "generate.cpp"
        text = gen_cpp.read_text(encoding="utf-8")
        m = re.search(r"static int strata_cli_value_arity\(.*?\n\}\n", text, re.S)
        self.assertIsNotNone(m)
        body = m.group(0)
        two = set(re.findall(r'"(--[^"]+)"', body.split("one_val")[0]))
        one = set(re.findall(r'"(--[^"]+)"', body.split("one_val")[1]))
        self.assertEqual(K._TWO_VALUE_FLAGS, two)
        self.assertEqual(K._ONE_VALUE_FLAGS, one)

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
        self.assertEqual(K.model_path({"args": ["--model=/m/eq1.gguf"]}), Path("/m/eq1.gguf"))
        self.assertEqual(K.model_path({"args": ["--native=/m/eq2.gguf"]}), Path("/m/eq2.gguf"))
        self.assertEqual(K.model_path({"args": ["--native", "a", "--model", "b"]}), Path("b"))
        self.assertEqual(K.model_path({"args": ["--model", "a", "--native", "b"]}), Path("b"))
        self.assertEqual(K.model_path({"args": ["--model", "a", "--", "--model", "b"]}), Path("a"))
        self.assertIsNone(K.model_path({"args": ["--draft", "--model", "foo"]}))
        self.assertIsNone(K.model_path({"args": ["--model"]}))
        self.assertIsNone(K.model_path({"args": ["--model="]}))
        self.assertIsNone(K.model_path({}))

    def test_model_path_detection(self):
        self.assertTrue(K.is_muse_model_path("/m/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf"))
        self.assertTrue(K.is_muse_model_path(r"C:\models\Muse-Glimmer.gguf"))
        self.assertTrue(K.is_muse_model_path("/m/muse_glimmer_q4.gguf"))
        self.assertFalse(K.is_muse_model_path("/m/Museum-Qwen.gguf"))
        self.assertFalse(K.is_muse_model_path("/m/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"))
        self.assertFalse(K.is_muse_model_path("/m/mmproj-Muse-Glimmer-1.5-30B.gguf"))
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
    def test_image_protocol_follows_actual_dispatch(self):
        self.assertTrue(K.uses_muse_reader_cfg("/opt/strata", ["--model", "Muse.gguf"]))
        self.assertTrue(K.uses_muse_reader_cfg("/opt/strata", ["--glimmer", "--model", "Muse.gguf"]))
        self.assertTrue(K.uses_muse_reader_cfg("/opt/strata-muse.exe", []))
        self.assertFalse(K.uses_muse_reader_cfg("C:/bin/strata-glimmer.exe", []))

    def test_blank_muse_exe_resolves_unified_component(self):
        from unittest.mock import patch
        from serve import server
        cfg = {"exe": "", "args": ["--model", "qwen.gguf", "--native=Muse-Glimmer.gguf"]}
        server._autocorrect_shape_config(cfg)
        self.assertEqual(cfg["arch"], K.ARCH)
        self.assertEqual(cfg["exe"], "component:strata-engine")
        with patch("serve.server_parts.http_api._component_exe", return_value="/opt/bin/strata") as resolve:
            resolved = server.with_component_engine(cfg)
        resolve.assert_called_once()
        self.assertEqual(resolve.call_args.args[0], "component:strata-engine")
        self.assertEqual(resolved["exe"], "/opt/bin/strata")
        self.assertTrue(K.uses_muse_reader_cfg(resolved["exe"], resolved["args"]))

    def test_legacy_components_migrate_but_explicit_paths_do_not(self):
        from serve import server
        for old in (K.REFERENCE, "component:strata-glimmer",
                    "component:strata-engine/strata-muse", "component:strata-engine/strata-glimmer"):
            with self.subTest(old=old):
                cfg = {"exe": old, "args": ["--model", "renamed.gguf"]}
                server._autocorrect_shape_config(cfg)
                self.assertEqual(cfg["arch"], K.ARCH)
                self.assertEqual(cfg["exe"], K.UNIFIED_REFERENCE)
                self.assertTrue(K.uses_muse_reader_cfg(cfg["exe"], cfg["args"]))
        cfg = {"exe": "/opt/previous/strata-glimmer", "args": ["--model", "Muse-Glimmer.gguf"]}
        server._autocorrect_shape_config(cfg)
        self.assertEqual(cfg["exe"], "/opt/previous/strata-glimmer")
        self.assertFalse(K.uses_muse_reader_cfg(cfg["exe"], cfg["args"]))

    def test_generic_strata_exe_is_kept_for_muse_models(self):
        # the unified strata binary runs Muse Glimmer in-process: arch is filled in, exe is not rewritten to a component
        from serve import server
        for exe in ("/opt/strata-muse", "strata", "/opt/strata", "component:strata-engine"):
            cfg = {"exe": exe, "args": ["--model", "/models/muse-glimmer-1.5-30b.gguf"]}
            server._autocorrect_shape_config(cfg)
            self.assertEqual(cfg["arch"], K.ARCH)
            self.assertEqual(cfg["exe"], exe)


class ServeParityTest(unittest.TestCase):
    def test_top_k_zero_is_sent_instead_of_falling_back_to_engine_default(self):
        from serve import server
        keys = server.StrataEngine.sampling_keys
        self.assertIn(" top_k=0", keys({"top_k": 0}, muse=True))
        self.assertNotIn("top_k=", keys({}, muse=True))
        self.assertNotIn("top_k=", keys({"top_k": False}, muse=True))

    def test_default_model_name_and_prefix(self):
        from serve import server
        from serve.server_parts import http_api
        self.assertEqual(http_api.default_model_name({"arch": "muse-glimmer"}), "muse-glimmer")
        self.assertTrue(server.Service.is_strata_model_id("muse-glimmer-iq4_xs"))
        self.assertEqual(server.Service._FAMILY_PREFIX.sub("", "muse-glimmer-iq4_xs", count=1), "iq4_xs")

    def test_xhigh_persists_on_reload(self):
        import json
        import tempfile
        from serve.server_parts import http_api
        saved = http_api.clean_shared_defaults({"reasoning_effort": "max"}, muse=True)
        self.assertEqual(saved, {"reasoning_effort": "xhigh"})
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shared.json"
            p.write_text(json.dumps(saved), encoding="utf-8")
            warnings = []
            loaded = http_api.load_shared_settings(p, warn=warnings.append, muse=True)
            self.assertEqual(loaded, {"reasoning_effort": "xhigh"})
            self.assertEqual(warnings, [])

    def test_ui_vision_disabled_strips_mmproj(self):
        from serve.server_parts import http_api
        cfg = {
            "arch": "muse-glimmer",
            "ui_vision_enabled": False,
            "args": ["--model", "Muse-Glimmer.gguf", "--mmproj", "p.gguf", "--max-context", "4096"],
        }
        lines = []
        pol = http_api.vision_policy(cfg, say=lines.append)
        self.assertEqual(pol["args"], ["--model", "Muse-Glimmer.gguf", "--max-context", "4096"])
        self.assertEqual(len(lines), 1)
        self.assertEqual(http_api.strip_vision_flags(["--model", "m.gguf", "--mmproj=p.gguf", "--x", "1"]),
                         ["--model", "m.gguf", "--x", "1"])
        self.assertEqual(K.engine_args(cfg), ["--model", "Muse-Glimmer.gguf", "--max-context", "4096"])

    def test_write_images_cleans_all_temp_files_on_failure_and_cancel(self):
        import threading
        created = []
        def load(src):
            if src == "bad":
                raise ValueError("boom")
            return b"ok"
        orig_mkstemp = __import__("tempfile").mkstemp
        def tracking_mkstemp(**kwargs):
            fd, path = orig_mkstemp(**kwargs)
            created.append(Path(path))
            return fd, path
        import tempfile
        saved = tempfile.mkstemp
        tempfile.mkstemp = tracking_mkstemp
        try:
            with self.assertRaises(ValueError):
                K.write_images(["good", "bad"], load, None)
            self.assertEqual(len(created), 1)
            self.assertFalse(created[0].exists())
            created.clear()
            ev2 = threading.Event()
            def load_flip(src):
                ev2.set()
                return b"ok"
            out = K.write_images(["first", "second"], load_flip, None, cancel=ev2)
            self.assertEqual(out, [])
            self.assertEqual(len(created), 0)
        finally:
            tempfile.mkstemp = saved

    def test_bco_coalesce_disabled_for_muse_engine(self):
        import threading
        from serve import server
        eng = object.__new__(server.StrataEngine)
        eng.muse_engine = True
        eng.slot_cv = threading.Condition()
        eng.arrivals = []
        eng.wait_lens = []
        sent = []
        eng._send = sent.append
        eng._coalesce(threading.Event(), [1] * 128)
        self.assertEqual(sent, [])

    def test_batch_eos_ids_set_for_muse(self):
        from serve import server
        eng = object.__new__(server.StrataEngine)
        eng.muse_engine = True
        eng.hy4_engine = False
        eng.inkling_engine = False
        eng.ling32_engine = False
        eng.nemochonk_engine = False
        eng.info = {}
        tpl = type("T", (), {"source": ""})()
        svc = server.Service(eng, FakeTokenizer(), tpl, model_name="muse-glimmer")
        self.assertIn(200008, eng.batch_eos_ids)
        self.assertIn(200001, eng.batch_eos_ids)
        self.assertEqual(eng.batch_eos_ids, svc.stop_ids)

    def test_muse_sampling_keys_include_penalties_and_unclamped_top_k(self):
        from serve import server
        keys = server.StrataEngine.sampling_keys(
            {"temperature": 0.8, "top_k": 90, "presence_penalty": 1.2,
             "frequency_penalty": 1.0, "repetition_penalty": 1.3},
            muse=True,
        )
        self.assertIn("temperature=0.8", keys)
        self.assertIn("top_k=90", keys)
        self.assertIn("penalty_repeat=1.3", keys)
        self.assertIn("penalty_freq=1.0", keys)
        self.assertIn("penalty_present=1.2", keys)
        self.assertIn("penalty_last_n=64", keys)

    def test_executable_only_muse_config_sets_arch_and_avoids_qwen_defaults(self):
        from serve import server
        from serve.server_parts import http_api
        cfg = {"exe": "strata-glimmer", "args": ["--model", "model.gguf"]}
        server._autocorrect_shape_config(cfg)
        self.assertEqual(cfg.get("arch"), K.ARCH)
        self.assertEqual(http_api.default_model_name(cfg), "muse-glimmer")
        self.assertEqual(http_api.model_card_sampling(cfg["arch"], thinking=False), {})

    def test_write_images_cancels_after_final_load(self):
        import tempfile
        import threading
        created = []
        orig_mkstemp = tempfile.mkstemp
        def tracking_mkstemp(**kwargs):
            fd, path = orig_mkstemp(**kwargs)
            created.append(Path(path))
            return fd, path
        ev = threading.Event()
        def load_sets_cancel(src):
            ev.set()
            return b"ok"
        tempfile.mkstemp = tracking_mkstemp
        try:
            out = K.write_images(["only"], load_sets_cancel, None, cancel=ev)
            self.assertEqual(out, [])
            self.assertEqual(created, [])
            # Also cancel during normalization of a second image after first was written.
            ev2 = threading.Event()
            def norm_sets_cancel(raw):
                if raw == b"second":
                    ev2.set()
                return raw
            out2 = K.write_images([b"first", b"second"], lambda s: s, norm_sets_cancel, cancel=ev2)
            self.assertEqual(out2, [])
            self.assertEqual(len(created), 1)
            self.assertFalse(created[0].exists())
        finally:
            tempfile.mkstemp = orig_mkstemp


if __name__ == "__main__":
    unittest.main()
