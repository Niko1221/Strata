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

    def test_projected_image_protocol(self):
        from serve import server, test_vision_never_blocks_5266
        self.assertTrue(K.uses_muse_reader(K.REFERENCE))
        self.assertTrue(K.uses_muse_reader("/opt/strata-muse"))
        self.assertTrue(K.uses_muse_reader(r"C:\bin\Strata-Muse.exe"))
        self.assertTrue(K.is_muse_exe("strata-glimmer"))
        self.assertTrue(K.is_muse({"exe": "strata", "args": ["--glimmer", "--model", "Muse-Glimmer.gguf"]}))
        self.assertTrue(K.is_muse({"arch": "muse_glimmer"}))
        self.assertFalse(K.is_muse({"exe": "strata", "args": ["--native", "qwen4.gguf"]}))
        self.assertFalse(K.is_muse({"exe": "strata", "args": ["--prompt", "--glimmer"]}))
        for exe in (
            "strata-glimmer", "strata-glimmer.exe", "strata-muse-ref", "strata-muse-ref.exe",
            "strata", "strata.exe", "component:strata-engine",
            "strata-qwen4", "strata-hy4", "strata-inkling", "strata-ling32", "strata-nemochonk",
            None,
        ):
            with self.subTest(exe=exe):
                self.assertFalse(K.uses_muse_reader(exe))
                self.assertIs(server.vision_reader_class({"exe": exe}), server.Vision)
        # Explicit negative controls for unified and non-Muse configs.
        non_muse_cfgs = [
            {"exe": "strata", "args": ["--native", "qwen4"]},
            {"exe": "component:strata-engine", "args": ["--native", "Qwen3.8-Flash-Next.gguf"]},
            {"exe": "strata", "arch": "qwen3.6", "args": ["--native", "Qwen3.6-35B-A3B.gguf"]},
            {"exe": "strata", "arch": "qwen3.5", "args": ["--native", "Qwen3.5.gguf"]},
            {"exe": "strata", "arch": "hy4-flash", "args": ["--native", "Hy4-Flash.gguf"]},
            {"exe": "strata", "arch": "inkling-2-mini", "args": ["--native", "Inkling.gguf"]},
            {"exe": "strata", "arch": "ling-3.2-air", "args": ["--native", "Ling.gguf"]},
            {"exe": "strata", "arch": "nemochonk", "args": ["--native", "NemoChonk.gguf"]},
            test_vision_never_blocks_5266.reporter_config(),
        ]
        for cfg in non_muse_cfgs:
            with self.subTest(cfg=cfg):
                self.assertFalse(K.is_muse(cfg))
                self.assertFalse(K.uses_muse_reader(cfg.get("exe")))
                self.assertIs(server.vision_reader_class(cfg), server.Vision)
                self.assertIsNot(server.vision_reader_class(cfg), server.MuseVision)

    def test_encode_path_escapes_percent_and_spaces(self):
        self.assertEqual(K.encode_path(r"C:\My Pics\100% ok.png"), r"C:\My%20Pics\100%25%20ok.png")
        self.assertEqual(K.encode_path("/tmp/a\rb\nc\td.png"), "/tmp/a%0Db%0Ac%09d.png")
        self.assertEqual(K.encode_path("/tmp/simple.png"), "/tmp/simple.png")

    def test_has_flag_matches_generate_cpp_arity_and_double_dash(self):
        self.assertFalse(K._has_flag(["--draft", "--glimmer", "--model", "other.gguf"], "--glimmer"))
        self.assertFalse(K._has_flag(["--image-cache-dir", "--glimmer"], "--glimmer"))
        self.assertFalse(K._has_flag(["--export-tokenizer", "m.gguf", "--glimmer"], "--glimmer"))
        self.assertFalse(K._has_flag(["--model", "x.gguf", "--", "--glimmer"], "--glimmer"))
        self.assertTrue(K._has_flag(["--export-tokenizer", "m.gguf", "out", "--glimmer"], "--glimmer"))
        self.assertTrue(K._has_flag(["--draft", "d.gguf", "--glimmer", "--model", "m.gguf"], "--glimmer"))
        self.assertFalse(K.is_muse({"exe": "strata", "args": ["--draft", "--glimmer", "--model", "other.gguf"]}))
        self.assertFalse(K.is_muse({"exe": "strata", "args": ["--model", "x.gguf", "--", "--glimmer"]}))

    def test_autocorrect_preserves_unified_glimmer_exe(self):
        from serve import server
        for exe, args in (
            ("/opt/bin/strata", ["--glimmer", "--model", "muse-glimmer.gguf"]),
            ("/opt/bin/strata", ["--model", "muse-glimmer.gguf"]),
            ("component:strata-engine", ["--model", "muse-glimmer.gguf"]),
            ("strata-engine.exe", ["--native=muse-glimmer.gguf"]),
        ):
            with self.subTest(exe=exe, args=args):
                cfg = {"exe": exe, "args": list(args)}
                server._autocorrect_shape_config(cfg)
                self.assertEqual(cfg["arch"], K.ARCH)
                self.assertEqual(cfg["exe"], exe)
                self.assertFalse(K.uses_muse_reader(cfg["exe"]))
                self.assertIs(server.vision_reader_class(cfg), server.Vision)
        # Empty exe defaults to REFERENCE; explicit legacy component:strata-muse stays MuseVision.
        cfg_empty = {"exe": "", "args": ["--model", "muse-glimmer.gguf"]}
        server._autocorrect_shape_config(cfg_empty)
        self.assertEqual(cfg_empty["arch"], K.ARCH)
        self.assertEqual(cfg_empty["exe"], K.REFERENCE)
        cfg_legacy = {"exe": "component:strata-muse", "args": ["--model", "muse-glimmer.gguf"]}
        server._autocorrect_shape_config(cfg_legacy)
        self.assertEqual(cfg_legacy["arch"], K.ARCH)
        self.assertEqual(cfg_legacy["exe"], "component:strata-muse")
        self.assertTrue(K.uses_muse_reader(cfg_legacy["exe"]))
        self.assertIs(server.vision_reader_class(cfg_legacy), server.MuseVision)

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

    def test_write_images_suffix_matches_magic_bytes(self):
        import os
        samples = [
            (b"BM\x36\x00\x00\x00fakebmp", ".bmp"),
            (b"\xff\xd8\xff\xe0fakejpg", ".jpg"),
            (b"\x89PNG\r\n\x1a\nfakepng", ".png"),
        ]
        paths = K.write_images([s for s, _ in samples], lambda x: x, None)
        try:
            self.assertEqual([Path(p).suffix for p in paths], [ext for _, ext in samples])
        finally:
            for p in paths:
                try:
                    os.unlink(p)
                except OSError:
                    pass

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


class ServeParityTest(unittest.TestCase):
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
            from serve.server_parts.engines import ClientGone
            with self.assertRaises(ClientGone):
                K.write_images(["first", "second"], load_flip, None, cancel=ev2)
            self.assertEqual(len(created), 0)
        finally:
            tempfile.mkstemp = saved

    def test_bco_coalesce_disabled_for_muse_engine(self):
        import threading
        import time
        from serve import server
        orig_co, orig_min, orig_wait = server.COALESCE_PREFILL, server.COALESCE_MIN_REQS, server.COALESCE_WAIT_MS
        server.COALESCE_PREFILL = 4
        server.COALESCE_MIN_REQS = 2
        server.COALESCE_WAIT_MS = 0
        try:
            def run_case(muse_flag: bool) -> list[str]:
                eng = object.__new__(server.StrataEngine)
                eng.muse_engine = muse_flag
                eng.batch = 2
                eng.slot_cv = threading.Condition()
                eng.slot_busy = [True, False]
                eng.slot_claims = {0}
                eng.slot_held = [[], []]
                eng.slot_live = [{}, {}]
                follower = threading.Event()
                follower_prompt = [2] * 64
                eng.arrivals = [time.monotonic(), time.monotonic()]
                eng.wait_lens = [(len(follower_prompt), time.monotonic(), True, follower_prompt, follower)]
                eng.pick_slot = lambda prompt: 1
                sent = []
                eng._send = sent.append
                eng._coalesce(threading.Event(), [1] * 128)
                return sent

            self.assertEqual(run_case(True), [])
            non_muse_sent = run_case(False)
            self.assertEqual(len(non_muse_sent), 1)
            self.assertTrue(non_muse_sent[0].startswith("BCO 1 "))
        finally:
            server.COALESCE_PREFILL, server.COALESCE_MIN_REQS, server.COALESCE_WAIT_MS = orig_co, orig_min, orig_wait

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
             "frequency_penalty": 1.0, "repetition_penalty": 1.3,
             "strata_hy4_images": ["/tmp/my dir/100%.png"]},
            muse=True,
        )
        self.assertIn("temperature=0.8", keys)
        self.assertIn("top_k=90", keys)
        self.assertIn("penalty_repeat=1.3", keys)
        self.assertIn("penalty_freq=1.0", keys)
        self.assertIn("penalty_present=1.2", keys)
        self.assertIn("penalty_last_n=64", keys)
        self.assertIn("image=/tmp/my%20dir/100%25.png", keys)
        for bad_seed in (True, False, 0):
            with self.subTest(bad_seed=bad_seed):
                self.assertNotIn("seed=", server.StrataEngine.sampling_keys({"seed": bad_seed}, muse=True))
        neg_seed = server.StrataEngine.sampling_keys({"seed": -1}, muse=True)
        self.assertIn("seed=", neg_seed)
        val = int(neg_seed.split("seed=", 1)[1].split()[0])
        self.assertGreater(val, 0)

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
            from serve.server_parts.engines import ClientGone
            with self.assertRaises(ClientGone):
                K.write_images(["only"], load_sets_cancel, None, cancel=ev)
            self.assertEqual(created, [])
            # Also cancel during normalization of a second image after first was written.
            ev2 = threading.Event()
            def norm_sets_cancel(raw):
                if raw == b"second":
                    ev2.set()
                return raw
            with self.assertRaises(ClientGone):
                K.write_images([b"first", b"second"], lambda s: s, norm_sets_cancel, cancel=ev2)
            self.assertEqual(len(created), 1)
            self.assertFalse(created[0].exists())
        finally:
            tempfile.mkstemp = orig_mkstemp


    def test_has_vision_respects_explicit_images_zero_and_missing_muse_attr(self):
        import types
        from serve import server
        eng_zero = types.SimpleNamespace(info={"images": 0})
        svc_zero = types.SimpleNamespace(vision=object(), engine=eng_zero, hy4=False, inkling=False, ling32=False)
        self.assertFalse(server.Service.has_vision(svc_zero))
        eng_zero_str = types.SimpleNamespace(info={"images": "0"})
        svc_zero_str = types.SimpleNamespace(vision=object(), engine=eng_zero_str, hy4=False, inkling=False, ling32=False)
        self.assertFalse(server.Service.has_vision(svc_zero_str))
        eng_one = types.SimpleNamespace(info={"images": 1})
        svc_no_muse = types.SimpleNamespace(vision=None, engine=eng_one, hy4=False, inkling=False, ling32=False)
        self.assertFalse(server.Service.has_vision(svc_no_muse))
        svc_muse = types.SimpleNamespace(vision=None, engine=eng_one, hy4=False, inkling=False, ling32=False, muse=True)
        self.assertTrue(server.Service.has_vision(svc_muse))


if __name__ == "__main__":
    unittest.main()
