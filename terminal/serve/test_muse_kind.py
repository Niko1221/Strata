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
        self.assertTrue(K.uses_muse_reader(K.REFERENCE))
        self.assertTrue(K.uses_muse_reader("/opt/strata-muse"))
        self.assertTrue(K.uses_muse_reader(r"C:\bin\Strata-Muse.exe"))
        self.assertTrue(K.is_muse_exe("strata-glimmer"))
        for exe in ("strata-glimmer", "strata-glimmer.exe", "strata-muse-ref", "strata-muse-ref.exe", None):
            with self.subTest(exe=exe):
                self.assertFalse(K.uses_muse_reader(exe))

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

    def test_cache_prompt_false_and_ignore_eos_reach_the_engine(self):
        from serve import server
        keys = lambda sampling: server.StrataEngine.sampling_keys(sampling, muse=True)
        self.assertEqual(keys({"cache_prompt": False}), " cache_prompt=0")
        for sampling in ({}, {"cache_prompt": True}, {"cache_prompt": None}):
            self.assertEqual(keys(sampling), "")
        self.assertIn("ignore_eos=1", keys({"ignore_eos": True}))
        self.assertNotIn("ignore_eos=1", keys({"ignore_eos": False}))

    def test_logprobs_allowed_when_engine_advertises_support(self):
        from serve.server import StrataEngine
        engine = type("E", (), {"muse_engine": True, "info": {"logprobs": "1"}})()
        K.refuse(engine, {"logprobs": True, "top_logprobs": 5})
        K.refuse(engine, {"logprobs": 20})
        with self.assertRaises(ValueError):
            K.refuse(engine, {"logit_bias": {"1": 2}})
        keys = StrataEngine.sampling_keys({"logprobs": 5, "allowed_token_ids": [10, 20]}, muse=True)
        self.assertIn("logprobs=5", keys)
        self.assertIn("allowed=10,20", keys)

    def test_vram_reserve_profile_and_binary_probe_12760(self):
        """#12760: ui_resource_profile='work' and explicit vram_reserve_mib forward --vram-reserve-mib when supported."""
        import tempfile
        from strata_control import glimmer_family as gf
        self.assertEqual(gf.vram_reserve_mib("work", 16.0), 1536)
        self.assertEqual(gf.vram_reserve_mib("work", 24.0), 1024)
        self.assertEqual(gf.vram_reserve_mib("work", 16.0, headless=True), 0)
        self.assertEqual(gf.vram_reserve_mib("work", 16.0, unified=True), 0)
        self.assertEqual(gf.vram_reserve_mib("performance", 16.0, display_floor=True), 512)
        self.assertEqual(gf.vram_reserve_mib("work", 16.0, user_mib=2048), 2048)
        self.assertEqual(gf.vram_reserve_mib("work", 16.0, user_mib=0), 0)

        with tempfile.TemporaryDirectory() as td:
            new_exe = Path(td) / "strata-glimmer-new"
            old_exe = Path(td) / "strata-glimmer-old"
            new_exe.write_bytes(b"ELF\x00--vram-reserve-mib\x00--slot-cache-mib\x00")
            old_exe.write_bytes(b"ELF\x00--slot-cache-mib\x00")

            cfg_work = {"arch": "muse-glimmer", "args": ["--model", "m.gguf"], "ui_resource_profile": "work"}
            got_new = K.engine_args(cfg_work, exe=str(new_exe), announce=False)
            self.assertEqual(got_new[-2:], ["--vram-reserve-mib", "1536"])
            got_old = K.engine_args(cfg_work, exe=str(old_exe), announce=False)
            self.assertNotIn("--vram-reserve-mib", got_old)

            cfg_user = {"arch": "muse-glimmer", "args": ["--model", "m.gguf"], "vram_reserve_mib": 2048}
            self.assertEqual(K.engine_args(cfg_user, exe=str(new_exe), announce=False)[-2:], ["--vram-reserve-mib", "2048"])
            cfg_zero = {"arch": "muse-glimmer", "args": ["--model", "m.gguf"], "ui_resource_profile": "work",
                        "user_args": ["--vram-reserve-mib", "0"]}
            self.assertEqual(K.engine_args(cfg_zero, exe=str(new_exe), announce=False)[-2:], ["--vram-reserve-mib", "0"])

    def test_executable_only_muse_config_sets_arch_and_avoids_qwen_defaults(self):
        from serve import server
        from serve.server_parts import http_api
        cfg = {"exe": "strata-glimmer", "args": ["--model", "model.gguf"]}
        server._autocorrect_shape_config(cfg)
        self.assertEqual(cfg.get("arch"), K.ARCH)
        self.assertEqual(http_api.default_model_name(cfg), "muse-glimmer")
        self.assertEqual(http_api.model_card_sampling(cfg["arch"], thinking=False), {"temperature": 1.0, "top_p": 0.95, "top_k": 64})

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

    def test_prompt_cache_spread_stripped_for_saved_glimmer_configs(self):
        """#10827: strata-glimmer rejects --prompt-cache-spread in --serve mode; strip it from saved configs and omit it on launch."""
        from strata_cli.launch import runner as R, settings as S
        from strata_control import tune_knobs

        cfg = {
            "arch": "muse-glimmer",
            "args": ["--model", "Muse-Glimmer.gguf", "--ctx", "131072", "--prompt-cache-spread"],
        }
        got = K.engine_args(cfg)
        self.assertNotIn("--prompt-cache-spread", got)
        self.assertEqual(got, ["--model", "Muse-Glimmer.gguf", "--ctx", "131072"])

        glimmer_base = {
            "exe": "component:strata-glimmer",
            "arch": "muse-glimmer",
            "args": ["--model", "Muse-Glimmer-1.5-30B.gguf", "--ctx", "131072"],
        }
        derived = R.derive_config(glimmer_base, S.LaunchSettings(family="glimmer"), bool_flags=tune_knobs.BOOL_FLAGS)
        self.assertNotIn("--prompt-cache-spread", derived["args"])

        # Non-Glimmer Flash-Next configs still keep the #6469 default.
        qwen_base = {
            "exe": "component:strata-engine",
            "arch": "qwen3.5",
            "args": ["--native", "qwen.gguf", "--max-context", "32768"],
        }
        qwen_derived = R.derive_config(qwen_base, S.LaunchSettings(), bool_flags=tune_knobs.BOOL_FLAGS)
        self.assertIn("--prompt-cache-spread", qwen_derived["args"])

    def test_encode_path_handles_spaces_and_percent_signs(self):
        # #11021: glimmer_main.cpp splits GEN/BGEN on whitespace and percent-decodes image=.
        from serve import glimmer_kind
        samples = [
            (r"C:\Users\John Smith\AppData\Local\Temp\strata_muse_img_1.png",
             r"C:\Users\John%20Smith\AppData\Local\Temp\strata_muse_img_1.png"),
            ("/tmp/my dir/100%20done.png", "/tmp/my%20dir/100%2520done.png"),
            ("/tmp/plain.png", "/tmp/plain.png"),
        ]
        for raw, expected in samples:
            self.assertEqual(K.encode_path(raw), expected)
            self.assertEqual(glimmer_kind.encode_path(raw), expected)
            self.assertNotIn(" ", K.encode_path(raw))

    def test_write_images_in_space_temp_dir_encodes_cleanly(self):
        import os
        import tempfile
        from urllib.parse import unquote
        with tempfile.TemporaryDirectory(prefix="strata John Smith ") as td:
            old_tmp = os.environ.get("TMP")
            old_temp = os.environ.get("TEMP")
            old_tmpdir = tempfile.tempdir
            os.environ["TMP"] = td
            os.environ["TEMP"] = td
            tempfile.tempdir = td
            paths = []
            try:
                paths = K.write_images([b"img-bytes"], lambda s: s, None)
                self.assertEqual(len(paths), 1)
                self.assertIn("John Smith", paths[0])
                enc = K.encode_path(paths[0])
                self.assertNotIn(" ", enc)
                self.assertEqual(unquote(enc), paths[0])
            finally:
                for p in paths:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
                tempfile.tempdir = old_tmpdir
                if old_tmp is None:
                    os.environ.pop("TMP", None)
                else:
                    os.environ["TMP"] = old_tmp
                if old_temp is None:
                    os.environ.pop("TEMP", None)
                else:
                    os.environ["TEMP"] = old_temp


class CachePromptLineTest(unittest.TestCase):
    """#11537: cache_prompt from the HTTP request to the GEN line the engine process reads."""
    ENGINE = (
        "import sys\n"
        "log = open(sys.argv[sys.argv.index('--record') + 1], 'a', encoding='utf-8')\n"
        "print('READY 4096 stop', flush=True)\n"
        "for line in sys.stdin:\n"
        "    if line.strip() == 'QUIT':\n"
        "        break\n"
        "    if line.startswith('GEN '):\n"
        "        print(line.strip(), file=log, flush=True)\n"
        "        print('T 120', flush=True)\n"
        "        print('DONE 1 5 1 1 stop 0 0 0', flush=True)\n")

    def test_only_false_is_sent(self):
        import json
        import tempfile
        import urllib.request
        from unittest import mock
        from serve import server
        from serve.frontend import ChatTemplate
        with tempfile.TemporaryDirectory() as tmp:
            script, record = Path(tmp) / "engine.py", Path(tmp) / "gen.txt"
            script.write_text(self.ENGINE, encoding="utf-8")
            real = server.subprocess.Popen
            with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engine = server.StrataEngine("strata-glimmer", ["--record", str(record)], muse=True)
            try:
                svc = server.Service(engine, server.ByteTokenizer(), ChatTemplate(TERMINAL / "serve/chat_template.jinja"))
                httpd = server.serve(svc, port=0)
                try:
                    for path in ("/v1/chat/completions", "/v1/messages"):
                        for extra, sent in (({}, 0), ({"cache_prompt": True}, 0), ({"cache_prompt": False}, 1)):
                            with self.subTest(path=path, extra=extra):
                                record.write_text("", encoding="utf-8")
                                body = {"model": "x", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}], **extra}
                                req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}{path}", json.dumps(body).encode(),
                                                             {"Content-Type": "application/json"})
                                with urllib.request.urlopen(req, timeout=30) as r:
                                    r.read()
                                lines = record.read_text(encoding="utf-8").splitlines()
                                self.assertEqual(len(lines), 1)
                                self.assertEqual(lines[0].split().count("cache_prompt=0"), sent)
                                self.assertEqual(lines[0].count("cache_prompt"), sent)
                finally:
                    httpd.shutdown()
                    httpd.server_close()
            finally:
                engine.close()

if __name__ == "__main__":
    unittest.main()
