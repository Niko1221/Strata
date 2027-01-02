"""Regression unit tests for the 3 macOS P0 release blockers from Gate 3A + server.py:child_env legacy hook:
1. Blocker #1: setup.mac_hy4_setup() passes multi=() (not bool) and install_hy4_flash_gguf() guards bool/None multi.
2. Blocker #2: setup.shape_engine_step() selects backend="metal" when sys.platform == "darwin".
3. Blocker #3: server.py promotes finish="length" -> "stop" when segment_done["finish"] == "stop" (defense-in-depth),
   without overriding cancel/repeat/loop/nonfinite/genuine length.
4. Legacy hook: server.child_env() invokes hy4_kind.with_pool_workers_env() so legacy saved configs map
   --pool-workers -> HY4_CPU_THREADS (AMD HIP) / STRATA_HY4_FLASH_CPU_WORKERS (CUDA GGUF).
"""
from __future__ import annotations

import json
import sys
import types
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

import setup  # noqa: E402
from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402
from strata_control import mac_fit  # noqa: E402


class Blocker1MacHy4MultiTests(unittest.TestCase):
    def test_mac_hy4_setup_passes_tuple_multi_not_bool(self):
        args = types.SimpleNamespace(
            family="hy4-flash",
            model="GSQ-RCO-IQ2_XXS",
            models_dir=None,
            data_dir=None,
            check=False,
            port=8080,
        )
        fake_info = {"chip": "Apple M5 Max", "ram_gb": 128.0, "macos": "27.4"}
        captured = {}

        def fake_install(*pos, **kw):
            captured["pos"] = pos
            return 0

        with mock.patch.object(mac_fit, "mac_info", return_value=fake_info), \
             mock.patch.object(mac_fit, "mac_problems", return_value=[]), \
             mock.patch.object(setup, "data_folder_for", return_value=(Path("/tmp/strata-test-data"), False)), \
             mock.patch.object(setup, "free_gb", return_value=500.0), \
             mock.patch.object(setup, "install_hy4_flash", side_effect=fake_install):
            rc = setup.mac_hy4_setup(args)

        self.assertEqual(rc, 0)
        # Signature: (a, family, gpu, hip, amd, cuda_tk, multi, port, ram, adopted)
        multi_arg = captured["pos"][6]
        self.assertNotIsInstance(multi_arg, bool)
        self.assertEqual(multi_arg, ())

    def test_install_hy4_flash_gguf_guards_bool_and_none_multi(self):
        class _StopAfterMultiCheck(Exception):
            pass

        for bad_multi in (False, True, None):
            with self.subTest(multi=bad_multi):
                args = types.SimpleNamespace(
                    model="GSQ-RCO-IQ2_XXS",
                    vision="yes",
                    gguf_dir=None,
                    drafter=None,
                    mtp=None,
                    gpus=None,
                )
                gpu = {"index": 0, "name": "Apple M5 Max", "vendor": "apple",
                       "vram_gb": 0.0, "unified_gb": 128.0, "uma": True, "count": 1}
                with mock.patch.object(setup, "hy4_folder", side_effect=_StopAfterMultiCheck()):
                    with self.assertRaises(_StopAfterMultiCheck):
                        setup.install_hy4_flash_gguf(
                            args, "hy4-flash", "GSQ-RCO-IQ2_XXS", gpu, False, False, None, bad_multi, 8080, 128.0, None
                        )


class Blocker2ShapeEngineStepDarwinTests(unittest.TestCase):
    def test_shape_engine_step_selects_metal_on_darwin(self):
        args = types.SimpleNamespace(build=False, backend=None)
        seen_backends: list[str] = []

        def fake_fetch(_a, *, backend):
            seen_backends.append(backend)
            return None

        with mock.patch.dict(setup.SHAPE_ENGINE, {"shape": "hy4"}, clear=False), \
             mock.patch.object(setup.sys, "platform", "darwin"), \
             mock.patch.object(setup, "llama_cpp_if_here", return_value=None), \
             mock.patch.object(setup, "shape_engine_fetch", side_effect=fake_fetch):
            setup.shape_engine_step(args, {"index": 0, "uma": True}, "none", hip=False)

        self.assertEqual(seen_backends, ["metal"])

    def test_shape_engine_step_preserves_non_darwin_backends(self):
        cases = [
            ("linux", "sycl", False, "sycl"),
            ("linux", None, True, "hip"),
            ("win32", None, False, "cuda"),
        ]
        for plat, req_backend, hip_flag, expected in cases:
            with self.subTest(platform=plat, req_backend=req_backend, hip=hip_flag):
                args = types.SimpleNamespace(build=False, backend=req_backend)
                seen: list[str] = []
                with mock.patch.dict(setup.SHAPE_ENGINE, {"shape": "hy4"}, clear=False), \
                     mock.patch.object(setup.sys, "platform", plat), \
                     mock.patch.object(setup, "llama_cpp_if_here", return_value=None), \
                     mock.patch.object(setup, "shape_engine_fetch",
                                       side_effect=lambda _a, *, backend: (seen.append(backend), None)[1]):
                    setup.shape_engine_step(args, {"index": 0}, "none", hip=hip_flag)
                self.assertEqual(seen, [expected])


class _SegmentDoneMockEngine(MockEngine):
    """Yields reply tokens WITHOUT an EOS stop token, while reporting a configurable DONE finish reason."""

    def __init__(self, tok: ByteTokenizer, reply: str, done_finish: str):
        super().__init__(tok, reply, max_context=4096)
        self._reply = reply
        self._done_finish = done_finish

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        toks = self.tok.encode(self._reply)[:max_new]
        for t in toks:
            if cancel.is_set():
                self.last = {"n": len(toks), "prompt": len(ids), "prompt_ms": 1.0, "decode_ms": 1.0,
                             "finish": "stopped", "accepted": 0, "offered": 0, "reused": 0}
                return
            yield t
        self.last = {"n": len(toks), "prompt": len(ids), "prompt_ms": 1.0, "decode_ms": 1.0,
                     "finish": self._done_finish, "accepted": 0, "offered": 0, "reused": 0}


class Blocker3SegmentDoneStopPromotionTests(unittest.TestCase):
    def _chat(self, done_finish: str, reply: str = "</think>\n\nHello from Metal.", max_tokens: int = 128) -> dict:
        tok = ByteTokenizer()
        eng = _SegmentDoneMockEngine(tok, reply, done_finish)
        svc = Service(eng, tok, ChatTemplate(TERMINAL_DIR / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": max_tokens,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode())

    def test_promotes_length_to_stop_when_engine_done_reports_stop(self):
        body = self._chat(done_finish="stop")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertIn("Hello from Metal.", body["choices"][0]["message"]["content"])

    def test_keeps_length_when_engine_done_reports_length(self):
        body = self._chat(done_finish="length")
        self.assertEqual(body["choices"][0]["finish_reason"], "length")

    def test_keeps_length_on_repeated_degenerate_output_even_if_done_stop(self):
        tok = ByteTokenizer()
        eng = _SegmentDoneMockEngine(tok, "</think>\n\n" + "a" * 40, done_finish="stop")
        svc = Service(eng, tok, ChatTemplate(TERMINAL_DIR / "serve/chat_template.jinja"))
        svc.repeat_stop_tokens = 8
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 128,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode())
        self.assertEqual(body["choices"][0]["finish_reason"], "length")


class Fix4ChildEnvPoolWorkersHookTests(unittest.TestCase):
    def test_child_env_maps_pool_workers_for_legacy_hy4_amd_and_cuda_configs(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            # Legacy AMD HIP saved config carrying --pool-workers N
            hip_cfg = {
                "arch": "hy4-flash",
                "backend": "hip",
                "exe": "strata-hy4",
                "args": ["--native", "m.gguf", "--pool-workers", "8"],
                "env": {},
            }
            hip_env = server.child_env(hip_cfg)
            self.assertEqual(hip_env.get("HY4_CPU_THREADS"), "8")
            self.assertNotIn("STRATA_HY4_FLASH_CPU_WORKERS", hip_env)

            # Legacy CUDA GGUF saved config carrying --pool-workers N
            cuda_cfg = {
                "arch": "hy4-flash",
                "backend": "cuda",
                "exe": "strata-hy4",
                "args": ["--native", "m.gguf", "--pool-workers", "10"],
                "env": {},
            }
            cuda_env = server.child_env(cuda_cfg)
            self.assertEqual(cuda_env.get("STRATA_HY4_FLASH_CPU_WORKERS"), "10")

            # Explicit cfg["env"] override wins
            hip_override = {**hip_cfg, "env": {"HY4_CPU_THREADS": "4"}}
            self.assertEqual(server.child_env(hip_override).get("HY4_CPU_THREADS"), "4")

            # Non-Hy4 config must NOT get Hy4 worker env vars
            other_cfg = {
                "arch": "qwen4",
                "backend": "hip",
                "exe": "strata-qwen4",
                "args": ["--model", "q.gguf", "--pool-workers", "8"],
                "env": {},
            }
            other_env = server.child_env(other_cfg)
            self.assertNotIn("HY4_CPU_THREADS", other_env)
            self.assertNotIn("STRATA_HY4_FLASH_CPU_WORKERS", other_env)


if __name__ == "__main__":
    unittest.main()
