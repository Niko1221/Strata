"""Unit tests for Strata v0.2.45 Lane 1 control/network/security/CLI/Wave-1 fixes."""

from __future__ import annotations

import json
import socket
import ssl
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import qwen4_card_env, qwen4_kind
from strata_cli.launch import access, runner as R, settings as S
from strata_control import engine_update, nemochonk_family, netpolicy as N, qwen4_family, shape_engine


class ProxyConnectTunnelReuseTests(unittest.TestCase):
    """#11494 / #11510 / #11589 / #11626: CONNECT tunnels behind one HTTP proxy must key by target host/port."""

    def test_tunnel_target_normalization(self):
        self.assertEqual(N._tunnel_target("github.com:443", 443), ("github.com", 443))
        self.assertEqual(N._tunnel_target("GITHUB.COM", 443), ("github.com", 443))
        self.assertEqual(N._tunnel_target("[::1]:8443", 443), ("::1", 8443))
        self.assertEqual(N._tunnel_target("[::1]", 443), ("::1", 443))

    def test_two_https_hosts_behind_one_proxy_do_not_collide(self):
        """Simulate two HTTPS hosts accessed sequentially via one HTTP CONNECT proxy."""
        seen_tunnels: list[str] = []
        created: list[object] = []

        class FakeResp:
            def __init__(self, body: bytes):
                self._body = body
                self._done = False
                self.status = 200
                self.reason = "OK"
                self.will_close = False
                self.chunked = False
                self.length = 0

            def read(self, amt=None):
                self._done = True
                return self._body

            def isclosed(self):
                return self._done

            def close(self):
                self._done = True

        class FakeHTTPSConn:
            def __init__(self, host, timeout=None, context=None):
                self.host = host
                self.timeout = timeout
                self.sock = None
                self.tunnel_host = None
                self.requests = []
                created.append(self)

            def set_debuglevel(self, lvl):
                pass

            def set_tunnel(self, host, headers=None):
                self.tunnel_host = host
                seen_tunnels.append(host)

            def request(self, method, selector, body, headers, encode_chunked=False):
                self.sock = object()
                self.requests.append((self.tunnel_host, selector))

            def getresponse(self):
                return FakeResp(self.tunnel_host.encode())

            def close(self):
                self.sock = None

        mixin = N._ReuseMixin()
        mixin._debuglevel = 0
        # Reset thread-local pool for isolation.
        N._reuse_local.conns = {}
        try:
            for url, tunnel in (
                ("https://github.com/a", "github.com:443"),
                ("https://release-assets.githubusercontent.com/b", "release-assets.githubusercontent.com:443"),
                ("https://github.com/c", "github.com:443"),
            ):
                req = urllib.request.Request(url)
                req.host = "127.0.0.1:7890"
                req._tunnel_host = tunnel
                req.timeout = 5
                with mock.patch.object(N.http.client, "HTTPSConnection", FakeHTTPSConn):
                    resp = mixin.do_open(FakeHTTPSConn, req)
                self.assertEqual(resp.read().decode(), tunnel)
                resp.close()
        finally:
            N._reuse_local.conns = {}

        # Exactly 2 distinct proxy tunnel connections created; 3rd request reused github.com's tunnel.
        self.assertEqual(len(created), 2)
        self.assertEqual(seen_tunnels, ["github.com:443", "release-assets.githubusercontent.com:443"])


class SecurityAndCliTests(unittest.TestCase):
    def test_mask_key_never_leaks_non_strata_prefix(self):
        """#11295: non-sk-strata- keys must never leak their first 10 real characters."""
        self.assertEqual(access.mask_key(None), "off")
        self.assertEqual(access.mask_key("sk-strata-abcdef123456"), "sk-strata-" + "•" * 8)
        self.assertEqual(access.mask_key("super-secret-docker-token-999"), "•" * 8)
        self.assertEqual(access.mask_key("short"), "•" * 8)

    def test_nemochonk_rehost_honors_hf_endpoint(self):
        """#11548: shipped NemoChonk HF URLs follow rehost (HF_ENDPOINT), custom sources stay intact."""
        rehost = lambda u: u.replace("https://huggingface.co", "https://hf-mirror.com")
        srcs = nemochonk_family.sources(env={}, cfg={}, rehost=rehost)
        for s in srcs:
            if s.get("site") in ("huggingface.co", "hf"):
                self.assertTrue(s["base"].startswith("https://hf-mirror.com"), s)
        custom = nemochonk_family.sources(env={"STRATA_NEMOCHONK_SOURCE": "https://huggingface.co/custom"}, rehost=rehost)
        self.assertEqual(custom[0]["base"], "https://huggingface.co/custom")

    def test_flow_control_handoff_surfaces_child_error(self):
        """#11443: if child emits {ok:false,error:{...}} without results, handoff reports a failed engine result."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            ctx = mock.MagicMock()
            ctx.components = Path(td)
            ctx.source = "https://example.invalid/feed.json"
            ctx.environ = {}
            entry = Path(td) / "control" / "0.2.38" / "strata.py"
            entry.parent.mkdir(parents=True, exist_ok=True)
            entry.write_text("# stub\n", encoding="utf-8")
            handoff = engine_update._flow_control_handoff(ctx, say=lambda _: None, emit=lambda _: None, feed=ctx.source)
            fake_done = mock.Mock(
                returncode=6,
                stdout=json.dumps({"ok": False, "error": {"message": "the update feed could not be read: timed out"}}) + "\n",
                stderr="",
            )
            with mock.patch("subprocess.run", return_value=fake_done):
                out = handoff({"control_handoff": {"version": "0.2.38"}})
            self.assertEqual(out["exit_code"], 6)
            self.assertEqual(out["results"][0]["status"], "failed")
            self.assertIn("timed out", out["results"][0]["error"])
            self.assertIn("Engine was not changed", engine_update.summary(out))

    def test_qwen4_effort_medium_does_not_clobber_saved_off(self):
        """#11387: --effort medium on Qwen4 must preserve previously saved 'off' instead of resetting to 'high'."""
        base = {"exe": "component:strata", "arch": "qwen4exp", "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
                "args": ["--native", "m.gguf", "--max-context", "131072"], **qwen4_family.effort_keys("high")}
        prev = {**base, **qwen4_family.effort_keys("off")}
        s = S.LaunchSettings(family="qwen4-35b-a3b", model="UD-Q4_K_XL", effort="medium")
        derived = R.derive_config(base, s, bool_flags=frozenset(), prev=prev)
        self.assertEqual(derived["effort"], "off")
        self.assertEqual(derived["thinking"], "off")

    def test_qwen4_all_42_gguf_builds_synced_and_offered(self):
        """GG-06 (#12678/#11171): all 12 verified non-mixed C1 Unsloth Dynamic v3.5 builds are synced into GGUF_BUILDS (3 mixed builds excluded)."""
        self.assertEqual(len(qwen4_family.GGUF_BUILDS), 42)
        self.assertEqual(set(qwen4_family.GGUF_BUILDS), set(qwen4_family.GGUF_QUANTS))
        for excluded in ("UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS"):
            self.assertNotIn(excluded, qwen4_family.GGUF_BUILDS)
            self.assertNotIn(excluded, qwen4_family.GGUF_QUANTS)
        for b in ("UD-IQ2_XS", "UD-IQ2_S", "UD-IQ2_M", "UD-Q2_K_XL",
                  "UD-IQ3_S", "UD-Q3_K_XL", "UD-IQ4_NL", "UD-Q4_K_S",
                  "UD-Q5_K_S", "UD-Q5_K_M", "UD-Q6_K", "Q8_0"):
            self.assertIn(b, qwen4_family.GGUF_QUANTS)
            self.assertIn(b, qwen4_family.GGUF_BUILDS)
            self.assertIn(b, qwen4_family.BUILD_ABOUT)
            self.assertIs(qwen4_family.GGUF_QUANTS[b].get("menu"), True)
            self.assertIn(b, qwen4_family.offered_builds("cuda"))


class Qwen4Wave1Tests(unittest.TestCase):
    def test_a1_safe_card_env_rules_and_user_override(self):
        rx6000 = qwen4_card_env.safe_card_env({"backend": "hip", "args": ["--max-context", "65536"]},
                                              existing_env={}, platform="win32", archs=["gfx1030"])
        self.assertEqual(rx6000["STRATA_SH_STREAM"], "0")
        self.assertEqual(rx6000["STRATA_SIDE_MIXER"], "0")
        # User override always wins.
        rx6000_override = qwen4_card_env.safe_card_env({"backend": "hip"}, existing_env={"STRATA_SH_STREAM": "1"},
                                                       platform="win32", archs=["gfx1030"])
        self.assertNotIn("STRATA_SH_STREAM", rx6000_override)
        self.assertEqual(rx6000_override["STRATA_SIDE_MIXER"], "0")

        # F15: a12 (R9700 selectors) and a17 (multi-Arc SOA) stopgaps are retired in v0.2.47+.
        r9700 = qwen4_card_env.safe_card_env({"backend": "hip"}, existing_env={}, platform="linux", archs=["gfx1201"])
        self.assertNotIn("STRATA_R9700_Q4_PF_SEL_H16", r9700)
        self.assertNotIn("STRATA_R9700_Q4_PF_SEL_F16", r9700)

        multi_arc = qwen4_card_env.safe_card_env({"backend": "sycl", "gpus": [0, 1]}, existing_env={}, platform="win32")
        self.assertNotIn("STRATA_PRIVATE_MTP_Q8_SOA", multi_arc)

        nv_small = qwen4_card_env.safe_card_env({"backend": "cuda", "args": ["--max-context", "32768"]},
                                                existing_env={}, platform="linux", vram_gib=8.0, ram_gib=64.0)
        self.assertEqual(nv_small["STRATA_KV_AUTO_RESIDENT"], "0")
        self.assertEqual(nv_small["STRATA_NATIVE_DENSE_ARENA"], "1")

    def test_a2_prefill_default_rules(self):
        cfg_cuda = {"arch": qwen4_family.ARCH, "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "backend": "cuda",
                    "args": ["--native", "m.gguf", "--prefill", "4096"],
                    "args_written": ["--native", "m.gguf", "--prefill", "4096"]}
        out = qwen4_kind._with_a2_prefill_default(cfg_cuda, list(cfg_cuda["args"]), engine_version="0.1.94", vram_gib=16.0, announce=False)
        self.assertEqual(out[out.index("--prefill") + 1], "auto")
        # Old engine keeps 4096.
        old = qwen4_kind._with_a2_prefill_default(cfg_cuda, list(cfg_cuda["args"]), engine_version="0.1.93", vram_gib=16.0, announce=False)
        self.assertEqual(old[old.index("--prefill") + 1], "4096")
        # Small card < 12 GB keeps 4096.
        small = qwen4_kind._with_a2_prefill_default(cfg_cuda, list(cfg_cuda["args"]), engine_version="0.1.94", vram_gib=8.0, announce=False)
        self.assertEqual(small[small.index("--prefill") + 1], "4096")
        # Windows RX 7000 uses 7168.
        cfg_hip = {"arch": qwen4_family.ARCH, "model_name": "qwen4-35b-a3b-gsq-rco-q3_k", "backend": "hip",
                   "args": ["--native", "m.gguf", "--prefill", "4096"],
                   "args_written": ["--native", "m.gguf", "--prefill", "4096"]}
        win_hip = qwen4_kind._with_a2_prefill_default(cfg_hip, list(cfg_hip["args"]), engine_version="0.1.94", platform="win32", archs=["gfx1100"], announce=False)
        self.assertEqual(win_hip[win_hip.index("--prefill") + 1], "7168")

    def test_a25_container_pins_bundled_engine(self):
        with mock.patch.dict("os.environ", {"STRATA_CONTAINER": "1"}, clear=False):
            with mock.patch.object(shape_engine, "newest_version", return_value="0.1.96"):
                fake_found = mock.Mock(exe=Path("/opt/strata/strata-q4-lite"))
                with mock.patch.object(shape_engine, "find", return_value=fake_found):
                    got = shape_engine.ensure("q4_lite", "https://example.invalid/feed.json", automatic=True)
                    self.assertEqual(got, fake_found.exe)

    def test_a5_linux_packaging_window_and_build_info(self):
        """A5 (#11491): Linux CUDA q4_lite defaults to -DSTRATA_WINDOW_MAX_T=128 and reads verify_max_t from --build-info."""
        import shutil
        import subprocess
        pack = Path(__file__).resolve().parents[3] / "tools" / "packaging"
        cuda_sh = pack / "build_cuda_linux.sh"
        sycl_sh = pack / "build_sycl_linux.sh"
        cuda_text = cuda_sh.read_text(encoding="utf-8")
        sycl_text = sycl_sh.read_text(encoding="utf-8")
        self.assertNotIn("\r", cuda_text)
        self.assertNotIn("\r", sycl_text)
        self.assertIn('q4lite_window_cmake="-DSTRATA_WINDOW_MAX_T=128"', cuda_text)
        self.assertIn("$q4lite_window_cmake", cuda_text)
        self.assertIn('q4_lite CUDA package requires verify_max_t >= 128', cuda_text)
        self.assertIn("--build-info", cuda_text)
        self.assertIn("--build-info", sycl_text)
        self.assertIn(r'\"verify_max_t\": $wmax', cuda_text)
        self.assertIn(r'\"verify_max_t\": $wmax', sycl_text)
        # Ensure BUILD.json is written after collect_libs.py so LD_LIBRARY_PATH/--build-info works.
        self.assertLess(cuda_text.index("collect_libs.py"), cuda_text.index("--build-info"))
        self.assertLess(cuda_text.index("--build-info"), cuda_text.index("package_engine.py --src"))
        self.assertLess(sycl_text.index("collect_libs.py"), sycl_text.index("--build-info"))
        self.assertLess(sycl_text.index("--build-info"), sycl_text.index("package_engine.py --src"))
        sh = shutil.which("sh")
        if sh:
            for script in (cuda_sh, sycl_sh):
                self.assertEqual(subprocess.run([sh, "-n", str(script)], capture_output=True).returncode, 0, script.name)

    def test_hy4_flash_dual_gpu_peer_device(self):
        """Lane 3 (#104): arch=hy4-flash uses --hy4-peer-device 1 on multi-GPU instead of --layer-split."""
        cfg = {"arch": "hy4-flash", "args": ["--native", "m.gguf", "--context", "65536"]}
        R.apply_cards(cfg, [0, 1])
        self.assertNotIn("layer_split", cfg)
        self.assertEqual(cfg["args"][-2:], ["--hy4-peer-device", "1"])

        # Switching back to 1 GPU strips stale --hy4-peer-device.
        R.apply_cards(cfg, [0])
        self.assertNotIn("layer_split", cfg)
        self.assertNotIn("--hy4-peer-device", cfg["args"])

        # Dict role payload behaves identically.
        R.apply_cards(cfg, {"gpu": [0, 1], "gpu_roles": {"0": "main", "1": "helper"}})
        self.assertNotIn("layer_split", cfg)
        self.assertEqual(cfg["args"].count("--hy4-peer-device"), 1)
        self.assertEqual(cfg["args"][cfg["args"].index("--hy4-peer-device") + 1], "1")
        R.apply_cards(cfg, {"gpu": 0, "gpu_roles": {"0": "main", "1": "off"}})
        self.assertNotIn("--hy4-peer-device", cfg["args"])

        # hy4_flash.config() emits --hy4-peer-device 1 only when >= 2 GPUs are requested.
        import tempfile
        from strata_control import hy4_flash
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model = tmp / "m.gguf"
            model.write_bytes(b"GGUF")
            pack = tmp / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            with mock.patch.object(hy4_flash, "model_file", return_value=model), \
                 mock.patch.object(hy4_flash, "pack_path", return_value=pack), \
                 mock.patch.object(hy4_flash, "missing_pack", return_value=[]), \
                 mock.patch.object(hy4_flash, "runtime_capabilities", return_value=set()), \
                 mock.patch.object(hy4_flash, "engine_path", return_value=tmp / "strata-hy4"), \
                 mock.patch.object(hy4_flash, "header_fingerprint", return_value="fp"), \
                 mock.patch.object(hy4_flash, "detect_build", return_value=None):
                s_one = S.LaunchSettings(family="hy4-flash", model="IQ2_XXS", model_path=str(model), gpus=[0], vision="off", mtp="off")
                s_two = S.LaunchSettings(family="hy4-flash", model="IQ2_XXS", model_path=str(model), gpus=[0, 1], vision="off", mtp="off")
                c_one = hy4_flash.config(s_one, tmp)
                c_two = hy4_flash.config(s_two, tmp)
                self.assertNotIn("--hy4-peer-device", c_one["args"])
                self.assertEqual(c_two["args"][c_two["args"].index("--hy4-peer-device") + 1], "1")


if __name__ == "__main__":
    unittest.main()
