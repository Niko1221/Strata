"""Regression tests for v0.2.45 download, mirror, proxy, drafter, vision, and MCP plan QA fixes.

    python -m unittest tests.terminal.test_dl_qa_fixes
"""
from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import setup  # noqa: E402
from strata_control import (  # noqa: E402
    download_files,
    drafting,
    drafting_fetch,
    dsv41_family,
    glimmer_family,
    inkling_family,
    ling32_family,
    nemochonk_family,
    pictures,
    qwen4_family,
    transfer,
)
from tools import download_source, mtp_fetch, strata_mcp  # noqa: E402


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class DownloadSourceAndPicturesTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        for k in ("STRATA_SOURCE", "HF_ENDPOINT", "MODELSCOPE_ENDPOINT", "STRATA_SETTINGS_FILE", "STRATA_NO_ACQUIRE"):
            os.environ.pop(k, None)

    def test_picture_urls_matches_already_rehosted_hf_endpoint_for_modelscope(self):
        env = {
            "STRATA_SOURCE": "modelscope",
            "HF_ENDPOINT": "https://hf-mirror.com",
            "MODELSCOPE_ENDPOINT": "https://www.modelscope.cn",
        }
        rehosted = f"https://hf-mirror.com/{pictures.QWEN.repo}/resolve/{pictures.QWEN.revision}/{pictures.QWEN.name}"
        urls = download_source.picture_urls([rehosted], env=env)
        self.assertEqual(
            urls[0],
            f"https://www.modelscope.cn/models/{pictures.QWEN.repo}/resolve/master/{pictures.QWEN.name}",
        )
        self.assertEqual(urls[1], rehosted)

    def test_classic_pictures_fetch_honors_modelscope_with_hf_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            settings = tmp / "app-settings.json"
            download_source.save(tmp, "modelscope")
            os.environ["STRATA_SETTINGS_FILE"] = str(settings)
            gguf = tmp / "models" / "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
            gguf.parent.mkdir(parents=True)
            gguf.write_bytes(b"GGUF")
            engine = tmp / "engine"
            engine.mkdir()
            (engine / ("strata-vision.exe" if os.name == "nt" else "strata-vision")).write_bytes(b"bin")
            cfg_path = tmp / "strata-qwen.json"
            cfg_path.write_text(json.dumps({"exe": str(engine / "strata"), "args": ["--model", str(gguf)], "model_name": "qwen3.8-flash-next-iq3_s"}), encoding="utf-8")

            seen_urls: list[str] = []

            def fake_download(url, partial, **kwargs):
                seen_urls.append(url)
                if "modelscope.cn" in url:
                    raise transfer.TransferError("mirror hiccup")
                Path(partial).write_bytes(b"ok")
                return Path(partial)

            with mock.patch.object(pictures, "_room"), \
                    mock.patch.object(pictures.transfer, "download", side_effect=fake_download), \
                    mock.patch.object(pictures, "reader_section", return_value=({"mmproj": str(tmp / "models" / pictures.QWEN.name)}, "")):
                got = pictures.fetch(cfg_path, engine_dir=engine, asked="yes", data_dir=tmp, family="qwen", online=lambda _u: True)

            self.assertTrue(got["fetched"])
            self.assertEqual(len(seen_urls), 2)
            self.assertTrue(seen_urls[0].startswith("https://www.modelscope.cn/models/" + pictures.QWEN.repo + "/"))
            self.assertTrue(seen_urls[1].startswith("https://huggingface.co/" + pictures.QWEN.repo + "/"))

    def test_glimmer_pictures_endpoint_override_does_not_crash_on_none_sha(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            www = tmp / "www"
            www.mkdir()
            payload = b"GGUF-glimmer-test"
            (www / glimmer_family.MMPROJ_FILE).write_bytes(payload)
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **k: QuietHandler(*a, directory=str(www), **k))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)

            model = tmp / "models" / "glimmer" / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
            model.parent.mkdir(parents=True)
            model.write_bytes(b"GGUF")
            cfg_path = tmp / "strata-glimmer.json"
            cfg_path.write_text(json.dumps({"arch": glimmer_family.ARCH, "args": ["--model", str(model)]}), encoding="utf-8")

            with mock.patch.object(glimmer_family, "pin_of", return_value=(len(payload), "0" * 64)):
                got = pictures.fetch(
                    cfg_path,
                    engine_dir=tmp,
                    asked="yes",
                    data_dir=tmp,
                    family="glimmer",
                    endpoint=f"http://127.0.0.1:{srv.server_address[1]}",
                    online=lambda _u: True,
                )
            self.assertTrue(got["fetched"])
            self.assertEqual(Path(got["mmproj"]).read_bytes(), payload)

    def test_qwen4_gguf_missing_mmproj_fetches_gguf_mmproj_not_strata_vision(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            os.environ["STRATA_SOURCE"] = "modelscope"
            trunk = tmp / "models" / "qwen4-35b-a3b" / "trunk40.gguf"
            trunk.parent.mkdir(parents=True)
            trunk.write_bytes(b"GGUF")
            cfg_path = tmp / "strata-q4-gguf.json"
            cfg_path.write_text(json.dumps({
                "exe": "component:strata-engine",
                "arch": qwen4_family.ARCH,
                "model_name": qwen4_family.model_key("UD-Q4_K_XL"),
                "backend": "cuda",
                "args": ["--model", str(trunk)],
            }), encoding="utf-8")
            seen_urls: list[str] = []

            def fake_dl(url, partial, **kwargs):
                seen_urls.append(url)
                Path(partial).write_bytes(b"GGUF")
                return Path(partial)

            with mock.patch.object(pictures, "_fetch_strata_vision", side_effect=AssertionError("must not fetch .strata vision")), \
                    mock.patch.object(pictures, "_room"), \
                    mock.patch.object(pictures.transfer, "download", side_effect=fake_dl), \
                    mock.patch.object(pictures, "reader_section", return_value=({"mmproj": str(trunk.parent / "mmproj-BF16.gguf")}, "")):
                got = pictures.fetch(cfg_path, engine_dir=tmp, asked="yes", data_dir=tmp, online=lambda _u: True)

            self.assertTrue(got["fetched"])
            self.assertEqual(Path(got["mmproj"]).name, "mmproj-BF16.gguf")
            self.assertTrue(seen_urls[0].startswith("https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/"))
            self.assertIsNotNone(got["vision"])


class DrafterAndMtpTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        for k in ("STRATA_SOURCE", "HF_ENDPOINT", "MODELSCOPE_ENDPOINT", "STRATA_SETTINGS_FILE", "STRATA_NO_ACQUIRE"):
            os.environ.pop(k, None)

    def test_drafting_fetch_file_urls_honor_modelscope_and_hf_endpoint(self):
        os.environ["STRATA_SOURCE"] = "modelscope"
        q38 = drafting_fetch._drafter_file_urls(None, drafting.base_url(drafting.HF_DEFAULT), "model.safetensors")
        self.assertTrue(q38[0].startswith("https://www.modelscope.cn/models/incoai/Qwen3.8-Flash-Next-DFlash2/"))
        self.assertTrue(q38[1].startswith("https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/"))

        q4 = drafting_fetch._drafter_file_urls(None, drafting.qwen4_base_url(drafting.HF_DEFAULT), "model.safetensors")
        self.assertTrue(q4[0].startswith("https://www.modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2/"))
        self.assertTrue(q4[1].startswith("https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/"))

        os.environ["STRATA_SOURCE"] = "huggingface"
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        q4_hf = drafting_fetch._drafter_file_urls(None, drafting.qwen4_base_url(drafting.HF_DEFAULT), "model.safetensors")
        self.assertEqual(len(q4_hf), 1)
        self.assertTrue(q4_hf[0].startswith("https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-Dflash2/"))

    def test_mtp_fetch_reads_saved_download_source_json(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            download_source.save(tmp, "modelscope")
            os.environ["STRATA_SETTINGS_FILE"] = str(tmp / "app-settings.json")
            url, table = mtp_fetch._family_checkpoint("qwen4-35b-a3b")
            self.assertTrue(url.startswith("https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/"))
            self.assertEqual(table, mtp_fetch.SHA256_QWEN4)

    def test_setup_fetch_mtp_falls_back_from_modelscope_to_hf(self):
        setup._sources.clear()
        os.environ["STRATA_SOURCE"] = "modelscope"
        calls: list[list[str]] = []

        def fake_run(cmd, env=None, check=False):
            calls.append(list(cmd))
            rc = 0 if len(calls) == 3 else 4
            return types.SimpleNamespace(returncode=rc)

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(setup, "run", side_effect=fake_run), \
                mock.patch.object(setup, "warn"):
            ok_res = setup.fetch_mtp(Path(d), {})
        self.assertTrue(ok_res)
        self.assertEqual(len(calls), 3)
        self.assertNotIn("--repo", calls[0])
        self.assertIn("https://www.modelscope.ai/models/Qwen/Qwen3.8-Flash-Next/resolve/master/", calls[1])
        self.assertTrue(any("huggingface.co/Qwen/Qwen3.8-Flash-Next/" in c for c in calls[2]))


class DownloadFilesTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        for k in ("STRATA_SOURCE", "HF_ENDPOINT", "MODELSCOPE_ENDPOINT", "STRATA_SETTINGS_FILE"):
            os.environ.pop(k, None)
        setup._sources.clear()

    def test_urls_for_covers_dsv41_inkling_nemochonk_and_classic_qwen(self):
        shard = dsv41_family.shards_of("GSQ-RCO-IQ2_XXS")[0]
        dsv_urls = download_files.urls_for(setup, {"family": "deepseek41", "model": "GSQ-RCO-IQ2_XXS"}, {"name": shard, "key": f"deepseek41|GSQ-RCO-IQ2_XXS|model|{shard}"})
        self.assertTrue(dsv_urls and shard in dsv_urls[0], dsv_urls)

        ink_urls = download_files.urls_for(setup, {"family": "inkling-2-mini", "model": "GSQ-RCO-IQ3_S"}, {"name": inkling_family.GSQ_IQ3S_FILE, "key": f"inkling-2-mini|GSQ-RCO-IQ3_S|model|{inkling_family.GSQ_IQ3S_FILE}"})
        self.assertTrue(ink_urls and inkling_family.GSQ_REPO in ink_urls[0], ink_urls)

        df2_urls = download_files.urls_for(setup, {"family": "inkling-2-mini", "model": "SQ-20"}, {"name": inkling_family.DFLASH2_FILE, "key": f"inkling-2-mini|SQ-20|drafter|{inkling_family.DFLASH2_FILE}"})
        self.assertTrue(df2_urls and any("DFlash2" in u for u in df2_urls), df2_urls)

        os.environ["STRATA_SOURCE"] = "modelscope"
        setup._sources.clear()
        setup._NEMO_RATES.clear()
        with mock.patch.object(setup.download_source, "measure", return_value=50e6):
            nemo_urls = download_files.urls_for(setup, {"family": "nemochonk", "model": "Compact"}, {"name": nemochonk_family.VISION_FILE, "key": f"nemochonk|Compact|vision|{nemochonk_family.VISION_FILE}"})
        self.assertTrue(nemo_urls and "modelscope" in nemo_urls[0], nemo_urls)

        qwen_mm = download_files.urls_for(setup, {"family": "qwen", "model": "IQ3_S"}, {"name": pictures.QWEN.name, "role": "mmproj", "key": f"qwen|IQ3_S|mmproj|{pictures.QWEN.name}"})
        self.assertTrue(qwen_mm and pictures.QWEN.repo in qwen_mm[0], qwen_mm)

    def test_download_files_passes_expect_and_uses_ling32_fetch_parts(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            ling_name = ling32_family.MODEL_FILE
            spec_path = tmp / "spec.json"
            spec_path.write_text(json.dumps({
                "family": "ling-3.2-air",
                "model": "SQ-96",
                "files": [{"name": ling_name, "to": str(tmp / ling_name), "bytes": ling32_family.FILES[ling_name][0], "sha256": None, "key": f"ling-3.2-air|SQ-96|model|{ling_name}"}],
            }), encoding="utf-8")
            fake_setup = mock.MagicMock()
            fake_setup.ling32_fetch_parts = mock.MagicMock()
            fake_setup.download = mock.MagicMock()
            with mock.patch("strata_control.model_scan._load_setup", return_value=fake_setup), \
                    mock.patch.object(download_files, "_ling32_part_groups", return_value=[["https://example/p1", "https://example/p2"]]):
                rc = download_files.main(str(spec_path))
            self.assertEqual(rc, 0)
            fake_setup.ling32_fetch_parts.assert_called_once()
            fake_setup.download.assert_not_called()


class SetupDownloadHardeningTests(unittest.TestCase):
    def setUp(self):
        for name in ("say", "ok", "warn"):
            p = mock.patch.object(setup, name, lambda *a, **k: None)
            p.start()
            self.addCleanup(p.stop)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        for k in ("STRATA_SOURCE", "HF_ENDPOINT", "MODELSCOPE_ENDPOINT", "STRATA_SETTINGS_FILE", "STRATA_NO_ACQUIRE", "STRATA_DL_CONNECTIONS"):
            os.environ.pop(k, None)
        setup._sources.clear()
        setup._ms_files.clear()

    def test_source_hint_and_ms_file_exclude_hf_only_repos(self):
        self.assertIn("--source modelscope", setup.source_hint(f"https://huggingface.co/{dsv41_family.GSQ_REPO}/resolve/main/a.gguf"))
        self.assertIn("--source modelscope", setup.source_hint(f"https://hf-mirror.com/{dsv41_family.GSQ_REPO}/resolve/main/a.gguf"))
        for hf_only in (
            f"https://huggingface.co/{glimmer_family.KUJIRACHAN_GSQ_REPO}/resolve/main/x.gguf",
            f"https://huggingface.co/{glimmer_family.KUJIRACHAN_UNSLOTH_REPO}/resolve/main/x.gguf",
            "https://huggingface.co/SC117/Qwen4-35B-A3B-GGUF/resolve/main/x.gguf",
            "https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local/resolve/main/config.json",
            "https://huggingface.co/strata-engine/Inkling-2-Mini-DFlash2/resolve/main/dflash2.safetensors",
        ):
            self.assertEqual(setup.source_hint(hf_only), "", hf_only)
            self.assertIsNone(setup.ms_file(hf_only), hf_only)
        os.environ["STRATA_SOURCE"] = "modelscope"
        setup._sources.clear()
        self.assertEqual(setup.source_hint(f"https://huggingface.co/{dsv41_family.GSQ_REPO}/resolve/main/a.gguf"), "")

    def test_download_single_unlinks_oversized_part_and_416_on_unknown_total(self):
        payload = b"0123456789abcdef" * 64

        class RangeServer(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                rng = self.headers.get("Range") or ""
                if rng.startswith("bytes="):
                    start = int(rng.split("=")[1].split("-")[0])
                    if start >= len(payload):
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(payload)}")
                        self.end_headers()
                        return
                    body = payload[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeServer)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}/blob.bin"

        with tempfile.TemporaryDirectory() as d:
            # Case 1: oversized .part with known total -> unlinked & cleanly redownloaded
            part1 = Path(d) / "a.bin.part"
            part1.write_bytes(b"X" * (len(payload) + 37))
            setup.download_single(url, part1, len(payload), "a.bin")
            self.assertEqual(part1.read_bytes(), payload)

            # Case 2: oversized .part with total == 0 -> HTTP 416 unlinks & retries immediately without sleeping
            part2 = Path(d) / "b.bin.part"
            part2.write_bytes(b"X" * (len(payload) + 37))
            with mock.patch.object(setup.time, "sleep", side_effect=AssertionError("must not sleep on 416 reset")):
                setup.download_single(url, part2, 0, "b.bin")
            self.assertEqual(part2.read_bytes(), payload)

    def test_head_403_from_redirected_cdn_falls_through_to_range_total(self):
        payload = b"hello-from-presigned-cdn" * 16
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "file.bin"
            url = "https://huggingface.co/example/repo/resolve/main/file.bin"
            redirected_403 = urllib.error.HTTPError(
                "https://cas-bridge.xethub.hf.co/signed/file.bin", 403, "Forbidden", {}, io.BytesIO(b"")
            )
            with mock.patch.object(setup, "_open_net", side_effect=redirected_403), \
                    mock.patch.object(setup, "range_total", return_value=len(payload)) as rt, \
                    mock.patch.object(setup, "download_single", side_effect=lambda u, part, tot, lbl: Path(part).write_bytes(payload)):
                os.environ["STRATA_DL_CONNECTIONS"] = "1"
                setup.download(url, dst, expect=(len(payload), None))
            rt.assert_called_once()
            self.assertEqual(dst.read_bytes(), payload)

    def test_download_rejects_mismatched_size_only_expect_before_transfer(self):
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "shard.gguf"
            url = "https://example.invalid/shard.gguf"

            class HeadResp:
                headers = {"Content-Length": "1234"}
                def __enter__(self): return self
                def __exit__(self, *a): pass

            with mock.patch.object(setup, "_open_net", return_value=HeadResp()), \
                    mock.patch.object(setup, "download_single", side_effect=AssertionError("must not start download")):
                with self.assertRaises(SystemExit):
                    setup.download(url, dst, expect=(9999, None))

    def test_dsv41_fetch_tries_fallback_url_and_passes_expect(self):
        with tempfile.TemporaryDirectory() as d:
            seen: list[tuple[str, object]] = []
            shard = dsv41_family.shards_of("GSQ-RCO-IQ2_XXS")[0]

            def fake_dl(url, dst, what=None, **kw):
                seen.append((url, kw.get("expect")))
                if len(seen) == 1:
                    raise SystemExit(1)
                Path(dst).write_bytes(b"ok")

            with mock.patch.object(dsv41_family, "urls_for", return_value=["https://a.invalid/1", "https://b.invalid/1"]), \
                    mock.patch.object(setup, "download", side_effect=fake_dl):
                out = setup.dsv41_fetch(types.SimpleNamespace(), shard, Path(d), own=False)
            self.assertTrue(out.is_file())
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[0][1], (dsv41_family.size_of(shard), None))

    def test_inkling_fetch_dflash2_prefers_modelscope_source_when_modelscope_set(self):
        os.environ["STRATA_SOURCE"] = "modelscope"
        setup._sources.clear()
        seen: list[tuple[str, object]] = []

        def fake_dl(url, dst, what=None, **kw):
            seen.append((url, kw.get("expect")))
            Path(dst).write_bytes(b"ok")

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(setup, "download", side_effect=fake_dl), \
                mock.patch.object(setup, "inkling_verify"):
            setup.inkling_fetch(types.SimpleNamespace(), inkling_family.DFLASH2_FILE, Path(d), own=False)
        self.assertTrue(seen and "incoai/Inkling-2-Mini-DFlash2" in seen[0][0], seen)
        self.assertEqual(seen[0][1], inkling_family.DRAFTER_FILES[inkling_family.DFLASH2_FILE])


class StrataMcpPlanTests(unittest.TestCase):
    def test_glimmer_download_gb_matches_download_left_gb_and_dsv41_plan_clean(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d) / "Strata-data"
            tmp.mkdir()
            s = strata_mcp.Strata(ROOT)
            t = strata_mcp.Tools(s)
            hw = {"ram_gb": 128, "ram_available_gb": 100, "gpus": [{"name": "RTX 5090", "vram_gb": 32, "make": "nvidia", "arch": "sm_120"}], "backend": "cuda"}
            with mock.patch.object(s, "hardware", return_value=hw), \
                    mock.patch.object(s, "disk_free", return_value=500.0):
                g_plan, _ = t.install_plan("glimmer", "GSQ-RCO-IQ3_XXS", None, "yes", None, None, None, None, None, None, str(tmp))
                self.assertEqual(g_plan["download_gb"], g_plan["download_left_gb"])

                d_plan, d_args = t.install_plan("deepseek41", "GSQ-RCO-IQ2_XXS", None, "yes", None, None, None, None, None, None, str(tmp), drafter="dflash2", effort="max")
                self.assertNotIn("--drafter", d_args)
                self.assertIn("--effort", d_args)
                self.assertEqual(d_args[d_args.index("--effort") + 1], "max")
                self.assertEqual(d_plan["disk_needed_gb"], round(d_plan["download_gb"] + 8))


if __name__ == "__main__":
    unittest.main()
