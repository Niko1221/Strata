"""Regression tests for zero-feature-loss L2 + L3 diet optimizations across tokenizer, serve, telemetry, Control updater, drafting, runtime log rotation, and packaging."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent / "tools" / "packaging"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import package_terminal as pt  # noqa: E402
import strata_tokenizer as st  # noqa: E402
from serve import server as srv, telemetry as tel  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from strata_control import drafting, drafting_fetch, engine_component as ec, runtime as rt, updater as upd  # noqa: E402


class TokenizerAndServeDietTests(unittest.TestCase):
    def test_merge_tuples_reuse_vocab_strings_and_piece_cache_is_bounded_and_clearable(self):
        b2u = st.BYTE_TO_UNICODE
        tokens = [b2u[b] for b in range(256)] + ["ab", "cd", "abcd"]
        with mock.patch.dict(os.environ, {"STRATA_BPE_CPP": "0"}):
            tok = st.Tokenizer(tokens, ["a b", "c d", "ab cd"], [1] * len(tokens))
            for (p0, p1), _rank in tok.ranks.items():
                self.assertIs(p0, tok.tokens[tok.ids[p0]])
                self.assertIs(p1, tok.tokens[tok.ids[p1]])

            tok.encode("hello world hello world")
            self.assertGreater(len(tok._piece_ids), 0)
            long_piece = "x" * 600
            self.assertEqual(tok.decode(tok.encode(long_piece)), long_piece)
            self.assertTrue(all(len(piece) <= 256 for piece in tok._piece_ids))
            tok.clear_caches()
            self.assertEqual(len(tok._piece_ids), 0)

    def test_service_unload_clears_prompt_and_piece_caches(self):
        b2u = st.BYTE_TO_UNICODE
        vocab = [b2u[b] for b in range(256)] + ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
        tpl = ChatTemplate(ROOT / "serve" / "chat_template.jinja")

        class Unloadable(srv.MockEngine):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self._alive = True

            def alive(self):
                return self._alive

            def unload(self):
                self._alive = False

        with mock.patch.dict(os.environ, {"STRATA_BPE_CPP": "0"}):
            tok = st.Tokenizer(vocab, [], [1] * 256 + [3, 3, 3])
            svc = srv.Service(Unloadable(tok, "ok", max_context=16384), tok, tpl)
            svc.encode_prompt([{"role": "user", "content": "cache me " * 20}], None, {})
            self.assertGreater(len(svc.prompts.entries), 0)
            self.assertGreater(len(tok._piece_ids), 0)
            self.assertEqual(svc.unload(), "unloaded")
            self.assertEqual(len(svc.prompts.entries), 0)
            self.assertEqual(len(tok._piece_ids), 0)

        tok_default = st.Tokenizer(vocab, [], [1] * 256 + [3, 3, 3])
        svc_default = srv.Service(Unloadable(tok_default, "ok", max_context=16384), tok_default, tpl)
        svc_default.encode_prompt([{"role": "user", "content": "cache me " * 20}], None, {})
        self.assertGreater(len(svc_default.prompts.entries), 0)
        with mock.patch.object(tok_default, "clear_caches", wraps=tok_default.clear_caches) as spy:
            self.assertEqual(svc_default.unload(), "unloaded")
        self.assertEqual(len(svc_default.prompts.entries), 0)
        spy.assert_called_once()

    def test_bounded_pretty_json_matches_dumps_slice_exactly(self):
        for payload in (
            {"messages": [{"role": "user", "content": "short héllo 🚀"}]},
            {"messages": [{"role": "user", "content": "x" * 300_000}, {"role": "user", "content": "y" * 300_000}]},
        ):
            got, trunc = srv.Service._bounded_pretty_json(payload)
            full = json.dumps(payload, ensure_ascii=False, indent=2)
            self.assertEqual(got, full[:262144])
            self.assertEqual(trunc, len(full) > 262144)

    def test_telemetry_backs_off_when_idle_and_wakes_immediately_on_read_or_close(self):
        sampler = tel.Telemetry(extra=lambda: {"tok_s": 0.0})
        try:
            deadline = time.monotonic() + 3.0
            while not sampler.snapshot()["now"] and time.monotonic() < deadline:
                time.sleep(0.02)
            sampler._last_read = time.monotonic() - (sampler.IDLE_AFTER_S + 5.0)
            with sampler._wake:
                sampler._wake.notify_all()
            deadline = time.monotonic() + 3.0
            while not sampler._idle_wait and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(sampler._idle_wait)
            sampler.snapshot()
            deadline = time.monotonic() + 0.5
            while sampler._idle_wait and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertFalse(sampler._idle_wait)
        finally:
            sampler.close()
            sampler._thread.join(timeout=1.0)
            self.assertFalse(sampler._thread.is_alive())


class ControlAndPackagingDietTests(unittest.TestCase):
    def test_engine_hardlink_dedup_skips_corrupt_sources_and_passes_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            comp_root = Path(tmp) / "components"
            e_corrupt = comp_root / "engine" / "0.1.68-windows-x86_64-cuda"
            e_good = comp_root / "engine" / "0.1.69-windows-x86_64-cuda"
            e_new = comp_root / "engine" / "0.1.70-windows-x86_64-cuda"
            lib_bytes = b"SHARED_CUDA_LIB_" * 2048
            lib_sha = hashlib.sha256(lib_bytes).hexdigest()
            for folder, ver, corrupt in ((e_corrupt, "0.1.68", True), (e_good, "0.1.69", False), (e_new, "0.1.70", False)):
                folder.mkdir(parents=True)
                exe_bytes = f"EXE_{ver}".encode()
                (folder / "strata.exe").write_bytes(exe_bytes)
                (folder / "strata.exe").chmod(0o755)            # verify() wants an executable entry point on Linux and macOS
                bad = bytearray(lib_bytes)
                bad[0] ^= 0xFF
                (folder / "cudart.dll").write_bytes(bytes(bad) if corrupt else lib_bytes)
                (folder / "engine-component.json").write_text(json.dumps({
                    "schema_version": 2, "id": "strata-engine", "name": "strata-engine",
                    "version": ver, "platform": "windows-x86_64", "backend": "cuda",
                    "archs": ["sm_86"], "build_id": ver, "entrypoint": "strata.exe",
                    "files": [
                        {"path": "strata.exe", "sha256": hashlib.sha256(exe_bytes).hexdigest(), "bytes": len(exe_bytes)},
                        {"path": "cudart.dll", "sha256": lib_sha, "bytes": len(lib_bytes)},
                    ],
                    "signature": None,
                }), encoding="utf-8")

            saved = upd.dedupe_engine_files(ec.read_manifest(e_new), comp_root)
            self.assertEqual(saved, len(lib_bytes))
            self.assertEqual((e_good / "cudart.dll").stat().st_ino, (e_new / "cudart.dll").stat().st_ino)
            self.assertNotEqual((e_corrupt / "cudart.dll").stat().st_ino, (e_new / "cudart.dll").stat().st_ino)
            ec.verify(ec.read_manifest(e_new), full=True)

    def test_dflash2_unlinks_intermediate_bf16_pack_only_on_non_sycl(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            bf16 = drafting.target_path(data)
            selq4 = drafting.converted_path(data)
            bf16.parent.mkdir(parents=True)
            payload = b"SELQ4_OK" * 128
            sha = hashlib.sha256(payload).hexdigest()
            bf16.write_bytes(b"BF16_SRC" * 256)
            selq4.write_bytes(payload)
            with mock.patch.object(drafting, "PACK_BYTES_SELQ4", len(payload)), \
                 mock.patch.object(drafting, "CONVERTED_BYTES", len(payload)), \
                 mock.patch.object(drafting, "CONVERTED_SHA256", sha), \
                 mock.patch.object(drafting, "engine_has_selector_q4", return_value=True):
                with mock.patch.object(drafting, "detect_hardware", return_value=("sycl", ["arc_a"])):
                    drafting_fetch.convert_selector(data)
                    self.assertTrue(bf16.is_file())
                with mock.patch.object(drafting, "detect_hardware", return_value=("cuda", ["sm_120"])):
                    drafting_fetch.convert_selector(data)
                    self.assertFalse(bf16.exists())
                    self.assertTrue(selq4.is_file())

    def test_runtime_rotates_logs_over_10_mib_and_sweep_cleans_stale_partials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "app-1.server.log"
            log.write_bytes(b"x" * (rt.MAX_LOG_BYTES + 16))
            rt._rotate_log(log)
            self.assertFalse(log.exists())
            self.assertEqual((root / "app-1.server.log.1").stat().st_size, rt.MAX_LOG_BYTES + 16)

            partial_dir = root / "components" / ".updates" / "partial"
            partial_dir.mkdir(parents=True)
            stale = partial_dir / "old.part"
            fresh = partial_dir / "new.part"
            stale.write_bytes(b"1")
            fresh.write_bytes(b"2")
            old_t = time.time() - 90000
            os.utime(stale, (old_t, old_t))
            self.assertEqual(upd.sweep_stale_partials(root / "components"), ["old.part"])
            self.assertFalse(stale.exists())
            self.assertTrue(fresh.exists())

    def test_package_terminal_excludes_serve_tests_and_prunes_dead_stdlib(self):
        ignored = pt.ignore(str(ROOT / "serve"), ["server.py", "test_server.py", "test_web_math.js", "fixtures", "mcp_fake_server.py", "chat_golden.json", "frontend.py"])
        self.assertEqual(ignored, {"test_server.py", "test_web_math.js", "fixtures", "mcp_fake_server.py", "chat_golden.json"})

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            lib = bundle / "python" / "Lib"
            for mod in ("idlelib", "turtledemo", "tkinter", "ensurepip", "urllib"):
                (lib / mod).mkdir(parents=True)
                (lib / mod / "__init__.py").write_text("# stub\n")
            (bundle / "python" / "include").mkdir(parents=True)
            (bundle / "python" / "include" / "Python.h").write_text("\n")
            gone = pt.prune_python_stdlib(bundle, "windows-x86_64")
            self.assertGreaterEqual(len(gone), 5)
            self.assertTrue((lib / "urllib" / "__init__.py").is_file())
            self.assertFalse((lib / "tkinter").exists())
            self.assertFalse((bundle / "python" / "include").exists())

    def test_prune_old_engines_keeps_active_plus_one_previous_per_backend_and_skips_in_use(self):
        from strata_control import folder_use
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "components"
            eng = root / "engine"
            for ver in ("0.1.50", "0.1.51", "0.1.52", "0.1.53"):
                folder = eng / f"{ver}-windows-x86_64-cuda"
                folder.mkdir(parents=True)
                data = f"bin-{ver}".encode()
                (folder / "strata.exe").write_bytes(data)
                manifest = {
                    "schema_version": 2, "id": ec.COMPONENT_ID, "version": ver, "build_id": ver,
                    "platform": "windows-x86_64", "backend": "cuda", "archs": ["sm_86"], "entrypoint": "strata.exe",
                    "files": [{"path": "strata.exe", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}],
                }
                (folder / ec.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            hip_folder = eng / "0.1.48-windows-x86_64-hip"
            hip_folder.mkdir(parents=True)
            hip_data = b"hip-bin"
            (hip_folder / "strata.exe").write_bytes(hip_data)
            (hip_folder / ec.MANIFEST).write_text(json.dumps({
                "schema_version": 2, "id": ec.COMPONENT_ID, "version": "0.1.48", "build_id": "0.1.48",
                "platform": "windows-x86_64", "backend": "hip", "archs": ["gfx1100"], "entrypoint": "strata.exe",
                "files": [{"path": "strata.exe", "bytes": len(hip_data), "sha256": hashlib.sha256(hip_data).hexdigest()}],
            }), encoding="utf-8")

            active = ec.read_manifest(eng / "0.1.53-windows-x86_64-cuda")
            section = {"previous": "0.1.50-windows-x86_64-cuda"}
            # Hold 0.1.50 busy first: only 0.1.51 is pruned while 0.1.50 is in use
            with mock.patch.object(folder_use, "in_use", side_effect=lambda p: Path(p).name == "0.1.50-windows-x86_64-cuda"):
                removed1 = upd.prune_old_engines(root, active=active, section=section)
            self.assertEqual(removed1, ["0.1.51-windows-x86_64-cuda"])
            self.assertTrue((eng / "0.1.50-windows-x86_64-cuda").is_dir())
            self.assertTrue(hip_folder.is_dir(), "another GPU backend's engine is untouched")

            # Once 0.1.50 is idle, pruning removes 0.1.50 and updates section['previous'] to 0.1.52
            with mock.patch.object(folder_use, "in_use", return_value=False):
                removed2 = upd.prune_old_engines(root, active=active, section=section)
            self.assertEqual(removed2, ["0.1.50-windows-x86_64-cuda"])
            self.assertEqual(section["previous"], "0.1.52-windows-x86_64-cuda")
            remaining = sorted(p.name for p in eng.iterdir() if p.is_dir())
            self.assertEqual(remaining, [
                "0.1.48-windows-x86_64-hip",
                "0.1.52-windows-x86_64-cuda",
                "0.1.53-windows-x86_64-cuda",
            ])


if __name__ == "__main__":
    unittest.main()
