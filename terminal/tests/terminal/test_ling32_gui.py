"""What the app (the host's Control calls) needs of Ling-3.2-Air beyond the launcher: the picture reader fetched by Load (strata_control/pictures.py), the platform codes of the
Models row (tools/strata_mcp.py ling32_platform: no speed figure, Intel lights up when the engine family names it), and the install arguments (`--mtp on|off`, `--tier`)."""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from strata_control import ling32_family, pictures

ROOT = Path(__file__).resolve().parents[2]


def tiny_files(names):
    table, data = dict(ling32_family.FILES), {}
    for i, name in enumerate(names):
        blob = (name.encode() * 50)[: 1000 + i * 77]
        table[name] = (len(blob), hashlib.sha256(blob).hexdigest())
        data[name] = blob
    return table, data


class Picture(unittest.TestCase):
    def test_family_of_knows_ling_by_ask_arch_exe_and_name(self):
        g = Path("Ling-3.2-Air-SQ-96.strata")
        self.assertEqual(pictures.family_of({}, g, "ling-3.2-air"), "ling-3.2-air")
        self.assertEqual(pictures.family_of({"arch": "ling32"}, None), "ling-3.2-air")
        self.assertEqual(pictures.family_of({"exe": "C:/x/strata-ling32.exe"}, None), "ling-3.2-air")
        self.assertEqual(pictures.family_of({"model_name": "ling-3.2-air-sq-96"}, None), "ling-3.2-air")
        self.assertEqual(pictures.family_of({"arch": "inkling2_loop"}, None), "inkling-2-mini")      # the others keep their answers
        self.assertEqual(pictures.family_of({"arch": "hy4flash"}, None), "hy4-flash")

    def test_load_fetches_the_vision_shard_once_over_http_and_reuses_it(self):
        names = (ling32_family.MODEL_FILE, ling32_family.VISION_FILE)
        table, data = tiny_files(names)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            served = root / "served"
            served.mkdir()
            for name, blob in data.items():
                (served / name).write_bytes(blob)

            class Quiet(http.server.SimpleHTTPRequestHandler):
                def log_message(self, *args):
                    pass

            class Server(http.server.ThreadingHTTPServer):
                allow_reuse_address = True

            srv = Server(("127.0.0.1", 0), functools.partial(Quiet, directory=str(served)))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                model_dir = root / "data" / "models" / "ling-3.2-air"
                model_dir.mkdir(parents=True)
                (model_dir / ling32_family.MODEL_FILE).write_bytes(data[ling32_family.MODEL_FILE])
                eng = root / "strata-ling32"
                eng.write_bytes(b"exe")
                vis = model_dir / ling32_family.VISION_FILE
                cfg_path = root / "strata-ling-3.2-air-sq-96.json"
                cfg_path.write_text(json.dumps({"exe": str(eng), "arch": "ling32", "model_name": "ling-3.2-air-sq-96", "tokenizer": str(root / "tok"),
                                                "args": ["--model", str(model_dir / ling32_family.MODEL_FILE), "--ctx", "131072"]}), encoding="utf-8")
                with mock.patch.object(ling32_family, "FILES", table), mock.patch.dict(os.environ, {"STRATA_LING32_SOURCE": f"http://127.0.0.1:{srv.server_address[1]}", "STRATA_NO_ACQUIRE": ""}):
                    got = pictures.fetch(cfg_path, engine_dir=root, asked="yes", data_dir=root / "data", family="ling-3.2-air")
                    self.assertTrue(got["fetched"])
                    self.assertEqual(Path(got["mmproj"]), vis)
                    self.assertEqual(vis.read_bytes(), data[ling32_family.VISION_FILE])
                    self.assertIsNone(got["vision"])                  # the reader is inside the program: the host writes `--vision FILE` into the arguments
                    self.assertEqual(got["family"], "ling-3.2-air")
                    again = pictures.fetch(cfg_path, engine_dir=root, asked="yes", data_dir=root / "data", family="ling-3.2-air", online=lambda url: self.fail("the verified file is reused"))
                    self.assertFalse(again["fetched"])
                    self.assertEqual(Path(again["mmproj"]), vis)
            finally:
                srv.shutdown()
                srv.server_close()


class PresignedSource(unittest.TestCase):
    def test_a_pre_signed_link_that_refuses_head_is_downloaded_with_a_ranged_get(self):
        """The private Ling source is pre-signed GET links: a HEAD request answers 403.  The size then comes from a one-byte ranged GET and the file arrives."""
        import setup
        body = bytes(range(256)) * 400

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_HEAD(self):
                self.send_response(403)
                self.end_headers()

            def do_GET(self):
                rng = self.headers.get("Range")
                start, end = 0, len(body) - 1
                if rng:
                    a, b = rng.split("=")[1].split("-")
                    start, end = int(a), int(b) if b else len(body) - 1
                chunk = body[start:end + 1]
                self.send_response(206 if rng else 200)
                self.send_header("Content-Length", str(len(chunk)))
                if rng:
                    self.send_header("Content-Range", f"bytes {start}-{start + len(chunk) - 1}/{len(body)}")
                self.end_headers()
                self.wfile.write(chunk)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"STRATA_NO_ACQUIRE": ""}):
                dst = Path(d) / "x.bin"
                setup.download(f"http://127.0.0.1:{srv.server_address[1]}/x.bin", dst, "x.bin")
                self.assertEqual(dst.read_bytes(), body)
        finally:
            srv.shutdown()
            srv.server_close()


class ControlModeTokenizer(unittest.TestCase):
    def test_the_app_installer_may_run_the_engines_export_tokenizer_when_its_python_has_no_zstd(self):
        """Found by the real-model run: the bundled Python reads no zstd, the fallback `strata-ling32 --export-tokenizer` was refused by Control mode ("only runs its bundled preparation
        tools"), and the tools folder was not on the path for `import ling32_tokenizer` at all."""
        import setup
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            eng = root / ("strata-ling32.exe" if os.name == "nt" else "strata-ling32")
            eng.write_bytes(b"")
            model = root / "Ling-3.2-Air-SQ-96.strata"
            model.write_bytes(b"STRATA\x00\x01" + b"\x00" * 4088)
            out = root / "tok"
            seen = []

            def fake_subproc(cmd, **kw):
                seen.append(cmd)
                raw = Path(cmd[3])
                raw.mkdir(parents=True, exist_ok=True)
                (raw / "tokenizer.hf.json").write_text("{}", encoding="utf-8")
                (raw / "chat_template.jinja").write_text("T", encoding="utf-8")
                return mock.Mock(returncode=0, stdout="")

            if str(ROOT / "tools") not in sys.path:
                sys.path.insert(0, str(ROOT / "tools"))
            import ling32_tokenizer
            with mock.patch.object(setup, "CONTROL", True), mock.patch.object(setup, "say"), mock.patch("subprocess.run", side_effect=fake_subproc), \
                    mock.patch.object(ling32_tokenizer, "read_manifest", side_effect=RuntimeError("no zstd")), mock.patch.object(ling32_tokenizer, "convert_files", return_value={}):
                got = setup.ling32_tokenizer_dir(model, out, eng)
            self.assertEqual(got, out)
            self.assertEqual(seen[0][:2], [str(eng), "--export-tokenizer"])

    def test_the_tools_folder_is_put_on_the_path_before_the_import(self):
        text = (ROOT / "setup.py").read_text(encoding="utf-8")
        body = text[text.index("def ling32_tokenizer_dir"):][:1800]
        self.assertLess(body.index('sys.path.insert(0, str(ROOT / "tools"))'), body.index("import ling32_tokenizer"))


class BackendOfAMixedPc(unittest.TestCase):
    def test_an_amd_integrated_gpu_beside_an_nvidia_card_does_not_make_it_a_hip_install(self):
        """Found by the Windows run on the owner PC (RTX 5070 + an AMD integrated GPU): setup wrote backend hip and asked for a HIP engine that does not exist there."""
        import setup
        a = mock.Mock(backend=None)
        amd_igpu = [{"name": "AMD Radeon(TM) Graphics", "vram_gb": 0.5}]
        self.assertEqual(setup.ling32_backend(a, False, amd_igpu), "cuda")        # NVIDIA chosen (the default): the AMD card is only there
        self.assertEqual(setup.ling32_backend(a, True, amd_igpu), "hip")          # the AMD cards chosen
        self.assertEqual(setup.ling32_backend(a, False, []), "cuda")


class OnAMac(unittest.TestCase):
    """Found by the real run on the Mac (m1002): the Mac model table had no Ling row, and the Mac's setup paths (the app's Control mode, `strata setup`) sent it to the Qwen installer or to the NVIDIA check."""

    def _mac_hw(self, ram_gib: float) -> dict:
        return {"ram_gb": ram_gib, "cpu": {"name": "Apple M5 Max", "cores": 18, "avx2": None, "avx512": None},
                "gpus": [{"index": 0, "name": "Apple M5 Max", "vendor": "apple", "vram_gb": 0.0, "unified_gb": ram_gib, "arch": "apple-gpu", "problem": None, "usable": True}],
                "mac": {"chip": "Apple M5 Max", "macos": "27.2", "unified_gb": ram_gib}, "nvidia_smi": False}

    def test_the_mac_model_table_lists_ling_with_the_whole_model_in_memory_and_pictures(self):
        from tools import strata_mcp as M
        with mock.patch.dict(os.environ, {"STRATA_LING32_SHOW": "1"}):
            s = M.Strata(ROOT)
            fam = next(f for f in s.model_table(self._mac_hw(128.0)) if f["family"] == "ling-3.2-air")
            size = fam["sizes"][0]
            self.assertEqual((size["model"], size["id"], size["images"], fam["images"]), ("SQ-96", "ling-3.2-air-sq-96", True, True))
            row = size["ling32"]
            self.assertEqual((row["backend"], row["mac"], row["engine_exists"], row["tier"]), ("metal", True, True, "A"))
            self.assertFalse(row["notes"][0]["below"])
            small = next(f for f in s.model_table(self._mac_hw(64.0)) if f["family"] == "ling-3.2-air")["sizes"][0]["ling32"]
            self.assertTrue(small["notes"][0]["below"])                      # a smaller Mac is warned, never refused

    def test_the_mac_paths_of_setup_go_to_the_ling_installer(self):
        text = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn("def mac_ling32_setup(a)", text)
        self.assertIn("return install_ling32_air(a, a.family or ling32_family.FAMILY, gpu, False, False, None, False, a.port or 8080, ram, None)", text)
        at = text.index("if sys.platform == \"darwin\":\n        if a.family in HY4_FAMILIES")
        block = text[at:text.index("return mac_control_setup(a)", at) + len("return mac_control_setup(a)")]     # the whole Mac block, however many families it has
        self.assertLess(block.index("return mac_ling32_setup(a)"), block.index("return mac_control_setup(a)"), "Ling goes before the Qwen-only Control path")
        self.assertIn("and not _ling_ask:", text, "`strata setup` on a Mac does not send Ling to metal/setup_mac.py")


class ContextOfTheInstalledModel(unittest.TestCase):
    def test_the_context_comes_from_ling32s_own_flag(self):
        from strata_control import models
        cfg = {"arch": "ling32", "model_name": "ling-3.2-air-sq-96", "args": ["--model", "m.strata", "--ctx", "131072"]}
        row = models._summary("ling-3.2-air-sq-96", Path("strata-ling-3.2-air-sq-96.json"), b"{}", cfg, {"ok": True, "components": [], "issues": []})
        self.assertEqual(row["context_tokens"], 131072)


class PlatformCodes(unittest.TestCase):
    def setUp(self):
        from tools import strata_mcp
        self.row = strata_mcp.Strata.ling32_platform if hasattr(strata_mcp, "Strata") else None
        self.mcp = strata_mcp

    def platform(self, cards, vram, ram, unified=False):
        cls = next(c for c in vars(self.mcp).values() if isinstance(c, type) and hasattr(c, "ling32_platform"))
        return cls.ling32_platform(cards, vram, ram, unified)

    def codes(self, out):
        return [n["code"] for n in out["notes"]]

    def test_nvidia_is_plain_and_the_draft_layer_is_on_by_default(self):
        out = self.platform([{"vendor": "nvidia", "vram_gb": 24.0, "usable": True, "arch": "sm_120", "name": "RTX 5090"}], 24.0, 64.0)
        self.assertEqual((out["backend"], out["engine_exists"], out["notes"], out["mtp_default"], out["mac"]), ("cuda", True, [], True, False))

    def test_a_small_card_has_the_draft_layer_off_by_default(self):
        out = self.platform([{"vendor": "nvidia", "vram_gb": 8.0, "usable": True, "arch": "sm_86", "name": "RTX 3050"}], 8.0, 32.0)
        self.assertEqual(self.codes(out), ["mtp_off_small_card"])
        self.assertFalse(out["mtp_default"])

    def test_old_nvidia_cards_are_named(self):
        out = self.platform([{"vendor": "nvidia", "vram_gb": 16.0, "usable": True, "arch": "sm_70", "name": "Tesla V100"}], 16.0, 64.0)
        self.assertEqual(out["notes"][0], {"code": "old_nvidia", "cards": ["Tesla V100"]})

    def test_amd_levels(self):
        tested = self.platform([{"vendor": "amd", "vram_gb": 32.0, "usable": True, "arch": "gfx1201:sramecc-:xnack-"}], 32.0, 64.0)
        self.assertEqual((tested["backend"], tested["engine_exists"], self.codes(tested)), ("hip", True, []))
        self.assertEqual(self.codes(self.platform([{"vendor": "amd", "vram_gb": 24.0, "usable": True, "arch": "gfx1100"}], 24.0, 64.0)), ["amd_compiled"])
        self.assertEqual(self.codes(self.platform([{"vendor": "amd", "vram_gb": 8.0, "usable": True, "arch": "gfx1030"}], 8.0, 32.0)), ["amd_compiled", "mtp_off_small_card"])     # the release HIP package holds code for gfx1030..1032 (ling32_family.HIP_COMPILED)
        self.assertEqual(self.codes(self.platform([{"vendor": "amd", "vram_gb": 8.0, "usable": True, "arch": "gfx906"}], 8.0, 32.0)), ["amd_unsupported", "mtp_off_small_card"])      # no code for a Vega card

    def test_a_mac_keeps_everything_in_memory_and_the_advice_is_the_one_sentence(self):
        small = self.platform([{"vendor": "apple", "vram_gb": 0.0, "unified_gb": 64.0, "usable": True, "arch": "apple-gpu"}], None, 64.0, True)
        self.assertEqual((small["backend"], small["mac"], small["engine_exists"]), ("metal", True, True))
        note = small["notes"][0]
        self.assertEqual((note["code"], note["below"], note["advice"]), ("mac_memory", True, ling32_family.metal_ram_advice()))
        self.assertEqual(small["mac_advice"], ling32_family.metal_ram_advice())
        big = self.platform([{"vendor": "apple", "vram_gb": 0.0, "unified_gb": 128.0, "usable": True, "arch": "apple-gpu"}], None, 128.0, True)
        self.assertFalse(big["notes"][0]["below"])

    def test_intel_has_no_engine_until_the_family_names_the_backend(self):
        card = [{"vendor": "intel", "vram_gb": 16.0, "usable": True, "arch": "xe", "name": "Arc B70"}]
        # the Intel engine ships (0.2.25): the row says so and carries no "no Intel engine yet" note (GUI-LING's B70 app run found the note beside a working row)
        out = self.platform(card, 16.0, 64.0)
        self.assertEqual((out["backend"], out["engine_exists"]), ("sycl", True))
        self.assertNotIn("intel_no_engine", self.codes(out))
        with mock.patch.object(ling32_family, "BACKENDS", tuple(b for b in ling32_family.BACKENDS if b != "sycl")), mock.patch.object(ling32_family, "SYCL_ENGINE_SHIPPED", False):
            off = self.platform(card, 16.0, 64.0)                                                   # the switches off: the old words
        self.assertEqual((off["engine_exists"], self.codes(off)[0]), (False, "intel_no_engine"))

    def test_no_card_is_said_and_no_text_carries_a_speed_figure(self):
        out = self.platform([], None, 32.0)
        self.assertIn("no_card", self.codes(out))
        text = json.dumps(out)
        self.assertNotIn("tok/s", text)

    def test_the_fit_row_carries_the_platform_fields(self):
        from strata_cli.launch.catalog import Catalog
        with mock.patch.dict(os.environ, {"STRATA_LING32_SHOW": "1"}), tempfile.TemporaryDirectory() as d:
            cat = Catalog(src=ROOT, root=Path(d))
            row = cat.strata.ling32_fit_row("SQ-96", 64.0, [{"vendor": "nvidia", "vram_gb": 24.0, "usable": True, "arch": "sm_120", "name": "RTX 5090"}])
            for key in ("tier", "placement", "mode", "feasible", "backend", "engine_exists", "notes", "mtp_default", "mac"):
                self.assertIn(key, row)
            self.assertEqual(row["backend"], "cuda")


class InstallArguments(unittest.TestCase):
    def test_the_install_tool_takes_mtp_and_tier_for_ling_only(self):
        from tools import strata_mcp
        schema = next(t for t in strata_mcp.TOOLS if t["name"] == "strata_install")["inputSchema"]["properties"] if hasattr(strata_mcp, "TOOLS") else None
        if schema is not None:
            self.assertEqual(schema["tier"]["enum"], ["auto", "A", "B", "C"])
            self.assertEqual(schema["mtp"]["enum"], ["on", "off"])
        text = (ROOT / "tools" / "strata_mcp.py").read_text(encoding="utf-8")
        self.assertIn('if tier in ("A", "B", "C") and md.get("ling32"):', text)
        self.assertIn('if mtp in ("on", "off") and (not md.get("hy4") or md.get("gguf")) and not md.get("inkling"):', text)


if __name__ == "__main__":
    unittest.main()
