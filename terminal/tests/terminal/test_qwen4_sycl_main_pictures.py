"""The main `strata` route of a Qwen4 .strata tier reads pictures on Intel Arc (SYCL) - only with an engine package that holds the picture reader (owner item 3, 0.2.32).

Before: the SYCL q4_lite package held `strata` (and `strata-q4-lite`) only, so a tier that spills the card stayed on strata-q4-lite while Read pictures was on (MAIN_ROUTE_PICTURES["sycl"] was False).
Now the package may hold `strata-vision` (the CPU reader, tools/packaging/vision_cpu.py) and declares the capability word `strata_vision` in its manifest.  ONE ENGINE (owner, 2026-12-14): every tier on Intel runs on
the main `strata` (no SYCL q4-lite is packaged); the word decides only whether the main route reads pictures there.  The engine (installed, or the one the kept feed offers a PC that has none) that declares it
gets pictures on by default; an older installed package (0.1.79 / 0.1.80) runs the tier on the main route with pictures OFF until it is updated.

    python -m unittest terminal.tests.terminal.test_qwen4_sycl_main_pictures -v     (or pytest)
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
PACKAGING = TERMINAL.parent / "tools" / "packaging"
if str(PACKAGING) not in sys.path:
    sys.path.insert(0, str(PACKAGING))

import setup  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

ON, OFF = {F.QWEN4_ON_MAIN_ENV: "1"}, {F.QWEN4_ON_MAIN_ENV: "0"}
OLD = ("strata_on_main", "strata_tiers")                       # the 0.1.79 / 0.1.80 SYCL package: serves the tiers, runs the main route, holds no reader
NEW = ("strata_on_main", "strata_tiers", "strata_vision")     # the package with strata-vision


def declares(*words, exe="/eng/strata.exe"):
    return mock.patch("strata_control.shape_engine.installed", return_value=[SimpleNamespace(version="0.1.81", exe=Path(exe), raw={"features": list(words)})])


class RuleWithAnInstalledEngine(unittest.TestCase):
    def main(self, build, backend, vram, ram=64.0, **kw):
        return F.uses_main_converter(build, backend, env={}, vram_gib=vram, ram_gib=ram, **kw)

    def test_a_package_with_the_reader_sends_a_spilling_tier_with_pictures_on_to_the_main_route(self):
        with declares(*NEW):
            for build, gib in (("Compact", 12.0), ("Compact", 16.0), ("Balanced", 24.0), ("Ultra", 24.0)):
                self.assertTrue(self.main(build, "sycl", gib), (build, gib))                       # pictures not named: the default is on
                self.assertTrue(self.main(build, "sycl", gib, pictures=True), (build, gib))
                self.assertTrue(self.main(build, "sycl", gib, pictures=False), (build, gib))       # pictures off: as before
            self.assertTrue(F.vision_ready("Compact", "sycl", env=ON))                              # the forced main route reads pictures with the package's reader
            self.assertTrue(F.vision_ready("Compact", "sycl", env=OFF))                             # q4-lite on Intel reads pictures itself
            self.assertEqual(F.program_for("Compact", "sycl", env={}, vram_gib=12.0, ram_gib=64.0), F.GGUF_PROGRAM)

    def test_a_tier_that_fits_the_card_is_on_the_main_route_with_either_package(self):
        for words in (OLD, NEW):
            with declares(*words):
                self.assertTrue(self.main("Compact", "sycl", 32.0), words)                         # no fit rule any more
                self.assertTrue(self.main("Compact", "sycl", 32.0, pictures=False), words)

    def test_an_old_package_runs_the_main_route_with_pictures_off(self):
        """The reader depends on the installed package, not on the table: 0.1.79 / 0.1.80 hold no reader and declare no word.  No q4-lite is left to keep the pictures, so the tier is main with pictures off."""
        with declares(*OLD):
            for build, gib in (("Compact", 12.0), ("Compact", 16.0), ("Balanced", 24.0), ("Ultra", 24.0)):
                for pictures in (None, True, False):
                    self.assertTrue(self.main(build, "sycl", gib, pictures=pictures), (build, gib, pictures))
            self.assertFalse(F.vision_ready("Compact", "sycl", env=ON))                             # no reader: no pictures
            self.assertFalse(F.vision_ready("Compact", "sycl", env={}))
            self.assertFalse(F.main_route_reads_pictures("sycl"))
        with declares("strata_on_main"):                                                           # a package with only the main-route word: no reader either
            self.assertFalse(F.main_route_reads_pictures("sycl"))
        with declares(*NEW):
            self.assertTrue(F.vision_ready("Compact", "sycl", env={}))                              # the package with the reader: pictures on by default, as everywhere else

    def test_the_word_is_only_needed_on_intel(self):
        with declares("strata_on_main"):
            self.assertTrue(F.main_route_reads_pictures("cuda"))
            self.assertTrue(F.main_route_reads_pictures("hip"))
            self.assertTrue(F.main_route_reads_pictures(None))
            self.assertTrue(self.main("Compact", "cuda", 12.0, pictures=True))                    # NVIDIA is unchanged
            self.assertFalse(F.main_route_reads_pictures("sycl"))

    def test_the_table_and_the_word(self):
        self.assertTrue(F.MAIN_ROUTE_PICTURES["sycl"])
        self.assertEqual(F.MAIN_ROUTE_PICTURES_NEEDS_FLAG, ("sycl",))
        self.assertEqual(F.ENGINE_CAPABILITY_FLAGS["main_pictures"], "strata_vision")

    def test_the_reader_of_the_main_route_runs_on_the_cpu_on_intel(self):
        self.assertEqual(F.main_reader_kind("sycl"), "cpu")
        self.assertEqual(F.main_reader_kind("cuda"), "gpu")
        self.assertEqual(F.main_reader_kind("hip", vram_gb=32.0), "gpu") # #10504: >= 24 GB / UMA AMD uses GPU vision
        self.assertEqual(F.main_reader_kind("hip", vram_gb=16.0), "cpu") # < 23.5 GB discrete AMD stays on CPU vision
        self.assertEqual(F.main_reader_kind(None), "gpu")

    def test_the_update_hint_is_for_amd_only(self):
        for words in (OLD, NEW):
            with declares(*words):
                self.assertIsNone(F.tier_update_hint("Compact", "sycl", 16.0))                             # the update goes to the main route, faster, with either package


class RuleBeforeAnEngineIsInstalled(unittest.TestCase):
    """A fresh install judges the engine it is about to install: the kept feed's entry for this PC carries the package's words."""

    def planned(self, pkg):
        return (mock.patch("strata_control.shape_engine.installed", return_value=[]), mock.patch("strata_control.shape_engine.planned_package", return_value=pkg),
                mock.patch("strata_control.feed_models.cached_feed", return_value=object()))

    def check(self, features, want):
        pkg = SimpleNamespace(features=features, backend="sycl", variant="port", version="0.1.81")
        a, b, c = self.planned(pkg)
        with a, b, c:
            self.assertEqual(F.main_route_reads_pictures("sycl"), want, features)
            self.assertTrue(F.uses_main_converter("Compact", "sycl", env={}, vram_gib=12.0, ram_gib=64.0, pictures=True), features)          # the route is main whatever the entry says
            self.assertEqual(F.vision_ready("Compact", "sycl", env={}), want, features)

    def test_the_feed_entry_that_names_the_word_gives_pictures(self):
        self.check(("strata_on_main", "strata_tiers", "strata_vision"), True)
        self.check(("strata_on_main", "strata_vision"), True)

    def test_a_feed_entry_without_the_word_or_without_any_features_has_no_pictures(self):
        self.check(("strata_on_main", "strata_tiers"), False)
        self.check(None, False)                                                                    # an older feed: the port variant is judged by its own two words, never the reader

    def test_no_kept_feed_plans_the_reader_of_this_generation(self):
        """The Control's own per-backend defaults (PLANNED_FEATURES_BY_BACKEND) name the reader for sycl: the packages of this generation hold it (package_engine writes the word for a sycl q4_lite package that carries strata-vision)."""
        with mock.patch("strata_control.shape_engine.installed", return_value=[]), mock.patch("strata_control.shape_engine.planned_package", return_value=None), \
                mock.patch("strata_control.feed_models.cached_feed", return_value=None):
            self.assertIn("strata_vision", F.planned_features(None, "sycl"))
            self.assertTrue(F.main_route_reads_pictures("sycl"))
            self.assertNotIn("strata_vision", F.planned_features(None, "cuda"))                    # (NVIDIA needs no word: the table says it)


class MovedConfigGetsTheReader(unittest.TestCase):
    """qwen4_main_prepare_if_needed on an Intel q4-lite config with pictures (`--vision <file>`): the converted config carries the "vision" section with the package's CPU reader."""

    def run_prepare(self, words, *, with_reader=True, vision_section=None):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            strata, ple, mtp, vis = (root / n for n in ("Qwen4-35B-A3B-Compact.strata", "Qwen4-35B-A3B-PLE-Q4.gguf", "Qwen4-35B-A3B-MTP.strata", "Qwen4-35B-A3B-Vision.strata"))
            for p in (strata, ple, mtp, vis):
                p.write_bytes(b"x")
            eng = root / "engine"
            eng.mkdir()
            (eng / "strata.exe").write_bytes(b"x")
            if with_reader:
                (eng / "strata-vision.exe").write_bytes(b"x")
            tok = {n: root / n for n in F.TOKENIZER_FILES}
            for p in tok.values():
                p.write_text("{}", encoding="utf-8")
            cfg = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact", "backend": "sycl",
                   "args": ["--model", str(strata), "--ple-gguf", str(ple), "--max-ctx", "65536", "--vision", str(vis)], F.MTP_CONFIG_KEY: str(mtp), F.MTP_MODE_KEY: "auto"}
            if vision_section is not None:
                cfg["vision"] = vision_section

            def fake_run(cmd, cwd=None, env=None, check=True, quiet=False):
                tool = Path(cmd[1]).name
                if tool == "qwen4_strata_to_gguf.py":
                    out = Path(cmd[cmd.index("--out") + 1]); out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(b"GGUF")
                elif tool == "iq_pack.py":
                    out = Path(cmd[cmd.index("--out") + 1]); (out / "tokenizer").mkdir(parents=True, exist_ok=True); (out / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
                    (out / "native_experts.txt").write_text("# v4\n", encoding="utf-8")
                elif tool == "qwen4_strata_pack_fix.py":
                    (Path(cmd[2]) / "native_experts.txt").write_text("# strata native experts v6 (n_expert 256)\n", encoding="utf-8")
                elif tool == "qwen4_mtp_strata_rt.py":
                    out = Path(cmd[cmd.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
                    (out / "dense.bin").write_bytes(b"d"); (out / "dense.txt").write_text("t f32 1 1 0 4\n", encoding="utf-8")
                    (out / "experts.txt").write_text(f"format q4s\nstrata_file {mtp}\n", encoding="utf-8")
                elif tool == "qwen4_vision_strata_to_gguf.py":
                    out = Path(cmd[cmd.index("--out") + 1]); out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(b"MMPROJ")

            with declares(*words, exe=str(eng / "strata.exe")), mock.patch.object(setup, "run", side_effect=fake_run), mock.patch.object(setup, "qwen4_ensure_zstd"):
                out = setup.qwen4_main_prepare_if_needed(cfg, tok=tok, free_bytes=50_000_000_000, env=ON, vram_gib=12.0)
            return cfg, out, eng

    def test_the_package_reader_is_written_as_a_cpu_reader(self):
        cfg, out, eng = self.run_prepare(NEW)
        self.assertTrue(F.is_main_converted_config(out))
        self.assertIn("--vision", out["args"])
        vis = out["vision"]
        self.assertEqual(Path(vis["exe"]), eng / "strata-vision.exe")
        self.assertFalse(vis["gpu"])                                                                # the CPU reader: no --gpu (it would exit 3 on a build without a GPU backend)
        self.assertEqual(vis["max_tokens"], setup.VISION["gpu"]["max_tokens"])                      # the Qwen4 picture budget (#9359): 1024 as q4-lite and the CUDA main route, NOT the CPU reader's 300
        self.assertEqual(vis["max_tokens"], 1024)
        self.assertEqual(vis["mmproj"], str(F.main_paths(Path(cfg["args"][1]).parent, "Compact")["mmproj"]))

    def test_a_kept_picture_budget_wins_whichever_reader_kept_it(self):
        for kept in ({"exe": "x", "gpu": True, "max_tokens": 700}, {"exe": "x", "gpu": False, "max_tokens": 700}, {"exe": "x", "max_tokens": 700}):
            _cfg, out, _eng = self.run_prepare(NEW, vision_section=kept)
            self.assertEqual((out["vision"]["max_tokens"], out["vision"]["gpu"]), (700, False), kept)
        _cfg, out, _eng = self.run_prepare(NEW, vision_section={"exe": "x", "gpu": False, "max_tokens": 1024})
        self.assertEqual(out["vision"]["max_tokens"], 1024)

    def test_the_budget_rule_is_one_rule(self):
        """setup.qwen4_main_prepare / install: --vision-tokens, else the kept value, else 1024.  The CUDA GPU-reader call is the one it always was."""
        for kind in ("gpu", "cpu"):
            self.assertEqual(setup.qwen4_main_vision_tokens(None, None, kind), 1024, kind)
            self.assertEqual(setup.qwen4_main_vision_tokens(None, {"gpu": True, "max_tokens": 700}, kind), 700, kind)
            with mock.patch.object(setup, "ok"):
                self.assertEqual(setup.qwen4_main_vision_tokens(1500, {"gpu": True, "max_tokens": 700}, kind), 1500, kind)       # --vision-tokens wins
        self.assertEqual(setup.qwen4_main_vision_tokens(None, {"gpu": False, "max_tokens": 700}, "cpu"), 700)       # a CPU section kept 700: the CPU reader of the main route carries it
        self.assertEqual(setup.qwen4_main_vision_tokens(None, {"gpu": False, "max_tokens": 700}, "gpu"), 1024)      # unchanged for the GPU reader: a CPU section's budget is not carried (as before)

    def test_a_q4_lite_config_without_a_budget_moves_with_the_default(self):
        """An Intel q4-lite config keeps no picture budget of its own (the engine reads `--vision <file>` at its own 1024): it moves with 1024."""
        cfg, out, _eng = self.run_prepare(NEW)
        self.assertNotIn("vision", cfg)
        self.assertEqual(out["vision"]["max_tokens"], 1024)

    def test_an_old_package_has_no_reader_so_the_converted_config_has_no_vision_section(self):
        cfg, out, _eng = self.run_prepare(OLD, with_reader=False)
        self.assertNotIn("vision", out)
        self.assertNotIn("--vision", out["args"])


class UpdateFromAnIntelQ4LiteConfigWithPictures(unittest.TestCase):
    """The 0.2.31 Intel install: a saved q4-lite config with Read pictures on (`--vision <Vision.strata>`) and the v2 file.  The v3 Update moves it to the main route only when the installed package holds
    the reader; with an old package nothing about the route changes (and nothing is converted or downloaded for it)."""

    V2, V3 = b"v2" * 500, b"v3" * 800

    def setUp(self):
        import hashlib
        self.td = tempfile.TemporaryDirectory()
        self.folder = Path(self.td.name) / "qwen4-35b-a3b"
        self.folder.mkdir()
        compact = "Qwen4-35B-A3B-Compact.strata"
        self.patches = [mock.patch.dict(F.FILES, {compact: (len(self.V3), hashlib.sha256(self.V3).hexdigest())}),
                        mock.patch.dict(F.FILES_V2, {compact: (len(self.V2), hashlib.sha256(self.V2).hexdigest())}),
                        mock.patch.object(F, "route_ram_gib", return_value=64.0),
                        mock.patch("strata_control.qwen4_update.engine_plan", lambda cfg, components=None: None)]
        for p in self.patches:
            p.start()
        self.path = self.folder / compact
        self.path.write_bytes(self.V2)
        self.path.with_name(compact + ".done").write_text(f"sha256 {hashlib.sha256(self.V2).hexdigest()}", encoding="utf-8")
        (self.folder / F.PLE_FILES["Q4"]).write_bytes(b"ple")
        (self.folder / F.VISION_FILE).write_bytes(b"vis")
        self.cfg_path = Path(self.td.name) / "strata-qwen4-35b-a3b-compact.json"
        self.cfg = {"model_name": F.model_key("Compact"), "exe": "component:strata-q4-lite/strata-q4-lite", "backend": "sycl",
                    "args": ["--model", str(self.path), "--ple-gguf", str(self.folder / F.PLE_FILES["Q4"]), "--max-ctx", "32768", "--vision", str(self.folder / F.VISION_FILE)]}
        self.cfg_path.write_text(json.dumps(self.cfg), encoding="utf-8")

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.td.cleanup()

    def update(self, words):
        def fetch(new):
            Path(new).parent.mkdir(parents=True, exist_ok=True)
            Path(new).write_bytes(self.V3)

        def prepare(cfg, **kw):
            mp = F.main_paths(self.folder, "Compact")
            return {**cfg, "exe": "component:strata-q4-lite", "args": F.main_engine_args(mp, self.folder / F.PLE_FILES["Q4"], ctx=32768, kv="int8", vision=True, build="Compact", backend="sycl"),
                    "vision": F.main_vision_section("strata-vision.exe", mp, 300, gpu=False)}
        with declares(*words), mock.patch.object(setup, "qwen4_main_prepare_if_needed", side_effect=prepare) as prep:
            res = setup.qwen4_update_tier(self.cfg_path, fetch=fetch, free_bytes=10 ** 12, running=lambda p: False, vram_gib=16.0, env={})
        return res, prep

    def test_an_old_package_moves_the_tier_to_the_main_route_with_pictures_off(self):
        """One engine (owner 2026-12-14): the old package holds no reader and no q4-lite is left, so the v3 update goes to the main route and the pictures are dropped, said once."""
        res, prep = self.update(OLD)
        self.assertEqual((res["updated"], res["route_changed"], res["rebuilt"]), (True, True, True), res)
        prep.assert_called_once()
        self.assertEqual(self.path.read_bytes(), self.V3)

    def test_a_package_with_the_reader_moves_it_to_the_main_route(self):
        res, prep = self.update(NEW)
        self.assertEqual((res["updated"], res["route_changed"], res["rebuilt"]), (True, True, True), res)
        prep.assert_called_once()
        self.assertTrue(F.is_main_converted_config(json.loads(self.cfg_path.read_text(encoding="utf-8"))))

    def test_a_package_with_the_reader_and_a_card_that_fits_moves_it_too(self):
        with declares(*NEW), mock.patch.object(setup, "qwen4_main_prepare_if_needed", side_effect=lambda cfg, **kw: {**cfg, "exe": "component:strata-q4-lite", "args": ["--pack", "p", "--native", "x/main/c/Compact.gguf", "--native-dense-gguf", "x/main/c/Compact.gguf", "--kv-grow"]}) as prep:
            res = setup.qwen4_update_tier(self.cfg_path, fetch=lambda new: (Path(new).parent.mkdir(parents=True, exist_ok=True), Path(new).write_bytes(self.V3)), free_bytes=10 ** 12,
                                          running=lambda p: False, vram_gib=32.0, env={})
        prep.assert_called_once()
        self.assertTrue(res["route_changed"], res)


class PackagerWord(unittest.TestCase):
    def test_package_engine_declares_the_word_for_a_sycl_q4_lite_package_with_the_reader(self):
        import package_engine
        self.assertEqual(package_engine.MAIN_PICTURES_FEATURE, F.ENGINE_CAPABILITY_FLAGS["main_pictures"])
        self.assertEqual(package_engine.capability_words("q4_lite", "sycl", has_reader=True), ["strata_on_main", "strata_vision"])
        self.assertEqual(package_engine.capability_words("q4_lite", "sycl", ["strata_tiers"], has_reader=True), ["strata_on_main", "strata_tiers", "strata_vision"])
        self.assertEqual(package_engine.capability_words("q4_lite", "sycl", has_reader=False), ["strata_on_main"])           # 0.1.79 / 0.1.80 shape

    def test_no_other_package_gets_the_word(self):
        import package_engine
        for shape, backend in (("q4_lite", "cuda"), ("q4_lite", "hip"), ("q4_lite", "metal"), ("", "sycl"), ("hy4", "sycl"), ("inkling2", "sycl"), ("", "cuda")):
            self.assertNotIn("strata_vision", package_engine.capability_words(shape, backend, has_reader=True), (shape, backend))

    def test_the_packagers_build_the_reader_and_keep_the_word(self):
        pack = PACKAGING
        for name in ("build_sycl_windows.py",):          # (the strata-q4-lite port packagers are gone since 0.2.34)
            text = (pack / name).read_text(encoding="utf-8")
            self.assertIn("vision_cpu.build(", text, name)
            self.assertIn('"--include", "strata-vision.exe"', text, name)
            self.assertIn("--no-reader", text, name)
        for name in ("build_sycl_linux.sh",):
            text = (pack / name).read_text(encoding="utf-8")
            self.assertIn("tools/packaging/vision_cpu.py", text, name)
            self.assertIn("READER", text, name)
        for gone in ("build_sycl_port_windows.py", "build_sycl_port_linux.sh"):
            self.assertFalse((pack / gone).exists(), gone)

    def test_the_cpu_reader_flags_have_no_gpu_backend(self):
        import vision_cpu
        for windows in (True, False):
            flags = vision_cpu.configure_flags(symbols=True, windows=windows)
            for off in ("-DSTRATA_VISION_CUDA=OFF", "-DSTRATA_VISION_HIP=OFF", "-DSTRATA_VISION_SYCL=OFF", "-DSTRATA_PORTABLE=ON", "-DSTRATA_KEEP_SYMBOLS=ON"):
                self.assertIn(off, flags)
            self.assertEqual("-DCMAKE_CXX_COMPILER=cl" in flags, windows)
        self.assertNotIn("-DSTRATA_KEEP_SYMBOLS=ON", vision_cpu.configure_flags(symbols=False, windows=False))


if __name__ == "__main__":
    unittest.main()
