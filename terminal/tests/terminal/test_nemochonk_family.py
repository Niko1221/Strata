"""NemoChonk-Nano-95B-A7B: the family module (pins, token ids, reasoning words, sources, file helpers), the one switch (`released`), the shape engine and the manifest / model-list recognition."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
from unittest import mock
import unittest
from sparse_sized import sparse_sized
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import nemochonk_family as F
from strata_control import shape_engine, strata_manifest


class Pins(unittest.TestCase):
    def test_the_four_packs_and_the_tokenizer_files_are_pinned(self):
        self.assertEqual(
            set(F.FILES),
            {
                F.MODEL_FILES["Ultra"],
                F.MODEL_FILES["Compact"],
                F.MODEL_FILES["CHiPS-Ultra"],
                F.MODEL_FILES["CHiPS-Compact"],
                F.DMTP5_FILE,
                F.VISION_FILE,
            },
        )
        for name, (size, sha) in {**F.FILES, **F.TOKENIZER_FILES}.items():
            self.assertGreater(size, 0, name)
            self.assertRegex(sha, r"^[0-9a-f]{64}$", name)
        self.assertEqual(round(F.gib_of(F.MODEL_FILES["Ultra"]), 2), 47.22)
        self.assertEqual(round(F.gib_of(F.MODEL_FILES["Compact"]), 2), 35.53)
        self.assertEqual(round(F.gib_of(F.DMTP5_FILE), 2), 1.00)
        self.assertEqual(round(F.gib_of(F.VISION_FILE), 2), 1.62)

    def test_names_and_builds(self):
        self.assertEqual(F.FAMILY, "nemochonk")
        self.assertEqual(F.model_key("Compact"), "nemochonk-compact")
        self.assertEqual(F.build_of_model_name("nemochonk-ultra"), "Ultra")
        self.assertEqual(F.build_of_model_name("nemochonk-compact"), "Compact")
        self.assertEqual(F.build_of_model_name("nemochonk"), "Ultra")
        self.assertIsNone(F.build_of_model_name("ling-3.2-air-sq-96"))
        self.assertEqual(F.build_of_file("C:/m/NemoChonk-Nano-95B-A7B-Compact.strata"), "Compact")
        self.assertFalse(F.DEFAULT_DMTP5)                               # release decision 2026-12-18: drafting is net slower on every measured device, so it is opt-in
        self.assertEqual(F.files_of("Compact"), [F.MODEL_FILES["Compact"], F.VISION_FILE])
        self.assertEqual(F.files_of("Compact", dmtp5=True), [F.MODEL_FILES["Compact"], F.VISION_FILE, F.DMTP5_FILE])
        self.assertEqual(F.files_of("Ultra", vision=False, dmtp5=False), [F.MODEL_FILES["Ultra"]])
        with self.assertRaises(KeyError):
            F.build_file("Small")

    def test_path_checks(self):
        self.assertTrue(F.is_nemochonk_model_path("D:/x/NemoChonk-Nano-95B-A7B-Ultra.strata"))
        self.assertFalse(F.is_nemochonk_model_path("D:/x/Ling-3.2-Air-SQ-96.strata"))
        self.assertTrue(F.is_companion_path("D:/x/" + F.DMTP5_FILE))
        self.assertTrue(F.is_companion_path("D:/x/" + F.VISION_FILE))
        self.assertFalse(F.is_nemochonk_path("D:/x/" + F.VISION_FILE))
        with tempfile.TemporaryDirectory() as d:
            gg = Path(d) / "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL.gguf"
            gg.write_bytes(b"GGUF")
            mtp = Path(d) / "mtp-NemoChonk-Q8_0.gguf"
            mtp.write_bytes(b"GGUF")
            self.assertTrue(F.is_nemochonk_path(gg))
            self.assertFalse(F.is_nemochonk_path(mtp))
            self.assertEqual(F.community_size(gg), "UD-Q4_K_XL")
            self.assertEqual(F.community_size(Path(d) / "NemoChonk-MXFP4_MOE.gguf"), "MXFP4_MOE")
            self.assertEqual(F.community_size(Path(d) / "NemoChonk-Nano-95B-A7B-IQ2_XXS.gguf"), "IQ2_XXS")
            self.assertEqual(F.community_size(Path(d) / "NemoChonk-Nano-95B-A7B-UD-IQ2_XXS.gguf"), "UD-IQ2_XXS")
            self.assertEqual(F.community_size(Path(d) / "NemoChonk-Nano-95B-A7B-UD-IQ4_XS.gguf"), "UD-IQ4_XS")
            self.assertEqual(F.community_size(Path(d) / "NemoChonk-Nano-95B-A7B-IQ3_XS.gguf"), "IQ3_XS")
            self.assertEqual(F.community_size(Path(d) / "NemoChonk-x.gguf"), "GGUF")
            self.assertEqual(F.local_model_in(d), gg)

    def test_original_folder_is_the_safetensors_size(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "params.json").write_text("{}", encoding="utf-8")
            (Path(d) / "tekken.json").write_text("{}", encoding="utf-8")
            self.assertEqual(F.community_size(d), F.SAFETENSORS_SIZE)
            self.assertEqual(F.local_model_in(d), Path(d))

    def test_explicit_model_path_coexists_when_compact_and_ultra_share_a_folder(self):
        with tempfile.TemporaryDirectory() as d:
            c = Path(d) / F.MODEL_FILES["Compact"]
            u = Path(d) / F.MODEL_FILES["Ultra"]
            v = Path(d) / F.VISION_FILE
            c.write_bytes(b"STRP")
            u.write_bytes(b"STRP")
            v.write_bytes(b"STRP")
            self.assertEqual(F.local_model_in(c), c)
            self.assertEqual(F.local_model_in(u), u)
            self.assertIsNone(F.local_model_in(v))
            self.assertIsNone(F.local_model_in(d))
            self.assertEqual(F.local_model_in(d, build="Compact"), c)
            self.assertEqual(F.local_model_in(d, build="Ultra"), u)


class Tokens(unittest.TestCase):
    """The ids come from the model's own tekken.json: the integration pack's text puts [THINK] at 32/33, the file has [ARGS] 32, [CALL_ID] 33, [THINK] 34, [/THINK] 35."""

    def test_the_ids(self):
        self.assertEqual((F.TOOL_CALLS_ID, F.ARGS_ID, F.CALL_ID_ID, F.THINK_ID, F.THINK_END_ID), (9, 32, 33, 34, 35))
        self.assertEqual((F.MODEL_SETTINGS_ID, F.MODEL_SETTINGS_END_ID, F.BOS_ID, F.EOS_ID), (36, 37, 1, 2))
        self.assertEqual(F.TOKEN_TEXTS[F.THINK_ID], "[THINK]")
        self.assertEqual(F.TOKEN_TEXTS[F.ARGS_ID], "[ARGS]")
        self.assertEqual(F.TOKEN_TEXTS[F.TOOL_CALLS_ID], "[TOOL_CALLS]")

    def test_sampling_defaults_follow_the_model_card(self):
        d = F.SAMPLING_DEFAULTS
        self.assertEqual((d["temperature"], d["top_p"], d["min_p"]), (1.0, 1.0, 0.005))
        self.assertEqual((d["repetition_penalty"], d["frequency_penalty"], d["presence_penalty"]), (1.0, 0.0, 0.0))

    def test_reasoning_words(self):
        self.assertEqual(F.reasoning_level(None), "high")
        self.assertEqual(F.reasoning_level("xhigh"), "max")
        self.assertEqual(F.reasoning_level("medium"), "high")
        self.assertEqual(F.reasoning_level("minimal"), "low")
        self.assertIsNone(F.reasoning_level("none"))
        self.assertIsNone(F.reasoning_level("off"))
        self.assertIsNone(F.reasoning_level(False))
        self.assertEqual(F.reasoning_level("nonsense"), "high")
        self.assertEqual(F.REASONING_LEVELS, ("low", "high", "max"))


class Sources(unittest.TestCase):
    def setUp(self):
        # the by-hand and on-disk cases are about a build whose shipped file says released:false; the real file is released:true (0.2.35)
        self._tmp = tempfile.TemporaryDirectory()
        unreleased = Path(self._tmp.name) / "nemochonk-sources-unreleased.json"
        unreleased.write_text(json.dumps({"released": False, "sources": []}), encoding="utf-8")
        self._real = F.SOURCES_FILE
        self._unreleased = unreleased

    def tearDown(self):
        self._tmp.cleanup()

    def _patched(self):
        return mock.patch.object(F, "SOURCES_FILE", self._unreleased)

    def test_the_shipped_file_is_released_and_lists_the_three_sources(self):
        self.assertTrue(F.released())
        self.assertEqual([s.get("site") for s in F.sources(env={})], ["huggingface.co", "modelscope.cn", "modelscope.ai"])
        self.assertTrue(F.shown(env={}))

    def test_not_released_uses_no_shipped_source(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            p.write_text(json.dumps({"released": False, "sources": json.loads(F.SOURCES_FILE.read_text(encoding="utf-8"))["sources"]}), encoding="utf-8")
            self.assertFalse(F.released(p))
            self.assertEqual(F.sources(env={}, shipped=p), [])

    def test_a_source_by_hand_and_the_show_switch(self):
        env = {F.SOURCE_ENV: "https://example.org/nc/"}
        with self._patched():
            self.assertEqual(F.sources(env=env), [{"kind": "http", "base": "https://example.org/nc", "files": {}}])
            self.assertTrue(F.shown(env=env))
            self.assertTrue(F.shown(env={F.SHOW_ENV: "1"}))
            self.assertFalse(F.shown(env={F.SHOW_ENV: "0"}))

    def test_released_file_gives_hf_and_two_modelscope_urls(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            p.write_text(json.dumps({"released": True, "sources": json.loads(F.SOURCES_FILE.read_text(encoding="utf-8"))["sources"]}), encoding="utf-8")
            srcs = F.sources(env={}, shipped=p)
            self.assertEqual([s.get("site") for s in srcs], ["huggingface.co", "modelscope.cn", "modelscope.ai"])
            self.assertTrue(F.released(p))
            urls = [F.urls_for(F.MODEL_FILES["Ultra"], s)[0] for s in srcs]
            self.assertTrue(urls[0].startswith("https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/resolve/main/NemoChonk-Nano-95B-A7B-Ultra.strata"))
            self.assertIn("modelscope", urls[1])
            tok = F.urls_for("tekken.json", srcs[0])[0]
            self.assertTrue(tok.endswith("/tokenizer/tekken.json"))

    def test_files_on_disk_make_it_show(self):
        with tempfile.TemporaryDirectory() as d, self._patched():
            self.assertFalse(F.shown(env={}, folder=d))
            name = F.DMTP5_FILE
            with open(Path(d) / name, "wb") as f:
                sparse_sized(f, F.FILES[name][0])                       # a sparse file of the pinned size
            self.assertEqual(set(F.local_files(d)), {name})
            self.assertTrue(F.shown(env={}, folder=d))


class Engine(unittest.TestCase):
    def test_shape_and_component(self):
        self.assertIn(shape_engine.NEMOCHONK_SHAPE, shape_engine.CUSTOM_SHAPES)
        self.assertEqual(shape_engine.component_id("nemochonk"), "strata-nemochonk")
        self.assertEqual(shape_engine.shape_of_component("strata-nemochonk"), "nemochonk")
        self.assertTrue(shape_engine.exe_name("nemochonk", target="windows-x86_64").endswith("strata-nemochonk.exe"))
        self.assertEqual(shape_engine.exe_name("nemochonk", target="linux-x86_64"), "strata-nemochonk")
        self.assertEqual(shape_engine.reference("nemochonk"), "component:strata-nemochonk")

    def test_manifest_words_name_the_family_before_the_size_guess(self):
        self.assertEqual(strata_manifest.family_of_manifest({"arch": "nemochonk_nano_v31"}), strata_manifest.NEMOCHONK)
        # the released Compact / Ultra files (.strata v3.1): the model is named under "architecture" and nothing else names it
        released = {"architecture": "nemochonk_mistral5_nano_95b_a7b", "format_version": "strata_v3.1_c1.2", "tier": "compact"}
        self.assertEqual(strata_manifest.family_of_manifest(released), strata_manifest.NEMOCHONK)
        self.assertEqual(strata_manifest.family_from_hints("NemoChonk-Nano-95B-A7B-Ultra.strata", 50_699_124_736), strata_manifest.NEMOCHONK)
        self.assertEqual(strata_manifest.family_from_hints("something.strata", 50_699_124_736), strata_manifest.HY4)       # the old size guess is unchanged for other names

    def test_updater_names_the_component(self):
        from strata_control import updater
        self.assertEqual(updater._config_component_id({"arch": "nemochonk", "args": []}), "strata-nemochonk")
        self.assertEqual(updater._config_component_id({"exe": "C:/e/strata-nemochonk.exe", "args": []}), "strata-nemochonk")
        self.assertEqual(updater._config_component_id({"args": ["--model", "C:/m/NemoChonk-Nano-95B-A7B-Ultra.strata"]}), "strata-nemochonk")


    def test_serve_tokenizer_dir_falls_back_when_model_dir_is_read_only(self):
        # #10337: when MODEL_PATH parent is read-only (:ro in Docker) and lacks tokenizer-serve/vocab.json, fall back to writable data_dir
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory(prefix="strata-nc-ro-") as td:
            root = Path(td)
            ro_dir = root / "ro_models"
            ro_dir.mkdir()
            data_dir = root / "writable_data"
            data_dir.mkdir()
            pack = ro_dir / F.MODEL_FILES["Compact"]
            # Writable case: beside the model
            self.assertEqual(F.serve_tokenizer_dir(pack, data_dir=data_dir), ro_dir / F.SERVE_TOKENIZER_DIR)
            # Read-only case: falls back into data_dir
            real_w = F._dir_writable
            with mock.patch.object(F, "_dir_writable", side_effect=lambda p: False if str(ro_dir) in str(p) else real_w(p)):
                got = F.serve_tokenizer_dir(pack, data_dir=data_dir)
                self.assertEqual(got, data_dir / "models" / F.FAMILY / F.SERVE_TOKENIZER_DIR)
            # Pre-populated vocab.json inside read-only dir: still reused directly
            (ro_dir / F.SERVE_TOKENIZER_DIR).mkdir()
            (ro_dir / F.SERVE_TOKENIZER_DIR / "vocab.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(F, "_dir_writable", return_value=False):
                self.assertEqual(F.serve_tokenizer_dir(pack, data_dir=data_dir), ro_dir / F.SERVE_TOKENIZER_DIR)


if __name__ == "__main__":
    unittest.main()
