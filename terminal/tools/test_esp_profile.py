"""Tests for the experimental-speed-projection profile (strata_control/esp.py) and setup's Qwen4-35B-A3B choice
(setup.qwen4_esp): the flags come from the JSON beside the vector, Flash-Next's start is unchanged, and the Qwen4
vector stays off unless it is chosen.

    python -m unittest tools.test_esp_profile
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402
from strata_control import esp, qwen4_family  # noqa: E402

FLASH_NEXT_ARGS = ["--control-vector-layer-range", "4", "44", "--cvec-mode", "project", "--cvec-dir", "per-layer"]


def quiet(fn, *args, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kw)


class Profile(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.gguf = Path(self.dir.name) / "v.gguf"
        self.gguf.write_bytes(b"GGUF")

    def tearDown(self):
        self.dir.cleanup()

    def test_without_a_json_flash_next_gets_its_old_flags(self):
        a = esp.engine_args(self.gguf)
        self.assertEqual(a[:2], ["--control-vector-scaled", f"{self.gguf}:1.0"])
        self.assertEqual(a[2:], FLASH_NEXT_ARGS)

    def test_the_shipped_flash_next_json_gives_the_same_flags(self):
        shipped = ROOT / "data" / "experimental-speed-projection" / "Qwen3.8-Flash-Next-experimental-speed-projection.json"
        if not shipped.is_file():
            self.skipTest("the Flash-Next package is not in this checkout")
        self.gguf.with_suffix(".json").write_text(shipped.read_text(encoding="utf-8"), encoding="utf-8")
        self.assertEqual(esp.engine_args(self.gguf)[2:], FLASH_NEXT_ARGS)

    def test_the_json_beside_the_vector_sets_scale_and_range(self):
        self.gguf.with_suffix(".json").write_text(json.dumps({"scale": 1.25, "layer_range": [8, 33], "note": "x"}), encoding="utf-8")
        a = esp.engine_args(self.gguf)
        self.assertEqual(a[1], f"{self.gguf}:1.25")
        self.assertEqual(a[2:5], ["--control-vector-layer-range", "8", "33"])
        self.assertEqual(a[5:], ["--cvec-mode", "project", "--cvec-dir", "per-layer"])

    def test_a_vector_without_a_json_takes_the_models_default(self):
        a = esp.engine_args(self.gguf, qwen4_family.ESP_DEFAULT)
        self.assertEqual(a[2:5], ["--control-vector-layer-range", "8", "33"])

    def test_rank_two_lists_the_second_file_and_keeps_them_apart(self):
        (Path(self.dir.name) / "v2.gguf").write_bytes(b"GGUF")
        self.gguf.with_suffix(".json").write_text(json.dumps({"layer_range": [8, 33], "extra_files": ["v2.gguf"], "combine": "separate"}), encoding="utf-8")
        a = esp.engine_args(self.gguf)
        self.assertEqual(a[:4], ["--control-vector-scaled", f"{self.gguf}:1.0", "--control-vector-scaled", f"{Path(self.dir.name) / 'v2.gguf'}:1.0"])
        self.assertEqual(a[-2:], ["--cvec-combine", "separate"])
        self.assertEqual(a[4:7], ["--control-vector-layer-range", "8", "33"])

    def test_the_shipped_qwen4_package_gives_two_separate_projections(self):
        d = ROOT / "data" / "experimental-speed-projection"
        first = d / qwen4_family.ESP_FILE
        if not first.is_file():
            self.skipTest("the Qwen4 package is not in this checkout")
        a = esp.engine_args(first, qwen4_family.ESP_DEFAULT)
        second = d / json.loads(first.with_suffix(".json").read_text(encoding="utf-8"))["extra_files"][0]
        self.assertTrue(second.is_file())
        self.assertEqual(a[:4], ["--control-vector-scaled", f"{first}:1.0", "--control-vector-scaled", f"{second}:1.0"])
        self.assertEqual(a[4:], ["--control-vector-layer-range", "8", "33", "--cvec-mode", "project", "--cvec-dir", "per-layer",
                                 "--cvec-combine", "separate"])

    def test_a_second_file_without_separate_is_summed_as_before(self):
        self.gguf.with_suffix(".json").write_text(json.dumps({"extra_files": ["v2.gguf"], "extra_scales": [0.5]}), encoding="utf-8")
        a = esp.engine_args(self.gguf)
        self.assertIn(f"{Path(self.dir.name) / 'v2.gguf'}:0.5", a)
        self.assertNotIn("--cvec-combine", a)

    def test_a_broken_json_falls_back_to_the_default(self):
        self.gguf.with_suffix(".json").write_text("{not json", encoding="utf-8")
        self.assertEqual(esp.engine_args(self.gguf)[2:], FLASH_NEXT_ARGS)


class Qwen4Choice(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = Path(self.dir.name)
        self.esp_dir = mock.patch.object(setup, "ESP_VECTOR", self.d / "Qwen3.8-Flash-Next-experimental-speed-projection.gguf")
        self.esp_dir.start()

    def tearDown(self):
        self.esp_dir.stop()
        self.dir.cleanup()

    def args(self, choice=None, yes=True):
        return types.SimpleNamespace(experimental_speed_projection=choice, yes=yes)

    def test_no_question_and_off_when_the_vector_does_not_ship(self):
        with mock.patch.object(setup, "ask") as ask:
            self.assertIsNone(quiet(setup.qwen4_esp, self.args()))
        ask.assert_not_called()

    def test_off_by_default_when_it_ships(self):
        (self.d / qwen4_family.ESP_FILE).write_bytes(b"GGUF")
        self.assertIsNone(quiet(setup.qwen4_esp, self.args()))          # --yes takes the default: n

    def test_on_picks_the_shipped_vector(self):
        (self.d / qwen4_family.ESP_FILE).write_bytes(b"GGUF")
        self.assertEqual(quiet(setup.qwen4_esp, self.args("on")), self.d / qwen4_family.ESP_FILE)

    def test_off_wins_over_a_shipped_vector(self):
        (self.d / qwen4_family.ESP_FILE).write_bytes(b"GGUF")
        self.assertIsNone(quiet(setup.qwen4_esp, self.args("off")))

    def test_an_own_file_is_taken_as_given(self):
        own = self.d / "mine.gguf"
        own.write_bytes(b"GGUF")
        self.assertEqual(quiet(setup.qwen4_esp, self.args(str(own))), own.resolve())


if __name__ == "__main__":
    unittest.main()
