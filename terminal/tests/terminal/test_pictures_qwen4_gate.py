"""APP-QA (0.2.28) and #7905: the picture reader Vision.strata (0.9 GB) is fetched for no Qwen4 run today.

* a .strata tier on the standalone host where the engine reads no pictures (cuda / hip today): the plan has pictures off, so nothing is downloaded, written or said (the answer's mmproj is "", never a null);
* a run on the program `strata` (the GGUF builds of every quant name, every build on a Mac): `--vision` is a bare switch and the reader is the run config's "vision" section whose picture file came with the
  install; Vision.strata is not used there, so it is not downloaded either; the answer is the picture file the section names (or "" when it is not there).

    python -m pytest tests/terminal/test_pictures_qwen4_gate.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_control import pictures, qwen4_family as F  # noqa: E402


def config(tmp: Path, *, model_name: str, backend: str, model_file: str, section=None) -> Path:
    cfg = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": model_name, "backend": backend, "args": ["--model", str(tmp / model_file), "--ple-gguf", str(tmp / "ple.gguf"), "--vision"]}
    if section is not None:
        cfg["vision"] = section
    path = tmp / "strata-q4.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


class NoRunFetchesTheStrataReader(unittest.TestCase):
    def fetch(self, *, mmproj: bool = True, **kw):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(pictures, "_fetch_strata_vision", return_value={"fetched": True, "mmproj": "downloaded", "family": "qwen4-35b-a3b"}) as fetched:
            tmp = Path(d)
            engine = tmp / "engine"
            engine.mkdir()
            file = tmp / "mmproj-BF16.gguf"
            if mmproj:
                file.write_bytes(b"m")
            section = {"exe": str(tmp / "strata-vision.exe"), "mmproj": str(file), "model": str(tmp / "trunk40.gguf"), "gpu": True, "max_tokens": 1024}
            got = pictures.fetch(config(tmp, section=section, **kw), engine_dir=engine, asked="yes", data_dir=tmp)
            return got, fetched.call_count, str(file)

    def test_a_strata_tier_on_cuda_or_hip_fetches_nothing(self):
        for backend in ("cuda", "hip"):
            for build in F.BUILDS:
                with self.subTest(backend=backend, build=build):
                    got, calls, _ = self.fetch(model_name=F.model_key(build), backend=backend, model_file=F.build_file(build))
                    self.assertEqual(calls, 0, "the reader is not downloaded")
                    self.assertFalse(got["fetched"])
                    self.assertIsNone(got["vision"])
                    self.assertEqual(got["mmproj"], "")
                    self.assertEqual(got["note"], "")

    def test_the_gguf_builds_of_every_quant_name_and_a_mac_fetch_nothing_and_answer_with_the_section_file(self):
        names = [F.model_key(b) for b in F.GGUF_BUILDS] + ["qwen4-35b-a3b-ud-q8_0", "qwen4-35b-a3b-my-own-quant"]
        for name in names:
            with self.subTest(gguf=name):
                got, calls, file = self.fetch(model_name=name, backend="cuda", model_file="trunk40.gguf")
                self.assertEqual(calls, 0)
                self.assertEqual(got["mmproj"], file)
                self.assertFalse(got["fetched"])
        for build in F.BUILDS:
            with self.subTest(mac=build):
                got, calls, file = self.fetch(model_name=F.model_key(build), backend="metal", model_file=F.build_file(build))
                self.assertEqual(calls, 0)
                self.assertEqual(got["mmproj"], file)

    def test_a_section_whose_picture_file_is_gone_answers_empty(self):
        got, calls, _ = self.fetch(mmproj=False, model_name=F.model_key(F.GGUF_BUILDS[0]), backend="cuda", model_file="trunk40.gguf")
        self.assertEqual(calls, 0)
        self.assertEqual(got["mmproj"], "")

    def test_the_engine_table_it_follows(self):
        for build in F.BUILDS:
            self.assertFalse(F.vision_ready(build, "cuda"))
            self.assertFalse(F.vision_ready(build, "hip"))
            self.assertTrue(F.uses_standalone_host(build, "cuda"))
            self.assertFalse(F.uses_standalone_host(build, "metal"))
        for build in F.GGUF_BUILDS:
            self.assertTrue(F.vision_ready(build, "cuda"))
            self.assertFalse(F.uses_standalone_host(build, "cuda"))


if __name__ == "__main__":
    unittest.main()
