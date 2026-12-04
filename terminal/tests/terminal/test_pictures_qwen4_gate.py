"""APP-QA (0.2.28): with Read pictures ticked on a backend whose engine cannot read pictures for Qwen4's .strata tiers (cuda / hip today), the Load fetched the 0.9 GB picture reader and then started with pictures off.
The plan has pictures off there, so strata_control.pictures.fetch does not download the reader: nothing is written, nothing is said.  A tier where the engine reads pictures (a Mac) and the UD GGUF builds keep fetching it.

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


def config(tmp: Path, *, model_name: str, backend: str, model_file: str) -> Path:
    cfg = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": model_name, "backend": backend, "args": ["--model", str(tmp / model_file), "--ple-gguf", str(tmp / "ple.gguf")]}
    path = tmp / "strata-q4.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


class ReaderIsFetchedOnlyWhereTheEngineReadsPictures(unittest.TestCase):
    def fetch(self, **kw):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(pictures, "_fetch_strata_vision", return_value={"fetched": True, "family": "qwen4-35b-a3b"}) as fetched:
            tmp = Path(d)
            engine = tmp / "engine"
            engine.mkdir()
            got = pictures.fetch(config(tmp, **kw), engine_dir=engine, asked="yes", data_dir=tmp)
            return got, fetched.call_count

    def test_a_strata_tier_on_cuda_or_hip_fetches_nothing(self):
        for backend in ("cuda", "hip"):
            for build in F.BUILDS:
                with self.subTest(backend=backend, build=build):
                    got, calls = self.fetch(model_name=F.model_key(build), backend=backend, model_file=F.build_file(build))
                    self.assertEqual(calls, 0, "the reader is not downloaded")
                    self.assertFalse(got["fetched"])
                    self.assertIsNone(got["vision"])
                    self.assertEqual(got["note"], "")

    def test_a_mac_tier_and_the_gguf_builds_still_fetch_it(self):
        for build in F.BUILDS:
            with self.subTest(mac=build):
                got, calls = self.fetch(model_name=F.model_key(build), backend="metal", model_file=F.build_file(build))
                self.assertEqual(calls, 1)
                self.assertTrue(got["fetched"])
        for build in F.GGUF_BUILDS:
            with self.subTest(gguf=build):
                got, calls = self.fetch(model_name=F.model_key(build), backend="cuda", model_file="trunk40.gguf")
                self.assertEqual(calls, 1)

    def test_the_engine_table_it_follows(self):
        for build in F.BUILDS:
            self.assertFalse(F.vision_ready(build, "cuda"))
            self.assertFalse(F.vision_ready(build, "hip"))
            self.assertTrue(F.vision_ready(build, "metal"))
        for build in F.GGUF_BUILDS:
            self.assertTrue(F.vision_ready(build, "cuda"))


if __name__ == "__main__":
    unittest.main()
