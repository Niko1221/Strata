"""Owner (pictures): "If they tick the box for reading images, the vision should be downloaded", and a load is never refused because of pictures.  The vision files of a Qwen4 model are fetched with the model again
(strata_control.pictures.fetch, what the app's Load calls: the 0.9 GB Qwen4-35B-A3B-Vision.strata, once), for every tier and backend; where the engine cannot read pictures yet (a .strata tier on cuda / hip) the start drops
the `--vision` flag and the model runs without pictures; a fetch that fails (offline, disk, checksum) is an error the app turns into "the model is loaded without picture reading" (never a refusal).
(The no-fetch commits "the 0.9 GB picture reader is not fetched when the plan turns pictures off" made the app refuse every load with Read pictures ticked: reverted.)

    python -m pytest tests/terminal/test_pictures_qwen4_fetch.py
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

from serve import qwen4_kind as K  # noqa: E402
from strata_control import pictures, qwen4_family as F  # noqa: E402


def config(tmp: Path, *, model_name: str, backend: str, model_file: str) -> Path:
    cfg = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": model_name, "backend": backend, "args": ["--model", str(tmp / model_file), "--ple-gguf", str(tmp / "ple.gguf"), "--vision"]}
    path = tmp / "strata-q4.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


class VisionIsFetchedWithTheModel(unittest.TestCase):
    def fetch(self, *, side_effect=None, **kw):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(pictures, "_fetch_strata_vision", side_effect=side_effect,
                                                                   return_value={"mmproj": str(Path(d) / F.VISION_FILE), "vision": None, "fetched": True, "note": "", "data_dir": d, "family": "qwen4-35b-a3b"}) as fetched:
            tmp = Path(d)
            engine = tmp / "engine"
            engine.mkdir()
            got = pictures.fetch(config(tmp, **kw), engine_dir=engine, asked="yes", data_dir=tmp)
            return got, fetched.call_count

    def test_a_strata_tier_on_every_backend_fetches_the_reader(self):
        for backend in ("cuda", "hip", "metal"):
            for build in F.BUILDS:
                with self.subTest(backend=backend, build=build):
                    got, calls = self.fetch(model_name=F.model_key(build), backend=backend, model_file=F.build_file(build))
                    self.assertEqual(calls, 1, "the picture reader is downloaded with pictures asked for")
                    self.assertTrue(got["mmproj"] and not got["mmproj"].startswith("--"), "a value the app writes after --vision")
                    self.assertEqual(Path(got["mmproj"]).name, F.VISION_FILE)

    def test_a_failed_fetch_is_an_error_the_app_answers_with_a_load_without_pictures(self):
        for code in ("offline", "disk", "failed", "checksum"):
            with self.subTest(code=code):
                with self.assertRaises(pictures.PicturesError) as raised:
                    self.fetch(side_effect=pictures.PicturesError(code, pictures.WORDS[code]), model_name=F.model_key("Balanced"), backend="cuda", model_file=F.build_file("Balanced"))
                self.assertEqual(raised.exception.code, code)
                self.assertTrue(str(raised.exception))


class TheStartDropsWhatTheEngineCannotRead(unittest.TestCase):
    """with the reader fetched and `--vision <Vision.strata>` in the run config, a .strata tier on cuda / hip starts without the flag (the standalone engine takes none yet): pictures ticked never stops a load"""

    def test_the_standalone_host_gets_no_vision_flag(self):
        for backend in ("cuda", "hip"):
            for build in F.BUILDS:
                with self.subTest(backend=backend, build=build):
                    cfg = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "model_name": F.model_key(build), "backend": backend, "drafting": "off",
                           "args": ["--model", f"C:/m/{F.build_file(build)}", "--ple-gguf", "C:/m/ple.gguf", "--max-ctx", "32768", "--vision", "C:/m/Qwen4-35B-A3B-Vision.strata"]}
                    with mock.patch("builtins.print"):
                        args = K.strata_engine_args(cfg, None, announce=True)
                    self.assertNotIn("--vision", args)
                    self.assertNotIn("C:/m/Qwen4-35B-A3B-Vision.strata", args)
                    self.assertEqual(args[args.index("--max-ctx") + 1], "32768", "the rest of the start is untouched")


if __name__ == "__main__":
    unittest.main()
