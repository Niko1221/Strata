"""Inkling-2-Mini: the picture reader (the Vision shard) is optional.  With pictures on (the app sends vision=yes by default) a Vision file that is not there and cannot be fetched
stopped the install with the download's error; it is now one warning, pictures off, and the model installs and starts."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve()
TERMINAL = HERE.parents[2]
sys.path.insert(0, str(TERMINAL))

import setup  # noqa: E402
from strata_control import inkling_family  # noqa: E402
from tests.terminal.test_inkling_gguf_import import make_fake_strata, write_fake_o200k_files  # noqa: E402


class VisionIsOptional(unittest.TestCase):

    def install(self, vision_fails: bool):
        gpu = {"index": 0, "name": "NVIDIA GeForce RTX 3090", "vendor": "nvidia", "vram_gb": 24.0, "count": 1}
        warned: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, install_dir, eng_dir = root / "data", root / "install", root / "eng"
            for d in (data_dir, install_dir, eng_dir):
                d.mkdir()
            (eng_dir / inkling_family.EXE).write_bytes(b"exe")
            args_ns = argparse.Namespace(model="SQ-20", family="inkling-2-mini", context=65536, vision="yes", yes=True, no_start=True, gguf_dir=None,
                                         models_dir=str(data_dir / "models"), data_dir=str(data_dir), backend=None, gpu=None, host=None, api_key=None,
                                         browser=None, port=8080)

            def fake_fetch(_a, name, folder, _own):
                if vision_fails and name == inkling_family.VISION_FILE:
                    raise SystemExit(1)                       # download() ended with fail()
                folder.mkdir(parents=True, exist_ok=True)
                p = folder / name
                p.write_bytes(make_fake_strata())
                write_fake_o200k_files(folder)
                return p

            with mock.patch.object(setup, "home", return_value=install_dir), \
                 mock.patch.object(setup, "data_folder_for", return_value=(data_dir, "explicit")), \
                 mock.patch.object(setup, "pip_install"), \
                 mock.patch.object(setup, "free_gb", return_value=500.0), \
                 mock.patch.object(setup, "inkling_fetch", side_effect=fake_fetch), \
                 mock.patch.object(setup, "inkling_fetch_dflash2", return_value=None), \
                 mock.patch.object(setup, "inkling_tokenizer_dir", return_value=root / "tok"), \
                 mock.patch.object(setup, "warn", lambda m="", *x: warned.append(str(m))), \
                 mock.patch.object(setup, "engine_step", return_value=(None, eng_dir, {"component": "strata-inkling"}, [], gpu, "none")), \
                 mock.patch.object(setup, "engine_exe", return_value="component:strata-inkling"), \
                 mock.patch.object(setup, "write_run_script", return_value=install_dir / "run.bat"):
                rc = setup.install_inkling2(args_ns, "inkling-2-mini", gpu, False, False, None, False, 8080, 64.0, None)
            self.assertEqual(rc, 0)
            cfg = json.loads(next(install_dir.glob("strata-inkling-2-mini-*.json")).read_text(encoding="utf-8"))
        return cfg, warned

    def test_a_vision_shard_that_cannot_be_fetched_is_pictures_off(self):
        cfg, warned = self.install(vision_fails=True)
        self.assertNotIn("--vision", cfg["args"])
        self.assertTrue(any("images will not work" in w for w in warned), warned)

    def test_with_the_vision_shard_pictures_are_on(self):
        cfg, _warned = self.install(vision_fails=False)
        self.assertIn("--vision", cfg["args"])


if __name__ == "__main__":
    unittest.main()
