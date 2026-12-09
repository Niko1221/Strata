"""GitHub #5266: an engine update's test start is TEXT ONLY.  On a Blackwell card the new engine's picture reader crashed at its start (0xC0000005); the test start included it (the run config's "vision"
section made the server start the reader even with --vision taken out of the args), so the whole engine update was rejected, on every try, since 0.1.60.  The test asks one thing: does the engine start and
answer a token.

    python -m pytest tests/terminal/test_engine_update_text_only_5266.py
"""
from __future__ import annotations

import inspect
import unittest

from strata_control import updater


def reporter_config() -> dict:
    return {"exe": "component:strata-engine", "model_name": "qwen3.8-flash-next-iq3_s", "ui_vision_enabled": False, "backend": "cuda",
            "args": ["--native", "C:/m/m-00001-of-00003.gguf", "--vision", "--vision-device", "cpu", "--mtp", "C:/m/mtp", "--spec", "4", "--max-context", "32768"],
            "vision": {"exe": "C:/Strata/components/engine/0.1.55-cuda13/strata-vision.exe", "mmproj": "C:/m/mmproj-BF16.gguf", "model": "C:/m/m.gguf", "gpu": True},
            "qwen4_mtp": "C:/m/mtp-rt", "qwen4_mtp_mode": "auto", "qwen4_mtp_spec": 3}


class TextOnlyTestStart(unittest.TestCase):
    def test_no_reader_no_draft_layer(self):
        cfg = reporter_config()
        out = updater.text_only_test_config(cfg)
        self.assertNotIn("vision", out)
        self.assertIs(out["ui_vision_enabled"], False)                          # the server then adds no --vision of its own for a missing section
        self.assertIs(out["mtp"], False)
        self.assertEqual(out["drafting"], "off")
        for key in ("qwen4_mtp", "qwen4_mtp_mode", "qwen4_mtp_spec"):
            self.assertNotIn(key, out)
        self.assertEqual(out["model_name"], cfg["model_name"])                  # the model, its files and the rest are the run config's own
        self.assertEqual(out["args"][:2], ["--native", "C:/m/m-00001-of-00003.gguf"])

    def test_the_config_on_disk_is_not_changed_and_a_config_without_pictures_still_works(self):
        cfg = reporter_config()
        updater.text_only_test_config(cfg)
        self.assertIn("vision", cfg)
        self.assertNotIn("mtp", cfg)
        plain = {"exe": "component:strata-engine", "args": ["--native", "m"]}
        out = updater.text_only_test_config(plain)
        self.assertEqual(out["args"], ["--native", "m"])
        self.assertNotIn("vision", plain)

    def test_the_test_start_uses_it_and_light_args_still_drop_the_vision_flag(self):
        self.assertIn("text_only_test_config(cfg)", inspect.getsource(updater.default_test_start))
        self.assertNotIn("--vision", updater.light_test_args(reporter_config()["args"]))


if __name__ == "__main__":
    unittest.main()
