"""strata launch --video on|off: opt-in videos through Strata's own picture reader (serve: Vision.video)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

import setup  # noqa: E402
from strata_cli.launch import runner as R  # noqa: E402
from strata_cli.launch import settings as S  # noqa: E402

READER = {"exe": "strata-vision.exe", "mmproj": "mmproj.gguf", "model": "model.gguf", "gpu": False, "max_tokens": 300}


class TestVideoChoice(unittest.TestCase):
    def test_off_by_default_and_kept_in_a_preset(self):
        self.assertIsNone(S.LaunchSettings().video)
        s = S.LaunchSettings(family="qwen", model="iq3_xxs", video="on")
        self.assertEqual(S.LaunchSettings.from_dict(s.to_dict()).video, "on")

    def test_setup_writes_the_vision_sections_video_key(self):
        cfg = {"args": ["--vision"], "vision": dict(READER)}
        self.assertIs(setup.with_video_choice(cfg, "on")["vision"]["video"], True)
        self.assertNotIn("video", setup.with_video_choice({**cfg, "vision": {**READER, "video": True}}, "off")["vision"])
        self.assertIs(setup.with_video_choice(cfg, None), cfg)                     # not given: as built
        no_reader = {"args": ["--vision", "x.strata"]}                              # a .strata Vision shard: no reader section
        self.assertIs(setup.with_video_choice(no_reader, "on"), no_reader)
        hy4 = {"vision": {"exe": "x"}}                                              # not Strata's own reader (no mmproj)
        self.assertIs(setup.with_video_choice(hy4, "on"), hy4)

    def test_write_config_applies_the_choice(self):
        old = setup.VIDEO_CHOICE
        try:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "strata-x.json"
                setup.VIDEO_CHOICE = "on"
                setup.write_config(p, {"args": ["--vision"], "vision": dict(READER)})
                self.assertIs(json.loads(p.read_text(encoding="utf-8"))["vision"]["video"], True)
                setup.VIDEO_CHOICE = None
                setup.write_config(p, {"args": ["--vision"], "vision": dict(READER)})
                self.assertNotIn("video", json.loads(p.read_text(encoding="utf-8"))["vision"])
        finally:
            setup.VIDEO_CHOICE = old

    def test_the_command_preview_shows_the_choice(self):
        cfg = {"args": ["--vision"], "vision": dict(READER)}
        self.assertIs(R.apply_choices(cfg, S.LaunchSettings(family="qwen", video="on"))["vision"]["video"], True)
        self.assertNotIn("video", R.apply_choices(cfg, S.LaunchSettings(family="qwen"))["vision"])
        self.assertNotIn("video", cfg["vision"])                                    # the installed config is not touched


if __name__ == "__main__":
    unittest.main()
