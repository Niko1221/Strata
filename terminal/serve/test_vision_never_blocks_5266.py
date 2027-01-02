"""GitHub #5266 (Windows, RTX 5080, Qwen3.8-Flash-Next IQ3_S): the engine update's test start died with "the vision encoder did not start ... exit code 0xC0000005" and every engine update on that PC was
rejected.  The run config had "ui_vision_enabled": false but its args still carried --vision and a "vision" section pointed at an older engine's strata-vision.exe.  The rules:
  - the Read pictures box off (ui_vision_enabled false) means no --vision and no reader, whatever the args and the section say (vision_policy);
  - the reader comes from the engine in use, also for an absolute engine path (with_component_engine / with_current_reader);
  - a reader that does not start (GPU, then CPU) never stops the engine: text only, one plain line (text_only_after_reader_failure, wired in main);
  - the log of the reader is never an integer file descriptor (#6467: the CPU fallback spawn died with 'Bad file descriptor').

    python -m pytest serve/test_vision_never_blocks_5266.py
"""
from __future__ import annotations

import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import server  # noqa: E402
from serve.server_parts import engines, http_api  # noqa: E402
from strata_control import vision_reader  # noqa: E402


def reporter_config() -> dict:
    """A run config like the reporter's install\\strata-iq3_s.json."""
    return {"exe": "component:strata-engine", "arch": "qwen3.8-flash-next", "backend": "cuda", "model_name": "qwen3.8-flash-next-iq3_s", "ui_vision_enabled": False,
            "args": ["--pack", "C:/Strata/packs/iq3_s", "--native", "C:/Strata/models/IQ3_S/m-00001-of-00003.gguf", "--vision", "--vram-reserve-mib", "700", "--max-context", "32768"],
            "vision": {"exe": "C:/Strata/components/engine/0.1.55-cuda13/strata-vision.exe", "mmproj": "C:/Strata/models/IQ3_S/mmproj-BF16.gguf",
                       "model": "C:/Strata/models/IQ3_S/m-00001-of-00003.gguf", "gpu": True, "max_tokens": 1024}}


class ReadPicturesBox(unittest.TestCase):
    def test_off_means_no_vision_flag_and_no_reader(self):
        cfg = reporter_config()
        lines: list = []
        out = http_api.vision_policy(cfg, say=lines.append)
        self.assertNotIn("vision", out)
        self.assertNotIn("--vision", out["args"])
        self.assertEqual(out["args"], ["--pack", "C:/Strata/packs/iq3_s", "--native", "C:/Strata/models/IQ3_S/m-00001-of-00003.gguf", "--vram-reserve-mib", "700", "--max-context", "32768"])
        self.assertIn("vision", cfg)                                              # the config as read is not changed (the section stays in the file for when the box is ticked again)
        self.assertIn("--vision", cfg["args"])
        self.assertEqual(len(lines), 1)
        self.assertIn("Read pictures is off", lines[0])

    def test_a_vision_file_and_the_tuning_flags_go_too(self):
        self.assertEqual(http_api.strip_vision_flags(["--model", "m", "--vision", "C:/m/Vision.strata", "--vision-device", "cpu", "--vision-max-pixels", "1000000", "--spec", "2"]),
                         ["--model", "m", "--spec", "2"])
        self.assertEqual(http_api.strip_vision_flags(["--vision", "--spec", "2"]), ["--spec", "2"])              # a bare flag does not take the next flag as its value
        self.assertEqual(http_api.strip_vision_flags(["--x", "1"]), ["--x", "1"])

    def test_on_absent_or_a_config_without_pictures_is_untouched(self):
        for flag in (True, None):
            cfg = reporter_config()
            if flag is None:
                cfg.pop("ui_vision_enabled")
            else:
                cfg["ui_vision_enabled"] = True
            self.assertIs(http_api.vision_policy(cfg, say=lambda line: None), cfg)
        plain = {"ui_vision_enabled": False, "args": ["--native", "m"]}
        self.assertIs(http_api.vision_policy(plain, say=lambda line: None), plain)             # nothing to remove: nothing said

    def test_main_applies_it_before_the_engine_arguments_are_made(self):
        text = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")
        self.assertRegex(text, r"cfg = vision_policy\(apply_vision_defaults\(with_component_engine\((?:qwen4_kind\.amd_main_cpu_reader\(cfg\)|cfg)\)\)\)")      # 0.2.34: the AMD main route reads pictures on the CPU (amd_main_cpu_reader) before the rest


class ReaderFromTheEngineInUse(unittest.TestCase):
    def test_an_absolute_engine_path_gets_the_reader_of_its_own_package(self):
        with tempfile.TemporaryDirectory() as d:
            engine = Path(d) / "engine"
            old, new = engine / "0.1.55-cuda13", engine / "0.1.73-cuda13"
            for folder in (old, new):
                folder.mkdir(parents=True)
                (folder / "strata-vision.exe").write_bytes(b"r")
                (folder / "strata.exe").write_bytes(b"e")
            cfg = {"exe": str(new / "strata.exe"), "vision": {"exe": str(old / "strata-vision.exe"), "mmproj": "m", "model": "x", "gpu": True}}
            out = http_api.with_component_engine(cfg)
            self.assertEqual(Path(out["vision"]["exe"]), new / "strata-vision.exe")
            self.assertEqual(cfg["vision"]["exe"], str(old / "strata-vision.exe"))           # the dict that came in is not changed
            same = {"exe": str(new / "strata.exe"), "vision": {"exe": str(new / "strata-vision.exe")}}
            self.assertIs(http_api.with_component_engine(same), same)                         # the engine's own reader: nothing to say

    def test_a_reader_that_is_gone_is_replaced_too(self):
        with tempfile.TemporaryDirectory() as d:
            new = Path(d) / "engine" / "0.1.73-cuda13"
            new.mkdir(parents=True)
            (new / "strata-vision.exe").write_bytes(b"r")
            (new / "strata.exe").write_bytes(b"e")
            cfg = {"exe": str(new / "strata.exe"), "vision": {"exe": str(Path(d) / "engine" / "0.1.55-cuda13" / "strata-vision.exe"), "mmproj": "m", "model": "x"}}
            self.assertEqual(Path(http_api.with_component_engine(cfg)["vision"]["exe"]), new / "strata-vision.exe")


class ReaderThatDoesNotStart(unittest.TestCase):
    def test_the_engine_goes_on_text_only_with_one_plain_line(self):
        cfg = {"args": ["--native", "m", "--vision", "--vram-reserve-mib", "700"], "vision": {"exe": "x"}, "ui_vision_enabled": True}
        lines: list = []
        error = RuntimeError("the vision encoder did not start: it ended without saying anything (exit code 0xC0000005: access violation)")
        out = http_api.text_only_after_reader_failure(cfg, error, say=lines.append)
        self.assertNotIn("vision", out)
        self.assertEqual(out["args"], ["--native", "m", "--vram-reserve-mib", "700"])
        self.assertEqual(len(lines), 1)
        self.assertIn("answers text only", lines[0])
        self.assertIn("0xC0000005", lines[0])
        self.assertIn("vision", cfg)                                                           # the caller's dict is not changed

    def test_a_reader_that_cannot_be_spawned_raises_what_main_catches(self):
        with tempfile.TemporaryDirectory() as d:
            gone = str(Path(d) / "no-such" / "strata-vision.exe")
            vcfg = {"exe": gone, "mmproj": str(Path(d) / "m.gguf"), "model": str(Path(d) / "x.gguf"), "gpu": False}
            with self.assertRaises((RuntimeError, OSError)):
                server.Vision(vcfg, log=None, env={}, lazy=False)

    def test_main_wraps_the_reader_start_so_a_failure_never_stops_the_engine(self):
        text = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")
        self.assertRegex(text, r"reader_class = MuseVision if [^\n]+ else Vision\n\s+vision = reader_class\(vcfg,[^\n]*\n[^\n]*lazy=lazy\)\n\s+except \(RuntimeError, OSError\) as e:[^\n]*\n\s+cfg = text_only_after_reader_failure\(cfg, e\)\n\s+vision = None")


class OnDemandReaderWhoseFileIsGone(unittest.TestCase):
    """An on-demand reader starts with the first picture: a missing file has to show at the start, not as an error for every picture."""

    def test_missing_file_names_what_is_not_there(self):
        with tempfile.TemporaryDirectory() as d:
            exe, cpu, mmproj = (Path(d) / n for n in ("strata-vision", "strata-vision-cpu", "mmproj.gguf"))
            section = {"exe": str(exe), "mmproj": str(mmproj), "gpu": True, "elastic": True}
            self.assertEqual(vision_reader.missing_file(section), str(exe))
            exe.write_bytes(b"r")
            self.assertEqual(vision_reader.missing_file(section), str(mmproj))
            mmproj.write_bytes(b"m")
            self.assertIsNone(vision_reader.missing_file(section))
            exe.unlink()
            cpu.write_bytes(b"r")
            self.assertIsNone(vision_reader.missing_file({**section, "cpu_exe": str(cpu)}))          # the CPU reader reads the pictures then
            self.assertEqual(vision_reader.missing_file({**section, "gpu": False, "cpu_exe": str(cpu)}), str(exe))   # without the GPU nothing falls back on it
            self.assertIsNone(vision_reader.missing_file({}))

    def test_main_checks_it_where_a_failure_means_text_only(self):
        text = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")
        self.assertRegex(text, r"try:\n(?:\s+if _vis_ref_err is not None:\n\s+raise RuntimeError\(str\(_vis_ref_err\)\)\n)?\s+gone = vision_reader\.missing_file\(vcfg\)\n\s+if gone:\n\s+raise FileNotFoundError\([^\n]+\n\s+reader_class = MuseVision")


class LogOfTheReader(unittest.TestCase):
    def test_an_integer_descriptor_is_never_opened_as_a_path(self):
        class WithFd:
            name = 3                                                           # what os.fdopen() gave on Windows: open(3) would wrap and CLOSE the server's own log (#6467)
        self.assertEqual(engines.vision_log_size(WithFd()), 0)
        self.assertEqual(engines.vision_log_tail(WithFd()), "")


if __name__ == "__main__":
    unittest.main()
