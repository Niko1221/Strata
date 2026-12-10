"""Qwen4-35B-A3B pictures on the standalone strata-q4-lite (0.2.28): the Control keeps `--vision FILE` only for an engine that says vision=1 to `--features`; an older engine (no such flag: exit 2)
and an engine that cannot be asked start without it, with one line, and never refuse a load; the server sends one `image=<path>` key per picture.

    python -m pytest serve/test_qwen4_vision_features.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind as K  # noqa: E402
from serve import server  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "drafting": "off", "backend": "cuda",
       "args": ["--native", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--vision", "C:/m/Qwen4-35B-A3B-Vision.strata", "--ctx", "32768"]}


def done(rc, out=""):
    return subprocess.CompletedProcess(["exe", "--features"], rc, stdout=out, stderr="")


class Features(unittest.TestCase):
    def setUp(self):
        K._FEATURES.clear()
        self.addCleanup(K._FEATURES.clear)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.exe = str(Path(self.dir.name) / "strata-q4-lite")
        Path(self.exe).write_bytes(b"x")

    def test_the_line_is_parsed(self):
        self.assertEqual(K.parse_features("model x\nfeatures vision=1 mtp=1 version=0.2.28\n"), {"vision": "1", "mtp": "1", "version": "0.2.28"})
        self.assertEqual(K.parse_features(""), {})
        self.assertEqual(K.parse_features("usage: strata-q4-lite --model"), {})

    def test_a_new_engine_reads_pictures(self):
        with mock.patch("subprocess.run", return_value=done(0, "features vision=1 mtp=1 loop=1 parallel=1 serve=1 version=0.2.28\n")) as run:
            self.assertTrue(K.engine_reads_pictures(self.exe))
            self.assertTrue(K.engine_reads_pictures(self.exe))                 # asked once per program file
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args[0][0], [self.exe, "--features"])

    def test_an_old_engine_exits_2_and_reads_none(self):
        with mock.patch("subprocess.run", return_value=done(2, "")):
            self.assertFalse(K.engine_reads_pictures(self.exe))
            self.assertIsNone(K.features(self.exe))

    def test_an_engine_that_cannot_be_asked_reads_none(self):
        self.assertFalse(K.engine_reads_pictures(None))
        self.assertFalse(K.engine_reads_pictures(str(Path(self.dir.name) / "missing")))
        K._FEATURES.clear()
        with mock.patch("subprocess.run", side_effect=OSError("boom")):
            self.assertFalse(K.engine_reads_pictures(self.exe))
        K._FEATURES.clear()
        with mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired("exe", 15)):
            self.assertFalse(K.engine_reads_pictures(self.exe))
        K._FEATURES.clear()
        with mock.patch("subprocess.run", return_value=done(0, "features vision=0\n")):
            self.assertFalse(K.engine_reads_pictures(self.exe))


class StartArguments(unittest.TestCase):
    """New Control + old engine and new Control + new engine: both load; the picture flag goes only to an engine that says it reads pictures."""

    def setUp(self):
        K._FEATURES.clear()
        self.addCleanup(K._FEATURES.clear)
        patcher = mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"vision": True})       # a picture-ready engine (the Control's version gate, ENGINE_FEATURE_MIN["vision"], says yes): the start's own probe is under test here
        patcher.start()
        self.addCleanup(patcher.stop)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.exe = str(Path(self.dir.name) / "strata-q4-lite")
        Path(self.exe).write_bytes(b"x")

    def args(self, rc, out="", cfg=None):
        with mock.patch("subprocess.run", return_value=done(rc, out)), mock.patch("builtins.print") as pr:
            got = server.engine_args(cfg or CFG, self.exe, announce=True)
        return got, " ".join(str(c) for c in pr.call_args_list)

    def test_the_table_says_pictures_are_ready_on_cuda_and_hip(self):
        self.assertTrue(F.vision_ready("Compact", "cuda"))
        self.assertTrue(F.vision_ready("Ultra", "hip"))

    def test_a_new_engine_gets_the_picture_flag(self):
        got, said = self.args(0, "features vision=1 mtp=1\n")
        self.assertEqual(got[got.index("--vision") + 1], "C:/m/Qwen4-35B-A3B-Vision.strata")
        self.assertNotIn(K.NO_IMAGES_NOTE, said)

    def test_an_old_engine_starts_without_it_and_says_so(self):
        got, said = self.args(2)
        self.assertNotIn("--vision", got)
        self.assertEqual(got[:2], ["--native", "C:/m/Qwen4-35B-A3B-Compact.strata"])        # the rest of the start is unchanged
        self.assertIn(K.NO_IMAGES_NOTE, said)

    def test_the_picture_options_follow_the_flag(self):
        cfg = {**CFG, "args": [*CFG["args"], "--vision-device", "cpu", "--vision-max-pixels", "1000000"]}
        got, _ = self.args(0, "features vision=1\n", cfg)
        self.assertEqual(got[got.index("--vision-device") + 1], "cpu")
        self.assertEqual(got[got.index("--vision-max-pixels") + 1], "1000000")
        K._FEATURES.clear()
        got, _ = self.args(2, "", cfg)
        for flag in ("--vision", "--vision-device", "--vision-max-pixels"):
            self.assertNotIn(flag, got)                                                      # never an unknown flag for an old engine (it would exit 2)

    def test_pictures_off_in_the_config_sends_nothing(self):
        cfg = {**CFG, "args": [a for a in CFG["args"] if a not in ("--vision", "C:/m/Qwen4-35B-A3B-Vision.strata")]}
        got, said = self.args(0, "features vision=1\n", cfg)
        self.assertNotIn("--vision", got)
        self.assertNotIn(K.NO_IMAGES_NOTE, said)

    def test_the_table_can_still_hold_the_flag_back(self):
        with mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"vision": False}):
            got, _ = self.args(0, "features vision=1\n")
        self.assertNotIn("--vision", got)


class ComponentReference(unittest.TestCase):
    """#8834: a run config names its engine as "component:strata-q4-lite/strata-q4-lite". _resolve_exe_path called engine_component.resolve_reference, which does not exist; the
    AttributeError was swallowed, the reference came back None, `--features` was never asked and the start went without `--vision`."""

    def setUp(self):
        K._FEATURES.clear()
        self.addCleanup(K._FEATURES.clear)
        patcher = mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"vision": True})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.exe = str(Path(self.dir.name) / "strata-q4-lite")
        Path(self.exe).write_bytes(b"x")

    def test_the_function_that_resolves_a_reference_exists(self):
        from strata_control import engine_component as ec
        self.assertTrue(hasattr(ec, "expand"))
        self.assertFalse(hasattr(ec, "resolve_reference"))          # the name the code used to call
        with mock.patch.object(ec, "expand", return_value=self.exe) as expand:
            self.assertEqual(K._resolve_exe_path("component:strata-q4-lite/strata-q4-lite", CFG), self.exe)
            self.assertEqual(K._resolve_exe_path(None, CFG), self.exe)                       # no exe given: the config's own
        self.assertEqual(expand.call_args.kwargs, {"full": False})

    def test_a_reference_that_resolves_to_nothing_is_none(self):
        from strata_control import engine_component as ec
        with mock.patch.object(ec, "expand", side_effect=ec.EngineMissing("no engine", Path(self.dir.name))):
            self.assertIsNone(K._resolve_exe_path("component:strata-q4-lite/strata-q4-lite", CFG))

    def test_a_referenced_engine_that_reads_pictures_gets_the_flag(self):
        from strata_control import engine_component as ec
        with mock.patch.object(ec, "expand", return_value=self.exe), \
                mock.patch("subprocess.run", return_value=done(0, "features vision=1 mtp=1 dflash2=1\n")), mock.patch("builtins.print"):
            self.assertTrue(K.engine_reads_pictures("component:strata-q4-lite/strata-q4-lite", CFG))
            got = server.engine_args(CFG, "component:strata-q4-lite/strata-q4-lite", announce=False)       # (the server passes the resolved file; the unresolved name used to lose the flag)
            self.assertEqual(got[got.index("--vision") + 1], "C:/m/Qwen4-35B-A3B-Vision.strata")
            K._FEATURES.clear()
            got = server.engine_args({**CFG, "exe": "component:strata-q4-lite/strata-q4-lite"}, None, announce=False)       # (no exe given: the config's reference)
            self.assertIn("--vision", got)


class ANameOfThePersonsOwn(unittest.TestCase):
    """#8834 as it was reported: a copy of the model named by the person (not one of the three builds, so the table has no word on it), the engine named as a component, the reader written as
    `--vision <Vision.strata>` and no "vision" section.  Every start was told "no pictures" whatever the engine said: the table had no word, the `--info` line never says images=1, and the
    bare switch the program `strata` takes is one this engine accepts and ignores."""

    CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-custom-qwen4-compact-abliterated",
           "display_name": "Qwen4 Compact abliterated", "drafting": "off", "backend": "cuda",
           "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact-abliterated.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf",
                    "--vision", "C:/m/Qwen4-35B-A3B-Vision.strata", "--vision-device", "cpu"]}

    def setUp(self):
        K._FEATURES.clear()
        self.addCleanup(K._FEATURES.clear)
        patcher = mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"vision": True})       # a Control whose version gate says pictures are ready: the table's word on the three builds is what the fallback tests
        patcher.start()
        self.addCleanup(patcher.stop)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.exe = str(Path(self.dir.name) / "strata-q4-lite")
        Path(self.exe).write_bytes(b"x")

    def args(self, features_rc, features_out="", info_out="", cfg=None):
        def run(argv, **kw):
            return done(features_rc, features_out) if "--features" in argv else done(0, info_out)
        with mock.patch("subprocess.run", side_effect=run), mock.patch("builtins.print") as pr:
            got = server.engine_args(cfg or self.CFG, self.exe, announce=True)
        return got, " ".join(str(c) for c in pr.call_args_list)

    def test_an_engine_that_reads_pictures_keeps_the_reader_it_is_given(self):
        got, said = self.args(0, "features vision=1 mtp=1 dflash2=1\n")
        self.assertEqual(got[got.index("--vision") + 1], "C:/m/Qwen4-35B-A3B-Vision.strata")       # the file is the reader: no "vision" section supplies it
        self.assertEqual(got[got.index("--vision-device") + 1], "cpu")
        self.assertNotIn(K.NO_IMAGES_NOTE, said)

    def test_an_engine_that_says_vision_0_starts_without_the_reader(self):
        got, said = self.args(0, "features vision=0 mtp=1\n")
        self.assertNotIn("--vision", got)
        self.assertIn(K.NO_IMAGES_NOTE, said)

    def test_an_engine_too_old_to_answer_still_uses_the_info_line(self):
        def run(argv, **kw):
            return done(2) if "--features" in argv else done(0, "arch=qwen4exp_q4_lite images=1 ctx=32768\n")
        with mock.patch("subprocess.run", side_effect=run), mock.patch("builtins.print") as pr:
            got = K.extra_args(CFG, list(CFG["args"]), self.exe, announce=True)       # a build the table knows, an engine that rejects `--features`: the --info line still decides
        self.assertEqual(got[got.index("--vision") + 1], "C:/m/Qwen4-35B-A3B-Vision.strata")
        self.assertNotIn(K.NO_IMAGES_NOTE, " ".join(str(c) for c in pr.call_args_list))

    def test_a_name_of_the_persons_own_with_no_answer_from_the_engine_starts_without_pictures(self):
        got, said = self.args(2, info_out="arch=qwen4exp_q4_lite images=1 ctx=32768\n")       # nothing to go on: no word from the table, none from the engine (the fallback's limit)
        self.assertNotIn("--vision", got)
        self.assertIn(K.NO_IMAGES_NOTE, said)


class RequestKeys(unittest.TestCase):
    def test_one_image_key_per_picture_in_order(self):
        keys = server.StrataEngine.sampling_keys({"temperature": 0.7, "strata_hy4_images": ["/tmp/a b.png", "/tmp/c%d.jpg"]}, q4s=True)
        self.assertEqual(keys, " temperature=0.7 image=/tmp/a%20b.png image=/tmp/c%25d.jpg")

    def test_no_pictures_no_key(self):
        self.assertNotIn("image=", server.StrataEngine.sampling_keys({"temperature": 0.7}, q4s=True))


if __name__ == "__main__":
    unittest.main()
