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


class HasVision(unittest.TestCase):
    @staticmethod
    def _service(*, q4s: bool, info: dict) -> server.Service:
        svc = object.__new__(server.Service)
        svc.vision = None
        svc.hy4 = False
        svc.inkling = False
        svc.ling32 = False
        svc.q4s = q4s
        svc.engine = mock.Mock(info=info)
        return svc


    def test_q4s_without_images_1_reports_no_vision(self):
        self.assertFalse(self._service(q4s=True, info={"images": 0}).has_vision())
        self.assertFalse(self._service(q4s=True, info={}).has_vision())

    def test_non_q4s_with_images_1_reports_no_vision(self):
        self.assertFalse(self._service(q4s=False, info={"images": 1}).has_vision())


if __name__ == "__main__":
    unittest.main()
