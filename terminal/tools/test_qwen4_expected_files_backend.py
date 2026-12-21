"""strata_mcp.expected_files / files_here take the engine backend of the PC: a Qwen4 .strata tier lists its Vision shard only where that backend's engine reads pictures
for it (qwen4_family.vision_ready).  Before 0.2.32 the list asked as NVIDIA does (no backend), so an AMD PC whose strata-q4-lite reads no pictures was told the Vision shard
belongs to the install, and "already on this computer" counted a file the install never fetches.

    python -m pytest tools/test_qwen4_expected_files_backend.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
import strata_mcp as M  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

FAMILY = "qwen4-35b-a3b"


def reads_pictures_except_amd(build, backend=None, **kw):
    return str(backend or "cuda") != "hip"


class ExpectedFilesBackend(unittest.TestCase):
    def names(self, backend):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(F, "vision_ready", side_effect=reads_pictures_except_amd) as vr:
            files = M.expected_files(setup, FAMILY, "Compact", Path(d), True, backend=backend)
            asked = [c.args[1] if len(c.args) > 1 else c.kwargs.get("backend") for c in vr.call_args_list]
        return [Path(f["path"]).name for f in files], asked

    def test_the_backend_reaches_the_vision_rule(self):
        names, asked = self.names("hip")
        self.assertEqual(asked, ["hip"])
        self.assertNotIn(F.VISION_FILE, names, "an AMD tier whose engine reads no pictures: no Vision shard in the list")
        self.assertIn("Qwen4-35B-A3B-Compact.strata", names)
        names, asked = self.names("cuda")
        self.assertEqual(asked, ["cuda"])
        self.assertIn(F.VISION_FILE, names)

    def test_no_backend_keeps_the_old_answer(self):
        _names, asked = self.names(None)
        self.assertEqual(asked, ["metal" if M.sys.platform == "darwin" else None])          # the platform strata_mcp sees (tools/conftest.py shows it "linux" on a Mac)
        with mock.patch.object(M.sys, "platform", "darwin"):
            _names, asked = self.names(None)
        self.assertEqual(asked, ["metal"])                                                  # a Mac with no backend named: the Metal rule

    def test_files_here_passes_it_on(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(M, "expected_files", return_value=[]) as ef:
            M.files_here(setup, FAMILY, "Compact", Path(d), True, backend="hip")
        self.assertEqual(ef.call_args.kwargs.get("backend"), "hip")


if __name__ == "__main__":
    unittest.main()
