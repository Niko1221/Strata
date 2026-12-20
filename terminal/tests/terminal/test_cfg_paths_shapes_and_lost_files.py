"""QA0234 GHV-N-10033 and GHV-N-10067 (cfg_paths):
- a run config's `cwd` / path into a REMOVED shape-engine folder (<components>/shapes/<shape>/engine/<version>-...) is pointed at the newest package of the same kind, as it already was for
  <components>/engine and <components>/control (it kept the dead path: "The directory name is invalid" / FileNotFoundError at the start);
- a path into a version folder that still exists but has LOST its file is pointed at the same file of the current version, when that has it.

    python -m pytest tests/terminal/test_cfg_paths_shapes_and_lost_files.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from strata_control import cfg_paths  # noqa: E402

KIND = "windows-x86_64-cuda-cuda13"


class Case:
    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.comps = Path(self.tmp.name) / "Strata" / "components"
        self.comps.mkdir(parents=True)
        self.p = mock.patch.object(cfg_paths, "_components", return_value=self.comps)
        self.p.start()
        return self

    def __exit__(self, *exc):
        self.p.stop()
        self.tmp.cleanup()

    def shape_engine(self, version, kind=KIND):
        d = self.comps / "shapes" / "q4_lite" / "engine" / f"{version}-{kind}"
        d.mkdir(parents=True)
        (d / "strata.exe").write_bytes(b"x")
        return d

    def control(self, version, with_profile=True, active=False):
        d = self.comps / "control" / version
        (d / "data").mkdir(parents=True)
        (d / "strata.py").write_text("x")
        if with_profile:
            (d / "data" / "expert-profile.bin").write_bytes(b"p")
        if active:
            (self.comps / "control" / "active.json").write_text(json.dumps({"folder": version}))
        return d


class ShapeEngineFolders(unittest.TestCase):
    def test_a_removed_shape_folder_in_cwd_is_pointed_at_the_current_package(self):
        with Case() as c:
            c.shape_engine("0.1.84")
            old = c.comps / "shapes" / "q4_lite" / "engine" / f"0.1.83-{KIND}"
            cfg, found, lost = cfg_paths.resolve_config({"cwd": str(old), "args": ["--x", str(old / "strata.exe")]})
            self.assertEqual(Path(cfg["cwd"]), c.comps / "shapes" / "q4_lite" / "engine" / f"0.1.84-{KIND}")
            self.assertEqual(Path(cfg["args"][1]), c.comps / "shapes" / "q4_lite" / "engine" / f"0.1.84-{KIND}" / "strata.exe")
            self.assertEqual(lost, [])
            self.assertEqual(len(found), 2)

    def test_another_kind_of_package_is_not_guessed(self):
        with Case() as c:
            c.shape_engine("0.1.84", kind="windows-x86_64-hip-rx9070")
            old = c.comps / "shapes" / "q4_lite" / "engine" / f"0.1.83-{KIND}"
            cfg, found, lost = cfg_paths.resolve_config({"cwd": str(old)})
            self.assertEqual(cfg["cwd"], str(old))
            self.assertEqual(found, [])
            self.assertEqual(len(lost), 1)

    def test_a_shape_folder_that_still_exists_is_left_alone(self):
        with Case() as c:
            old = c.shape_engine("0.1.83")
            c.shape_engine("0.1.84")
            cfg, found, lost = cfg_paths.resolve_config({"cwd": str(old), "args": [str(old / "strata.exe")]})
            self.assertEqual(cfg["cwd"], str(old))
            self.assertEqual((found, lost), ([], []))

    def test_the_strata_engines_own_folders_still_resolve(self):
        with Case() as c:
            new = c.comps / "engine" / f"0.1.84-{KIND}"
            new.mkdir(parents=True)
            (new / "strata.exe").write_bytes(b"x")
            old = c.comps / "engine" / f"0.1.83-{KIND}"
            cfg, found, _lost = cfg_paths.resolve_config({"cwd": str(old)})
            self.assertEqual(Path(cfg["cwd"]), new)


class LostFileInAFolderThatStays(unittest.TestCase):
    def test_a_path_whose_file_is_gone_from_a_kept_folder_follows_the_current_version(self):
        with Case() as c:
            c.control("0.1.83", active=True)
            old = c.control("0.1.80", with_profile=False)               # the folder is there, the file is not
            lost_file = old / "data" / "expert-profile.bin"
            cfg, found, lost = cfg_paths.resolve_config({"cwd": str(old), "args": ["--expert-profile", str(lost_file)]})
            self.assertEqual(Path(cfg["args"][1]), c.comps / "control" / "0.1.83" / "data" / "expert-profile.bin")
            self.assertEqual(cfg["cwd"], str(old))                       # the folder itself exists: cwd stays
            self.assertEqual(lost, [])

    def test_when_the_current_version_has_no_such_file_nothing_is_guessed(self):
        with Case() as c:
            c.control("0.1.83", with_profile=False, active=True)
            old = c.control("0.1.80", with_profile=False)
            lost_file = old / "data" / "expert-profile.bin"
            cfg, found, lost = cfg_paths.resolve_config({"args": ["--expert-profile", str(lost_file)]})
            self.assertEqual(cfg["args"][1], str(lost_file))
            self.assertEqual((found, lost), ([], []))

    def test_a_path_whose_file_exists_is_left_alone(self):
        with Case() as c:
            c.control("0.1.83", active=True)
            old = c.control("0.1.80")
            f = old / "data" / "expert-profile.bin"
            cfg, found, lost = cfg_paths.resolve_config({"args": ["--expert-profile", str(f)]})
            self.assertEqual(cfg["args"][1], str(f))
            self.assertEqual((found, lost), ([], []))


if __name__ == "__main__":
    unittest.main()
