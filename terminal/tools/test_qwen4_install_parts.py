"""The install job's parts list counts EVERY file a Qwen4 install fetches (QA RC3: an in-app Compact "Download & load" showed "0 MB / 11 GB" and sat at 100 % for about 10 minutes while the PLE table, 21.8 GB,
was still coming: the list had the build alone).  The build, the PLE table the RAM picks, the MTP sidecar and the picture reader are in it with their pinned sizes; the percent reaches 100 with the last file."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
import strata_mcp as M  # noqa: E402
from strata_control import qwen4_family as F, qwen4_fit  # noqa: E402

FAMILY = "qwen4-35b-a3b"


def _grow(fh, size: int) -> None:
    """Make an open file `size` bytes long without writing them: truncate() on Windows writes the zeros (a model-sized file fills the disk), so mark it sparse and write only the last byte."""
    if sys.platform != "win32":
        fh.truncate(size)
        return
    import ctypes
    import msvcrt
    ctypes.windll.kernel32.DeviceIoControl(ctypes.c_void_p(msvcrt.get_osfhandle(fh.fileno())), 0x000900C4,  # FSCTL_SET_SPARSE
                                           None, 0, None, 0, ctypes.byref(ctypes.c_ulong(0)), None)
    if size <= 0:
        fh.truncate(0)
        return
    fh.seek(size - 1)
    fh.write(b"\0")


def tier_names(build="Compact", ram=128.0, vram=24.0):
    return qwen4_fit.strata_install_names(build, backend="cuda", vram_gib=vram, ram_gib=ram, unified=False, ctx=F.DEFAULT_CONTEXT, vision=True, mtp_mode="on", loop=False, card_name=None)


class TierParts(unittest.TestCase):
    def test_the_job_lists_every_file_the_install_fetches(self):
        names = tier_names()
        self.assertIn(F.PLE_FILES["Q8"], names)                                       # a RAM-rich PC: the 21.8 GB table
        with tempfile.TemporaryDirectory() as d:
            files = M.expected_files(setup, FAMILY, "Compact", Path(d), True, names=names)
        self.assertEqual([Path(f["path"]).name for f in files], names)
        self.assertEqual(sum(f["bytes"] for f in files), sum(F.size_of(n) for n in names))
        self.assertGreater(sum(f["bytes"] for f in files) / 1e9, 30)                   # about 33 GB, not the build's 11
        self.assertEqual([f["role"] for f in files if Path(f["path"]).name == F.VISION_FILE], ["vision"])

    def test_the_bar_does_not_reach_100_before_the_last_file(self):
        names = tier_names()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / F.FAMILY
            folder.mkdir()
            files = M.expected_files(setup, FAMILY, "Compact", Path(d), True, names=names)
            job = {"files": files, "total_gb": sum(F.size_of(n) for n in names) / 1e9, "folder": str(folder)}
            prog = M.files_progress({"download": {"file": names[1], "done_gb": 1.0, "total_gb": 21.8}}, dict(job), files)
            self.assertGreater(prog["download"]["total_gb"], 30)
            self.assertEqual(prog["download"]["done_gb"], 0.0)
            # a whole first file, the rest waiting: the figure is the share of the TOTAL and never 100
            first = files[0]
            with open(first["path"], "wb") as fh:
                _grow(fh, first["bytes"])
            prog = M.files_progress({}, dict(job), files)
            self.assertLess(prog["download"]["percent"], 100)
            self.assertLessEqual(prog["download"]["done_gb"], prog["download"]["total_gb"])
            self.assertGreater(prog["download"]["total_gb"] - prog["download"]["done_gb"], 20)        # the PLE table (21.8 GB) is still to come
            for f in files:                                                                  # every file whole
                with open(f["path"], "wb") as fh:
                    _grow(fh, f["bytes"])
            prog = M.files_progress({}, dict(job), files)
            self.assertEqual(prog["download"]["percent"], 100)
            self.assertTrue(all(p["state"] == "done" for p in prog["parts"]))

    def test_a_small_ram_pc_gets_the_small_table_in_the_list(self):
        names = tier_names(ram=24.0, vram=12.0)
        self.assertIn(F.PLE_FILES["Q4"], names)
        self.assertNotIn(F.PLE_FILES["Q8"], names)


class GgufParts(unittest.TestCase):
    def test_the_picture_file_is_in_the_list_with_the_box_off_too(self):
        for vision in (True, False):
            with tempfile.TemporaryDirectory() as d:
                files = M.expected_files(setup, FAMILY, "UD-Q4_K_XL", Path(d), vision)
            names = [Path(f["path"]).name for f in files]
            self.assertEqual(len(names), 3)                                                 # shard 1, shard 2, the picture file
            self.assertEqual([f["role"] for f in files], ["model", "model", "vision"])
            self.assertTrue(all(f["bytes"] for f in files))


if __name__ == "__main__":
    unittest.main()
