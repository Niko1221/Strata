"""0.2.32: a Qwen4 .strata tier whose pinned draft layer file (Qwen4-35B-A3B-MTP.strata) is already on the disk but whose run config has no draft-layer key (Auto resolved
to off at the install, or the key was lost) counts as needing the repair while Drafting Auto means the MTP on this card; the repair then only writes the keys (setup's
deferral path finds the file and uses it), nothing is downloaded: the plan says mtp_gb 0 and the Load / start say so.  And the strata-q4-lite config shape setup writes
(drafting "off" = DFlash2's word, qwen4_mtp + qwen4_mtp_mode auto, no --mtp in the saved arguments) starts the engine WITH --mtp and --spec.

    python -m pytest tools/test_qwen4_mtp_key_repair.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from serve import qwen4_kind as K  # noqa: E402
from strata_cli import drafting_cmd  # noqa: E402
from strata_control import qwen4_family as F, qwen4_mtp_repair as Q  # noqa: E402

BIG = 24.0


def small_pin(size=3):
    """The MTP file's pin with a tiny size, so a test can write a 'whole' file."""
    return mock.patch.dict(F.FILES, {F.MTP_FILE: (size,) + tuple(F.FILES[F.MTP_FILE][1:])})


def q4lite(root: Path, **extra) -> dict:
    tier = root / "models" / F.FAMILY / "Qwen4-35B-A3B-Compact.strata"
    tier.parent.mkdir(parents=True, exist_ok=True)
    tier.write_bytes(b"t")
    cfg = {"exe": "component:strata-q4-lite/strata-q4-lite", "backend": "hip", "model_name": F.model_key("Compact"), "drafting": "off",
           "args": ["--model", str(tier), "--max-ctx", "131072", "--kv", "int8"]}
    cfg.update(extra)
    return cfg


class KeyOnly(unittest.TestCase):
    def test_file_here_without_the_key_is_repaired_without_a_download(self):
        with tempfile.TemporaryDirectory() as d, small_pin():
            root = Path(d)
            cfg = q4lite(root)
            side = root / "models" / F.FAMILY / F.MTP_FILE
            self.assertTrue(Q.needed(cfg, vram_gib=BIG))                     # no key: needed, the file is not here yet
            self.assertIsNone(Q.file_on_disk(cfg))
            self.assertAlmostEqual(Q.download_gb(cfg), Q.mtp_gb())
            self.assertEqual(Q.repair_line(cfg), Q.LOAD_LINE.format(gb=Q.mtp_gb()))
            side.write_bytes(b"mtp")                                          # the pinned size (3 here)
            self.assertTrue(Q.needed(cfg, vram_gib=BIG), "the file is on the disk but the config does not name it: still repaired (keys only)")
            self.assertEqual(Q.file_on_disk(cfg), side)
            self.assertEqual(Q.download_gb(cfg), 0.0)
            self.assertEqual(Q.repair_line(cfg), Q.ON_LINE)
            self.assertFalse(Q.needed({**cfg, F.MTP_CONFIG_KEY: str(side)}, vram_gib=BIG), "once the key names it, nothing to repair")
            side.write_bytes(b"short!")                                       # not the pinned size: not counted as here
            self.assertIsNone(Q.file_on_disk(cfg))
            self.assertFalse(Q.needed({**cfg, "mtp": False}, vram_gib=BIG), "Off stays off")

    def test_the_main_route_finds_it_in_the_family_folder(self):
        with tempfile.TemporaryDirectory() as d, small_pin():
            root = Path(d)
            dd = root / "models" / F.FAMILY / F.MAIN_SUBDIR / "compact"
            (dd / "pack").mkdir(parents=True)
            (dd / "Compact.gguf").write_bytes(b"x")
            cfg = {"exe": str(root / "engine" / "strata"), "model_name": F.model_key("Compact"), "arch": F.ARCH, "drafting": "off",
                   "args": ["--pack", str(dd / "pack"), "--native", str(dd / "Compact.gguf"), "--spec", "2"]}
            (root / "models" / F.FAMILY / F.MTP_FILE).write_bytes(b"mtp")
            self.assertEqual(Q.file_on_disk(cfg), root / "models" / F.FAMILY / F.MTP_FILE)
            self.assertEqual(Q.download_gb(cfg), 0.0)

    def test_the_plan_says_no_download(self):
        with tempfile.TemporaryDirectory() as d, small_pin():
            root = Path(d)
            cfg = q4lite(root)
            (root / "models" / F.FAMILY / F.MTP_FILE).write_bytes(b"mtp")
            p = root / "cfg.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            self.assertEqual(drafting_cmd._qwen4_mtp_gb(SimpleNamespace(config=str(p))), 0.0)
            (root / "models" / F.FAMILY / F.MTP_FILE).unlink()
            self.assertEqual(drafting_cmd._qwen4_mtp_gb(SimpleNamespace(config=str(p))), round(Q.mtp_gb(), 2))

    def test_setup_uses_a_present_file_instead_of_fetching(self):
        src = (HERE.parent / "setup.py").read_text(encoding="utf-8")
        body = src[src.index("def install_qwen4(a, family,"):]
        body = body[:body.index("\ndef ", 10)]
        self.assertIn("mtp_path = qwen4_family.find_file(qwen4_family.MTP_FILE, model_path, [folder, *extra])                     # an existing sidecar is used, none is fetched", body)
        self.assertIn("qwen4_family.find_file(qwen4_family.MTP_FILE, None, [folder]) is None and qwen4_main_repairs_drafter(", body)
        self.assertIn("auto (on: the engine drafts with it on this card)", body)                 # what happens: --mtp and --spec reach strata-q4-lite (it never decides by itself)
        self.assertNotIn("the engine decides at start whether it pays here", body)


class Q4LiteArgv(unittest.TestCase):
    def test_the_saved_q4_lite_shape_starts_with_mtp_and_spec(self):
        """QA's 0.2.31 boxia config: drafting "off" (DFlash2's word), qwen4_mtp + mode auto, no --mtp in the saved arguments: the start adds --mtp FILE and --spec."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            side = root / "models" / F.FAMILY / F.MTP_FILE
            cfg = q4lite(root, **{F.MTP_CONFIG_KEY: str(side), F.MTP_MODE_KEY: "auto"})
            side.write_bytes(b"mtp")
            self.assertNotIn("--mtp", cfg["args"])
            with contextlib.redirect_stdout(io.StringIO()):
                out = K.extra_args(cfg, list(cfg["args"]), None, announce=True)
            self.assertTrue(F.STRATA_BUILD_FLAG_READY["mtp"])
            self.assertIn(F.STRATA_BUILD_FLAGS["mtp"], out)
            self.assertEqual(out[out.index(F.STRATA_BUILD_FLAGS["mtp"]) + 1], str(side))
            self.assertIn("--spec", out)
            off = K.extra_args({**cfg, "mtp": False}, list(cfg["args"]), None, announce=False)
            self.assertNotIn("--mtp", off)


if __name__ == "__main__":
    unittest.main()
