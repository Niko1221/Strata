"""0.2.32 (drafter audit #5): an Inkling-2-Mini install whose dflash2.safetensors failed to download or was deleted used to get `--draft off` and "drafting": "off"
written into its run config, and the drafting plan never said the file was needed, so the drafter never came back.  Now only the person's Off is written; a missing file is
decided at each start (serve/inkling_kind.engine_args), and the plan says needed (with its size) for Strata's own install so the app's Load fetches it back.

    python -m pytest tests/terminal/test_inkling_drafter_refetch.py
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve import inkling_kind  # noqa: E402
from strata_cli import drafting_cmd  # noqa: E402
from strata_control import inkling_family  # noqa: E402


def write_config(folder: Path, model_dir: Path, drafting="auto") -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    model = model_dir / "Inkling-2-Mini-SQ-15.strata"
    model.write_bytes(b"x")
    cfg = {"exe": "component:strata-inkling", "arch": inkling_kind.ARCH, "args": ["--native", str(model), "--max-context", "32768"],
           "model_name": "inkling-2-mini-sq-15", "drafting": drafting}
    path = folder / "strata-inkling.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def ns(config, command="plan", mode=None):
    return argparse.Namespace(config=str(config), drafting_command=command, mode=mode, output="json", family=None, model=None, data_dir=None)


class MissingDrafter(unittest.TestCase):
    def test_strata_s_own_install_without_the_file_is_needed_with_its_size(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = write_config(root, root / "data" / "models" / inkling_family.FAMILY)
            got = drafting_cmd._inkling_missing_drafter(ns(cfg))
            self.assertIsNotNone(got)
            self.assertEqual(got[0], root / "data" / "models" / inkling_family.FAMILY)
            self.assertEqual(got[1], inkling_family.size_of(inkling_family.DFLASH2_FILE))

    def test_not_needed_with_the_file_for_off_or_for_the_person_s_own_folder(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "data" / "models" / inkling_family.FAMILY
            cfg = write_config(root, folder)
            with mock.patch.object(inkling_family, "dflash2_sidecar", return_value=folder / inkling_family.DFLASH2_FILE):
                self.assertIsNone(drafting_cmd._inkling_missing_drafter(ns(cfg)))
            self.assertIsNone(drafting_cmd._inkling_missing_drafter(ns(cfg, mode="off")))
            off = write_config(root, folder, drafting="off")
            self.assertIsNone(drafting_cmd._inkling_missing_drafter(ns(off)))
            own = write_config(root, root / "my-models" / "inkling")                     # the person's own folder: never written to
            self.assertIsNone(drafting_cmd._inkling_missing_drafter(ns(own)))
            self.assertIsNone(drafting_cmd._inkling_missing_drafter(argparse.Namespace(config=None)))

    def test_the_plan_says_needed_and_the_install_fetches_through_setup(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "data" / "models" / inkling_family.FAMILY
            cfg = write_config(root, folder)
            with mock.patch.object(drafting_cmd, "_is_inkling_drafting", return_value=True), \
                    mock.patch.object(drafting_cmd, "_is_hy4_drafting", return_value=False):
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(drafting_cmd.run(ns(cfg)), 0)
                plan = json.loads(out.getvalue())
                self.assertTrue(plan["needed"])
                self.assertFalse(plan["ready"])
                self.assertAlmostEqual(plan["gb"], inkling_family.size_of(inkling_family.DFLASH2_FILE) / 1e9, places=1)
                fetched = []

                class FakeSetup:
                    @staticmethod
                    def inkling_fetch_dflash2(a, where, own):
                        fetched.append((where, own))
                        return where / inkling_family.DFLASH2_FILE
                fake_catalog = mock.MagicMock()
                fake_catalog.return_value.strata.setup_module.return_value = FakeSetup
                with mock.patch("strata_cli.launch.catalog.Catalog", fake_catalog):
                    out = io.StringIO()
                    with redirect_stdout(out):
                        self.assertEqual(drafting_cmd.run(ns(cfg, command="install")), 0)
                self.assertEqual(fetched, [(folder, False)])
                res = json.loads(out.getvalue())
                self.assertTrue(res["ok"])
                self.assertFalse(res["skipped"])
                self.assertIsNotNone(res["pack"])


class OnlyTheChoiceIsWritten(unittest.TestCase):
    def test_setup_and_adopt_write_draft_off_only_for_the_person_s_off(self):
        setup_src = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn("    if not want_drafter:                         # only the person's Off is written into the run config", setup_src)
        adopt_src = (ROOT / "strata_cli" / "launch" / "adopt.py").read_text(encoding="utf-8")
        self.assertIn('mode = "off" if draft_off else (', adopt_src)
        self.assertNotIn('mode = "off" if (draft_off or sidecar is None) else (', adopt_src)

    def test_the_start_still_says_off_without_the_file_and_uses_it_once_there(self):
        cfg = {"arch": inkling_kind.ARCH, "args": ["--native", "/m/Inkling-2-Mini-SQ-15.strata"], "drafting": "dflash2"}
        with mock.patch.object(inkling_family, "dflash2_sidecar", return_value=None):
            self.assertEqual(inkling_kind.drafter_args(cfg, {}), ["--draft", "off"])
        with mock.patch.object(inkling_family, "dflash2_sidecar", return_value=Path("/m/dflash2.safetensors")):
            self.assertEqual(inkling_kind.drafter_args(cfg, {})[:2], ["--draft", inkling_family.DEFAULT_DRAFTER])


if __name__ == "__main__":
    unittest.main()
