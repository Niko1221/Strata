"""QA0234 (QA-WIN-NV): the Models page said "Model files on disk / Set up & load" for files in <models folder>\\qwen4-35b-a3b, and the Set up job fetched the whole 38 GB again into
<models folder>\\models\\qwen4-35b-a3b (a doubled "models" path): the page looked for the files in the models folder the app was told (STRATA_MODELS_DIR, a folder chosen in Settings) and setup
wrote <data>/models/<family>.  Now the detection, the download figure of the plan and setup's --models-dir all name the ONE folder that holds the files.

    python -m pytest tools/test_qwen4_models_folder_agree.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
import strata_mcp as M  # noqa: E402
from strata_control import qwen4_family as F, qwen4_fit  # noqa: E402
import test_setup_qwen4 as T  # noqa: E402


def hardware():
    return {"ram_gb": 64.0, "disk_free_gb": 5000.0, "os": "Linux", "cpu": {"avx2": True, "name": "x"},
            "gpus": [{"index": 0, "name": "RTX 4090", "vendor": "nvidia", "vram_gb": 24.0, "usable": True, "arch": "89"}]}


NAMES = qwen4_fit.strata_install_names("Compact", backend="cuda", vram_gib=24.0, ram_gib=64.0, ctx=F.DEFAULT_CONTEXT, card_name="RTX 4090")


class Case:
    """A data folder and a separate models folder (STRATA_MODELS_DIR): the sandbox / custom-folder layout."""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.data, self.lib = root / "Strata-data", root / "lib-models"
        self.data.mkdir()
        self.lib.mkdir()
        self.patch = mock.patch.dict(F.FILES, T.TINY)
        self.patch.start()
        self.env = mock.patch.dict(os.environ, {"STRATA_MODELS_DIR": str(self.lib), "STRATA_DATA_DIR": str(self.data)})
        self.env.start()
        self.s = M.Strata(self.data, HERE.parent)
        return self

    def __exit__(self, *exc):
        self.env.stop()
        self.patch.stop()
        self.tmp.cleanup()

    def put(self, folder: Path, names=NAMES):
        (folder / F.FAMILY).mkdir(parents=True, exist_ok=True)
        for n in names:
            (folder / F.FAMILY / n).write_bytes(T.BLOB)


class Agree(unittest.TestCase):
    def test_files_in_the_models_folder_are_found_counted_and_given_to_setup(self):
        with Case() as c:
            c.put(c.lib)
            hw = hardware()
            with mock.patch.object(c.s, "hardware", return_value=hw), mock.patch.object(c.s, "disk_free", return_value=500.0):
                # detection: the models folder is the one that holds the files
                self.assertEqual(c.s.qwen4_models_base(c.data), c.lib)
                # the plan counts nothing left to download
                self.assertEqual(c.s.qwen4_download_gb("Compact", 64.0, M.Strata.engine_gpus(hw), 99.0, data_dir=c.data), 0.0)
                plan, args = M.Tools(c.s).install_plan(F.FAMILY, "Compact", None, "no", None, None, None, None, "auto", None, str(c.data), ple=None)
                self.assertEqual(plan["download_gb"], 0.0)
            self.assertIn("--models-dir", args)
            self.assertEqual(args[args.index("--models-dir") + 1], str(c.lib))
            # setup, given that argument, looks in the same folder
            self.assertEqual(setup.qwen4_folder(SimpleNamespace(models_dir=str(c.lib), gguf_dir=None)), c.lib / F.FAMILY)
            self.assertEqual(setup.qwen4_strata_folder(SimpleNamespace(models_dir=str(c.lib), gguf_dir=None)), c.lib / F.FAMILY)

    def test_the_reverse_files_where_the_app_hands_setup_the_folder_are_found_by_the_card(self):
        """QA34-WIN-01 addendum 2: files in <models folder>/models/<family> (where setup writes when the app passes the models folder as the data folder) made the card say "Download & load"."""
        with Case() as c:
            c.put(c.lib / "models")
            self.assertIn(c.lib / "models", c.s._candidate_models_dirs())
            hw = hardware()
            with mock.patch.object(c.s, "hardware", return_value=hw), mock.patch.object(c.s, "disk_free", return_value=500.0):
                # the card (no data folder given): the files are found, nothing left to fetch
                self.assertEqual(c.s.qwen4_models_base(c.data), c.lib / "models")
                self.assertEqual(c.s.qwen4_download_gb("Compact", 64.0, M.Strata.engine_gpus(hw), 99.0), 0.0)
                # the install, with the app's data folder = the models folder: setup's own folder already is that one, no extra argument
                self.assertIsNone(c.s.qwen4_models_base(c.lib))
                self.assertEqual(c.s.qwen4_download_gb("Compact", 64.0, M.Strata.engine_gpus(hw), 99.0, data_dir=c.lib), 0.0)

    def test_files_in_data_models_keep_the_usual_layout(self):
        with Case() as c:
            c.put(c.data / "models")
            hw = hardware()
            with mock.patch.object(c.s, "hardware", return_value=hw), mock.patch.object(c.s, "disk_free", return_value=500.0):
                self.assertIsNone(c.s.qwen4_models_base(c.data))
                _plan, args = M.Tools(c.s).install_plan(F.FAMILY, "Compact", None, "no", None, None, None, None, "auto", None, str(c.data), ple=None)
            self.assertNotIn("--models-dir", args)

    def test_files_in_both_prefer_data_models(self):
        with Case() as c:
            c.put(c.data / "models")
            c.put(c.lib)
            self.assertIsNone(c.s.qwen4_models_base(c.data))

    def test_no_files_anywhere_is_a_normal_download_into_data_models(self):
        with Case() as c:
            hw = hardware()
            with mock.patch.object(c.s, "hardware", return_value=hw), mock.patch.object(c.s, "disk_free", return_value=500.0):
                self.assertIsNone(c.s.qwen4_models_base(c.data))
                _plan, args = M.Tools(c.s).install_plan(F.FAMILY, "Compact", None, "no", None, None, None, None, "auto", None, str(c.data), ple=None)
                full = c.s.qwen4_download_gb("Compact", 64.0, M.Strata.engine_gpus(hw), 99.0, data_dir=c.data)
            self.assertNotIn("--models-dir", args)
            self.assertEqual(full, round(sum(F.size_of(n) / 1e9 for n in NAMES), 1))

    def test_the_models_page_label_agrees_with_the_plan(self):
        with Case() as c:
            c.put(c.lib, NAMES[:2])
            hw = hardware()
            with mock.patch.object(c.s, "hardware", return_value=hw), mock.patch.object(c.s, "disk_free", return_value=500.0):
                rows = [size for row in c.s.model_table(hw) if row["family"] == F.FAMILY for size in row["sizes"] if size["model"] == "Compact"]
                label = rows[0]
                plan, _args = M.Tools(c.s).install_plan(F.FAMILY, "Compact", None, "no", None, None, None, None, "auto", None, str(c.data), ple=None)
            want = round(sum(F.size_of(n) / 1e9 for n in NAMES[2:]), 1)
            self.assertEqual(label["download_gb"], want)
            self.assertEqual(plan["download_gb"], want)


class EveryFamily(unittest.TestCase):
    """One rule for every family (models_base_found): Flash-Next and the other GGUF sizes, Hy4-Flash (Ling and Inkling take the same two branches)."""

    def fake_files_here(self, lib):
        """files_here stand-in: a build's files are complete in the folder `lib` only."""
        def fake(S, family, model, base, vision, backend=None):
            return {"complete": True, "left_gb": 1.5 if vision else 0.0} if Path(base) == Path(lib) else None
        return fake

    def test_flash_next_in_the_models_folder_is_found_and_given_to_setup(self):
        with Case() as c:
            S = c.s.setup_module()
            with mock.patch.object(M, "files_here", self.fake_files_here(c.lib)):
                self.assertEqual(c.s.models_base_found(S, "qwen", "IQ3_S", {}, {}, c.data), (c.lib, 1.5))
                self.assertEqual(c.s.models_base(S, "qwen", "IQ3_S", {}, {}, c.data), c.lib)
                self.assertTrue(c.s._local_build_status(S, "qwen", "IQ3_S", {}, {})[0], "the page says files on disk for the same folder")

    def test_flash_next_already_in_data_models_keeps_the_usual_layout(self):
        with Case() as c:
            S = c.s.setup_module()
            with mock.patch.object(M, "files_here", self.fake_files_here(c.data / "models")):
                self.assertEqual(c.s.models_base_found(S, "qwen", "IQ3_S", {}, {}, c.data), (None, None))

    def test_flash_next_with_no_files_is_a_normal_download(self):
        with Case() as c:
            S = c.s.setup_module()
            with mock.patch.object(M, "files_here", lambda *a, **k: None):
                self.assertEqual(c.s.models_base_found(S, "qwen", "IQ3_S", {}, {}, c.data), (None, None))
                self.assertFalse(c.s._local_build_status(S, "qwen", "IQ3_S", {}, {})[0])

    def test_the_install_plan_of_flash_next_passes_the_models_folder_to_setup(self):
        with Case() as c:
            hw = hardware()
            with mock.patch.object(c.s, "hardware", return_value=hw), mock.patch.object(c.s, "disk_free", return_value=500.0), \
                    mock.patch.object(M, "files_here", self.fake_files_here(c.lib)):
                plan, args = M.Tools(c.s).install_plan("qwen", "IQ3_S", None, "no", None, None, None, None, "auto", None, str(c.data))
            self.assertIn("--models-dir", args)
            self.assertEqual(args[args.index("--models-dir") + 1], str(c.lib))
            self.assertEqual(plan["download_gb"], 0.0)       # the figure is what is left (vision off: nothing)

    def test_hy4_flash_in_the_models_folder(self):
        from strata_control import hy4_family

        def local(folder):
            return {"X.gguf": Path(folder) / "X.gguf"} if Path(folder) == c.lib / hy4_family.FAMILY else {}
        with Case() as c:
            (c.lib / hy4_family.FAMILY).mkdir()
            S = c.s.setup_module()
            with mock.patch.object(hy4_family, "local_files", side_effect=local), mock.patch.object(hy4_family, "build_file", return_value="X.gguf"), \
                    mock.patch.object(hy4_family, "files_of", return_value=["X.gguf"]), mock.patch.object(hy4_family, "size_of", return_value=0):
                self.assertEqual(c.s.models_base(S, "hy4-flash", "SQ-64", {"hy4": True}, {}, c.data), c.lib)


if __name__ == "__main__":
    unittest.main()
