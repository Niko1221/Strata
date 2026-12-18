"""The download figure of Qwen4-35B-A3B says what the install fetches (0.2.28, APP-QA's nit: Balanced showed "35 GB download" and fetched 44.8 GB because the label counted the Q4 PLE table while a PC with the RAM for it gets the Q8_0
one).  ONE list of files (qwen4_fit.strata_install_names; for the UD GGUF builds the shards, the picture reader and the drafter's tensors): the catalog label, the fit row and the install plan all say its bytes, minus what is
already in the models folder; this test runs the real install (setup.install_qwen4 with only the network faked) over every tier and compares the files it fetches with the figures.

    python -m pytest tools/test_qwen4_download_label.py
"""
from __future__ import annotations

import os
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
from strata_control import qwen4_family as F, qwen4_fit  # noqa: E402
import test_setup_qwen4 as T  # noqa: E402

# the PCs: (name, vram_gb, ram_gb, card name): a 12 GB card with 16 GB of RAM (PLE Q4), a 24 GB card with 64 GB (PLE Q8), a 48 GB card with 128 GB, a 6 GB card (MTP Auto off), a 4 GB card
PCS = (("12 GB card, 16 GB RAM", 12.0, 16.0, "RTX 4070"), ("24 GB card, 64 GB RAM", 24.0, 64.0, "RTX 4090"), ("48 GB card, 128 GB RAM", 48.0, 128.0, "RTX 6000"), ("5 GB card, 32 GB RAM", 5.0, 32.0, "GTX 1660"))


def hardware(vram, ram, name):
    return {"ram_gb": ram, "disk_free_gb": 5000.0, "os": "Linux", "cpu": {"avx2": True, "name": "x"},
            "gpus": [{"index": 0, "name": name, "vendor": "nvidia", "vram_gb": vram, "usable": True, "arch": "86"}]}


def label_of(s, hw, build):
    for row in s.model_table(hw):
        if row["family"] == F.FAMILY:
            for size in row["sizes"]:
                if size["model"] == build:
                    return size
    raise AssertionError(f"no row for {build}")


def main_route_fakes(eng, gpu):
    """The conversion of the main route (converters, tokenizer, reader) needs the real tools and files: stand-ins that say it worked, so the install goes on to write its config."""
    tok = {n: Path("tok") / n for n in F.TOKENIZER_FILES}
    return {"qwen4_main_prepare": lambda mp, strata, ple, tok_, mtp, vision, **kw: {"ok": True, "reason": None, "message": None, "mtp_ok": mtp is not None, "vision_ok": vision is not None},
            "qwen4_tokenizer_raw": lambda *a, **k: tok, "qwen4_ensure_zstd": lambda *a, **k: None,
            "free_gb": lambda *a, **k: 10_000.0}          # (the install checks the free disk for the conversion; the test PC's own disk must not decide)


class StrataTiers(unittest.TestCase):
    def test_the_label_the_fit_row_and_the_plan_say_what_the_real_install_fetches(self):
        for name, vram, ram, card in PCS:
            for build in F.BUILDS:
                for ple in (None, "q4", "q8"):
                    with self.subTest(pc=name, build=build, ple=ple), tempfile.TemporaryDirectory() as d:
                        # the real install, with only the network faked: the files it asks for are the ones it fetches
                        # (one engine, owner 2026-12-14: a tier on NVIDIA installs on the main route; only its conversion step is faked here, the files it asks for are the real ones)
                        rc, written, says, fetched, _root = T.Install.run_install(T.Install(), model=build, vram_gb=vram, ram=ram, ple=ple, backend="cuda", extra_patches=main_route_fakes)
                        self.assertEqual(rc, 0)
                        pc_names = qwen4_fit.strata_install_names(build, backend="cuda", vram_gib=vram, ram_gib=ram, unified=False, ctx=F.DEFAULT_CONTEXT, ple=ple, vision=True, mtp_mode="auto", loop=False, card_name=card)
                        self.assertEqual(sorted(set(fetched)), sorted(set(pc_names)), "the install fetches exactly the files the figure counts")
                        want = round(sum(F.size_of(n) / 1e9 for n in pc_names), 1)
                        s = M.Strata(Path(d), HERE.parent)
                        hw = hardware(vram, ram, card)
                        with mock.patch.object(s, "hardware", return_value=hw), mock.patch.object(s, "disk_free", return_value=500.0):
                            if ple is None:                                                         # the label and the fit row know no --ple: the rule's table
                                self.assertEqual(label_of(s, hw, build)["download_gb"], want, "the catalog label")
                                row = label_of(s, hw, build)["qwen4"]
                                self.assertEqual(row["download_gb"], want, "the fit row")
                            plan, _args = M.Tools(s).install_plan(F.FAMILY, build, None, "no", None, None, None, None, "auto", None, None, ple=ple)
                            self.assertEqual(plan["download_gb"], want, "the install plan")

    def test_a_pc_with_the_ram_for_the_q8_table_counts_it(self):
        names = qwen4_fit.strata_install_names("Balanced", backend="cuda", vram_gib=24.0, ram_gib=64.0, ctx=F.DEFAULT_CONTEXT, card_name="RTX 4090")
        self.assertIn(F.PLE_FILES["Q8"], names)                                                     # APP-QA: Balanced shows 35 GB and fetches 44.8 GB
        small = qwen4_fit.strata_install_names("Balanced", backend="cuda", vram_gib=12.0, ram_gib=16.0, ctx=F.DEFAULT_CONTEXT, card_name="RTX 4070")
        self.assertIn(F.PLE_FILES["Q4"], small)
        self.assertGreater(sum(F.size_of(n) for n in names), sum(F.size_of(n) for n in small))

    def test_files_already_on_disk_are_not_counted(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(F.FILES, T.TINY):
            s = M.Strata(Path(d), HERE.parent)
            hw = hardware(24.0, 64.0, "RTX 4090")
            folder = Path(d) / "models" / F.FAMILY
            folder.mkdir(parents=True)
            names = qwen4_fit.strata_install_names("Compact", backend="cuda", vram_gib=24.0, ram_gib=64.0, ctx=F.DEFAULT_CONTEXT, card_name="RTX 4090")
            full = s.qwen4_download_gb("Compact", 64.0, M.Strata.engine_gpus(hw), 99.0, data_dir=Path(d))
            self.assertEqual(full, round(sum(F.size_of(n) / 1e9 for n in names), 1))
            for n in names[:2]:
                (folder / n).write_bytes(T.BLOB)                                                    # the model and the PLE table are there (the tiny pinned size)
            self.assertEqual(s.qwen4_download_gb("Compact", 64.0, M.Strata.engine_gpus(hw), 99.0, data_dir=Path(d)), round(sum(F.size_of(n) / 1e9 for n in names[2:]), 1))

    def test_an_unknown_pc_keeps_the_catalog_figure(self):
        s = M.Strata(HERE.parent)
        self.assertEqual(s.qwen4_download_gb("Compact", None, [], 34.5), 34.5)


class UnslothQuants(unittest.TestCase):
    def test_the_label_and_the_plan_count_the_shards_the_reader_and_the_drafters_tensors(self):
        for name, vram, ram, card in PCS:
            for build in (b for b in F.GGUF_BUILDS if not F.gsq_hidden(b, "cuda")):          # (GSQ-RCO-Q2_K_XL is Intel Arc only: not in the CUDA catalog, tests/tools/test_qwen4_intel_auto.py)
                with self.subTest(pc=name, build=build), tempfile.TemporaryDirectory() as d:
                    files = F.gguf_files(build)
                    expect = setup.qwen4_gguf_bytes("shard1", build) + setup.qwen4_gguf_bytes("shard2", build) + setup.qwen4_gguf_bytes("mmproj", build)
                    mtp_on = qwen4_fit.mtp_auto_on(vram, False, build, card)
                    expect += qwen4_fit.gguf_mtp_fetch_bytes(build) if mtp_on else 0          # (0 for a GSQ-RCO build: its draft layer is in its file)
                    want = round(expect / 1e9, 1)
                    s = M.Strata(Path(d), HERE.parent)
                    hw = hardware(vram, ram, card)
                    env = mock.patch.dict(os.environ, {"STRATA_DATA_DIR": str(Path(d))})
                    env.start()
                    self.addCleanup(env.stop)
                    with mock.patch.object(s, "hardware", return_value=hw), mock.patch.object(s, "disk_free", return_value=500.0):
                        self.assertEqual(label_of(s, hw, build)["download_gb"], want, "the catalog label")
                        plan, _args = M.Tools(s).install_plan(F.FAMILY, build, None, "yes", None, None, None, None, "auto", None, None)
                        self.assertEqual(plan["download_gb"], want, "the install plan")
                    # shard files on disk are subtracted
                    folder = Path(d) / "models" / F.FAMILY
                    folder.mkdir(parents=True)
                    (folder / files["shard1"][0].rsplit("/", 1)[-1]).write_bytes(b"x")
                    with mock.patch.object(s, "hardware", return_value=hw), mock.patch.object(s, "disk_free", return_value=500.0):
                        self.assertEqual(label_of(s, hw, build)["download_gb"], round((expect - setup.qwen4_gguf_bytes("shard1", build)) / 1e9, 1), "minus a shard that is there")


if __name__ == "__main__":
    unittest.main()
