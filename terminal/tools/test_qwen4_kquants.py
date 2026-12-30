"""ISTA-DASLab's GSQ-RCO kquants of Qwen4-35B-A3B (Q3_K_XXS, Q3_K, Q3_K_XL, Q4_K_S) and the PLE (word table) choice of 0.2.32: the four rows, the one repo constant, the offer rules (not public yet, the app
and engine versions, the Mac gate), the full-precision BF16 table as a choice (where it comes from, its size in the fit and the download, the saved choice), and the kquants' own picture reader.

    python -m pytest tools/test_qwen4_kquants.py
"""
from __future__ import annotations

import argparse
import json
import re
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
from strata_control import model_scan, qwen4_family as F, qwen4_fit  # noqa: E402

KQ = ("GSQ-RCO-Q3_K_XXS", "GSQ-RCO-Q3_K", "GSQ-RCO-Q3_K_XL", "GSQ-RCO-Q4_K_S")
#: the makers' files (first read 2026-12-14): the API's sizes and LFS SHA-256; the repo and revision are qwen4_family.KQ_REPO / KQ_REVISION
PINS = {"GSQ-RCO-Q3_K_XXS": ("Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf", 14_460_526_880, "34b840dd43e0fe8a261718571c7e0d114a201cdf2369e2bdbe492ee292d1a6fe"),
        "GSQ-RCO-Q3_K": ("Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf", 16_614_736_160, "9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5"),
        "GSQ-RCO-Q3_K_XL": ("Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf", 18_772_705_568, "4e2eb154f46317735a9d6ab93e6dc20526b648d2e3840ce6e8e543e8dbd735ad"),
        "GSQ-RCO-Q4_K_S": ("Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", 20_924_383_520, "1176f80cdc04a581ce8490405217ee98112fd96fec488d02d8bd6d4f4390f374")}
BF16 = ("Qwen4-35B-A3B-ngram-BF16.gguf", 40_960_917_696, "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49")
WITH_CHOICE = KQ + ("GSQ-RCO-IQ3_S",) + F.ABIRAY_BUILDS


def engine(version):
    return mock.patch.object(F, "installed_engine_version", lambda components=None: version)


class Rows(unittest.TestCase):
    def test_the_four_follow_ukis_and_are_gsq_rco_builds(self):
        self.assertEqual(F.KQ_BUILDS, KQ)
        self.assertEqual(F.GGUF_BUILDS[-13:], KQ + F.ATOMIC_BUILDS + F.ABIRAY_BUILDS)
        self.assertEqual(F.GSQ_BUILDS[-5:], KQ + F.ABIRAY_BUILDS)
        self.assertEqual(qwen4_fit.GGUF_QUANT_NAMES[:len(F.GGUF_BUILDS)], F.GGUF_BUILDS)
        self.assertEqual(set(qwen4_fit.GGUF_QUANT_NAMES), set(F.GGUF_QUANTS))
        for b in KQ:
            self.assertTrue(F.is_gsq_build(b), b)
            self.assertIn(b, F.BUILD_ABOUT)

    def test_every_row_reads_the_one_repo_constant_and_is_pinned(self):
        self.assertRegex(F.KQ_REVISION, r"^[0-9a-f]{40}$")
        for b, pin in PINS.items():
            row = F.GGUF_QUANTS[b]
            self.assertIs(row["repo"], F.KQ_REPO, b)
            self.assertIs(row["revision"], F.KQ_REVISION, b)
            self.assertEqual(row["shard1"], pin, b)
            self.assertEqual(row["remote"], pin[0], b)
            self.assertEqual(F.gguf_source(b), (F.KQ_REPO, F.KQ_REVISION), b)
            self.assertEqual(F.gguf_source(b, "shard2"), (F.GGUF_REPO, F.GGUF_REVISION), b)           # the PLE table and the picture reader stay the pinned Unsloth files
            self.assertEqual(F.gguf_files(b)["mmproj"], F.GGUF_FILES["mmproj"], b)
            self.assertEqual(F.gguf_ple_kind(b), "Q8_0", b)
            self.assertTrue(row["mtp_in_file"], b)
            self.assertEqual(F.gguf_mtp_rt_name(b), F.GGUF_MTP_RT_FILE)
            self.assertNotIn("mtp_patch", row)
            self.assertLess(row["trunk_view"], pin[1], b)                                              # the trunk view leaves blk.40 (486,792,192 B) out
            self.assertEqual(pin[1] - row["trunk_view"], 486_792_192 - 6_176, b)
            self.assertEqual(setup.qwen4_gguf_on_modelscope(b, "shard1"), True, b)                      # mirrored byte-identical on modelscope.cn

    def test_a_move_to_another_repo_is_one_constant(self):
        src = (HERE.parent / "strata_control" / "qwen4_family.py").read_text(encoding="utf-8")
        self.assertRegex(F.KQ_REPO, r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")                              # owner/name: a move to another repo is this one line (the files are pinned by size and SHA-256)
        self.assertEqual(src.count(f'KQ_REPO = "{F.KQ_REPO}"'), 1)                                # one line names it (another family's rows may name the same repo: the makers' own)
        self.assertEqual(src.count("KQ_REPO = "), 1)
        self.assertEqual(src.count("KQ_REVISION = "), 1)

    def test_bits_per_weight_grow_with_the_files(self):
        sizes = [F.GGUF_QUANTS[b]["shard1"][1] for b in KQ]
        self.assertEqual(sizes, sorted(sizes))
        self.assertEqual([F.GGUF_QUANTS[b]["bpw"] for b in KQ], [3.0, 3.5, 4.0, 4.5])


class Offer(unittest.TestCase):
    def test_the_shipped_switch_is_public(self):
        self.assertIs(F.KQ_PUBLIC, True)                                                          # the makers published the repo: the four builds are offered (the next test pins what False does)

    def test_not_public_means_never_offered_with_one_plain_reason(self):
        with mock.patch.object(F, "KQ_PUBLIC", False), engine(None):
            for be in ("cuda", "hip", "sycl", "metal"):
                for b in KQ:
                    why = F.gsq_hidden(b, be)
                    self.assertIn("not published yet", why, (b, be))
                self.assertFalse(set(KQ) & set(F.offered_builds(be)), be)

    def test_once_public_they_run_on_nvidia_amd_intel_and_a_mac_with_the_new_engine(self):
        with mock.patch.object(F, "KQ_PUBLIC", True), engine(None):
            for be in ("cuda", "hip", "sycl", "metal"):                                          # no engine installed: offered (the install brings the current one)
                self.assertEqual([b for b in KQ if F.gsq_hidden(b, be)], [], be)
                self.assertTrue(set(KQ) <= set(F.offered_builds(be)), be)
            for b in KQ:
                self.assertIn("metal", F.GGUF_QUANTS[b]["backends"], b)
            self.assertIs(F.ENGINE_FEATURE_MIN["metal_kquants"], F.METAL_KQ_ENGINE)            # THE one constant: the 0.2.32 Metal engine's version
        old = ".".join(F.METAL_KQ_ENGINE.split(".")[:-1] + [str(int(F.METAL_KQ_ENGINE.split(".")[-1]) - 1)])
        with mock.patch.object(F, "KQ_PUBLIC", True):
            with engine(old):                                                                     # an older Mac engine refuses their Q2_K / IQ4_XS experts at load
                for b in KQ:
                    self.assertEqual(F.gsq_hidden(b, "metal"), f"This build needs engine {F.METAL_KQ_ENGINE} or newer; update Strata first", b)
                self.assertFalse(set(KQ) & set(F.offered_builds("metal")))
            with engine(F.METAL_KQ_ENGINE):
                self.assertEqual([b for b in KQ if F.gsq_hidden(b, "metal")], [])
            with mock.patch.dict(F.ENGINE_FEATURE_MIN, {"metal_kquants": None}), engine(None):     # None: never on a Mac
                self.assertTrue(all(F.gsq_hidden(b, "metal") for b in KQ))
            with mock.patch.dict(F.ENGINE_FEATURE_MIN, {"metal_kquants": "9.9.9"}), engine("1.0.0"):  # the Mac takes its own minimum, not the CUDA one
                self.assertIsNone(F.gsq_hidden("GSQ-RCO-Q4_K_S", "cuda"))
                self.assertIn("needs engine 9.9.9", F.gsq_hidden("GSQ-RCO-Q4_K_S", "metal"))
            with engine(None):
                self.assertIsNone(F.gsq_hidden("GSQ-RCO-IQ3_S", "metal"))                            # GSQ-RCO-IQ3_S runs natively on Metal (IQ2_S/IQ2_XS/IQ2_XXS/IQ3_S down kernels)
                self.assertIsNone(F.gsq_hidden("GSQ-RCO-IQ2_S", "metal"))                            # GSQ-RCO-IQ2_S runs on Metal via --iq1s-as-iq1m (U7)
                self.assertIn("no kernels", F.gsq_hidden("GSQ-RCO-Q2_K_XL", "metal"))                # Q2_K_XL stays off Metal (IQ1_M down lacks a Metal kernel)

    def test_the_engine_and_app_versions(self):
        self.assertEqual((F.ENGINE_FEATURE_MIN["gsq_kq"], F.METAL_KQ_ENGINE), ("0.1.81", "0.1.81"))       # 0.2.32 ships Control and engine components 0.1.81 (0.2.31 shipped Control 0.1.80)
        with mock.patch.object(F, "KQ_PUBLIC", True):
            for old in ("0.1.79", "0.1.80"):                                                      # 0.1.80 is 0.2.31's number: older than the kquants' engine
                with engine(old):
                    for b in KQ:
                        self.assertEqual(F.gsq_hidden(b, "cuda"), "This build needs engine 0.1.81 or newer; update Strata first", (b, old))
                    self.assertIsNone(F.gsq_hidden("GSQ-RCO-IQ3_S", "cuda"))                      # the earlier GSQ-RCO builds keep their own minimum
            with engine("0.1.81"), mock.patch.dict("os.environ", {"STRATA_APP_VERSION": "0.2.31"}):
                for b in KQ:
                    self.assertIn("app 0.2.32", F.gsq_hidden(b, "cuda"), b)
            with engine("0.1.81"), mock.patch.dict("os.environ", {"STRATA_APP_VERSION": "0.2.32"}):
                self.assertEqual([b for b in KQ if F.gsq_hidden(b, "cuda")], [])

    def test_setup_takes_the_files_on_the_disk_while_not_public(self):
        """The Terminal's --gguf-dir with the private files a tester already has: not refused for being unpublished (nothing is downloaded)."""
        src = (HERE.parent / "setup.py").read_text(encoding="utf-8")
        self.assertIn("model in qwen4_family.KQ_BUILDS and not qwen4_family.KQ_PUBLIC and getattr(a, \"gguf_dir\", None)", src)
        self.assertIn("qwen4_family.gsq_hidden(model, backend, public=True)", src)          # the files on the disk skip only the "not published" reason: engine, app and backend still decide
        with engine(None):
            self.assertIsNone(F.gsq_hidden("GSQ-RCO-Q4_K_S", "cuda", public=True))
            self.assertIsNone(F.gsq_hidden("GSQ-RCO-Q4_K_S", "metal", public=True))
        with engine("0.1.79"):
            self.assertIn("needs engine", F.gsq_hidden("GSQ-RCO-Q4_K_S", "hip", public=True))


class EngineAfterTheEngineStep(unittest.TestCase):
    """m1002 live check (12-15): with no q4_lite engine installed the list does not judge the engine (the install brings the current one), and the engine step fetched the feed's older 0.1.79; the
    kquants install finished on it.  Setup now judges again right after its engine step and stops before anything is downloaded or prepared."""

    def test_an_empty_shape_folder_then_an_older_engine_from_the_feed_stops_setup(self):
        installed = {"v": None}
        with mock.patch.object(F, "KQ_PUBLIC", True), mock.patch.object(F, "installed_engine_version", lambda components=None: installed["v"]):
            for backend in ("metal", "cuda", "hip", "sycl"):
                installed["v"] = None                                                              # the list: nothing installed, offered
                self.assertIsNone(F.gsq_hidden("GSQ-RCO-Q4_K_S", backend), backend)
                setup.qwen4_gguf_engine_gate("GSQ-RCO-Q4_K_S", backend)                           # nothing installed yet: not judged
                installed["v"] = "0.1.79"                                                          # the engine step brought the feed's older engine
                with mock.patch.object(setup, "fail", side_effect=lambda msg, *a, **k: (_ for _ in ()).throw(SystemExit(msg))):
                    with self.assertRaises(SystemExit) as stop:
                        setup.qwen4_gguf_engine_gate("GSQ-RCO-Q4_K_S", backend)
                self.assertEqual(str(stop.exception), "This build needs engine 0.1.81 or newer; update Strata first", backend)
                installed["v"] = "0.1.81"
                setup.qwen4_gguf_engine_gate("GSQ-RCO-Q4_K_S", backend)
            installed["v"] = "0.1.75"                                                              # the other gated rows the same way (GSQ-RCO: 0.1.76)
            with mock.patch.object(setup, "fail", side_effect=lambda msg, *a, **k: (_ for _ in ()).throw(SystemExit(msg))):
                with self.assertRaises(SystemExit) as stop:
                    setup.qwen4_gguf_engine_gate("UkisAI-GSQ-RCO-IQ3_S", "cuda")
            self.assertEqual(str(stop.exception), "This build needs engine 0.1.76 or newer; update Strata first")
            setup.qwen4_gguf_engine_gate("UD-Q4_K_XL", "cuda")                                    # an ungated build: nothing
            setup.qwen4_gguf_engine_gate("compact", "metal")

    def test_the_gate_runs_right_after_the_engine_step_before_the_download(self):
        src = (HERE.parent / "setup.py").read_text(encoding="utf-8")
        body = src.split("\ndef install_qwen4_gguf(", 1)[1].split("\ndef ", 1)[0]
        engine_at = body.index("qwen4_engine_result(a, gpu, hip, amd, cuda_tk)")
        gate_at = body.index("qwen4_gguf_engine_gate(model, backend)")
        download_at = body.index('step(5, f"downloading')
        self.assertLess(engine_at, gate_at)
        self.assertLess(gate_at, download_at)


class MacDraftLayer(unittest.TestCase):
    """m1002 live check (12-15): on a Mac a GSQ-RCO build drafts with Qwen's separate Qwen4-35B-A3B-MTP.strata, not with the file's own blk.40.  The row texts say so there, setup provides the file
    also for the person's own folder (downloaded into Strata's folder), and the Save screen lists what is really downloaded."""

    def test_the_row_texts_are_true_per_platform(self):
        gb = f"{F.size_of(F.MTP_FILE) / 1e9:.2f}"
        self.assertEqual(gb, "0.38")
        for b in F.GSQ_BUILDS:
            mac = [F.build_about(b, "metal"), F.gguf_about(b, "metal"), F.gguf_hint(b, "metal") or ""]
            for text in mac:
                self.assertNotIn("own draft layer", text, b)
                self.assertNotIn("draft layer that is in the file", text, b)
            self.assertIn(f"separate draft layer file on a Mac ({gb} GB", F.build_about(b, "metal"), b)
            self.assertIn(f"separate draft layer file on a Mac ({gb} GB", F.gguf_about(b, "metal"), b)
            for be in (None, "cuda", "hip", "sycl"):
                self.assertEqual(F.build_about(b, be), F.BUILD_ABOUT[b], (b, be))
                self.assertEqual(F.gguf_about(b, be), F.gguf_about(b), (b, be))
                self.assertIn("draft layer that is in the file", F.gguf_about(b, be), (b, be))
        self.assertEqual(F.build_about("UD-Q4_K_XL", "metal"), F.BUILD_ABOUT["UD-Q4_K_XL"])             # the Unsloth builds: unchanged
        src = (HERE.parent / "setup.py").read_text(encoding="utf-8")
        self.assertIn("qwen4_family.gguf_about(model, backend)", src)
        self.assertIn("qwen4_family.build_about(g, backend)", src)

    def _metal_mtp(self, folder: Path, own: bool, fetched: list):
        prep, home = folder / "prep", folder / "strata-models"
        (prep / "mtp").mkdir(parents=True)
        (prep / "mtp" / F.METAL_MTP_GGUF).write_bytes(b"x")                                        # the converted draft layer (the conversion itself is not this test's)

        def optional(a, name, where, own_flag, model, extra, what):
            fetched.append((name, Path(where), own_flag))
            got = Path(where) / name
            got.write_bytes(b"x")
            return got
        with mock.patch.object(setup, "qwen4_optional", optional), mock.patch.object(setup, "qwen4_draft_fresh", lambda *a, **k: True), \
                mock.patch.object(setup, "qwen4_require_sidecar", lambda *a, **k: None):
            return setup.qwen4_gguf_metal_mtp(SimpleNamespace(), prep, folder, own, folder / "trunk.gguf", [home], False), home

    def test_a_mac_install_from_the_persons_own_folder_downloads_mtp_strata_into_strata_s_folder(self):
        with tempfile.TemporaryDirectory() as d:
            fetched = []
            rt, home = self._metal_mtp(Path(d), True, fetched)
            self.assertEqual(fetched, [(F.MTP_FILE, home, False)])                                     # downloaded (own=False) into Strata's family folder, never into the person's
            self.assertEqual(rt, Path(d) / "prep" / "mtp" / "rt")
        with tempfile.TemporaryDirectory() as d:                                                     # their own MTP.strata (at its pinned size) is used, nothing is downloaded
            with open(Path(d) / F.MTP_FILE, "wb") as f:
                f.truncate(F.size_of(F.MTP_FILE))
            fetched = []
            rt, _home = self._metal_mtp(Path(d), True, fetched)
            self.assertEqual(fetched, [])
            self.assertIsNotNone(rt)
        with tempfile.TemporaryDirectory() as d:                                                     # Strata's own folder: as before (downloaded beside the model)
            fetched = []
            self._metal_mtp(Path(d), False, fetched)
            self.assertEqual(fetched, [(F.MTP_FILE, Path(d), False)])

    def test_the_save_screen_lists_only_what_is_downloaded(self):
        from strata_cli.launch import modelstate
        for b, backend, want in (("GSQ-RCO-Q4_K_S", "cuda", None), ("GSQ-RCO-IQ3_S", None, None), ("GSQ-RCO-Q4_K_S", "metal", round(F.size_of(F.MTP_FILE) / 1e9, 2)),
                                 ("UD-Q4_K_XL", "cuda", round(qwen4_fit.gguf_mtp_fetch_bytes("UD-Q4_K_XL") / 1e9, 2))):
            with self.subTest(build=b, backend=backend), tempfile.TemporaryDirectory() as td:
                cat = mock.Mock()
                cat.data_dir.return_value = td
                folder = Path(td) / "models" / F.FAMILY
                folder.mkdir(parents=True)
                cat.model_folder.return_value = folder
                cat.rows.return_value = []
                cat.installed_config.return_value = None
                st = modelstate.assess(cat, F.FAMILY, b, vision="off", data_dir=td, rows=[], mtp="auto", use_installed=False, backend=backend)
                got = [p.gb for p in st.parts if p.kind == "mtp"]
                self.assertEqual(got, [] if want is None else [want])
                if backend == "metal":                                                                 # placed by setup: nothing more to download
                    with open(folder / F.MTP_FILE, "wb") as f:
                        f.truncate(F.size_of(F.MTP_FILE))
                    st = modelstate.assess(cat, F.FAMILY, b, vision="off", data_dir=td, rows=[], mtp="auto", use_installed=False, backend=backend)
                    self.assertEqual([p for p in st.parts if p.kind == "mtp"], [])


class CardFigures(unittest.TestCase):
    """The Models card follows the chosen word table (owner's goal: correct fit / RAM / disk numbers): Control gives each option what choosing it adds, from the plan setup and the TUI use."""

    def _row(self, build, ram, gpus, models_dir):
        import os
        import strata_mcp as M
        with mock.patch.dict(os.environ, {F.SHOW_ENV: "1"}):
            srv = M.Strata(HERE.parent)
            with mock.patch.object(srv, "_candidate_models_dirs", lambda *a, **k: [Path(models_dir)]):
                return srv.qwen4_fit_row(build, ram, gpus)

    def test_ram_and_download_follow_the_full_precision_table(self):
        b = "GSQ-RCO-IQ3_S"
        nv = [{"vendor": "nvidia", "vram_gb": 12.0, "arch": "120", "usable": True}]
        with tempfile.TemporaryDirectory() as d:
            opts = {o["id"]: o for o in self._row(b, 64.0, nv, d)["ple_options"]}
            self.assertEqual((opts["default"]["ram_extra_gb"], opts["default"]["download_extra_gb"]), (0.0, 0.0))
            plain = setup.qwen4_gguf_advise(12.0, 64.0, build=b)
            full = setup.qwen4_gguf_advise(12.0, 64.0, build=b, ple="bf16")
            self.assertGreater(full["ram_need_gib"], plain["ram_need_gib"])                     # 64 GB holds it: the plan's RAM grows by the table's difference
            self.assertAlmostEqual(opts["bf16"]["ram_extra_gb"], round((full["ram_need_gib"] - plain["ram_need_gib"]) * qwen4_fit.GIB_TO_GB, 1), places=1)
            q8 = F.gguf_files(b)["shard2"][1]
            self.assertEqual(opts["bf16"]["download_extra_gb"], round((BF16[1] - q8) / 1e9, 1))              # setup fetches the chosen table INSTEAD of the build's own: 41.0 - 21.8
            self.assertAlmostEqual(opts["bf16"]["download_extra_gb"],
                                   setup.qwen4_gguf_download_gb(build=b, ple="bf16") - setup.qwen4_gguf_download_gb(build=b), places=1)          # = setup's own download figure
            self.assertIsNone(opts["bf16"]["note"])
            small = {o["id"]: o for o in self._row(b, 32.0, [{"vendor": "nvidia", "vram_gb": 16.0, "arch": "86", "usable": True}], d)["ple_options"]}
            self.assertEqual(small["bf16"]["ram_extra_gb"], 0.0)                                  # the plan reads it from the disk: the RAM stays, the PC line says so
            self.assertEqual(small["bf16"]["note"], F.PLE_BF16_STREAM_LINE)
            mac = {o["id"]: o for o in self._row("GSQ-RCO-Q4_K_S", 64.0, [{"vendor": "apple", "unified_gb": 64.0, "usable": True, "arch": "apple-gpu"}], d)["ple_options"]} \
                if F.KQ_PUBLIC else None
            if mac is not None:
                self.assertEqual((mac["bf16"]["ram_extra_gb"], mac["bf16"]["note"]), (0.0, None))
            real = F.gguf_files

            def small_table(build=None):                                                          # the table already in the models folder (a small stand-in for the 41 GB file)
                out = dict(real(build))
                out["ple_bf16"] = (out["ple_bf16"][0], 5) + tuple(out["ple_bf16"][2:])
                return out
            (Path(d) / F.FAMILY / "ngram").mkdir(parents=True)
            (Path(d) / F.FAMILY / "ngram" / BF16[0]).write_bytes(b"12345")
            with mock.patch.object(F, "gguf_files", small_table):
                here = {o["id"]: o for o in self._row(b, 64.0, nv, d)["ple_options"]}
            self.assertEqual(here["bf16"]["download_extra_gb"], -round(q8 / 1e9, 1))                      # the chosen table is here: the build's own is no longer fetched

            def both_small(build=None):                                                                # the build's own table on the disk too, the chosen one not
                out = dict(real(build))
                out["shard2"] = (out["shard2"][0], 7) + tuple(out["shard2"][2:])
                return out
            (Path(d) / F.FAMILY / "ngram" / BF16[0]).unlink()
            (Path(d) / F.FAMILY / F.gguf_files(b)["shard2"][0]).write_bytes(b"1234567")
            with mock.patch.object(F, "gguf_files", both_small):
                own_here = {o["id"]: o for o in self._row(b, 64.0, nv, d)["ple_options"]}
            self.assertEqual(own_here["bf16"]["download_extra_gb"], round(BF16[1] / 1e9, 1))


class OptionalDraftStep(unittest.TestCase):
    """m1002 re-run (12-15): the Mac draft-layer conversion failed and setup printed "[X] command failed ... Setup stopped" and then "MTP: off ... All set" (exit 0).  An optional step that fails says
    ONE warning line (setup.QWEN4_DRAFT_OFF) and setup goes on."""

    def test_a_fail_inside_an_optional_step_prints_nothing_and_fail_comes_back(self):
        real = setup.fail
        said = []
        with mock.patch.object(setup, "say", lambda *a, **k: said.append(" ".join(map(str, a)))):
            with self.assertRaises(SystemExit) as stop:
                with setup.optional_step():
                    setup.fail("command failed (exit 1): python")
        self.assertEqual(str(stop.exception), "command failed (exit 1): python")
        self.assertFalse(any("Setup stopped" in x for x in said), said)
        self.assertIs(setup.fail, real)

    def test_the_mac_conversion_failing_is_one_warning_never_setup_stopped(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / F.MTP_FILE).write_bytes(b"x")
            said, warned = [], []

            def convert(paths, strata, main=False):
                setup.fail("command failed (exit 1): python")                                       # what run() does when the converter exits 1 (gguf-py was not found)
            with mock.patch.object(setup, "say", lambda *a, **k: said.append(" ".join(map(str, a)))), mock.patch.object(setup, "warn", lambda m, *a, **k: warned.append(m)), \
                    mock.patch.object(setup, "qwen4_draft_fresh", lambda *a, **k: False), mock.patch.object(setup, "qwen4_ensure_zstd", lambda *a, **k: None), \
                    mock.patch.object(setup, "qwen4_convert_tier_draft", convert), mock.patch.object(F, "find_file", lambda name, model, extra=(): folder / name):
                rt = setup.qwen4_gguf_metal_mtp(SimpleNamespace(), folder / "prep", folder, True, folder / "trunk.gguf", [folder / "home"], False)
            self.assertIsNone(rt)
            self.assertFalse(any("Setup stopped" in x for x in said), said)
            self.assertEqual(warned, [f"{setup.QWEN4_DRAFT_OFF} (command failed (exit 1): python)"])
            self.assertEqual(setup.QWEN4_DRAFT_OFF, "the draft layer could not be prepared: drafting is off; run setup again to retry")

    def test_the_in_file_draft_layer_run_is_an_optional_step_too(self):
        src = (HERE.parent / "setup.py").read_text(encoding="utf-8")
        self.assertIn("            with optional_step():\n                run([sys.executable, str(tool), \"--gguf\", str(shard1), \"--out\", str(out), \"--experts\", \"native\"])", src)


class SaveScreenWordTable(unittest.TestCase):
    """m1002 re-run (12-15): with --ple bf16 the TUI's Download list left the full-precision table out (only the notice said +41 GB).  It is now its own item, and the free-disk check counts it."""

    def _assess(self, td, b, ple):
        from strata_cli.launch import modelstate
        cat = mock.Mock()
        cat.data_dir.return_value = td
        folder = Path(td) / "models" / F.FAMILY
        folder.mkdir(parents=True, exist_ok=True)
        cat.model_folder.return_value = folder
        cat.rows.return_value = []
        cat.installed_config.return_value = None
        return modelstate.assess(cat, F.FAMILY, b, vision="off", data_dir=td, rows=[], mtp="off", use_installed=False, ple=ple), folder

    def test_the_full_precision_table_is_listed_and_counted_until_it_is_on_the_disk(self):
        b = "GSQ-RCO-IQ3_S"
        with tempfile.TemporaryDirectory() as td:
            st, folder = self._assess(td, b, "bf16")
            self.assertEqual([(p.kind, p.label, p.gb) for p in st.parts],
                             [("weights", "the model", round(F.gguf_files(b)["shard1"][1] / 1e9, 1)), ("ple", "the full-precision word table", round(BF16[1] / 1e9, 1))])
            plain, _ = self._assess(td, b, "default")
            self.assertEqual([p.kind for p in plain.parts], ["weights"])                       # the standard table: as before, inside "the model"
            real = F.gguf_files

            def small_table(build=None):
                out = dict(real(build))
                out["ple_bf16"] = (out["ple_bf16"][0], 5) + tuple(out["ple_bf16"][2:])
                return out
            (folder / "ngram").mkdir()
            (folder / "ngram" / BF16[0]).write_bytes(b"12345")
            with mock.patch.object(F, "gguf_files", small_table):
                here, _ = self._assess(td, b, "bf16")
            self.assertNotIn("ple", [p.kind for p in here.parts])
        from strata_cli.launch import modelstate
        self.assertIsNone(modelstate.qwen4_ple_part("UD-Q4_K_XL", "bf16", []))                    # a build without the choice
        self.assertIsNone(modelstate.qwen4_ple_part(b, "q8", []))


class DownloadExtra(unittest.TestCase):
    """The option's download figure is what choosing it really adds (the coordinator, 12-15: "+41 GB download" next to a total going 39 -> 59 GB read as a contradiction): ONE function,
    qwen4_family.ple_download_extra_bytes, for the app's option and total, the TUI notice and setup's question and line."""

    def test_the_extra_is_the_swap_with_each_table_counted_only_when_it_is_not_on_the_disk(self):
        b = "GSQ-RCO-IQ3_S"
        q8, bf = F.gguf_files(b)["shard2"][1], BF16[1]
        for have, want in (({}, bf - q8), ({"ple_bf16"}, -q8), ({"shard2"}, bf), ({"ple_bf16", "shard2"}, 0)):
            self.assertEqual(F.ple_download_extra_bytes(b, "bf16", lambda r, h=have: r in h), want, have)
        self.assertEqual(F.ple_download_extra_bytes(b, "default", lambda r: False), 0)
        self.assertEqual(F.ple_download_extra_bytes("UD-Q4_K_XL", "bf16", lambda r: False), 0)
        self.assertEqual(F.ple_download_extra_bytes(b, "bf16", lambda r: False),
                         round((setup.qwen4_gguf_download_gb(build=b, ple="bf16") - setup.qwen4_gguf_download_gb(build=b)) * 1e9))     # = setup's own download figures
        self.assertEqual(F.ple_extra_words(bf - q8), "+19 GB download")
        self.assertEqual(F.ple_extra_words(-q8), "+0 GB download")
        self.assertEqual(F.ple_extra_words(bf), "+41 GB download")
        # the shown extra = the difference of the two totals AS SHOWN (whole GB, half up as the app's Math.round), including the on-disk cases
        total = round(setup.qwen4_gguf_download_gb(build=b) * 1e9)
        whole = lambda n: int(round(max(0, n) / 1e9, 1) + 0.5)                                         # 0.1 GB (Control), then whole GB half up (the app)
        for extra in (bf - q8, -q8, bf, 0):
            self.assertEqual(F.ple_extra_words(extra, total), f"+{max(0, whole(total + extra) - whole(total))} GB download", extra)
        self.assertEqual((whole(total), whole(total + bf - q8)), (39, 59))
        self.assertEqual(F.ple_extra_words(bf - q8, total), "+20 GB download")
        src = (HERE.parent / "setup.py").read_text(encoding="utf-8")
        self.assertEqual(src.count("round(qwen4_gguf_download_gb(build=model) * 1e9)"), 2)                    # the first-install question and the install's line

    def test_setup_and_the_launch_notice_say_the_computed_extra(self):
        b = "GSQ-RCO-IQ3_S"
        with tempfile.TemporaryDirectory() as d:
            have = setup.qwen4_ple_have(SimpleNamespace(), b, Path(d), False)
            self.assertEqual(F.ple_extra_words(F.ple_download_extra_bytes(b, "bf16", have)), "+19 GB download")
            from strata_cli.launch import settings as S
            with mock.patch("strata_control.drafting.default_data_dir", lambda: None):
                notices = S.check_qwen4(S.LaunchSettings(family=F.FAMILY, model=b, ple="bf16", data_dir=d), vram_gb=12, ram_gb=64, vendor="nvidia",
                                        cards=[{"vendor": "nvidia", "arch": 120, "vram_gb": 12}])
            texts = [n.text for n in notices]
            self.assertIn(f"Full-precision word table. {F.PLE_BF16_LINE} +20 GB download.", texts)          # 59 - 39 GB: the shown totals (58.5 rounds up)
            (Path(d) / "models" / F.FAMILY).mkdir(parents=True)
            real = F.gguf_files

            def small_q8(build=None):                                                                  # the standard table already in the data folder: the full one adds its whole size
                out = dict(real(build))
                out["shard2"] = (out["shard2"][0], 3) + tuple(out["shard2"][2:])
                return out
            (Path(d) / "models" / F.FAMILY / F.gguf_files(b)["shard2"][0]).write_bytes(b"123")
            with mock.patch.object(F, "gguf_files", small_q8), mock.patch("strata_control.drafting.default_data_dir", lambda: None):
                texts = [n.text for n in S.check_qwen4(S.LaunchSettings(family=F.FAMILY, model=b, ple="bf16", data_dir=d), vram_gb=12, ram_gb=64, vendor="nvidia",
                                                       cards=[{"vendor": "nvidia", "arch": 120, "vram_gb": 12}])]
            self.assertIn(f"Full-precision word table. {F.PLE_BF16_LINE} +41 GB download.", texts)
        src = (HERE.parent / "setup.py").read_text(encoding="utf-8")
        self.assertIn('qwen4_family.ple_extra_words(qwen4_family.ple_download_extra_bytes(model, w["id"], have),', src)            # the first-install question (with its total: the shown extra)
        self.assertIn("A full-precision one is also offered (--ple bf16, {qwen4_family.ple_extra_words(extra, round(qwen4_gguf_download_gb(build=model) * 1e9))})", src)             # the install's line
        self.assertNotIn("GB download\" if w[\"id\"]", src)


class OwnFolderFullTable(unittest.TestCase):
    """4090 live check (12-15): `--gguf-dir <own folder> --ple bf16` stopped with "...-ngram-BF16.gguf is missing"; while KQ_PUBLIC is False the kquants exist only as own-folder installs, so
    their full-precision table could never be had.  The chosen table now downloads from its public repo into Strata's family folder (never the person's), checked against its pin."""

    def _fetch(self, own: Path, strata: Path, build="GSQ-RCO-Q4_K_S", role="ple_bf16"):
        got = []

        def download(url, dst, base, **kw):
            got.append((url, Path(dst)))
            Path(dst).write_bytes(b"table")
        a = argparse.Namespace(gguf_dir=str(own), models_dir=str(strata), gguf_file=None)
        quiet = dict(say=lambda *x, **k: None, ok=lambda *x, **k: None, warn=lambda *x, **k: None)
        with mock.patch.multiple(setup, download=download, verify_sha256=lambda *x, **k: None, **quiet), \
                mock.patch.object(setup, "qwen4_auto_plan", lambda urls, role, build, size, *, sha=None: (urls, (), None)):
            path = setup.qwen4_gguf_fetch(a, role, own, True, build)
        return path, got

    def test_an_own_folder_without_the_table_downloads_it_into_strata_s_folder(self):
        for pub, b in ((p, b) for p in (False, True) for b in ("GSQ-RCO-Q4_K_S", "GSQ-RCO-IQ3_S")):          # the same with the kquants' repo private or public
            with tempfile.TemporaryDirectory() as d, mock.patch.object(F, "KQ_PUBLIC", pub):
                own, strata = Path(d) / "own", Path(d) / "models"
                own.mkdir()
                (own / F.gguf_files(b)["shard1"][0]).write_bytes(b"x")
                path, got = self._fetch(own, strata, b)
                self.assertEqual(path, strata / F.FAMILY / BF16[0], b)
                self.assertEqual(len(got), 1, b)
                self.assertTrue(got[0][0].endswith("/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88/ngram/" + BF16[0]), got)   # the public repo, pinned
                self.assertEqual(sorted(x.name for x in own.iterdir()), [F.gguf_files(b)["shard1"][0]], b)                                   # the person's folder is not written to
                path2, got2 = self._fetch(own, strata, b)                                                                                   # a second run: it is there now
                self.assertEqual((path2, got2), (strata / F.FAMILY / BF16[0], []))

    def test_the_standard_table_follows_the_same_rule(self):
        """The coordinator (12-15): the build's own table (shard 2, Q8_0) missing from the person's folder is downloaded from Unsloth's pinned repo into Strata's folder too (it used to stop)."""
        q8 = F.gguf_files("GSQ-RCO-Q4_K_S")["shard2"][0]
        with tempfile.TemporaryDirectory() as d:
            own, strata = Path(d) / "own", Path(d) / "models"
            own.mkdir()
            path, got = self._fetch(own, strata, role="shard2")
            self.assertEqual(path, strata / F.FAMILY / q8)
            self.assertEqual(len(got), 1)
            self.assertIn("/resolve/" + F.GGUF_REVISION + "/", got[0][0])                                # Unsloth's pinned revision
            self.assertEqual(list(own.iterdir()), [])
        with tempfile.TemporaryDirectory() as d:                                                       # theirs (ISTA's n-gram name) is used: nothing is downloaded
            own, strata = Path(d) / "own", Path(d) / "models"
            (own / "ngram").mkdir(parents=True)
            (own / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf").write_bytes(b"x")
            path, got = self._fetch(own, strata, role="shard2")
            self.assertEqual((path, got), (own / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf", []))
            self.assertTrue(F.ple_have_own("GSQ-RCO-Q4_K_S", [own])("shard2"))
        self.assertFalse(F.ple_have_own("GSQ-RCO-Q4_K_S", [])("shard2"))

    def test_the_save_screen_counts_a_missing_standard_table_for_own_files(self):
        from strata_cli.launch import modelstate
        b = "GSQ-RCO-Q4_K_S"
        with tempfile.TemporaryDirectory() as td:
            own = Path(td) / "own"
            own.mkdir()
            (own / F.gguf_files(b)["shard1"][0]).write_bytes(b"x")
            cat = mock.Mock()
            cat.data_dir.return_value = str(Path(td) / "data")
            st = modelstate.assess(cat, F.FAMILY, b, vision="off", model_path=str(own / F.gguf_files(b)["shard1"][0]), rows=[], mtp="off", ple="default")
            self.assertEqual([(p.kind, p.label, p.gb) for p in st.parts], [("ple", "the standard word table", round(F.gguf_files(b)["shard2"][1] / 1e9, 1))])
            (own / "ngram").mkdir()
            (own / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf").write_bytes(b"x")
            st = modelstate.assess(cat, F.FAMILY, b, vision="off", model_path=str(own / F.gguf_files(b)["shard1"][0]), rows=[], mtp="off", ple="default")
            self.assertEqual(st.parts, [])

    def test_an_own_folder_with_the_table_downloads_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            own, strata = Path(d) / "own", Path(d) / "models"
            (own / "ngram").mkdir(parents=True)
            (own / "ngram" / BF16[0]).write_bytes(b"x")
            path, got = self._fetch(own, strata)
            self.assertEqual((path, got), (own / "ngram" / BF16[0], []))
            self.assertFalse((strata / F.FAMILY).exists())

    def test_the_saved_choice_and_the_figures_see_the_table_in_strata_s_folder(self):
        src = (HERE.parent / "setup.py").read_text(encoding="utf-8")
        self.assertIn("qwen4_gguf_have(a, qwen4_strata_folder(a) / here.name, psize)", src)
        b = "GSQ-RCO-Q4_K_S"
        with tempfile.TemporaryDirectory() as d:
            own, strata = Path(d) / "own", Path(d) / "models"
            own.mkdir()
            a = argparse.Namespace(gguf_dir=str(own), models_dir=str(strata), gguf_file=None)
            self.assertEqual(F.ple_download_extra_bytes(b, "bf16", setup.qwen4_ple_have(a, b, own, True)), BF16[1] - F.gguf_files(b)["shard2"][1])
            real = F.gguf_files

            def small(build=None):
                out = dict(real(build))
                out["ple_bf16"] = (out["ple_bf16"][0], 5) + tuple(out["ple_bf16"][2:])
                return out
            (strata / F.FAMILY).mkdir(parents=True)
            (strata / F.FAMILY / BF16[0]).write_bytes(b"12345")
            with mock.patch.object(F, "gguf_files", small):
                self.assertEqual(F.ple_download_extra_bytes(b, "bf16", setup.qwen4_ple_have(a, b, own, True)), -F.gguf_files(b)["shard2"][1])


class PleChoice(unittest.TestCase):
    def test_the_rows_that_offer_bf16(self):
        self.assertEqual(sorted(b for b in F.GGUF_BUILDS if F.gguf_ple_options(b)), sorted(WITH_CHOICE))
        self.assertEqual(F.gguf_ple_options("UD-Q4_K_XL"), ())
        self.assertEqual(F.gguf_ple_options("GSQ-RCO-IQ3_XXS"), ())

    def test_words(self):
        for b in WITH_CHOICE:
            self.assertEqual(F.gguf_ple_choice(b, "BF16"), "bf16")
            self.assertEqual(F.gguf_ple_choice(b, "bf16"), "bf16")
            self.assertEqual(F.gguf_ple_choice(b, None), "default")
            self.assertEqual(F.gguf_ple_choice(b, "q8"), "default")
            self.assertEqual(F.gguf_ple_role(b, "bf16"), "ple_bf16")
            self.assertEqual(F.gguf_ple_role(b, "default"), "shard2")
        self.assertEqual(F.gguf_ple_choice("UD-Q4_K_XL", "bf16"), "default")                       # a build without the choice runs with its own table
        self.assertEqual(F.gguf_ple_role("UD-Q4_K_XL", "bf16"), "shard2")

    def test_the_table_comes_from_ista_daslabs_public_repo(self):
        b = "GSQ-RCO-Q4_K_S"
        self.assertEqual(F.gguf_files(b)["ple_bf16"], BF16)
        self.assertEqual(F.gguf_remote(b)["ple_bf16"], "ngram/" + BF16[0])
        self.assertEqual(F.gguf_source(b, "ple_bf16"), ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "57c1c9fe6aeb68330d48cbe970f17e514896ba88"))
        self.assertTrue(setup.qwen4_gguf_on_modelscope(b, "ple_bf16"))
        self.assertNotIn("ple_bf16", F.gguf_files("UD-Q4_K_XL"))
        self.assertEqual(F.gguf_files_of(True, build=b)[1], F.GGUF_PLE_SHARDS["Q8_0"][0])            # the default download is unchanged
        urls = setup.qwen4_gguf_urls("ple_bf16", b)
        self.assertTrue(urls[-1].endswith("/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88/ngram/" + BF16[0]), urls)

    def test_sizes_in_the_fit_and_the_download(self):
        b = "GSQ-RCO-Q3_K"
        self.assertEqual(qwen4_fit.gguf_ple_bytes(b), 21_760_487_616)
        self.assertEqual(qwen4_fit.gguf_ple_bytes(b, "bf16"), BF16[1])
        self.assertEqual(qwen4_fit.gguf_ple_bytes("UD-Q4_K_XL", "bf16"), qwen4_fit.gguf_ple_bytes("UD-Q4_K_XL"))
        d0, d1 = setup.qwen4_gguf_download_gb(build=b), setup.qwen4_gguf_download_gb(build=b, ple="bf16")
        self.assertAlmostEqual(d1 - d0, (BF16[1] - 21_760_487_616) / 1e9, places=3)
        big = qwen4_fit.gguf_plan(24.0, 256.0, build=b, ple="bf16")
        small = qwen4_fit.gguf_plan(24.0, 256.0, build=b)
        self.assertGreater(big[1], small[1])

    def test_one_plain_line_when_the_pc_cannot_hold_it_never_a_refusal(self):
        b = "GSQ-RCO-Q3_K_XXS"
        line = qwen4_fit.ple_stream_note(b, "bf16", 16.0, 32.0)
        self.assertEqual(line, "On this PC it is read from the disk: replies start a little slower.")          # measured: decode unchanged, a 1K-4K prompt 21-23% slower from the SSD
        self.assertIsNone(qwen4_fit.ple_stream_note(b, "bf16", None, 16.0, unified=True, mac=True))          # a Mac: no line (its engine always reads the table from the SSD, at no measured cost)
        self.assertIsNone(qwen4_fit.ple_stream_note(b, "bf16", 16.0, 256.0))
        self.assertIsNone(qwen4_fit.ple_stream_note(b, "default", 16.0, 32.0))
        self.assertIsNone(qwen4_fit.ple_stream_note(b, "bf16", 16.0, None))
        self.assertEqual(F.PLE_BF16_LINE, "Slightly closer to the original model on the larger builds (up to a few percent on Q4_K_S), no change on the smallest.")      # the coordinator's newest wording (12-15)
        mac_bf16 = setup.qwen4_gguf_advise(None, 16.0, unified=True, mac=True, build=b, ple="bf16")
        mac_own = setup.qwen4_gguf_advise(None, 16.0, unified=True, mac=True, build=b)
        self.assertEqual((mac_bf16["mode"], mac_bf16["ram_need_gib"], mac_bf16["ple_note"]), (mac_own["mode"], mac_own["ram_need_gib"], None))   # the Mac plan is the build's own
        self.assertEqual(mac_bf16["files"][1], BF16[0])
        adv = setup.qwen4_gguf_advise(16.0, 32.0, build=b, ple="bf16")
        self.assertEqual(adv["ple_choice"], "bf16")
        self.assertIn(line, adv["warnings"])
        self.assertEqual(adv["files"][1], BF16[0])
        plain = setup.qwen4_gguf_advise(16.0, 32.0, build=b)
        self.assertEqual((plain["mode"], plain["ram_need_gib"]), (adv["mode"], adv["ram_need_gib"]))     # streamed: the plan is the build's own (the table is read from the drive)

    def test_choice_words_for_the_menus(self):
        words = F.ple_choice_words("GSQ-RCO-IQ3_S")
        self.assertEqual([w["id"] for w in words], ["default", "bf16"])
        self.assertEqual([w["kind"] for w in words], ["Q8_0", "BF16"])
        self.assertEqual(words[1]["bytes"], BF16[1])
        self.assertEqual(F.ple_choice_words("UD-Q4_K_XL"), [])


class SavedChoice(unittest.TestCase):
    def pick(self, word, saved=None, build="GSQ-RCO-Q4_K_S"):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "strata-x.json"
            if saved is not None:
                cfg.write_text(json.dumps({F.PLE_CHOICE_KEY: saved}), encoding="utf-8")
            with mock.patch.object(setup, "warn") as w:
                got = setup.qwen4_gguf_ple_pick(SimpleNamespace(ple=word), build, (cfg, None))
            return got, [c.args[0] for c in w.call_args_list]

    def test_the_word_wins_then_the_saved_choice_then_default(self):
        self.assertEqual(self.pick("bf16")[0], ("bf16", True))
        self.assertEqual(self.pick("default", saved="bf16")[0], ("default", True))
        self.assertEqual(self.pick(None, saved="bf16")[0], ("bf16", False))
        self.assertEqual(self.pick(None, saved="default")[0], ("default", False))
        self.assertEqual(self.pick(None)[0], ("default", False))

    def test_words_that_do_not_apply_say_so(self):
        got, said = self.pick("bf16", build="UD-Q4_K_XL")
        self.assertEqual(got, ("default", True))
        self.assertTrue(any("not offered" in s for s in said))
        got, said = self.pick("q8")
        self.assertEqual(got, ("default", False))
        self.assertTrue(any("does not apply" in s for s in said))

    def test_setup_and_launch_take_the_new_words(self):
        ap_src = (HERE.parent / "setup.py").read_text(encoding="utf-8")
        self.assertIn("choices=[k.lower() for k in qwen4_family.PLE_KINDS] + list(qwen4_family.PLE_CHOICES)", ap_src)
        from strata_cli.launch import settings as S
        self.assertEqual(S.PLE_MODES, ("q4", "q8", "default", "bf16"))
        self.assertIn("cfg[qwen4_family.PLE_CHOICE_KEY] = ple_choice", ap_src)                 # the run config keeps it


class OwnFiles(unittest.TestCase):
    def test_the_kquants_picture_reader_is_accepted_beside_the_files_and_never_downloaded(self):
        alt = F.KQ_MMPROJ_ALT
        self.assertEqual(alt, ("mmproj-Qwen4-35B-A3B-BF16.gguf", 902_822_048, "93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a"))
        self.assertNotEqual(F.gguf_files("GSQ-RCO-Q4_K_S")["mmproj"][0], alt[0])
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / alt[0]).write_bytes(b"GGUF")
            self.assertEqual(setup.qwen4_gguf_own_file("mmproj", Path(d), "GSQ-RCO-Q4_K_S"), Path(d) / alt[0])
            (Path(d) / "ngram").mkdir()
            (Path(d) / "ngram" / BF16[0]).write_bytes(b"GGUF")
            self.assertEqual(setup.qwen4_gguf_own_file("ple_bf16", Path(d), "GSQ-RCO-Q4_K_S"), Path(d) / "ngram" / BF16[0])

    def test_the_scan_knows_both_picture_readers_and_the_bf16_table(self):
        with mock.patch.object(F, "KQ_PUBLIC", True), engine(None):
            sets = [s for s in model_scan.build_sets() if s["family"] == F.FAMILY and s["model"] in ("GSQ-RCO-Q4_K_S", "UD-Q4_K_XL")]
        self.assertEqual(len(sets), 2)
        for s in sets:
            slots = {sl["role"]: sl for sl in s["slots"]}
            self.assertEqual([p["name"] for p in slots["mmproj"]["pins"]], [F.GGUF_FILES["mmproj"][0], F.KQ_MMPROJ_ALT[0], F.GGUF_MMPROJ_F16_ALT[0]])
        kq = next(s for s in sets if s["model"] == "GSQ-RCO-Q4_K_S")
        self.assertIn(BF16[0], [p["name"] for p in {sl["role"]: sl for sl in kq["slots"]}["shard2"]["pins"]])

    def test_explicit_ple_gguf_and_ple_switch_reconfiguration(self):
        """#10702: --ple-gguf naming the BF16 table infers bf16, and --ple default|bf16 triggers reconfiguration."""
        from strata_cli.launch import modelstate, runner, settings as S
        # 1) qwen4_gguf_ple_pick infers bf16 when user passes --ple-gguf <BF16 file> without --ple
        a = SimpleNamespace(ple=None, extra_args=["--ple-gguf", f"/m/{BF16[0]}"])
        self.assertEqual(setup.qwen4_gguf_ple_pick(a, "GSQ-RCO-Q4_K_S"), ("bf16", True))
        # 2) runner.qwen4_ple_changed detects default <-> bf16 switches on installed GGUF configs
        cfg_bf16 = {"arch": F.ARCH, "model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s", F.PLE_CHOICE_KEY: "bf16", "args": []}
        cfg_def = {"arch": F.ARCH, "model_name": "qwen4-35b-a3b-gsq-rco-q4_k_s", F.PLE_CHOICE_KEY: "default", "args": []}
        self.assertTrue(runner.qwen4_ple_changed(cfg_bf16, S.LaunchSettings(family=F.FAMILY, model="GSQ-RCO-Q4_K_S", ple="default")))
        self.assertTrue(runner.qwen4_ple_changed(cfg_def, S.LaunchSettings(family=F.FAMILY, model="GSQ-RCO-Q4_K_S", ple="bf16")))
        self.assertFalse(runner.qwen4_ple_changed(cfg_bf16, S.LaunchSettings(family=F.FAMILY, model="GSQ-RCO-Q4_K_S", ple="bf16")))
        self.assertFalse(runner.qwen4_ple_changed(cfg_bf16, S.LaunchSettings(family=F.FAMILY, model="GSQ-RCO-Q4_K_S", ple=None)))
        # 3) modelstate.qwen4_ple_part reports missing standard table when switching back to default
        with tempfile.TemporaryDirectory() as d:
            part = modelstate.qwen4_ple_part("GSQ-RCO-Q4_K_S", "default", [d], check_default=True)
            self.assertIsNotNone(part)
            self.assertEqual(part.kind, "ple")
            self.assertEqual(part.label, "the standard word table")


if __name__ == "__main__":
    unittest.main()
