"""Qwen Qwen4-35B-A3B in setup.py and the catalog (tools/strata_mcp.py): the family table, when it is offered (the release switch), the file fetch from a configured source (and never
without one), the engine arguments and the run config the installer writes (build by the PC, PLE table, Effort, Loop, MTP, pictures), the engine pick of the card, the model row, the install
plan and the expected files.

    python -m pytest tools/test_setup_qwen4.py
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import errno
import hashlib
import http.server
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
import strata_mcp as M  # noqa: E402
from strata_control import qwen4_family, qwen4_fit  # noqa: E402
ALL_READY = {k: True for k in qwen4_family.LOOP_READY}          # the table with every (source, backend) supported: the behaviour of Loop on
STRATA_READY = {k: True for k in qwen4_family.STRATA_BUILD_FLAG_READY}          # the strata-q4-lite flag table with every flag ready

_MODULE_PATCHES = ()


def setUpModule():
    """The route default reads the card of the PC the tests run on (and, with no engine installed, the engine this Control installs): these tests are about the standalone host, so the switch says it; the route has its own tests."""
    global _MODULE_PATCHES
    patch = mock.patch.dict(os.environ, {"STRATA_QWEN4_ON_MAIN": "0"})
    _MODULE_PATCHES = (patch,)
    patch.start()


def tearDownModule():
    for patch in reversed(_MODULE_PATCHES):          # (pytest does not run unittest.addModuleCleanup: stop them here, or they leak into the next module)
        patch.stop()


BLOB = b"STRATA\x00\x01" + b"q4" * 40
TINY = {n: (len(BLOB), hashlib.sha256(BLOB).hexdigest()) for n in qwen4_family.FILES}       # every file a few bytes: the real ones are 11 to 28 GB


def ns(**kw) -> argparse.Namespace:
    base = dict(thinking=None, effort=None, ple=None, loop=None, mtp=None, vision=None, gguf_dir=None, models_dir=None, model=None, context=None, yes=True)
    base.update(kw)
    return argparse.Namespace(**base)


@contextlib.contextmanager
def qwen4_switch(released: bool):
    """The shipped release switch (terminal/data/qwen4-sources.json "released") pinned to one value, so a test does not depend on what the repository ships today."""
    with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}):
        os.environ.pop(qwen4_family.SOURCE_ENV, None)
        os.environ.pop(qwen4_family.SHOW_ENV, None)
        f = Path(d) / "qwen4-sources.json"
        f.write_text(json.dumps({"released": released, "sources": [{"kind": "http", "base": "https://example.invalid/qwen4"}]}), encoding="utf-8")
        with mock.patch.object(qwen4_family, "SOURCES_FILE", f):
            yield


class Table(unittest.TestCase):
    def test_the_family_matches_the_data(self):
        fam = setup.QWEN4_FAMILIES["qwen4-35b-a3b"]
        self.assertEqual(list(fam["models"]), ["Compact", "Balanced", "Ultra", "UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL", "UD-Q4_K_M", "GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S", "GSQ-RCO-IQ3_XXS-abliterated", "GSQ-RCO-IQ2_S-abliterated", "UkisAI-GSQ-RCO-IQ2_S", "UkisAI-GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-IQ3_XXS", "UkisAI-GSQ-RCO-IQ3_S", "GSQ-RCO-Q3_K_XXS", "GSQ-RCO-Q3_K", "GSQ-RCO-Q3_K_XL", "GSQ-RCO-Q4_K_S", *qwen4_family.qwen4_atomic.BUILDS])
        self.assertEqual((fam["arch"], fam["tag"], fam["name"], fam["title"]), (qwen4_family.ARCH, "qwen4-35b-a3b-", "qwen4-35b-a3b", "Qwen Qwen4-35B-A3B"))
        self.assertTrue(fam["qwen4"])
        for name, (size, sha) in qwen4_family.FILES.items():
            self.assertTrue(re.fullmatch(r"[0-9a-f]{64}", sha), name)
        self.assertEqual([qwen4_family.size_of(qwen4_family.build_file(b)) for b in qwen4_family.BUILDS], [15_262_613_504, 24_869_666_816, 28_078_309_376])        # v3 Compact and Balanced, Ultra v2

    def test_it_is_not_in_the_tables_other_tests_pin(self):
        for table in (setup.FAMILIES, setup.OWN_PATH_FAMILIES, setup.HY4_FAMILIES, setup.INKLING_FAMILIES, setup.LING32_FAMILIES):
            self.assertNotIn("qwen4-35b-a3b", table)
        for b in qwen4_family.BUILDS:                                  # the three build names are nobody else's size names
            for table in (setup.HY4_FAMILIES, setup.INKLING_FAMILIES, setup.LING32_FAMILIES, setup.OWN_PATH_FAMILIES):
                self.assertFalse([f for f in table.values() if b in setup.sizes_of_family(f)])
            self.assertNotIn(b, setup.MODELS)

    def test_the_cli_takes_the_family_and_the_flags(self):
        r = subprocess.run([sys.executable, str(HERE.parent / "setup.py"), "--family", "qwen4-35b-a3b", "--help"], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0)
        for flag in ("qwen4-35b-a3b", "--ple", "--effort", "--loop", "--thinking", "Compact"):
            self.assertIn(flag, r.stdout)
        self.assertIn("off|low|high|xhigh", r.stdout)
        bad = subprocess.run([sys.executable, str(HERE.parent / "setup.py"), "--family", "qwen4-35b-a3b", "--effort", "medium", "--yes", "--no-start"], capture_output=True, text=True, timeout=120)
        self.assertEqual(bad.returncode, 2)
        # --model UD-Q4_K_XL is accepted by the parser (the only complaint is the bad effort), and a name nobody has is refused
        r = subprocess.run([sys.executable, str(HERE.parent / "setup.py"), "--family", "qwen4-35b-a3b", "--model", "UD-Q4_K_XL", "--effort", "medium", "--yes", "--no-start"], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 2)
        self.assertIn("--effort", r.stderr)
        self.assertIn("argument --effort: invalid choice", r.stderr)               # (the usage line names every flag; the error line is the one complaint)
        self.assertNotIn("argument --model", r.stderr)
        r = subprocess.run([sys.executable, str(HERE.parent / "setup.py"), "--family", "qwen4-35b-a3b", "--model", "UD-Q9", "--yes", "--no-start"], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 2)
        self.assertIn("argument --model: invalid choice", r.stderr)
        self.assertIn("--loop", subprocess.run([sys.executable, str(HERE.parent / "setup.py"), "--family", "qwen4-35b-a3b", "--help"], capture_output=True, text=True, timeout=120).stdout)
        self.assertIn("Looped transformer loops over each word twice", " ".join(subprocess.run([sys.executable, str(HERE.parent / "setup.py"), "--family", "qwen4-35b-a3b", "--help"], capture_output=True, text=True, timeout=120).stdout.split()))


class Offered(unittest.TestCase):
    def test_nothing_is_offered_while_unreleased_without_a_source_a_file_or_show(self):
        with qwen4_switch(False), tempfile.TemporaryDirectory() as d, mock.patch.object(M.Strata, "data_dir", return_value=Path(d) / "no-such-strata-dir"):
            self.assertFalse(setup.qwen4_offered(ns(models_dir=d)))
            self.assertFalse(M.Strata(HERE.parent).qwen4_visible())
            self.assertNotIn("qwen4-35b-a3b", M.Strata(HERE.parent).own_families())
            self.assertEqual(qwen4_family.sources(), [])                  # the shipped source is ignored until released is true

    def test_released_it_is_offered_with_no_source_and_no_file(self):
        with qwen4_switch(True), tempfile.TemporaryDirectory() as d, mock.patch.object(M.Strata, "data_dir", return_value=Path(d) / "no-such-strata-dir"):
            self.assertTrue(setup.qwen4_offered(ns(models_dir=d)))
            self.assertTrue(M.Strata(HERE.parent).qwen4_visible())
            self.assertEqual([s["base"] for s in qwen4_family.sources()], ["https://example.invalid/qwen4"])

    def test_the_shipped_file_is_released_and_names_the_public_hugging_face_repo(self):
        data = json.loads(qwen4_family.SOURCES_FILE.read_text(encoding="utf-8"))
        self.assertIs(data["released"], True)                                # 0.2.26: the file in the repository is released
        self.assertEqual([s["base"] for s in data["sources"]], ["https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main",
                                                                "https://www.modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata/resolve/master",
                                                                "https://www.modelscope.ai/models/strata-engine/Qwen4-35B-A3B-Strata/resolve/master"])      # W1-12: ModelScope holds the same files
        self.assertNotIn("r2", json.dumps(data["sources"]).lower())      # R2 is internal only

    def test_a_source_show_or_a_whole_file_offers_it(self):
        with qwen4_switch(False), tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, {qwen4_family.SOURCE_ENV: "https://example.invalid/x"}):
                self.assertTrue(setup.qwen4_offered(ns(models_dir=d)))
            with mock.patch.dict(os.environ, {qwen4_family.SHOW_ENV: "1"}), mock.patch.object(M.Strata, "data_dir", return_value=Path(d) / "none"):
                self.assertTrue(setup.qwen4_offered(ns(models_dir=d)))
                self.assertTrue(M.Strata(HERE.parent).own_families()["qwen4-35b-a3b"]["qwen4"])
        with qwen4_switch(False), tempfile.TemporaryDirectory() as d, mock.patch.dict(qwen4_family.FILES, TINY):
            folder = Path(d) / "qwen4-35b-a3b"
            folder.mkdir()
            (folder / qwen4_family.build_file("Compact")).write_bytes(BLOB)
            self.assertTrue(setup.qwen4_offered(ns(models_dir=d)))


class Fetch(unittest.TestCase):
    def test_no_source_is_a_plain_failure_naming_the_variable(self):
        with qwen4_switch(False), tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
            with mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
                try:
                    setup.qwen4_fetch(ns(), qwen4_family.MTP_FILE, Path(d), False)
                finally:
                    self.assertIn(qwen4_family.SOURCE_ENV, fail.call_args[0][1])

    def test_released_the_shipped_source_is_used_with_nothing_set(self):
        seen = []

        def fake_download(url, dst, name, *a, **k):
            seen.append(url)
            Path(dst).write_bytes(BLOB)

        with qwen4_switch(True), mock.patch.dict(qwen4_family.FILES, TINY), tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "download", side_effect=fake_download):
            got = setup.qwen4_fetch(ns(), qwen4_family.MTP_FILE, Path(d), False)
            self.assertEqual(got, Path(d) / qwen4_family.MTP_FILE)
        self.assertEqual(seen, ["https://example.invalid/qwen4/Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata"])        # the 2026-12-07 sidecar has its own name in the repo (qwen4_family.REMOTE_NAMES); the local name is unchanged

    def test_one_file_from_a_configured_source_is_downloaded_and_hash_checked(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(qwen4_family.FILES, TINY):
            served = Path(d) / "served"
            served.mkdir()
            (served / qwen4_family.VISION_FILE).write_bytes(BLOB)

            class Q(http.server.SimpleHTTPRequestHandler):
                def log_message(self, *a):
                    pass
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Q, directory=str(served)))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with mock.patch.dict(os.environ, {qwen4_family.SOURCE_ENV: f"http://127.0.0.1:{srv.server_address[1]}"}):
                    dst = setup.qwen4_fetch(ns(), qwen4_family.VISION_FILE, Path(d) / "models", False)
                self.assertEqual(dst.read_bytes(), BLOB)
                with mock.patch.dict(os.environ, {}), mock.patch.object(setup, "download", side_effect=AssertionError("downloaded twice")):
                    self.assertEqual(setup.qwen4_fetch(ns(), qwen4_family.VISION_FILE, Path(d) / "models", False), dst)
            finally:
                srv.shutdown()

    def test_a_wrong_hash_is_refused(self):
        wrong = {**TINY, qwen4_family.MTP_FILE: (len(BLOB), "0" * 64)}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(qwen4_family.FILES, wrong), mock.patch.dict(os.environ, {qwen4_family.SOURCE_ENV: "https://example.invalid/x"}):
            with mock.patch.object(setup, "download", side_effect=lambda url, dst, name, *a, **k: Path(dst).write_bytes(BLOB)):
                with self.assertRaises(SystemExit):
                    setup.qwen4_fetch(ns(), qwen4_family.MTP_FILE, Path(d), False)

    def test_an_optional_file_that_cannot_be_fetched_is_a_warning_and_off(self):
        with qwen4_switch(False), tempfile.TemporaryDirectory() as d:
            with mock.patch.object(setup, "fail", side_effect=SystemExit(1)), mock.patch.object(setup, "warn") as warn:
                self.assertIsNone(setup.qwen4_optional(ns(), qwen4_family.MTP_FILE, Path(d), False, Path(d) / "m.strata", (), "MTP"))
            self.assertIn("going on without MTP", warn.call_args[0][0])
            with mock.patch.object(setup, "warn") as warn:
                self.assertIsNone(setup.qwen4_optional(ns(), qwen4_family.VISION_FILE, Path(d), True, Path(d) / "Mine.strata", (), "pictures"))     # the person's own files: nothing is downloaded
            self.assertIn("not beside your file", warn.call_args[0][0])


class Choices(unittest.TestCase):
    @mock.patch.dict(qwen4_family.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_the_engine_arguments_come_from_the_one_flag_table(self):
        args = setup.qwen4_engine_args("/m/a.strata", "/m/ple.gguf", None, "/m/v.strata", 65536)
        f = qwen4_family.STRATA_BUILD_FLAGS                               # the standalone strata-q4-lite engine's own spelling (CORE-API.md section 0)
        self.assertEqual(args, [f["model"], "/m/a.strata", f["ple"], "/m/ple.gguf", f["ctx"], "65536", "--kv", "int8", f["vision"], "/m/v.strata"])
        self.assertNotIn(f["loop"], args)
        self.assertNotIn(f["mtp"], args)                                   # the sidecar is a config key (Control reads --mtp <folder> as Flash-Next's draft layer)
        with_loop = setup.qwen4_engine_args("/m/a.strata", "/m/ple.gguf", "/m/loop.safetensors", None, 8192)
        self.assertEqual(with_loop[with_loop.index(f["loop"]) + 1], "/m/loop.safetensors")     # `--loop-adapter FILE --loop-passes 2`: the names of the GGUF engine (INT #48)
        self.assertEqual(with_loop[with_loop.index(f["loop_passes"]) + 1], "2")
        self.assertNotIn("--loop-coda", with_loop)                                              # the engine picks the coda of the tier (compact for Compact) itself
        self.assertNotIn("--loop-direct-t1", with_loop)                                         # the Python server's own option, never the engine's

    @mock.patch.dict(qwen4_family.LOOP_READY, ALL_READY)          # the engine supports Loop: the behaviour of the switch on
    def test_the_words_of_the_person(self):
        self.assertEqual(setup.qwen4_effort(ns()), qwen4_family.DEFAULT_EFFORT)       # the model's own default (high)
        self.assertEqual(setup.qwen4_effort(ns(effort="xhigh")), "xhigh")
        self.assertEqual(setup.qwen4_effort(ns(thinking="on")), "high")           # --thinking is the alias
        self.assertEqual(setup.qwen4_effort(ns(thinking="off")), "off")
        self.assertEqual(setup.qwen4_effort(ns(effort="low", thinking="on")), "low")      # --effort wins
        self.assertFalse(setup.qwen4_loop_wanted(ns()))
        self.assertTrue(setup.qwen4_loop_wanted(ns(loop="on"), "Compact", "cuda"))
        self.assertFalse(setup.qwen4_loop_wanted(ns(loop="off"), "Compact", "cuda"))
        self.assertEqual(setup.qwen4_mtp_mode(ns()), "auto")
        self.assertEqual(setup.qwen4_mtp_mode(ns(mtp="on")), "on")
        self.assertEqual(setup.qwen4_mtp_mode(ns(mtp="off")), "off")
        self.assertEqual(setup.qwen4_ple_choice(ns(ple="q8")), "Q8")
        self.assertIsNone(setup.qwen4_ple_choice(ns()))
        self.assertFalse(setup.qwen4_vision_wanted(ns(vision="no")))
        self.assertTrue(setup.qwen4_vision_wanted(ns(vision="gpu")))
        self.assertTrue(setup.qwen4_vision_wanted(ns()))

    def test_the_engine_pick_says_how_far_the_card_was_run_and_offers_strix_and_intel_while_blocking_small_igpus(self):
        for backend, arch, ok in (("cuda", "61", True), ("cuda", "70", True), ("cuda", "75", True), ("cuda", "86", True), ("cuda", "89", True), ("cuda", "120", True),
                                  ("hip", "gfx1030", True), ("hip", "gfx1100", True), ("hip", "gfx1201:sramecc-:xnack-", True), ("metal", "apple-gpu", True)):
            with mock.patch.object(setup, "warn") as warn:
                setup.qwen4_pick_engine(ns(), {"arch": arch}, backend == "hip", backend)
            self.assertTrue(warn.called or backend == "x", (backend, arch))             # compiled / experimental rows warn once
        for backend, arch in (("hip", "gfx1151"), ("sycl", "")):
            with mock.patch.object(setup, "warn") as warn, mock.patch.object(setup, "fail") as fail:
                setup.qwen4_pick_engine(ns(backend="sycl" if backend == "sycl" else None), {"arch": arch}, backend == "hip", backend)
            self.assertFalse(warn.called, (backend, arch))                              # Strix Halo & Intel SYCL are level="tested": no warn, no fail
            self.assertFalse(fail.called, (backend, arch))
        with mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
            with self.assertRaises(SystemExit):
                setup.qwen4_pick_engine(ns(), {"arch": "gfx1103"}, True, "hip")         # 780M iGPU remains in NOT_OFFERED_GFX
            self.assertIn("not offered", fail.call_args[0][0])

    def test_pascal_volta_use_the_cuda_12_engine_without_the_opt_in(self):
        found = [{"index": 0, "arch": "61", "name": "GTX 1070 Ti", "vram_gb": 8.0}, {"index": 1, "arch": "70", "name": "Tesla V100", "vram_gb": 32.0}]
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("STRATA_EXPERIMENTAL_SM60", None)
            self.assertEqual(setup.old_gpus_opt_in(found, qwen4=True), setup.QWEN4_OLD_GPUS)
            self.assertIsNone(setup.old_gpus_opt_in([{"index": 0, "arch": "86", "name": "RTX 3060", "vram_gb": 12.0}], qwen4=True))
            self.assertIsNone(setup.old_gpus_opt_in(found + [{"index": 2, "arch": "86", "name": "RTX 3090", "vram_gb": 24.0}]))        # every other family keeps the opt-in
            self.assertEqual(setup.old_gpus_opt_in(found[:1], other=False), "it is the only kind of NVIDIA GPU in this PC")
        tk, why = setup.cuda_choice([61, 70], None, 580, qwen4=True)
        self.assertEqual(tk, 12)
        self.assertIn("Qwen4-35B-A3B", why)
        self.assertEqual(setup.cuda_choice([61], None, 580)[0], 12)
        self.assertIn("experimental", setup.cuda_choice([61], None, 580)[1])         # the other families' wording is unchanged
        self.assertEqual(setup.cuda_choice([86, 120], None, 580), (13, None))


class Install(unittest.TestCase):
    """install_qwen4 steps 2-7 end to end with the outside world replaced (engine fetch, pip, the downloads, the config writer): the config it writes is what serve and the launcher read."""

    def run_install(self, *, previous=None, **kw):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(qwen4_family.FILES, TINY):
            root = Path(d)
            backend = kw.pop("backend", "hip")          # AMD: the one backend whose .strata tiers still install on strata-q4-lite (owner 2026-12-14, one engine); an NVIDIA / Intel install is the main route (tests/terminal/test_qwen4_on_main.py)
            arch = kw.pop("arch", "86")
            ram = kw.pop("ram", 64)
            vram = kw.pop("vram_gb", 24.0)
            seed = kw.pop("seed", ())                                  # files of the model already on the disk (a Load / Prepare of an existing model, not a fresh download)
            extra_patches = kw.pop("extra_patches", None)              # a function (engine folder, gpu) -> more names of setup to replace
            around = kw.pop("around", None)                            # a context manager around the call (what the installed engine declares, ...)
            unified = backend == "metal"
            written, says, fetched = {}, [], []
            gpu = {"index": 0, "name": "Test card", "vram_gb": vram, "count": 1, "arch": arch}
            a = ns(context=kw.pop("context", 65536), models_dir=str(root / "models"), rope_scaling=None, rope_scale=None, kv=kw.pop("kv", None), resident_budget_gib=None, low_ram=None,
                   backend=None, gpu=None, host=None, api_key=None, browser=None, no_start=True, **kw)
            eng = root / "engine"
            eng.mkdir()
            tok = root / "data" / "packs" / "tok"
            (root / "models" / "qwen4-35b-a3b").mkdir(parents=True)
            for name in seed:
                (root / "models" / "qwen4-35b-a3b" / name).write_bytes(BLOB)

            def capture_config(path, cfg, *args, after_carry=None):
                if previous is not None:
                    setup.carry_over(previous, cfg)
                    after_carry(cfg)
                written.update(path=path, cfg=cfg)

            def fake_fetch(a_, name, folder, own):
                fetched.append(name)
                p = Path(folder) / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(BLOB)
                return p
            patches = dict(say=lambda *x, **y: says.append(" ".join(map(str, x))), ok=lambda t="": says.append("ok " + t), warn=lambda t="", *x: says.append("warn " + t), step=lambda *x: None,
                           pip_install=lambda *x, **y: None, runtime_packages=lambda: [], own_strata_check=lambda p: None,
                           engine_step=lambda *x, **y: (None, eng, {"version": "9"}, [], gpu, "none"), data_folder_for=lambda a: (root / "data", False), home=lambda: root,
                           write_setup_config=capture_config, write_run_script=lambda *x, **y: Path("run.bat"),
                           engine_exe=lambda e: "component:strata-q4-lite", run_tag=lambda a, family, fam, model: fam["tag"] + model.lower(),
                           qwen4_tokenizer_dir=lambda *x, **y: tok, qwen4_fetch=fake_fetch, qwen4_backend=lambda *x, **y: backend,
                           hy4_pc=(lambda g, r: (None, float(r), True)) if unified else (lambda g, r: (g.get("vram_gb"), float(r), False)), explicit_args=lambda a: [])
            if extra_patches:
                patches.update(extra_patches(eng, gpu))
            with mock.patch.dict(os.environ, {"STRATA_QWEN4_ON_MAIN": "0"}), mock.patch.multiple(setup, **patches), (around() if around else contextlib.nullcontext()):          # the route default reads this PC's card: these tests are about the standalone install (the route has its own)
                rc = setup.install_qwen4(a, "qwen4-35b-a3b", gpu, backend == "hip", [], None, False, 8080, ram, None)
            return rc, written, says, fetched, root

    def test_a_fresh_install_installs_the_engine_before_it_chooses_the_route(self):
        """rel0230 pass FAIL 1: the route was chosen before step 4 installed the q4_lite engine, so engine_declares said no and a 12 GB card started on strata-q4-lite.  The engine goes in FIRST (once), then the rule
        reads its manifest: the main route."""
        from types import SimpleNamespace
        state, calls = {"engine": False}, []

        def engine(eng, gpu):
            def step(*x, **y):
                calls.append("engine_step")
                state["engine"] = True
                return (None, eng, {"version": "9"}, [], gpu, "none")

            def main(*x, **y):
                calls.append("main_installed_engine=%s" % state["engine"])
                return 0
            return {"engine_step": step, "install_qwen4_main": main}

        def installed(shape, components=None):
            return [SimpleNamespace(version="0.1.79", exe=Path("/eng/strata"), raw={"features": ["strata_on_main"]})] if state["engine"] else []

        def around():
            stack = contextlib.ExitStack()
            stack.enter_context(mock.patch("strata_control.shape_engine.installed", side_effect=installed))
            stack.enter_context(mock.patch("strata_control.shape_engine.planned_package", return_value=None))
            stack.enter_context(mock.patch("strata_control.feed_models.cached_feed", return_value=object()))          # a kept feed that offers this PC nothing: the engine on the disk is the only word
            stack.enter_context(mock.patch.dict(os.environ, {}))
            os.environ.pop("STRATA_QWEN4_ON_MAIN", None)
            return stack
        rc, w, says, fetched, root = self.run_install(model="Compact", ple="q4", backend="cuda", vram_gb=12.0, ram=64, extra_patches=engine, around=around)
        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["engine_step", "main_installed_engine=True"], calls)          # one engine step, before the route was chosen: the main route

    def test_the_intel_card_reaches_the_main_route_through_the_install_whatever_its_memory(self):
        """One engine (owner 2026-12-14): a tier on an Intel Arc PC (12 GB B580, 16 GB A770, 32 GB B70) installs on the main route on every card, with Read pictures on or off (no reader in the package yet: pictures end up off)."""
        from types import SimpleNamespace
        for gib in (12.0, 16.0, 32.0):
            for kw in ({"vision": "no"}, {}):
                calls = []

                def engine(eng, gpu, calls=calls):
                    return {"install_qwen4_main": lambda *x, **y: (calls.append("main"), 0)[1]}

                def around():
                    stack = contextlib.ExitStack()
                    stack.enter_context(mock.patch("strata_control.shape_engine.installed", return_value=[SimpleNamespace(version="0.1.79", exe=Path("/eng/strata"), raw={"features": ["strata_on_main"]})]))
                    stack.enter_context(mock.patch.dict(os.environ, {}))
                    os.environ.pop("STRATA_QWEN4_ON_MAIN", None)
                    return stack
                rc, w, says, fetched, root = self.run_install(model="Compact", ple="q4", backend="sycl", arch="", vram_gb=gib, ram=64, extra_patches=engine, around=around, **kw)
                self.assertEqual(calls, ["main"], (gib, kw, calls, rc))

    @mock.patch.dict(qwen4_family.STRATA_BUILD_FLAG_READY, STRATA_READY)
    def test_a_tier_that_is_on_the_disk_never_fetches_the_draft_layer_with_drafting_auto(self):
        seed = (qwen4_family.build_file("Balanced"), qwen4_family.ple_file("Q4"))
        with mock.patch.object(setup, "qwen4_main_repairs_drafter", return_value=False):            # where Auto does not mean the MTP: the 0.2.28 rule as it was
            rc, w, says, fetched, root = self.run_install(model="Balanced", ple="q4", vram_gb=32.0, seed=seed)
        self.assertEqual(rc, 0)
        self.assertNotIn(qwen4_family.MTP_FILE, fetched)
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        self.assertTrue(any("Draft layer not downloaded; turn Drafting to MTP to download it" in s for s in says), says)
        with mock.patch.object(setup, "qwen4_main_repairs_drafter", return_value=True):             # the owner's repair (0.2.32): Auto means the MTP here and the file is missing: fetched once
            rc, w, says, fetched, root = self.run_install(model="Balanced", ple="q4", vram_gb=32.0, seed=seed)
        self.assertEqual(rc, 0)
        self.assertIn(qwen4_family.MTP_FILE, fetched)
        self.assertIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        self.assertTrue(any("The draft layer (MTP) is missing; downloading it once" in s for s in says), says)
        rc, w, says, fetched, root = self.run_install(model="Balanced", ple="q4", vram_gb=32.0, seed=seed, mtp="on")          # named: fetched
        self.assertIn(qwen4_family.MTP_FILE, fetched)
        self.assertIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        rc, w, says, fetched, root = self.run_install(model="Balanced", ple="q4", vram_gb=32.0, seed=seed + (qwen4_family.MTP_FILE,))   # already here: used, not fetched
        self.assertNotIn(qwen4_family.MTP_FILE, fetched)
        self.assertIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        rc, w, says, fetched, root = self.run_install(model="Balanced", ple="q4", vram_gb=32.0)                                  # a fresh download: fetched
        self.assertIn(qwen4_family.MTP_FILE, fetched)

    def test_a_gsq_rco_install_from_the_0_2_28_app_is_refused_in_plain_words(self):
        """Control 0.1.76 under the 0.2.28 app (owner 12-07: GSQ-RCO through the Terminal now): strata_install / setup stop before anything is fetched."""
        for app in ("0.2.28", "not-a-version"):
            with mock.patch.dict(os.environ, {"STRATA_APP_VERSION": app}), mock.patch.object(qwen4_family, "installed_engine_version", lambda components=None: None), \
                    mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
                with self.assertRaises(SystemExit):
                    self.run_install(model="GSQ-RCO-IQ2_S")
                self.assertEqual(fail.call_args[0], ("GSQ-RCO builds need Strata app 0.2.29 or newer", "choose another build"), app)

    @mock.patch.dict(qwen4_family.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_the_config_is_what_serve_and_the_launcher_read(self):
        rc, w, says, fetched, root = self.run_install(model="Balanced", ple="q4", vram_gb=32.0)
        self.assertEqual(rc, 0)
        cfg = w["cfg"]
        self.assertEqual((cfg["arch"], cfg["exe"], cfg["model_name"], cfg["drafting"]), (qwen4_family.ARCH, "component:strata-q4-lite", "qwen4-35b-a3b-balanced", "off"))
        self.assertEqual(cfg["args"][0], qwen4_family.STRATA_BUILD_FLAGS["model"])                # --model, not --native
        self.assertTrue(cfg["args"][1].endswith("Qwen4-35B-A3B-Balanced.strata"))
        self.assertEqual(cfg["args"][cfg["args"].index("--max-ctx") + 1], "65536")                # --max-ctx, not --ctx
        self.assertNotIn("--ctx", cfg["args"])
        self.assertNotIn("--native", cfg["args"])
        self.assertEqual(cfg[qwen4_family.EFFORT_CONFIG_KEY], qwen4_family.DEFAULT_EFFORT)
        self.assertEqual(cfg["thinking"], "off" if qwen4_family.DEFAULT_EFFORT == "off" else "on")
        self.assertTrue(any("Effort:" in s and qwen4_family.EFFORT_WORDS[qwen4_family.DEFAULT_EFFORT] in s for s in says), says)
        self.assertEqual(w["path"].name, "strata-qwen4-35b-a3b-balanced.json")
        self.assertIn(qwen4_family.MTP_CONFIG_KEY, cfg)                       # MTP is on by default: Auto
        self.assertEqual(cfg[qwen4_family.MTP_MODE_KEY], "auto")
        self.assertNotIn(qwen4_family.LOOP_CONFIG_KEY, cfg)                   # Loop is off by default and its file is not fetched
        self.assertNotIn(qwen4_family.LOOP_FILE, fetched)
        self.assertIn(qwen4_family.STRATA_BUILD_FLAGS["vision"], cfg["args"])    # pictures on by default (the engine takes them: STRATA_READY)
        self.assertEqual(fetched[:2], ["Qwen4-35B-A3B-Balanced.strata", "Qwen4-35B-A3B-PLE-Q4.gguf"])
        self.assertTrue(any("Loop:" in s and qwen4_family.LOOP_WORDS in s for s in says), says)

    def test_the_build_follows_the_pc_when_none_is_named(self):
        for vram, ram, build in ((12.0, 32, "Compact"), (16.0, 32, "Compact"), (24.0, 64, "Balanced"), (32.0, 128, "Ultra")):
            _, w, _, _, _ = self.run_install(vram_gb=vram, ram=ram)
            self.assertEqual(w["cfg"]["model_name"], f"qwen4-35b-a3b-{build.lower()}", (vram, ram))

    def test_ple_q8_when_the_ram_allows_and_when_asked(self):
        _, w, _, fetched, _ = self.run_install(vram_gb=32.0, ram=128)
        self.assertIn("Qwen4-35B-A3B-PLE-Q8_0.gguf", fetched)
        _, w, _, fetched, _ = self.run_install(vram_gb=32.0, ram=128, ple="q4")
        self.assertIn("Qwen4-35B-A3B-PLE-Q4.gguf", fetched)
        self.assertNotIn("Qwen4-35B-A3B-PLE-Q8_0.gguf", fetched)
        _, w, _, fetched, _ = self.run_install(vram_gb=12.0, ram=24)
        self.assertIn("Qwen4-35B-A3B-PLE-Q4.gguf", fetched)

    def test_effort_and_the_thinking_alias(self):
        self.assertEqual(self.run_install(effort="xhigh")[1]["cfg"][qwen4_family.EFFORT_CONFIG_KEY], "xhigh")
        cfg = self.run_install(thinking="on")[1]["cfg"]
        self.assertEqual((cfg[qwen4_family.EFFORT_CONFIG_KEY], cfg["thinking"]), ("high", "on"))
        says = self.run_install(effort="low")[2]
        self.assertTrue(any("Effort:" in s and "Low" in s for s in says), says)
        self.assertFalse([s for s in says if s.strip().startswith("Thinking:")])

    @mock.patch.dict(qwen4_family.LOOP_READY, ALL_READY)          # the engine supports Loop: the behaviour of the switch on
    @mock.patch.dict(qwen4_family.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_loop_is_fetched_only_when_on(self):
        rc, w, says, fetched, _ = self.run_install(loop="on")
        cfg = w["cfg"]
        self.assertIn(qwen4_family.LOOP_FILE, fetched)
        self.assertTrue(cfg[qwen4_family.LOOP_CONFIG_KEY].endswith("Loop.safetensors"))
        self.assertEqual(cfg["args"][cfg["args"].index("--loop-adapter") + 1], cfg[qwen4_family.LOOP_CONFIG_KEY])      # a .strata build: `--loop-adapter FILE --loop-passes 2` (INT #48)
        self.assertEqual(cfg["args"][cfg["args"].index("--loop-passes") + 1], "2")
        self.assertNotIn("--loop-coda", cfg["args"])
        self.assertNotIn("--loop-direct-t1", cfg["args"])

    @mock.patch.dict(qwen4_family.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_pictures_and_mtp_can_be_left_out(self):
        _, w, _, fetched, _ = self.run_install(vision="no", mtp="off")
        cfg = w["cfg"]
        self.assertNotIn(qwen4_family.ENGINE_FILE_FLAGS["vision"], cfg["args"])
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, cfg)
        self.assertIn(qwen4_family.VISION_FILE, fetched, "0.2.28 (owner): the picture file comes with the model; the box only decides USE (no flag above)")
        self.assertNotIn(qwen4_family.MTP_FILE, fetched)
        _, w, _, _, _ = self.run_install(mtp="on")
        self.assertEqual(w["cfg"][qwen4_family.MTP_MODE_KEY], "on")

    def test_amd_and_mac_write_their_backend(self):
        _, w, says, _, _ = self.run_install(backend="hip", arch="gfx1100", vram_gb=24.0)
        self.assertEqual(w["cfg"]["backend"], "hip")
        self.assertTrue(any(s.startswith("warn") and "RDNA 3" in s for s in says), says)
        # (a Mac: the .strata tiers are converted at install and run on `strata`: tools/test_setup_qwen4_mac.py)

    def test_a_pc_that_cannot_hold_the_build_is_told_not_refused(self):
        rc, w, says, _, _ = self.run_install(model="Ultra", vram_gb=12.0, ram=16)
        self.assertEqual(rc, 0)
        self.assertTrue(any(s.startswith("warn") and re.fullmatch(r"warn Ultra needs about \d+ GB; this PC has \d+ GB\.", s) for s in says), says)       # owner ruling: it runs, never blocked; ONE short factual line, no explanation
        self.assertFalse(any("Memory plan" in s or "never wrong" in s or "least-used" in s or "read from the drive" in s for s in says), says)
        rc, w, says, _, _ = self.run_install(model="Compact", vram_gb=12.0, ram=64)                      # a 12 GB card: Compact runs (elastic memory on NVIDIA): no warning that says it is too big
        self.assertEqual(rc, 0)
        self.assertFalse(any("needs 13 GB of video memory" in s or "memory tiering lands" in s for s in says), says)
        rc, w, says, _, _ = self.run_install(model="Compact", vram_gb=4.0, ram=64)                       # even a 4 GB card is not refused
        self.assertEqual(rc, 0)

    def test_a_bad_build_name_stops_in_plain_words(self):
        with mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
            with self.assertRaises(SystemExit):
                self.run_install(model="SQ-96")
        self.assertIn("has no SQ-96 model file", fail.call_args[0][0])


class TokenizerFiles(unittest.TestCase):
    """qwen4_tokenizer_dir: the four Hugging Face tokenizer files, pinned by size and SHA-256, converted by strata_tokenizer.extract_hf (pre qwen35) into <packs>/<tag>/tokenizer."""
    CONTENT = {n: (n + " of the test").encode() * 3 for n in qwen4_family.TOKENIZER_FILES}
    PINS = {n: (len(b), hashlib.sha256(b).hexdigest()) for n, b in CONTENT.items()}

    def fake_convert(self, calls):
        def convert(raw, out_dir, pre="gpt-4o", special_ids=None):
            calls.append((Path(raw), Path(out_dir), pre))
            tok = Path(out_dir) / "tokenizer"
            tok.mkdir(parents=True, exist_ok=True)
            (tok / "vocab.json").write_text("{}", encoding="utf-8")
            (tok / "chat_template.jinja").write_text("t", encoding="utf-8")
            return {}
        return convert

    def run_tok(self, d: Path, *, beside=True, source=None, own=False, only=None):
        model = d / "models" / "m.strata"
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(BLOB)
        for n, b in self.CONTENT.items():
            if beside and (only is None or n in only):
                (model.parent / n).write_bytes(b)
        calls, downloaded = [], []

        def fake_download(url, dst, what=None, **kw):                # (mirrors=, expect=, switch_below=: the hosts' plan, qwen4_download)
            downloaded.append(url)
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            Path(dst).write_bytes(self.CONTENT[Path(dst).name])
        import strata_tokenizer
        env = {qwen4_family.SOURCE_ENV: source} if source else {}
        with mock.patch.object(qwen4_family, "TOKENIZER_FILES", self.PINS), mock.patch.object(strata_tokenizer, "extract_hf", self.fake_convert(calls)), \
                mock.patch.object(setup, "download", fake_download), mock.patch.object(setup, "warn"), mock.patch.object(setup, "say"), qwen4_switch(False), mock.patch.dict(os.environ, env):
            if source:
                os.environ[qwen4_family.SOURCE_ENV] = source
            got = setup.qwen4_tokenizer_dir(model, d / "data" / "packs" / "t" / "tokenizer", None, None, d / "data", own)
        return got, calls, downloaded

    def test_files_beside_the_model_are_converted_with_the_qwen35_rule(self):
        with tempfile.TemporaryDirectory() as d:
            got, calls, downloaded = self.run_tok(Path(d))
            self.assertEqual(got, Path(d) / "data" / "packs" / "t" / "tokenizer")
            self.assertEqual(downloaded, [])
            raw, out_dir, pre = calls[0]
            self.assertEqual((pre, raw.name, out_dir), (qwen4_family.TOKENIZER_PRE, "tokenizer-hf", Path(d) / "data" / "packs" / "t"))
            self.assertEqual(sorted(p.name for p in raw.iterdir()), sorted(self.CONTENT))

    def test_the_files_are_downloaded_from_a_configured_source_and_checked(self):
        with tempfile.TemporaryDirectory() as d:
            got, calls, downloaded = self.run_tok(Path(d), beside=False, source="https://example.invalid/q4")
            self.assertIsNotNone(got)
            self.assertEqual(sorted(downloaded), sorted(f"https://example.invalid/q4/tokenizer/{n}" for n in self.CONTENT))

    def test_no_source_and_no_tokenizer_json_is_a_missing_tokenizer_not_a_failure(self):
        with tempfile.TemporaryDirectory() as d:
            got, calls, downloaded = self.run_tok(Path(d), beside=False)
            self.assertIsNone(got)
            self.assertEqual((calls, downloaded), ([], []))
            got, calls, downloaded = self.run_tok(Path(d), beside=True, only=("tokenizer_config.json", "chat_template.jinja", "generation_config.json"))
            self.assertIsNone(got)                                  # the three small ones are not enough: tokenizer.json has no copy of its own

    def test_the_persons_own_files_download_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            got, calls, downloaded = self.run_tok(Path(d), beside=False, source="https://example.invalid/q4", own=True)
            self.assertIsNone(got)
            self.assertEqual(downloaded, [])

    def test_a_small_file_missing_everywhere_falls_back_to_the_copy_that_ships(self):
        with tempfile.TemporaryDirectory() as d:
            got, calls, downloaded = self.run_tok(Path(d), only=(qwen4_family.TOKENIZER_FILE,))
            self.assertIsNotNone(got)
            raw = calls[0][0]
            self.assertEqual((raw / "chat_template.jinja").read_bytes(), (HERE.parent / "tests" / "data" / "qwen4" / "chat_template.jinja").read_bytes())

    def test_a_converted_folder_is_reused(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "tok"
            out.mkdir()
            (out / "vocab.json").write_text("{}", encoding="utf-8")
            (out / "chat_template.jinja").write_text("t", encoding="utf-8")
            self.assertEqual(setup.qwen4_tokenizer_dir(Path(d) / "m.strata", out, None), out)


class GgufBuild(unittest.TestCase):
    """The fourth build, Unsloth's UD-Q4_K_XL GGUF: downloads with no pins yet, the two preparation tools (faked), the engine arguments of qwen4_family.gguf_engine_args."""

    def test_local_atomic_v6_uses_its_own_trunk_and_the_same_ple(self):
        from strata_control import model_scan

        for build in qwen4_family.qwen4_atomic.BUILDS:
            row = qwen4_family.GGUF_QUANTS[build]
            digest, = row["local_shas"]["shard1"]
            self.assertNotEqual(digest, row["shard1"][2])
            with self.subTest(build=build), tempfile.TemporaryDirectory() as d:
                folder = Path(d)
                trunk, ple = (folder / row[role][0] for role in ("shard1", "shard2"))
                trunk.write_bytes(b"v6")
                ple.write_bytes(b"ple")
                with mock.patch.dict(row, shard1=(trunk.name, 2, row["shard1"][2]), shard2=(ple.name, 3, row["shard2"][2])), \
                        mock.patch.object(model_scan, "state_folder", return_value=folder / "cache"), \
                        mock.patch.object(setup, "_hash_file", return_value=digest):
                    self.assertEqual(setup.qwen4_gguf_fetch(ns(gguf_dir=d), "shard1", folder, True, build), trunk)
                    self.assertEqual(qwen4_family.published_pair([ple, trunk]), build)
                    self.assertFalse(model_scan.published_file_matches(ple, 3, row["shard2"][2], hash_file=setup._hash_file))
                    self.assertIsNone(qwen4_family.published_pair([ple, trunk]))

    def run_install(self, *, tools=("split", "mtp"), source=False, pins=None, fail_steps=(), **kw):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_root = root / "src"
            (fake_root / "tools").mkdir(parents=True)
            if "split" in tools:
                (fake_root / qwen4_family.GGUF_SPLIT_TOOL).write_text("# fake", encoding="utf-8")
            for step in ("mtp", "mtp_fetch", "mtp_pack", "mtp_rt"):                        # the BF16-route chain: fetch -> pack -> rt (a tool name leaves its step out)
                if step in tools or ("mtp" in tools and step != "mtp"):
                    if step != "mtp" and step not in tools and ("no_" + step) in tools:
                        continue
                    if step != "mtp":
                        (fake_root / "tools" / f"{step}.py").write_text("# fake", encoding="utf-8")
            vram = kw.pop("vram_gb", 24.0)
            ram = kw.pop("ram", 64)
            model = kw.pop("model", "UD-Q4_K_XL")
            saved_vision_tokens = kw.pop("saved_vision_tokens", None)
            saved_vision_gpu = kw.pop("saved_vision_gpu", False)
            adopt_vision_config = kw.pop("adopt_vision_config", False)
            seed = kw.pop("seed", ())                                  # "shards": the model's two shards are already on the disk; "rt": and the draft layer's runtime too
            backend_name = kw.pop("backend_name", None)                # "metal": the install runs as on a Mac
            mtp_here = kw.pop("mtp_here", False)                       # (Mac) MTP.strata is already on the disk
            optional_fails = kw.pop("optional_fails", False)           # (Mac) MTP.strata cannot be fetched
            written, says, ran, downloaded = {}, [], [], []
            gpu = {"index": 0, "name": "Test card", "vram_gb": vram, "count": 1, "arch": "86"}
            a = ns(model=model, context=65536, models_dir=str(root / "models"), rope_scaling=None, rope_scale=None, kv=kw.pop("kv", None), resident_budget_gib=None, low_ram=None,
                   backend=None, gpu=None, host=None, api_key=None, browser=None, no_start=True, **kw)
            eng = root / "engine"
            eng.mkdir()
            (eng / setup.VEXE).write_bytes(b"vision")           # the picture reader program of the engine package
            adopted = None
            if saved_vision_tokens is not None:
                previous_dir = root / "adopted" if adopt_vision_config else root
                previous_dir.mkdir(exist_ok=True)
                previous = previous_dir / f"strata-qwen4-35b-a3b-{model.lower()}.json"
                previous.write_text(json.dumps({"vision": {"gpu": bool(saved_vision_gpu), "max_tokens": saved_vision_tokens}}), encoding="utf-8")
                if adopt_vision_config:
                    adopted = previous
            if seed:
                folder0 = root / "models" / "qwen4-35b-a3b"
                folder0.mkdir(parents=True, exist_ok=True)
                files0 = qwen4_family.gguf_files(model)
                for r in ("shard1", "shard2"):
                    (folder0 / files0[r][0].rsplit("/", 1)[-1]).write_bytes(BLOB)
                if "rt" in seed:
                    (folder0 / qwen4_family.GGUF_MTP_RT).mkdir(parents=True, exist_ok=True)
                    (folder0 / qwen4_family.GGUF_MTP_RT / "dense.bin").write_bytes(b"rt")

            def fake_download(url, dst, what=None, **k):
                downloaded.append(url)
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_bytes(BLOB)

            write_config = setup.write_setup_config

            def capture_config(path, cfg, *args, **kwargs):
                if saved_vision_tokens is not None:
                    write_config(path, cfg, *args, **kwargs)
                    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
                written.update(path=path, cfg=cfg)

            def fake_run(cmd, *x, **y):
                ran.append([str(c) for c in cmd])
                tool = Path(next(str(c) for c in cmd if str(c).endswith(".py"))).name
                out = Path(str(cmd[cmd.index("--out") + 1]))
                if tool in fail_steps:
                    raise SystemExit(1)
                if tool == "qwen4_split_gguf.py":
                    out.write_bytes(b"trunk")
                elif tool == "iq_pack.py":
                    (out / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (out / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
                    (out / "native_experts.txt").write_text("x", encoding="utf-8")
                elif tool == "qwen4_mtp_strata_to_gguf.py":
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(b"mtp-gguf")
                elif tool == "mtp_fetch.py":
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "mtp-manifest.json").write_text("{}", encoding="utf-8")
                elif tool == "mtp_pack.py":
                    out.write_bytes(b"packed")
                elif tool == "mtp_rt.py":
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "dense.bin").write_bytes(b"rt")
            patches = dict(say=lambda *x, **y: says.append(" ".join(map(str, x))), ok=lambda t="": says.append("ok " + t), warn=lambda t="", *x: says.append("warn " + t), step=lambda *x: None,
                           pip_install=lambda *x, **y: None, runtime_packages=lambda: [], engine_step=lambda *x, **y: (None, eng, {"version": "9"}, [], gpu, "none"),
                           data_folder_for=lambda a: (root / "data", False), free_gb=lambda p: 1000.0, home=lambda: root, ROOT=fake_root, run=fake_run, download=fake_download,
                           write_setup_config=capture_config, write_run_script=lambda *x, **y: Path("run.bat"),
                           engine_exe=lambda e: "component:strata-q4-lite", run_tag=lambda a, family, fam, model: fam["tag"] + model.lower(),
                           hy4_pc=lambda g, r: (g.get("vram_gb"), float(r), False), explicit_args=lambda a: [])
            if backend_name:
                patches["qwen4_backend"] = lambda *x, **y: backend_name
                if backend_name == "metal":
                    patches["hy4_pc"] = lambda g, r: (None, float(r), True)
                    mtp_file = root / "models" / "qwen4-35b-a3b" / qwen4_family.MTP_FILE

                    def fake_optional(a_, name, folder, own, model, extra=(), what=""):
                        downloaded.append("optional:" + name)
                        if optional_fails:
                            return None
                        p = Path(folder) / name
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(BLOB)
                        return p
                    patches["qwen4_optional"] = fake_optional
                    patches["qwen4_ensure_zstd"] = lambda: None
                    patches["qwen4_metal_tool"] = lambda key, what: fake_root / "tools" / (qwen4_family.METAL_TOOLS[key].rsplit("/", 1)[-1])
                    if mtp_here:
                        mtp_file.parent.mkdir(parents=True, exist_ok=True)
                        with open(mtp_file, "wb") as fh:
                            fh.truncate(qwen4_family.size_of(qwen4_family.MTP_FILE))          # sparse: the pinned size, no data
            unpinned = pins or {r: (v[0], None, None) for r, v in qwen4_family.gguf_files(model).items()}      # the fixtures are a few bytes: the real pins would refuse them
            _kind = qwen4_family.gguf_ple_kind(model)                                                          # the PLE shard of the quant: pinned in GGUF_PLE_SHARDS, so the fixture unpins it there too
            ple_row = {_kind: qwen4_family.GGUF_PLE_SHARDS[_kind][:1] + (None, None) + qwen4_family.GGUF_PLE_SHARDS[_kind][3:]}
            quant_row = {"shard1": unpinned["shard1"]}                                                          # another quant's shard 1 lives in the per-quant table
            with mock.patch.multiple(setup, **patches), mock.patch.dict(os.environ, {"STRATA_SOURCE": "huggingface"}), mock.patch.dict(qwen4_family.GGUF_FILES, unpinned if model == qwen4_family.GGUF_BUILD else {k: v for k, v in unpinned.items() if k != "shard1"}), \
                    mock.patch.dict(qwen4_family.GGUF_QUANTS[model], quant_row), mock.patch.dict(qwen4_family.GGUF_PLE_SHARDS, ple_row), qwen4_switch(False):
                if source:
                    os.environ[qwen4_family.SOURCE_ENV] = "https://example.invalid/x"
                rc = setup.install_qwen4(a, "qwen4-35b-a3b", gpu, False, [], None, False, 8080, ram, adopted)
            return rc, written, says, ran, downloaded, root

    def test_an_existing_model_with_drafting_auto_never_fetches_the_draft_layer(self):
        """Owner rule (0.2.28): a Load / Prepare / Use-my-files Start of a model whose main files are on the disk with Drafting Auto starts without drafting and says how to get it; the app's
        Load had silently downloaded and rebuilt the draft layer (16-17 connections, no offer)."""
        rc, w, says, ran, downloaded, root = self.run_install(seed=("shards",))
        self.assertEqual(rc, 0)
        tools = [Path(next(x for x in c if x.endswith(".py"))).name for c in ran]
        self.assertFalse([t for t in tools if t.startswith("mtp_")], tools)                    # no fetch, no pack, no runtime
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        self.assertTrue(any("Draft layer not downloaded; turn Drafting to MTP to download it" in s for s in says), says)
        self.assertEqual(w["cfg"]["args"].count("--mtp"), 0)

    def test_naming_the_draft_layer_fetches_it_for_an_existing_model(self):
        for kw in ({"mtp": "on"}, {"drafting": "mtp"}):
            with self.subTest(kw=kw):
                rc, w, says, ran, downloaded, root = self.run_install(seed=("shards",), **kw)
                tools = [Path(next(x for x in c if x.endswith(".py"))).name for c in ran]
                self.assertEqual([t for t in tools if t.startswith("mtp_")], ["mtp_fetch.py", "mtp_pack.py", "mtp_rt.py"])
                self.assertIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
                self.assertFalse(any("Draft layer not downloaded" in s for s in says))

    def test_a_fresh_download_still_fetches_the_draft_layer(self):
        rc, w, says, ran, downloaded, root = self.run_install()
        tools = [Path(next(x for x in c if x.endswith(".py"))).name for c in ran]
        self.assertEqual([t for t in tools if t.startswith("mtp_")], ["mtp_fetch.py", "mtp_pack.py", "mtp_rt.py"])
        self.assertIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        self.assertFalse(any("Draft layer not downloaded" in s for s in says))

    def test_an_existing_model_with_the_draft_layer_already_built_uses_it(self):
        rc, w, says, ran, downloaded, root = self.run_install(seed=("shards", "rt"))
        tools = [Path(next(x for x in c if x.endswith(".py"))).name for c in ran]
        self.assertFalse([t for t in tools if t.startswith("mtp_")], tools)
        self.assertEqual(w["cfg"][qwen4_family.MTP_CONFIG_KEY], str(root / "models" / "qwen4-35b-a3b" / qwen4_family.GGUF_MTP_RT))
        self.assertFalse(any("Draft layer not downloaded" in s for s in says))

    def test_drafting_off_stays_off_for_an_existing_model(self):
        rc, w, says, ran, downloaded, root = self.run_install(seed=("shards",), mtp="off")
        tools = [Path(next(x for x in c if x.endswith(".py"))).name for c in ran]
        self.assertFalse([t for t in tools if t.startswith("mtp_")], tools)
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        self.assertFalse(any("Draft layer not downloaded" in s for s in says))                  # off is off: nothing to offer

    def test_a_ud_build_on_a_mac_gets_the_metal_draft_layer_of_the_tiers(self):
        """Q4-METAL2 (M5 Max, released engine 0.1.74): MTP.strata -> qwen4_mtp_strata_to_gguf.py -> <prepared>/mtp/mtp-q2_0.gguf + <prepared>/mtp/rt, run with --mtp <rt> --spec 3; never the CUDA-style
        mtp-rt (mtp_fetch / mtp_pack / mtp_rt) that the Metal engine cannot read.  Fresh download and a named layer fetch MTP.strata; an installed model with Auto fetches nothing; Off makes none."""
        def tools_of(ran):
            return [Path(next(x for x in c if x.endswith(".py"))).name for c in ran]
        for seed, kw in (((), {}), (("shards",), {"mtp": "on"}), ((("shards",)), {"drafting": "mtp"})):
            with self.subTest(seed=seed, kw=kw):
                rc, w, says, ran, downloaded, root = self.run_install(seed=seed, backend_name="metal", **kw)
                self.assertEqual(rc, 0)
                self.assertEqual(tools_of(ran).count("qwen4_mtp_strata_to_gguf.py"), 1, tools_of(ran))
                self.assertFalse([t for t in tools_of(ran) if t.startswith("mtp_")], tools_of(ran))              # none of the CUDA-style chain
                self.assertIn("optional:" + qwen4_family.MTP_FILE, downloaded)
                rt = Path(w["cfg"][qwen4_family.MTP_CONFIG_KEY])
                self.assertEqual(rt.name, "rt")
                conv = next(c for c in ran if c[1].endswith("qwen4_mtp_strata_to_gguf.py"))
                staged = Path(conv[conv.index("--out") + 1])
                self.assertEqual(staged.parent.parent, rt.parent.parent)
                self.assertNotEqual(staged.parent, rt.parent)
                self.assertEqual(staged.name, qwen4_family.METAL_MTP_GGUF)
                self.assertEqual(conv[conv.index("--strata") + 1], str(root / "models" / "qwen4-35b-a3b" / qwen4_family.MTP_FILE))   # made from the .strata that stays where it is
                self.assertEqual(w["cfg"][qwen4_family.MTP_SPEC_CONFIG_KEY], 3)
                self.assertFalse(any("Draft layer not downloaded" in s for s in says))

    def test_an_installed_ud_build_on_a_mac_with_auto_fetches_no_draft_layer(self):
        rc, w, says, ran, downloaded, root = self.run_install(seed=("shards",), backend_name="metal")
        self.assertEqual(rc, 0)
        self.assertNotIn("optional:" + qwen4_family.MTP_FILE, downloaded)
        self.assertFalse([Path(next(x for x in c if x.endswith(".py"))).name for c in ran if Path(next(x for x in c if x.endswith(".py"))).name.startswith(("mtp_", "qwen4_mtp"))])
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        self.assertTrue(any("Draft layer not downloaded; turn Drafting to MTP to download it" in s for s in says), says)

    def test_an_installed_ud_build_on_a_mac_uses_the_sidecar_that_is_already_there(self):
        rc, w, says, ran, downloaded, root = self.run_install(seed=("shards",), backend_name="metal", mtp_here=True)
        self.assertEqual(rc, 0)
        self.assertNotIn("optional:" + qwen4_family.MTP_FILE, downloaded)                           # nothing fetched
        self.assertTrue(Path(w["cfg"][qwen4_family.MTP_CONFIG_KEY]).name == "rt")                  # but the layer is made from the file that is here
        self.assertFalse(any("Draft layer not downloaded" in s for s in says))

    def test_drafting_off_on_a_mac_makes_no_draft_layer(self):
        rc, w, says, ran, downloaded, root = self.run_install(seed=(), backend_name="metal", mtp="off")
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        self.assertNotIn("optional:" + qwen4_family.MTP_FILE, downloaded)
        self.assertFalse([c for c in ran if any("qwen4_mtp" in x or "mtp_" in Path(x).name for x in c)])

    def test_a_draft_layer_that_cannot_be_fetched_leaves_the_model_without_drafting(self):
        rc, w, says, ran, downloaded, root = self.run_install(seed=(), backend_name="metal", optional_fails=True)
        self.assertEqual(rc, 0)
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])

    def test_the_helpers_decide_by_the_word_and_the_files(self):
        a = ns(mtp=None, drafting=None)
        self.assertTrue(setup.qwen4_defer_drafter(a, "auto", True))
        self.assertFalse(setup.qwen4_defer_drafter(a, "auto", False))                           # a fresh download
        self.assertFalse(setup.qwen4_defer_drafter(a, "on", True))
        self.assertFalse(setup.qwen4_defer_drafter(a, "off", True))
        self.assertFalse(setup.qwen4_defer_drafter(ns(mtp=None, drafting="mtp"), "auto", True))
        self.assertFalse(setup.qwen4_defer_drafter(ns(mtp=None, drafting="on"), "auto", True))
        self.assertTrue(setup.qwen4_defer_drafter(ns(mtp=None, drafting="auto"), "auto", True))

    def test_the_family_lists_six_builds_and_the_rule_never_recommends_an_unsloth_quant(self):
        self.assertEqual(list(setup.QWEN4_FAMILIES["qwen4-35b-a3b"]["models"]), ["Compact", "Balanced", "Ultra", "UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL", "UD-Q4_K_M", "GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S", "GSQ-RCO-IQ3_XXS-abliterated", "GSQ-RCO-IQ2_S-abliterated", "UkisAI-GSQ-RCO-IQ2_S", "UkisAI-GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-IQ3_XXS", "UkisAI-GSQ-RCO-IQ3_S", "GSQ-RCO-Q3_K_XXS", "GSQ-RCO-Q3_K", "GSQ-RCO-Q3_K_XL", "GSQ-RCO-Q4_K_S", *qwen4_family.qwen4_atomic.BUILDS])
        for vram, ram in ((8.0, 16), (16.0, 32), (24.0, 64), (32.0, 128), (96.0, 256)):
            self.assertNotIn(qwen4_fit.recommend(vram, ram)["build"], qwen4_family.GGUF_BUILDS)
        self.assertEqual(qwen4_family.model_key("UD-Q4_K_XL"), "qwen4-35b-a3b-ud-q4_k_xl")

    def test_setup_keeps_the_gguf_picture_budget_unless_it_is_explicitly_changed(self):
        for adopt in (False, True):
            for saved_gpu in (False, True):
                for requested, expected in ((None, 1024), (2048, 2048)):
                    with self.subTest(adopt=adopt, saved_gpu=saved_gpu, requested=requested):
                        rc, written, *_ = self.run_install(seed=("shards",), saved_vision_tokens=1024,
                                                           saved_vision_gpu=saved_gpu, adopt_vision_config=adopt,
                                                           vision_tokens=requested)
                        self.assertEqual(rc, 0)
                        self.assertIs(written["cfg"]["vision"]["gpu"], saved_gpu)
                        self.assertEqual(written["cfg"]["vision"]["max_tokens"], expected)

    def test_setup_uses_cpu_picture_default_when_explicitly_switched_from_saved_gpu(self):
        for adopt in (False, True):
            with self.subTest(adopt=adopt):
                rc, written, *_ = self.run_install(seed=("shards",), saved_vision_tokens=1024,
                                                   saved_vision_gpu=True, adopt_vision_config=adopt,
                                                   vision="cpu")
                self.assertEqual(rc, 0)
                self.assertIs(written["cfg"]["vision"]["gpu"], False)
                self.assertEqual(written["cfg"]["vision"]["max_tokens"], 300)

    def test_the_install_writes_the_gguf_engine_arguments_and_the_mtp_runtime_key(self):
        rc, w, says, ran, downloaded, root = self.run_install()
        self.assertEqual(rc, 0)
        cfg = w["cfg"]
        folder = root / "models" / "qwen4-35b-a3b"
        trunk = folder / qwen4_family.GGUF_TRUNK_VIEW
        shard2 = folder / qwen4_family.GGUF_FILES["shard2"][0]
        mmproj = folder / qwen4_family.GGUF_FILES["mmproj"][0]
        pack = root / "data" / "packs" / "qwen4-35b-a3b-ud-q4_k_xl"
        self.assertEqual(cfg["args"], qwen4_family.gguf_engine_args(trunk, shard2, pack=pack, profile=folder / qwen4_family.GGUF_PROFILE_FILE, vision=mmproj, ctx=65536, vram_gb=24.0, ram_gb=64))   # the elastic KV: a 24 GB card at 64K keeps 32768 cells
        self.assertEqual(cfg["vision"]["mmproj"], str(mmproj))
        self.assertEqual(cfg["vision"]["model"], str(trunk))
        self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
        self.assertEqual(w["path"].name, "strata-qwen4-35b-a3b-ud-q4_k_xl.json")
        self.assertEqual(cfg[qwen4_family.MTP_CONFIG_KEY], str(folder / qwen4_family.GGUF_MTP_RT))      # the runtime: serve turns it into --mtp <rt> --spec K --spec-min-p 0.5
        self.assertEqual(cfg[qwen4_family.MTP_SPEC_CONFIG_KEY], 3)                                      # K = 3 on every card
        self.assertEqual(cfg["args"][cfg["args"].index("--spec") + 1], "2")          # a native pack needs --spec >= 2; with MTP serve swaps it for --spec 4 --spec-min-p 0.5
        self.assertEqual(cfg[qwen4_family.MTP_MODE_KEY], "auto")
        self.assertEqual(cfg["tokenizer"], str(root / "data" / "packs" / "qwen4-35b-a3b-ud-q4_k_xl" / "tokenizer"))
        tools = [Path(next(x for x in c if x.endswith(".py"))).name for c in ran]
        self.assertEqual(tools, ["qwen4_split_gguf.py", "iq_pack.py", "mtp_fetch.py", "mtp_pack.py", "mtp_rt.py"])          # the BF16 route, in order
        self.assertEqual(ran[2][ran[2].index("--repo") + 1], f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{qwen4_family.HF_REVISION}/")      # the PINNED revision, public Hugging Face
        self.assertIn("q8_0", ran[3])
        self.assertFalse((root / "models" / "qwen4-35b-a3b" / qwen4_family.GGUF_MTP_WORKDIR).exists())                       # the fetched tensors are removed once the runtime is built
        self.assertEqual(ran[0][2:], ["--gguf", str(folder / qwen4_family.GGUF_FILES["shard1"][0]), "--out", str(trunk)])
        self.assertNotIn("PLE", " ".join(downloaded))                          # shard 2 holds the PLE table: no separate download
        self.assertEqual(len(downloaded), 3)                                   # two shards and the picture reader: the 1.95 GB Unsloth MTP file is not downloaded any more
        self.assertFalse(any("mtp-Qwen4-35B-A3B-Q8_0" in u for u in downloaded), downloaded)
        self.assertTrue(all(u.startswith(f"https://huggingface.co/{qwen4_family.GGUF_REPO}/resolve/") for u in downloaded), downloaded)
        self.assertTrue(any("no pinned size or SHA-256" in s for s in says), says)     # nothing is verified by hash yet: said plainly

    def test_each_quant_installs_with_the_same_flow_and_its_own_files(self):
        for quant in ("UD-IQ4_XS", "UD-IQ3_XXS", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL"):
            with self.subTest(quant=quant):
                rc, w, says, ran, downloaded, root = self.run_install(model=quant)
                self.assertEqual(rc, 0)
                cfg, low = w["cfg"], quant.lower()
                folder = root / "models" / "qwen4-35b-a3b"
                trunk = folder / qwen4_family.gguf_trunk_view(quant)
                self.assertEqual(trunk.name, f"trunk40-{quant}.gguf")                               # its own trunk view: two quants share one folder
                shard2 = folder / qwen4_family.gguf_files(quant)["shard2"][0]                       # the PLE shard of this quant (IQ4_NL / Q5_1 / Q8_0: qwen4_family.GGUF_PLE_SHARDS)
                mmproj = folder / qwen4_family.GGUF_FILES["mmproj"][0]
                pack = root / "data" / "packs" / f"qwen4-35b-a3b-{low}"
                self.assertEqual(cfg["args"], qwen4_family.gguf_engine_args(trunk, shard2, pack=pack, profile=folder / qwen4_family.GGUF_PROFILE_FILE, vision=mmproj, ctx=65536, vram_gb=24.0, ram_gb=64))
                self.assertEqual(cfg["model_name"], f"qwen4-35b-a3b-{low}")
                self.assertEqual(w["path"].name, f"strata-qwen4-35b-a3b-{low}.json")
                self.assertEqual(cfg["tokenizer"], str(pack / "tokenizer"))
                self.assertEqual(cfg[qwen4_family.MTP_CONFIG_KEY], str(folder / qwen4_family.GGUF_MTP_RT))      # the one shared drafter runtime (BF16 route), K = 3
                self.assertEqual(cfg[qwen4_family.MTP_SPEC_CONFIG_KEY], 3)
                self.assertEqual(cfg[qwen4_family.MTP_MODE_KEY], "auto")
                self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "int8")                            # int8 K/V like UD-Q4_K_XL
                self.assertEqual(cfg["args"][cfg["args"].index("--spec") + 1], "2")
                tools = [Path(next(x for x in c if x.endswith(".py"))).name for c in ran]
                self.assertEqual(tools, ["qwen4_split_gguf.py", "iq_pack.py", "mtp_fetch.py", "mtp_pack.py", "mtp_rt.py"])
                self.assertEqual(ran[0][2:], ["--gguf", str(folder / qwen4_family.GGUF_QUANTS[quant]["shard1"][0]), "--out", str(trunk)])
                self.assertEqual(ran[1][ran[1].index("--gguf") + 1], str(trunk))
                self.assertEqual(len(downloaded), 3)                                                          # shard 1 of this quant, the shared shard 2, the picture reader
                self.assertTrue(any(u.endswith(f"/{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf") for u in downloaded), downloaded)
                self.assertTrue(any(u.endswith("/" + qwen4_family.gguf_remote(quant)["shard2"]) for u in downloaded), downloaded)      # shard 2: one file, fetched once
                self.assertTrue(all(f"/resolve/{qwen4_family.GGUF_REVISION}/" in u for u in downloaded), downloaded)                              # every file at the one pinned revision
                self.assertTrue(any(f"{quant} (Unsloth GGUF)" in s or f"Unsloth's {quant} GGUF" in s for s in says), says)

    def test_the_second_quant_finds_the_shared_files_already_there(self):
        for quant in ("UD-IQ4_XS", "UD-IQ3_XXS"):
            self.assertEqual(qwen4_family.gguf_files(quant)["shard2"], qwen4_family.gguf_files("UD-Q4_K_XL")["shard2"])        # one local name, one size, one hash: never downloaded twice
            self.assertEqual(qwen4_family.gguf_files(quant)["mmproj"], qwen4_family.gguf_files("UD-Q4_K_XL")["mmproj"])
            self.assertEqual(qwen4_family.gguf_remote(quant)["shard2"], qwen4_family.gguf_remote("UD-Q4_K_XL")["shard2"])
            self.assertNotEqual(qwen4_family.gguf_files(quant)["shard1"][0], qwen4_family.gguf_files("UD-Q4_K_XL")["shard1"][0])
            self.assertEqual(setup.qwen4_gguf_urls("shard1", quant)[-1], f"https://huggingface.co/{qwen4_family.GGUF_REPO}/resolve/{qwen4_family.GGUF_REVISION}/{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf")

    def test_the_quant_table_has_every_pin_filled(self):
        self.assertEqual(qwen4_family.GGUF_BUILDS, ("UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL", "UD-Q4_K_M", "GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S", "GSQ-RCO-IQ3_XXS-abliterated", "GSQ-RCO-IQ2_S-abliterated", "UkisAI-GSQ-RCO-IQ2_S", "UkisAI-GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-IQ3_XXS", "UkisAI-GSQ-RCO-IQ3_S", "GSQ-RCO-Q3_K_XXS", "GSQ-RCO-Q3_K", "GSQ-RCO-Q3_K_XL", "GSQ-RCO-Q4_K_S", *qwen4_family.qwen4_atomic.BUILDS))
        self.assertEqual(set(qwen4_family.GGUF_QUANTS), set(qwen4_family.GGUF_BUILDS))
        self.assertEqual(qwen4_family.GGUF_BUILD, qwen4_family.GGUF_BUILDS[0])                      # the default pick keeps the old name
        self.assertEqual(qwen4_family.GGUF_FILES["shard1"], qwen4_family.GGUF_QUANTS["UD-Q4_K_XL"]["shard1"])
        self.assertEqual(qwen4_family.GGUF_QUANTS["UD-IQ4_XS"]["shard1"], ("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20_516_282_464, "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"))
        self.assertEqual(qwen4_family.GGUF_QUANTS["UD-IQ3_XXS"]["shard1"], ("Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", 17_214_963_808, "baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30"))
        self.assertEqual(qwen4_family.GGUF_QUANTS["UD-Q4_K_M"]["shard1"], ("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", 23_664_328_800, "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433"))     # #7902: the HF LFS oid at GGUF_REVISION (252c8a4e)
        for b, q in qwen4_family.GGUF_QUANTS.items():
            name, size, sha = q["shard1"]
            self.assertTrue(size and re.fullmatch(r"[0-9a-f]{64}", sha), b)
            self.assertEqual(qwen4_family.gguf_title(b), f"{b.replace('-abliterated', ' uncensored')} (SC117 GGUF)" if b in qwen4_family.ABL_BUILDS else f"{b} (Swift, UkisAI GGUF)" if b in qwen4_family.UKIS_BUILDS else f"{b} (ISTA-DASLab GGUF)" if b in qwen4_family.GSQ_BUILDS else f"{b} (AtomicChat GGUF)" if b in qwen4_family.qwen4_atomic.BUILDS else f"{b} (Unsloth GGUF)")
            self.assertEqual(qwen4_family.gguf_pack_name(b), f"pack-{b}")
            self.assertEqual(qwen4_family.build_of_gguf_file(name), b)
            self.assertEqual(qwen4_family.build_of_gguf_file("/x/" + qwen4_family.gguf_trunk_view(b)), b)
            self.assertEqual(qwen4_family.model_key(b), "qwen4-35b-a3b-" + b.lower())
            self.assertEqual(qwen4_family.build_of_model_name("qwen4-35b-a3b-" + b.lower()), b)
            self.assertTrue(qwen4_family.is_gguf_build(b) and qwen4_family.is_qwen4_model_path(name))
            self.assertEqual(qwen4_family.gguf_files_of(True, build=b)[0], name)
        self.assertEqual(len({qwen4_family.gguf_trunk_view(b) for b in qwen4_family.GGUF_BUILDS}), 29)
        self.assertEqual(qwen4_family.gguf_trunk_view("UD-Q4_K_XL"), qwen4_family.GGUF_TRUNK_VIEW)          # an earlier install is still found
        self.assertEqual(qwen4_fit.GGUF_QUANT_NAMES, qwen4_family.GGUF_BUILDS)
        for b in qwen4_family.GGUF_BUILDS:                                                                  # the same engine argv for every quant: only the trunk's name differs
            a = qwen4_family.gguf_engine_args(f"/f/{b}.gguf", "/f/s2.gguf", pack="/p", profile="/f/prof", ctx=65536)
            self.assertEqual([x for x in a if x != f"/f/{b}.gguf"], [x for x in qwen4_family.gguf_engine_args("/f/x.gguf", "/f/s2.gguf", pack="/p", profile="/f/prof", ctx=65536) if x != "/f/x.gguf"])

    def test_ud_q4_k_m_is_hidden_from_an_app_that_does_not_name_it(self):
        """#7902: UD-Q4_K_M is in the app's tables from APP_FEATURE_MIN["ud_q4_k_m"]; an older app is not offered it (it would not know the name), the Terminal and a new app are."""
        for app in ("0.2.30", "0.2.29", "0.2.28", "x.y.z"):
            with mock.patch.dict(os.environ, {"STRATA_APP_VERSION": app}):
                self.assertEqual(qwen4_family.gsq_hidden("UD-Q4_K_M", "cuda"), "UD-Q4_K_M needs Strata app 0.2.31 or newer", app)
                self.assertNotIn("UD-Q4_K_M", qwen4_family.offered_builds("cuda"), app)
                self.assertIsNone(qwen4_family.gsq_hidden("UD-Q4_K_XL", "cuda"), app)          # the other Unsloth builds are as they were
        for app in ("0.2.31", "0.2.31.1", "0.3.0"):
            with mock.patch.dict(os.environ, {"STRATA_APP_VERSION": app}):
                self.assertIsNone(qwen4_family.gsq_hidden("UD-Q4_K_M", "cuda"), app)
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("STRATA_APP_VERSION", None)
            self.assertIn("UD-Q4_K_M", qwen4_family.offered_builds("cuda"))

    def test_the_ple_shard_is_per_quant(self):
        """Unsloth's shard 2 is NOT one file: IQ4_NL (Q2-Q4), Q5_1 (Q5_K_*), Q8_0 (Q6_K*, Q8*): name, size and sha256 pinned per quant, the fit counts the bigger table."""
        want = {"UD-Q4_K_XL": "IQ4_NL", "UD-IQ4_XS": "IQ4_NL", "UD-IQ3_XXS": "IQ4_NL", "UD-Q5_K_XL": "Q5_1", "UD-Q6_K_XL": "Q8_0", "UD-Q8_K_XL": "Q8_0", "UD-Q4_K_M": "IQ4_NL"}
        for b, kind in want.items():
            self.assertEqual(qwen4_family.gguf_ple_kind(b), kind, b)
            name, size, sha = qwen4_family.gguf_files(b)["shard2"]
            self.assertEqual((name, size, sha), qwen4_family.GGUF_PLE_SHARDS[kind][:3])
            self.assertTrue(re.fullmatch(r"[0-9a-f]{64}", sha), b)
            self.assertEqual(qwen4_fit.gguf_ple_bytes(b), size)
            self.assertTrue(qwen4_family.gguf_remote(b)["shard2"].endswith("/" + name), b)
        self.assertEqual(qwen4_family.gguf_files("UD-Q4_K_XL")["shard2"], qwen4_family.GGUF_FILES["shard2"])        # the old name: an earlier install is complete
        self.assertEqual(len({qwen4_family.gguf_files(b)["shard2"] for b in want}), 3)
        self.assertGreater(qwen4_fit.gguf_plan(24.0, 64.0, ctx=65536, build="UD-Q6_K_XL")[1], qwen4_fit.gguf_plan(24.0, 64.0, ctx=65536, build="UD-IQ3_XXS")[1] + 10)

    def test_the_fit_is_per_quant_and_never_blocks(self):
        needs = {b: setup.qwen4_gguf_advise(24.0, 64.0, ctx=65536, build=b) for b in qwen4_family.GGUF_BUILDS}
        self.assertEqual([needs[b]["build"] for b in qwen4_family.GGUF_BUILDS], list(qwen4_family.GGUF_BUILDS))
        self.assertGreater(needs["UD-Q4_K_XL"]["vram_need_gib"], needs["UD-IQ4_XS"]["vram_need_gib"])
        self.assertGreater(needs["UD-IQ4_XS"]["vram_need_gib"], needs["UD-IQ3_XXS"]["vram_need_gib"])
        self.assertGreater(needs["UD-Q8_K_XL"]["download_gb"], needs["UD-Q6_K_XL"]["download_gb"])
        self.assertGreater(needs["UD-Q6_K_XL"]["download_gb"], needs["UD-Q5_K_XL"]["download_gb"])
        self.assertGreater(needs["UD-Q5_K_XL"]["download_gb"], needs["UD-Q4_K_XL"]["download_gb"])
        self.assertGreater(needs["UD-Q4_K_XL"]["download_gb"], needs["UD-Q4_K_M"]["download_gb"])
        self.assertGreater(needs["UD-Q4_K_M"]["download_gb"], needs["UD-IQ4_XS"]["download_gb"])
        self.assertGreater(needs["UD-Q4_K_XL"]["vram_need_gib"], needs["UD-Q4_K_M"]["vram_need_gib"])
        self.assertGreater(needs["UD-IQ4_XS"]["download_gb"], needs["UD-IQ3_XXS"]["download_gb"])
        self.assertEqual(needs["UD-IQ3_XXS"]["mode"], "resident")                                           # the smallest sits wholly on a 24 GB card at 64K
        self.assertIn("UD-IQ4_XS", [f for f in needs["UD-IQ4_XS"]["files"]][0])
        for b in qwen4_family.GGUF_BUILDS:                                                                  # nothing is refused anywhere: a small card only warns and says where the rest lives
            small = setup.qwen4_gguf_advise(8.0, 16.0, build=b)
            self.assertEqual(small["mode"], "drive")
            self.assertTrue(small["warnings"] and small["warnings"][0].startswith(b), b)
            self.assertEqual(setup.qwen4_gguf_advise(None, 192.0, unified=True, build=b)["mode"], "unified")
        self.assertEqual(qwen4_fit.gguf_plan(12.0, 64.0, ctx=131072, build="UD-IQ3_XXS")[2], "hybrid")      # a 12 GB card: the experts that do not fit stream from RAM (4947 of 10240 slots measured)
        for b in qwen4_family.GGUF_BUILDS:                                                                  # the K/V step-down and 1M context go through the same fit for every quant
            kv, stepped = qwen4_fit.kv_step_down(b, 1048576, 24.0, 64.0, kv="int8", ready=["int8", "k8v4", "q4_0"])
            self.assertIn(kv, ("int8", "k8v4", "q4_0"))
            self.assertTrue(qwen4_fit.kv_fits(b, 131072, 48.0, 128.0, "int8", mtp=True))

    def test_the_catalog_rows_carry_the_quant_sizes_and_the_models_own_context_menu(self):
        with qwen4_switch(False), mock.patch.dict(os.environ, {qwen4_family.SHOW_ENV: "1"}):
            s = M.Strata(HERE.parent)
            sizes = {b: s.own_size("qwen4-35b-a3b", b) for b in qwen4_family.GGUF_BUILDS}
            self.assertEqual([sizes[b]["label"] for b in qwen4_family.GGUF_BUILDS], [f"{b.replace('-abliterated', ' uncensored')} (SC117 GGUF)" if b in qwen4_family.ABL_BUILDS else f"{b} (Swift, UkisAI GGUF)" if b in qwen4_family.UKIS_BUILDS else f"{b} (ISTA-DASLab GGUF)" if b in qwen4_family.GSQ_BUILDS else f"{b} (AtomicChat GGUF)" if b in qwen4_family.qwen4_atomic.BUILDS else f"{b} (Unsloth GGUF)" for b in qwen4_family.GGUF_BUILDS])
            self.assertEqual([sizes[b]["arena_gb"] for b in qwen4_family.GGUF_BUILDS], [round(qwen4_fit.gguf_trunk_bytes(b) / 1e9, 1) for b in qwen4_family.GGUF_BUILDS])
            self.assertGreater(sizes["UD-Q4_K_XL"]["download_gb"], sizes["UD-IQ4_XS"]["download_gb"])
            self.assertGreater(sizes["UD-IQ4_XS"]["download_gb"], sizes["UD-IQ3_XXS"]["download_gb"])
            for b in qwen4_family.GGUF_BUILDS:
                row = s.qwen4_fit_row(b, 64.0, [{"vendor": "nvidia", "vram_gb": 24.0, "arch": "86", "usable": True}])
                self.assertFalse(row["recommended"], b)
                self.assertTrue(row["loop_available"] and row["mtp_available"], b)                           # Loop (2 steps) and the draft layer offered on CUDA, as for UD-Q4_K_XL
                self.assertEqual(row["kv_default"], "int8", b)
                self.assertEqual(row["contexts"][-2:], [524288, 1048576], b)                                 # 512K and 1M in the app's table
                self.assertEqual(row["contexts"], qwen4_fit.CONTEXTS)
                self.assertEqual(row["quant_hint"], qwen4_family.GGUF_QUANTS[b]["hint"])
            row = s.qwen4_fit_row("Compact", 64.0, [{"vendor": "nvidia", "vram_gb": 24.0, "arch": "86", "usable": True}])
            self.assertEqual(row["contexts"], qwen4_fit.CONTEXTS_STRATA)                                    # the .strata builds: one maximum per source, 512K with the released engines (1M with 0.1.75+)
            self.assertEqual(row["contexts"][-1], 524288)
            self.assertTrue(row["loop_available"])
        with tempfile.TemporaryDirectory() as d:
            for b in qwen4_family.GGUF_BUILDS[1:]:
                files = M.expected_files(setup, "qwen4-35b-a3b", b, Path(d), True)
                self.assertEqual([Path(f["path"]).name for f in files], [qwen4_family.GGUF_QUANTS[b]["shard1"][0], qwen4_family.gguf_files(b)["shard2"][0], qwen4_family.GGUF_FILES["mmproj"][0]])

    def test_without_the_split_tool_it_stops_in_one_sentence_before_any_download(self):
        with mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
            with self.assertRaises(SystemExit):
                self.run_install(tools=())
        self.assertIn("qwen4_split_gguf.py", fail.call_args[0][0])
        self.assertIn("not in this Strata yet", fail.call_args[0][0])

    def test_without_the_mtp_tool_mtp_is_off_and_the_install_goes_on(self):
        rc, w, says, ran, _, _ = self.run_install(tools=("split",))
        self.assertEqual(rc, 0)
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        self.assertTrue(any(s.startswith("warn") and "MTP is off" in s for s in says), says)

    @mock.patch.dict(qwen4_family.LOOP_READY, ALL_READY)          # the engine supports Loop: the behaviour of the switch on
    def test_pictures_mtp_ple_and_loop_options(self):
        _, w, _, ran, downloaded, _ = self.run_install(vision="no", mtp="off")
        self.assertEqual(len(downloaded), 3, "the two shards and the picture file (0.2.28: it comes with the model whatever the box says)")
        self.assertNotIn("--vision", w["cfg"]["args"])
        self.assertNotIn("vision", w["cfg"], "downloaded, not used: no reader section")
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        self.assertFalse([c for c in ran if "mtp_" in c[1] or any("mtp_" in x for x in c)])               # MTP off: no step of the chain runs
        _, _, says, _, _, _ = self.run_install(ple="q8")
        self.assertTrue(any(s.startswith("warn") and "--ple does not apply" in s for s in says), says)
        with mock.patch.dict(qwen4_family.FILES, TINY):
            _, w, _, _, _, _ = self.run_install(loop="on", source=True)
        self.assertIn("--loop-passes", w["cfg"]["args"])
        self.assertEqual(w["cfg"]["args"][w["cfg"]["args"].index("--loop-coda") + 1], "universal")      # the GGUF build: universal
        self.assertNotIn("--loop-direct-t1", w["cfg"]["args"])      # the server's own option (loop_direct_default), never an engine flag

    @mock.patch.dict(qwen4_family.LOOP_READY, ALL_READY)
    def test_gguf_loop_on_and_off_on_cuda_with_the_draft_layer_asked_for(self):
        with mock.patch.dict(qwen4_family.FILES, TINY):
            _, off, says_off, _, fetched_off, _ = self.run_install(source=True)                 # no --loop: nothing about Loop is written or fetched
            _, absent, _, _, fetched_x, _ = self.run_install(loop="off", source=True)
            _, on, says_on, _, fetched_on, root = self.run_install(loop="on", source=True)
        for w, fetched in ((off, fetched_off), (absent, fetched_x)):
            self.assertNotIn(qwen4_family.LOOP_CONFIG_KEY, w["cfg"])
            for flag in qwen4_family.ALL_LOOP_FLAGS:
                self.assertNotIn(flag, w["cfg"]["args"])
            self.assertFalse(any(qwen4_family.LOOP_FILE in u for u in fetched))
            self.assertIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        cfg = on["cfg"]
        self.assertIs(cfg[qwen4_family.LOOP_DIRECT_CONFIG_KEY], True)                           # the server's option as a config key (loop_passes=1 for Effort Off)
        self.assertNotIn(qwen4_family.LOOP_DIRECT_CONFIG_KEY, off["cfg"])
        loop = root / "models" / "qwen4-35b-a3b" / qwen4_family.LOOP_FILE
        self.assertEqual(cfg[qwen4_family.LOOP_CONFIG_KEY], str(loop))
        self.assertTrue(any(qwen4_family.LOOP_FILE in u for u in fetched_on))
        args = cfg["args"]
        self.assertEqual(args[args.index("--loop-adapter") + 1], str(loop))
        self.assertEqual(args[args.index("--loop-passes") + 1], "2")
        self.assertEqual(args[args.index("--loop-coda") + 1], "universal")
        self.assertNotIn("--loop-direct-t1", args)
        self.assertNotIn("--mtp", args)                                                         # the MTP runtime is a config key: the server leaves it out while Loop is on
        self.assertEqual(args[args.index("--spec") + 1], "2")
        self.assertIn(qwen4_family.MTP_CONFIG_KEY, cfg)                                          # kept, so Loop off brings the draft layer back
        self.assertTrue(any(qwen4_family.LOOP_MTP_NOTE in s for s in says_on))
        self.assertFalse(any(qwen4_family.LOOP_MTP_NOTE in s for s in says_off))

    def test_gguf_loop_per_backend_in_the_flags_and_the_switch(self):
        for backend, ready in (("cuda", True), ("metal", True), ("hip", False)):
            self.assertEqual(qwen4_family.loop_ready("UD-Q4_K_XL", backend), ready, backend)
            with mock.patch.object(setup, "warn"):
                self.assertEqual(setup.qwen4_loop_wanted(ns(loop="on"), "UD-Q4_K_XL", backend), ready, backend)
        for backend in ("cuda", "metal"):
            args = qwen4_family.gguf_engine_args("/t/trunk", "/t/s2", mtp_rt="/m/rt", loop="/m/L", backend=backend)
            self.assertEqual(args[args.index("--loop-coda") + 1], "universal")
            self.assertNotIn("--mtp", args)
            self.assertNotIn("--loop-direct-t1", args)
            plain = qwen4_family.gguf_engine_args("/t/trunk", "/t/s2", mtp_rt="/m/rt", backend=backend)
            self.assertIn("--mtp", plain)

    def test_a_pinned_size_is_checked_and_a_wrong_one_is_refused(self):
        pins = {**qwen4_family.GGUF_FILES, "shard1": (qwen4_family.GGUF_FILES["shard1"][0], len(BLOB) + 1, None)}
        with mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
            with self.assertRaises(SystemExit):
                self.run_install(pins=pins)
        self.assertIn("should be", fail.call_args[0][0])

    def test_the_uniform_expert_profile_is_the_engines_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / qwen4_family.GGUF_PROFILE_FILE
            qwen4_family.write_uniform_profile(p)
            raw = p.read_bytes()
        self.assertEqual(len(raw), 81944)                       # 40 x 256 pairs, Q4-GGUF's q4g_profile.py
        self.assertEqual(raw[:4], b"STRP")

    def test_the_urls_follow_the_pinned_revision_and_the_repo_paths(self):
        urls = setup.qwen4_gguf_urls("shard2") + setup.qwen4_gguf_urls("mtp") + setup.qwen4_gguf_urls("mmproj")
        rev = qwen4_family.GGUF_REVISION
        self.assertEqual(rev, "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c")
        self.assertIn(f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{rev}/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", urls)
        self.assertIn(f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{rev}/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", urls)
        self.assertIn(f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{rev}/mmproj-BF16.gguf", urls)
        self.assertTrue(all(v[1] and len(v[2]) == 64 for v in qwen4_family.GGUF_FILES.values()))

    def test_the_advice_and_the_catalog_rows(self):
        adv = setup.qwen4_gguf_advise(24.0, 64.0, ctx=65536)
        self.assertEqual((adv["build"], adv["ple"], adv["mode"]), ("UD-Q4_K_XL", None, "hybrid"))        # the trunk is 23 GiB: a 24 GB card keeps part of it in RAM
        self.assertEqual(setup.qwen4_gguf_advise(8.0, 16.0)["mode"], "drive")                              # nothing is refused: the least-used parts are read from the drive
        self.assertEqual(setup.qwen4_gguf_advise(None, 64.0, unified=True)["mode"], "unified")
        with qwen4_switch(False), mock.patch.dict(os.environ, {qwen4_family.SHOW_ENV: "1"}):
            s = M.Strata(HERE.parent)
            size = s.own_size("qwen4-35b-a3b", "UD-Q4_K_XL")
            self.assertTrue(size["qwen4"])
            self.assertEqual(size["format"], "gguf")
            self.assertEqual(s.sizes_of(setup.MODELS, "qwen4-35b-a3b")[-29:], ["UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL", "UD-Q4_K_M", "GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S", "GSQ-RCO-IQ3_XXS-abliterated", "GSQ-RCO-IQ2_S-abliterated", "UkisAI-GSQ-RCO-IQ2_S", "UkisAI-GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-IQ3_XXS", "UkisAI-GSQ-RCO-IQ3_S", "GSQ-RCO-Q3_K_XXS", "GSQ-RCO-Q3_K", "GSQ-RCO-Q3_K_XL", "GSQ-RCO-Q4_K_S", *qwen4_family.qwen4_atomic.BUILDS])
            row = s.qwen4_fit_row("UD-Q4_K_XL", 64.0, [{"vendor": "nvidia", "vram_gb": 24.0, "arch": "86", "usable": True}])
            self.assertFalse(row["recommended"])
            self.assertEqual(row["mode"], "hybrid")
        with tempfile.TemporaryDirectory() as d:
            files = M.expected_files(setup, "qwen4-35b-a3b", "UD-Q4_K_XL", Path(d), True)
            self.assertEqual([(Path(f["path"]).name, f["role"]) for f in files],
                             [(qwen4_family.GGUF_FILES["shard1"][0], "model"), (qwen4_family.GGUF_FILES["shard2"][0], "model"), (qwen4_family.GGUF_FILES["mmproj"][0], "vision")])

    def test_choices_are_read_back(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "strata-qwen4-35b-a3b-ud-q4_k_xl.json"
            p.write_text(json.dumps({"arch": qwen4_family.ARCH, "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "port": 8080, "args": ["--native", "t.gguf", "--ctx", "8192"]}), encoding="utf-8")
            got = setup.choices_from_config(p)
            self.assertEqual((got["family"], got["model"], got["context"]), ("qwen4-35b-a3b", "UD-Q4_K_XL", 8192))


class ConfigAndCatalog(unittest.TestCase):
    def test_choices_are_read_back_from_a_qwen4_config(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "strata-qwen4-35b-a3b-ultra.json"
            p.write_text(json.dumps({"exe": "component:strata-q4-lite", "arch": qwen4_family.ARCH, "model_name": "qwen4-35b-a3b-ultra", "port": 8080, "host": "127.0.0.1",
                                     "qwen4_mtp": "C:/m/Qwen4-35B-A3B-MTP.strata",
                                     "args": ["--native", "C:/m/Qwen4-35B-A3B-Ultra.strata", "--vision", "C:/m/v.strata", "--ctx", "65536"]}), encoding="utf-8")
            got = setup.choices_from_config(p)
            self.assertEqual((got["family"], got["model"], got["context"], got["vision"], got["mtp"]), ("qwen4-35b-a3b", "Ultra", 65536, "yes", "on"))
        self.assertIn("qwen4-35b-a3b", setup.calibration_targets([], None, None) or ["qwen4-35b-a3b"])

    @mock.patch.dict(qwen4_family.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_the_catalog_lists_the_family_when_shown_and_the_others_are_unchanged(self):
        with qwen4_switch(False), mock.patch.dict(os.environ, {qwen4_family.SHOW_ENV: "1"}):
            s = M.Strata(HERE.parent)
            fams = s.own_families()
            self.assertTrue(fams["qwen4-35b-a3b"]["qwen4"])
            for name in ("Compact", "Balanced", "Ultra"):
                self.assertIn(name, s.own_size_names())
            size = s.own_size("qwen4-35b-a3b", "Compact")
            self.assertEqual(size["download_gb"], round((15_262_613_504 + 11_520_226_288 + 893_190_144 + 375_226_368) / 1e9, 1))     # model (v3) + PLE-Q4 + Vision + MTP
            self.assertTrue(size["qwen4"])
            self.assertEqual(s.sizes_of(setup.MODELS, "qwen4-35b-a3b"), ["Compact", "Balanced", "Ultra", "UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL", "UD-Q4_K_M", "GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S", "GSQ-RCO-IQ3_XXS-abliterated", "GSQ-RCO-IQ2_S-abliterated", "UkisAI-GSQ-RCO-IQ2_S", "UkisAI-GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-IQ3_XXS", "UkisAI-GSQ-RCO-IQ3_S", "GSQ-RCO-Q3_K_XXS", "GSQ-RCO-Q3_K", "GSQ-RCO-Q3_K_XL", "GSQ-RCO-Q4_K_S", *qwen4_family.qwen4_atomic.BUILDS])
        with qwen4_switch(False), mock.patch.object(M.Strata, "data_dir", return_value=Path(tempfile.gettempdir()) / "no-such-strata-dir"):
            fams = M.Strata(HERE.parent).own_families()
            self.assertNotIn("qwen4-35b-a3b", fams)
            self.assertIn("ling-3.2-air", fams if "ling-3.2-air" in fams else {"ling-3.2-air": 1})     # (Ling is its own switch)

    def test_the_fit_row_follows_the_build_rule_and_the_engine_pick(self):
        s = M.Strata(HERE.parent)
        row = s.qwen4_fit_row("Compact", 32.0, [{"vendor": "nvidia", "vram_gb": 16.0, "arch": "86", "usable": True}])
        self.assertEqual((row["build"], row["recommended"], row["mode"], row["backend"]), ("Compact", True, "hybrid", "cuda"))        # the v3 file (14.2 GiB) and its context do not fit a 16 GB card: card + RAM
        self.assertEqual(row["engine"]["key"], "rtx30")
        big = s.qwen4_fit_row("Ultra", 128.0, [{"vendor": "nvidia", "vram_gb": 32.0, "arch": "120", "usable": True}])
        self.assertTrue(big["recommended"])
        self.assertEqual(big["engine"]["key"], "rtx50")
        small = s.qwen4_fit_row("Ultra", 16.0, [{"vendor": "nvidia", "vram_gb": 12.0, "arch": "75", "usable": True}])
        self.assertTrue(small["feasible"])                                                           # owner ruling: never blocked
        self.assertEqual(small["mode"], "drive")
        amd = s.qwen4_fit_row("Balanced", 64.0, [{"vendor": "amd", "vram_gb": 24.0, "arch": "gfx1100", "usable": True}])
        self.assertEqual((amd["backend"], amd["engine"]["key"]), ("hip", "rdna3"))
        strix = s.qwen4_fit_row("Ultra", 31.65, [{"vendor": "amd", "vram_gb": 107.7, "arch": "gfx1151", "uma": True, "usable": True}])
        self.assertEqual((strix["backend"], strix["engine"]["key"], strix["engine"]["level"], strix["notes"]), ("hip", "strix", "tested", []))
        intel = s.qwen4_fit_row("Compact", 32.0, [{"vendor": "intel", "vram_gb": 16.0, "usable": True}])
        self.assertTrue(intel["engine_exists"])
        self.assertEqual((intel["backend"], intel["engine"]["key"], intel["engine"]["level"]), ("sycl", "intel", "tested"))
        self.assertIsNone(s.qwen4_fit_row("Compact", None, []))

    @mock.patch.dict(qwen4_family.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_expected_files(self):
        with tempfile.TemporaryDirectory() as d:
            files = M.expected_files(setup, "qwen4-35b-a3b", "Balanced", Path(d), False)
            self.assertEqual([Path(f["path"]).name for f in files], ["Qwen4-35B-A3B-Balanced.strata", "Qwen4-35B-A3B-PLE-Q4.gguf"])
            self.assertEqual(files[0]["bytes"], 24_869_666_816)
            self.assertEqual(Path(files[0]["path"]).parent, Path(d) / "qwen4-35b-a3b")
            both = M.expected_files(setup, "qwen4-35b-a3b", "Compact", Path(d), True)
            self.assertEqual([(Path(f["path"]).name, f["role"]) for f in both], [("Qwen4-35B-A3B-Compact.strata", "model"), ("Qwen4-35B-A3B-PLE-Q4.gguf", "ple"), ("Qwen4-35B-A3B-Vision.strata", "vision")])

    def test_setup_flags_know_the_engines_file_flags(self):
        setup._SETUP_FLAGS = None
        flags = setup.setup_flags()
        for f in qwen4_family.ENGINE_FILE_FLAGS.values():
            self.assertIn(f, flags)


class LoopComing(unittest.TestCase):
    """`--loop on` where qwen4_family.LOOP_READY is False for the build and backend: one warning, behaves as off (no key, no flags, no download)."""

    def test_loop_on_warns_once_and_is_off(self):
        said = []
        with mock.patch.object(setup, "warn", side_effect=lambda t="", *x: said.append(t)):
            self.assertFalse(setup.qwen4_loop_wanted(ns(loop="on"), "UD-Q4_K_XL", "hip"))          # (the GGUF build on an AMD card: the qwen4exp engine's Loop is CUDA and Metal only so far)
            self.assertFalse(setup.qwen4_loop_wanted(ns(loop="off"), "UD-Q4_K_XL", "hip"))
            self.assertFalse(setup.qwen4_loop_wanted(ns(), "UD-Q4_K_XL", "hip"))
        self.assertEqual(said, [qwen4_family.loop_coming_note("UD-Q4_K_XL", "hip")])
        self.assertIn("UD-Q4_K_XL on an AMD card", said[0])
        with mock.patch.object(setup, "warn", side_effect=lambda t="", *x: said.append(t)):
            self.assertTrue(setup.qwen4_loop_wanted(ns(loop="on"), "Compact", "cuda"))          # on CUDA it counts since INT #48

    def test_the_install_writes_no_loop_and_fetches_no_loop_file(self):
        with mock.patch.dict(qwen4_family.LOOP_READY, {("strata", "hip"): False}):          # (the table as before INT #48: a build whose Loop is still coming)
            rc, w, says, fetched, _ = Install.run_install(Install(), loop="on")
        cfg = w["cfg"]
        self.assertNotIn(qwen4_family.LOOP_FILE, fetched)
        self.assertNotIn(qwen4_family.LOOP_CONFIG_KEY, cfg)
        for flag in qwen4_family.ENGINE_LOOP_FLAGS:
            self.assertNotIn(flag, cfg["args"])
        self.assertTrue(any("is coming" in s for s in says), says)

    def test_only_the_gguf_build_on_cuda_gets_loop_when_only_that_is_ready(self):
        with mock.patch.dict(qwen4_family.LOOP_READY, {("gguf", "cuda"): True, ("strata", "hip"): False}):
            rc, w, says, fetched, _ = Install.run_install(Install(), loop="on")             # a .strata build (Compact): still nothing
            self.assertNotIn(qwen4_family.LOOP_FILE, fetched)
            self.assertNotIn(qwen4_family.LOOP_CONFIG_KEY, w["cfg"])
            self.assertNotIn("--loop-adapter", w["cfg"]["args"])

    def test_the_catalog_row_says_which_combination_has_loop(self):
        s = M.Strata(HERE.parent)
        cards = [{"vendor": "nvidia", "vram_gb": 24.0, "arch": "86", "usable": True}]
        self.assertTrue(s.qwen4_fit_row("Compact", 64.0, cards, loop=True)["loop_available"], "Compact on CUDA: the standalone host takes the Loop (INT #48)")
        self.assertTrue(s.qwen4_fit_row("UD-Q4_K_XL", 64.0, cards, loop=True)["loop_available"], "UD-Q4_K_XL on CUDA is ready in this release")
        amd_cards = [{"vendor": "amd", "vram_gb": 24.0, "arch": "gfx1100", "usable": True}]
        self.assertTrue(s.qwen4_fit_row("Compact", 64.0, amd_cards, loop=True)["loop_available"], "Compact on AMD: the standalone host takes the Loop (INT #55)")
        self.assertFalse(s.qwen4_fit_row("UD-Q4_K_XL", 64.0, amd_cards, loop=True)["loop_available"], "UD-Q4_K_XL on AMD: the qwen4exp engine's Loop is CUDA and Metal only")
        with mock.patch.dict(qwen4_family.LOOP_READY, {("gguf", "cuda"): True, ("strata", "hip"): False}):
            self.assertTrue(s.qwen4_fit_row("UD-Q4_K_XL", 64.0, cards, loop=True)["loop_available"])
            self.assertFalse(s.qwen4_fit_row("Compact", 64.0, amd_cards, loop=True)["loop_available"])
            amd = [{"vendor": "amd", "vram_gb": 24.0, "arch": "gfx1100", "usable": True}]
            self.assertFalse(s.qwen4_fit_row("UD-Q4_K_XL", 64.0, amd, loop=True)["loop_available"])
        with mock.patch.dict(qwen4_family.LOOP_READY, {k: True for k in qwen4_family.LOOP_READY}):
            self.assertTrue(s.qwen4_fit_row("Compact", 64.0, cards, loop=True)["loop_available"])


class StrataFlagsComing(unittest.TestCase):
    """A .strata build while the engine takes no --mtp, --vision or --loop: no flag, no key, no file, one plain sentence."""

    def test_the_install_leaves_out_what_the_engine_does_not_take(self):
        rc, w, says, fetched, _ = Install.run_install(Install(), model="Compact")          # (Compact holds the default 24 GB card: Auto keeps the draft layer on AMD, qwen4_fit.HIP_SPILL_PLAIN_WHY)
        cfg = w["cfg"]
        for flag in ("--native", "--ctx", "--vision", "--mtp", "--spec", "--loop", "--loop-file"):
            self.assertNotIn(flag, cfg["args"], flag)                           # the sidecar is a config key, never a flag in "args"
        self.assertEqual(cfg["args"][0], "--model")
        self.assertIn("--max-ctx", cfg["args"])
        self.assertIn(qwen4_family.MTP_CONFIG_KEY, cfg)                         # the draft layer is ready on the standalone host (6 GB cards and up): its file is downloaded and the key written
        self.assertIn(qwen4_family.MTP_FILE, fetched)
        self.assertNotIn(qwen4_family.LOOP_CONFIG_KEY, cfg)
        self.assertIn(qwen4_family.VISION_FILE, fetched, "the picture file is downloaded with the model; no flag is written while the engine reads none")
        self.assertNotIn(qwen4_family.ENGINE_FILE_FLAGS["vision"], cfg["args"])
        self.assertFalse(any("images are not available" in s or qwen4_family.coming_note("Compact", "cuda") in s for s in says), says)       # pictures are off and nothing is said (owner rule: never block, no extra text)

    def test_the_draft_layer_follows_the_card_and_the_word(self):
        """MTP Auto is on for a card of 6 GB or more (the owner's rule), off below; `--mtp off` always wins; no --embed-host anywhere (Q4-CORE #56)."""
        _, w, _, fetched, _ = Install.run_install(Install(), model="Compact", vram_gb=24.0)          # (a card that holds the tier: on AMD a spilled tier is plain under Auto, qwen4_fit.HIP_SPILL_PLAIN_WHY)
        self.assertIn(qwen4_family.MTP_FILE, fetched)
        self.assertEqual(w["cfg"][qwen4_family.MTP_MODE_KEY], "auto")
        self.assertNotIn("--embed-host", w["cfg"]["args"])
        _, w, says, fetched, _ = Install.run_install(Install(), model="Compact", vram_gb=8.0)          # AMD, Compact spills an 8 GB card: Auto is off, said once (qwen4_fit.HIP_SPILL_PLAIN_WHY)
        self.assertNotIn(qwen4_family.MTP_FILE, fetched)
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        self.assertTrue(any(qwen4_fit.HIP_SPILL_PLAIN_WHY in s for s in says), says)
        _, w, says, fetched, _ = Install.run_install(Install(), model="Balanced")                       # Balanced on the default 24 GB AMD card: spills, Auto is off
        self.assertNotIn(qwen4_family.MTP_FILE, fetched)
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        _, w, says, fetched, _ = Install.run_install(Install(), vram_gb=4.0)                 # under 6 GB: Auto is off
        self.assertNotIn(qwen4_family.MTP_FILE, fetched)
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
        _, w, _, fetched, _ = Install.run_install(Install(), mtp="off")
        self.assertNotIn(qwen4_family.MTP_FILE, fetched)
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])

    def test_the_catalog_and_the_plan_leave_them_out_too(self):
        s = M.Strata(HERE.parent)
        s._q4_row_backend = "hip"                                                # AMD: the standalone host (one engine, owner 2026-12-14: the only backend that still has it); NVIDIA is the main route, which reads pictures
        with mock.patch.dict(os.environ, {qwen4_family.SHOW_ENV: "1"}):
            size = s.qwen4_size("qwen4-35b-a3b", "Compact")
        self.assertFalse(size["vision"])                                          # no picture option for a .strata build yet
        names = qwen4_family.files_of("Compact", vision=False, mtp=True, ple="Q4")          # the draft layer (0.35 GB) is in the default set
        self.assertEqual(size["download_gb"], round(sum(qwen4_family.size_of(n) for n in names) / 1e9, 1))
        with tempfile.TemporaryDirectory() as d:
            files = M.expected_files(setup, "qwen4-35b-a3b", "Compact", Path(d), True)
            self.assertIn(qwen4_family.VISION_FILE, [Path(f["path"]).name for f in files])          # (no backend given: NVIDIA, whose main route reads pictures; the AMD PC's row above leaves it out)
        with mock.patch.dict(qwen4_family.STRATA_BUILD_FLAG_READY, STRATA_READY):
            with mock.patch.dict(os.environ, {qwen4_family.SHOW_ENV: "1"}):
                self.assertTrue(s.qwen4_size("qwen4-35b-a3b", "Compact")["vision"])
        s._q4_row_backend = None
        with mock.patch.dict(os.environ, {qwen4_family.SHOW_ENV: "1"}):
            self.assertTrue(s.qwen4_size("qwen4-35b-a3b", "Compact")["vision"])        # NVIDIA: the main route reads pictures


class BlackwellCudaChoice(unittest.TestCase):
    """cuda_choice for Qwen4-35B-A3B: a Blackwell card (sm_100 and up) gets CUDA 13 even with a driver between the CUDA 12 floor and the CUDA 13 one; everything else is as it was."""

    def test_an_old_driver_does_not_give_blackwell_the_slow_engine(self):
        tk, why = setup.cuda_choice([120], None, setup.CUDA12_COMPAT_DRIVER + 5, qwen4=True)
        self.assertEqual(tk, 13)
        self.assertIn("update the NVIDIA driver: Qwen4-35B-A3B on this card needs the CUDA 13 engine", why)
        self.assertIn("about 9 times slower", why)
        self.assertEqual(setup.cuda_choice([121], None, setup.MIN_DRIVER - 1, qwen4=True)[0], 13)
        self.assertEqual(setup.cuda_choice([120], None, setup.MIN_DRIVER, qwen4=True), (13, None))          # a new driver: nothing to say

    def test_an_explicit_cuda_12_still_wins_with_the_speed_warning(self):
        tk, why = setup.cuda_choice([120], "12", None, qwen4=True)
        self.assertEqual(tk, 12)
        self.assertIn("about 9 times slower", why)
        self.assertNotIn("about 9 times slower", setup.cuda_choice([120], "12", None, qwen4=False)[1])          # not for any other family

    def test_every_other_family_and_card_is_byte_identical(self):
        old_driver = setup.CUDA12_COMPAT_DRIVER + 5
        for kw in ({}, {"ling": True}):
            tk, why = setup.cuda_choice([120], None, old_driver, **kw)
            self.assertEqual(tk, 12)                                                                            # the old-driver fallback of every other model
            self.assertIn("older than CUDA 13 needs", why)
        self.assertEqual(setup.cuda_choice([89], None, old_driver, qwen4=True)[0], 12)                         # Ada with an old driver: the old fallback, as before
        self.assertEqual(setup.cuda_choice([70], None, None, qwen4=True)[0], 12)                              # Volta: CUDA 12 plain kernels
        self.assertEqual(setup.cuda_choice([86, 120], None, None, qwen4=True), (13, None))


class KvInstall(unittest.TestCase):
    """setup --kv for Qwen4: validated against qwen4_family.KV_CHOICES; both sources write `--kv X` (int8 by default: the engine's own default is fp16), a word that is not offered becomes the default with one note."""

    def test_a_strata_build_writes_int8_by_default_and_takes_the_listed_words(self):
        rc, w, says, _, _ = Install.run_install(Install())
        a = w["cfg"]["args"]
        self.assertEqual(a[a.index("--kv") + 1], "int8")
        for kv in ("q4_0", "k8v4", "fp16"):
            rc, w, says, _, _ = Install.run_install(Install(), kv=kv)
            a = w["cfg"]["args"]
            self.assertEqual(a[a.index("--kv") + 1], kv)
        rc, w, says, _, _ = Install.run_install(Install(), kv="k8v8")
        a = w["cfg"]["args"]
        self.assertEqual(a[a.index("--kv") + 1], "int8")
        self.assertTrue(any(s.startswith("warn") and "k8v8" in s for s in says), says)

    def test_the_gguf_build_defaults_to_int8_and_takes_the_listed_words(self):
        rc, w, says, _, _, _ = GgufBuild.run_install(GgufBuild())
        a = w["cfg"]["args"]
        self.assertEqual(a[a.index("--kv") + 1], "int8")
        for kv in ("q4_0", "k8v4", "fp16"):
            rc, w, says, _, _, _ = GgufBuild.run_install(GgufBuild(), kv=kv)
            a = w["cfg"]["args"]
            self.assertEqual(a[a.index("--kv") + 1], kv)
        rc, w, says, _, _, _ = GgufBuild.run_install(GgufBuild(), kv="k8v8")
        a = w["cfg"]["args"]
        self.assertEqual(a[a.index("--kv") + 1], "int8")
        self.assertTrue(any(s.startswith("warn") and "k8v8" in s for s in says), says)

    def test_the_catalog_row_lists_what_this_build_takes(self):
        s = M.Strata(HERE.parent)
        cards = [{"vendor": "nvidia", "vram_gb": 24.0, "arch": "86", "usable": True}]
        g = s.qwen4_fit_row("UD-Q4_K_XL", 64.0, cards)
        self.assertEqual((g["kv"], g["kv_default"], g["kv_choices"]), ("int8", "int8", ["int8", "fp16", "k8v4", "fp8", "q4_0"]))
        c = s.qwen4_fit_row("Compact", 64.0, cards)
        self.assertEqual((c["kv"], c["kv_default"], c["kv_choices"]), ("int8", "int8", ["int8", "fp16", "k8v4", "fp8", "q4_0"]))     # the .strata builds take every format since the kvfix (#50)
        self.assertEqual(s.qwen4_fit_row("UD-Q4_K_XL", 64.0, cards, kv="q4_0")["kv"], "q4_0")
        self.assertLess(s.qwen4_fit_row("UD-Q4_K_XL", 64.0, cards, ctx=262144, kv="q4_0")["placement"]["vram_gb"], s.qwen4_fit_row("UD-Q4_K_XL", 64.0, cards, ctx=262144, kv="fp16")["placement"]["vram_gb"])


class MtpChain(unittest.TestCase):
    """The GGUF build's drafter is built at install: fetch (pinned Qwen revision) -> pack q8_0 -> rt; any failing step is MTP off with one warning, never a failed install."""

    def test_a_failing_step_is_mtp_off_with_one_warning_and_the_install_goes_on(self):
        for step in ("mtp_fetch.py", "mtp_pack.py", "mtp_rt.py"):
            rc, w, says, ran, downloaded, root = GgufBuild.run_install(GgufBuild(), fail_steps=(step,))
            self.assertEqual(rc, 0, step)
            self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"], step)
            self.assertNotIn(qwen4_family.MTP_SPEC_CONFIG_KEY, w["cfg"], step)
            self.assertEqual(len([s for s in says if s.startswith("warn") and "MTP is off for this build" in s]), 1, (step, says))
            self.assertEqual(w["cfg"]["args"][w["cfg"]["args"].index("--spec") + 1], "2")              # the plain native-pack start

    def test_a_missing_tool_is_mtp_off_too(self):
        for gone in ("no_mtp_fetch", "no_mtp_pack", "no_mtp_rt"):
            rc, w, says, ran, _, _ = GgufBuild.run_install(GgufBuild(), tools=("split", "mtp", gone))
            self.assertEqual(rc, 0, gone)
            self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"], gone)

    def test_the_drafter_is_counted_as_the_runtime_not_the_sidecar_file(self):
        self.assertEqual(setup.qwen4_gguf_bytes("mtp"), qwen4_fit.GGUF_MTP_BYTES)
        self.assertEqual(qwen4_fit.GGUF_MTP_BYTES, 923 * 2 ** 20)
        self.assertNotIn(qwen4_family.GGUF_FILES["mtp"][0], qwen4_family.gguf_files_of(True))
        self.assertNotIn(qwen4_family.GGUF_FILES["mtp"][0], setup.qwen4_gguf_advise(24.0, 64.0)["files"])
        self.assertIn(qwen4_family.GGUF_FILES["mtp"][0], qwen4_family.gguf_files_of(True, mtp=True))      # the optional role is still defined
        with_mtp, without = setup.qwen4_gguf_download_gb(True, True), setup.qwen4_gguf_download_gb(True, False)
        self.assertAlmostEqual(with_mtp - without, qwen4_fit.GGUF_MTP_DOWNLOAD_BYTES / 1e9, places=3)      # the download is what the install FETCHES (the 1.717 GB of BF16 tensors REL measured), not the 0.92 GB runtime built from them and not the 1.95 GB Unsloth sidecar
        self.assertEqual(qwen4_fit.GGUF_MTP_DOWNLOAD_BYTES, 1_717_000_000)
        self.assertEqual(qwen4_fit.GGUF_MTP_FETCH_BYTES, qwen4_fit.GGUF_MTP_DOWNLOAD_BYTES)


class GgufRamAndSlots(unittest.TestCase):
    """UD-Q4_K_XL: about 64 GB of RAM is recommended (a warning below it), and the expert slots a card holds are said in words."""

    def test_the_ram_recommendation(self):
        self.assertEqual(qwen4_fit.GGUF_RAM_NEED_GIB, 64.0)
        low = setup.qwen4_gguf_advise(24.0, 32.0)
        self.assertTrue(any("about 64 GB of RAM" in w for w in low["warnings"]), low["warnings"])
        self.assertFalse(any("about 64 GB of RAM" in w for w in setup.qwen4_gguf_advise(24.0, 64.0)["warnings"]))
        self.assertFalse(any("about 64 GB of RAM" in w for w in setup.qwen4_gguf_advise(None, 16.0, unified=True)["warnings"]))     # a unified pool has its own rule

    def test_the_slots_by_card(self):
        for gib, n in ((32.0, 10240), (31.5, 5800), (16.0, 5800), (12.0, 3800), (10.0, 2700), (8.0, 1500)):
            self.assertEqual(qwen4_fit.gguf_expert_slots(gib), n, gib)
        self.assertIsNone(qwen4_fit.gguf_expert_slots(6.0))
        self.assertIsNone(qwen4_fit.gguf_expert_slots(None))
        self.assertTrue(any("about 3800 of the 10240 expert slots" in w for w in setup.qwen4_gguf_advise(12.0, 64.0)["warnings"]))
        row = M.Strata(HERE.parent).qwen4_fit_row("UD-Q4_K_XL", 64.0, [{"vendor": "nvidia", "vram_gb": 12.0, "arch": "86", "usable": True}])
        self.assertEqual((row["expert_slots"], row["expert_slots_total"]), (3800, 10240))


class OwnFiles(unittest.TestCase):
    """The person's own .strata (a fine-tune) goes through the same flow as the other families: `--gguf-dir FILE` with `--custom-label`, used where it is, never hash-checked."""

    def test_an_own_strata_is_used_as_it_is(self):
        with tempfile.TemporaryDirectory() as d:
            mine = Path(d) / "my-finetune.strata"
            mine.write_bytes(BLOB)
            rc, w, says, fetched, _root = Install.run_install(Install(), model="Compact", gguf_dir=str(mine), custom_label="My finetune")
            self.assertEqual(rc, 0)
            cfg = w["cfg"]
            self.assertEqual(Path(cfg["args"][cfg["args"].index("--model") + 1]), mine)                  # the engine reads the person's file, where it is
            self.assertNotIn("Qwen4-35B-A3B-Compact.strata", fetched)                                     # the published build is not downloaded in its place

    def test_the_custom_flow_knows_the_family(self):
        from strata_control import custom_models
        self.assertIn("qwen4-35b-a3b", custom_models.SUPPORTED_FAMILIES)


class VisionNeverBlocks(unittest.TestCase):
    """0.2.26 user bug: the app sends vision=yes (a saved or default setting) and a .strata tier whose engine reads no pictures here ended the install with "images are not available ... use vision=no".
    Owner rule: never block.  A request for pictures installs with pictures off, no error and no text, for every tier and every source."""

    def plan(self, model, vision, *, mac=False):
        import strata_mcp as M
        import io
        with tempfile.TemporaryDirectory() as d:
            s = M.Strata(Path(d), HERE.parent)
            t = M.Tools(s)
            hw = {"ram_gb": 64.0, "gpus": [{"index": 0, "name": "RX 7900 XTX", "vram_gb": 24.0, "usable": True, "vendor": "amd", "arch": "gfx1100"}]}          # AMD: the standalone host (one engine, owner 2026-12-14); on NVIDIA the tiers read pictures on the main route
            with mock.patch.object(s, "hardware", return_value=hw), mock.patch.object(s, "disk_free", return_value=500.0), mock.patch.object(M.sys, "platform", "darwin" if mac else M.sys.platform), \
                    contextlib.redirect_stdout(io.StringIO()):
                return t.install_plan("qwen4-35b-a3b", model, None, vision, None, None, None, None, None, None, None)

    def test_every_tier_and_source_installs_when_pictures_are_asked(self):
        from strata_control import qwen4_family
        for model in (*qwen4_family.BUILDS, *qwen4_family.GGUF_BUILDS):
            for vision in ("yes", "gpu", "cpu", "no", None):
                with self.subTest(model=model, vision=vision):
                    plan, args = self.plan(model, vision)
                    self.assertEqual(args[args.index("--model") + 1] if "--model" in args else model, model)
                    if model in qwen4_family.BUILDS and vision in ("yes", "gpu", "cpu"):
                        i = args.index("--vision") if "--vision" in args else -1
                        self.assertTrue(i < 0 or args[i + 1] in ("no", "none"), (model, vision, args))      # off on the standalone host (the engine reads no pictures yet), nothing said

    def test_the_old_error_is_gone(self):
        src = (HERE / "strata_mcp.py").read_text(encoding="utf-8")
        self.assertNotIn("use vision=no", src)
        self.assertNotIn("images are not available with", (HERE.parent / "setup.py").read_text(encoding="utf-8"))

    def test_a_mac_reads_pictures_on_every_tier(self):
        from strata_control import qwen4_family
        import strata_mcp as M
        with tempfile.TemporaryDirectory() as d, mock.patch.object(M.sys, "platform", "darwin"):
            s = M.Strata(Path(d), HERE.parent)
            for model in qwen4_family.BUILDS:
                row = s.qwen4_size("qwen4-35b-a3b", model)
                self.assertTrue(row["vision"], model)                                                       # the Mac engine reads pictures on all three tiers (tested): the install keeps them on


class StandaloneMtpSidecar(unittest.TestCase):
    """Explicit standalone MTP sidecar selection, packing, caching, refresh protection, validation, and precedence (#8644)."""

    def _run_gguf(self, *, tools=("split", "mtp", "qwen4_mtp_rt"), env=None, **kw):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_root = root / "src"
            (fake_root / "tools").mkdir(parents=True)
            if "split" in tools:
                (fake_root / qwen4_family.GGUF_SPLIT_TOOL).write_text("# fake", encoding="utf-8")
            if "qwen4_mtp_rt" in tools:
                (fake_root / qwen4_family.GGUF_MTP_FILE_TOOL).write_text("# fake", encoding="utf-8")
            for step in ("mtp_fetch", "mtp_pack", "mtp_rt"):
                if "mtp" in tools:
                    (fake_root / "tools" / f"{step}.py").write_text("# fake", encoding="utf-8")
            model = kw.pop("model", "UD-Q4_K_XL")
            seed = kw.pop("seed", ())
            written, says, ran, downloaded = {}, [], [], []
            gpu = {"index": 0, "name": "Test card", "vram_gb": kw.pop("vram_gb", 24.0), "count": 1, "arch": "86"}
            a = ns(model=model, context=65536, models_dir=str(root / "models"), rope_scaling=None, rope_scale=None, kv=None, resident_budget_gib=None, low_ram=None,
                   backend="cuda", gpu=None, host=None, api_key=None, browser=None, no_start=True, **kw)
            eng = root / "engine"
            eng.mkdir()
            (eng / setup.VEXE).write_bytes(b"vision")
            if "shards" in seed:
                folder0 = root / "models" / "qwen4-35b-a3b"
                folder0.mkdir(parents=True, exist_ok=True)
                files0 = qwen4_family.gguf_files(model)
                for r in ("shard1", "shard2"):
                    (folder0 / files0[r][0].rsplit("/", 1)[-1]).write_bytes(BLOB)

            def fake_download(url, dst, what=None, **k):
                downloaded.append(url)
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_bytes(BLOB)

            def fake_run(cmd, *x, **y):
                ran.append([str(c) for c in cmd])
                tool = Path(next(str(c) for c in cmd if str(c).endswith(".py"))).name
                out = Path(str(cmd[cmd.index("--out") + 1]))
                if tool == "qwen4_split_gguf.py":
                    out.write_bytes(b"trunk")
                elif tool == "iq_pack.py":
                    (out / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (out / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
                    (out / "native_experts.txt").write_text("x", encoding="utf-8")
                elif tool in ("qwen4_mtp_rt.py", "mtp_rt.py"):
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "dense.bin").write_bytes(b"rt")
                elif tool == "mtp_fetch.py":
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "mtp-manifest.json").write_text("{}", encoding="utf-8")
                elif tool == "mtp_pack.py":
                    out.write_bytes(b"packed")

            patches = dict(say=lambda *x, **y: says.append(" ".join(map(str, x))), ok=lambda t="": says.append("ok " + t), warn=lambda t="", *x: says.append("warn " + t), step=lambda *x: None,
                           pip_install=lambda *x, **y: None, runtime_packages=lambda: [], engine_step=lambda *x, **y: (None, eng, {"version": "9"}, [], gpu, "none"),
                           data_folder_for=lambda a: (root / "data", False), free_gb=lambda p: 1000.0, home=lambda: root, ROOT=fake_root, run=fake_run, download=fake_download,
                           write_setup_config=lambda path, cfg, *x, **y: written.update(path=path, cfg=cfg), write_run_script=lambda *x, **y: Path("run.sh"),
                           engine_exe=lambda e: "component:strata-q4-lite", run_tag=lambda a, family, fam, model: fam["tag"] + model.lower(),
                           hy4_pc=lambda g, r: (g.get("vram_gb"), float(r), False), explicit_args=lambda a: [], qwen4_backend=lambda *x, **y: "cuda",
                           refresh_draft_vocab=lambda rt, *x, **y: None)
            unpinned = {r: (v[0], None, None) for r, v in qwen4_family.gguf_files(model).items()}
            _kind = qwen4_family.gguf_ple_kind(model)
            ple_row = {_kind: qwen4_family.GGUF_PLE_SHARDS[_kind][:1] + (None, None) + qwen4_family.GGUF_PLE_SHARDS[_kind][3:]}
            quant_row = {"shard1": unpinned["shard1"]}
            env_patch = {"STRATA_SOURCE": "huggingface", **(env or {})}
            with mock.patch.multiple(setup, **patches), mock.patch.dict(os.environ, env_patch), \
                    mock.patch.dict(qwen4_family.GGUF_FILES, unpinned if model == qwen4_family.GGUF_BUILD else {k: v for k, v in unpinned.items() if k != "shard1"}), \
                    mock.patch.dict(qwen4_family.GGUF_QUANTS[model], quant_row), mock.patch.dict(qwen4_family.GGUF_PLE_SHARDS, ple_row), qwen4_switch(False):
                if not env or qwen4_family.MTP_SIDECAR_ENV not in env:
                    os.environ.pop(qwen4_family.MTP_SIDECAR_ENV, None)
                rc = setup.install_qwen4(a, "qwen4-35b-a3b", gpu, False, [], None, False, 8080, 64, None)
            return rc, written, says, ran, downloaded, root

    def test_cli_gguf_sidecar_packs_via_qwen4_mtp_rt_and_skips_bf16_and_deferral(self):
        with tempfile.TemporaryDirectory() as sd:
            sidecar = Path(sd) / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
            sidecar.write_bytes(b"GGUF\x03\x00\x00\x00payload")
            rc, w, says, ran, _, root = self._run_gguf(seed=("shards",), mtp_sidecar=str(sidecar))
            self.assertEqual(rc, 0)
            tools = [Path(c[1]).name for c in ran]
            self.assertEqual(tools, ["qwen4_split_gguf.py", "iq_pack.py", "qwen4_mtp_rt.py"])
            pack_cmd = ran[2]
            self.assertEqual(pack_cmd[pack_cmd.index("--gguf") + 1], str(sidecar))
            self.assertEqual(pack_cmd[pack_cmd.index("--experts") + 1], "native")
            want_rt = root / "models" / "qwen4-35b-a3b" / qwen4_family.GGUF_MTP_RT_SIDECAR
            self.assertEqual(w["cfg"][qwen4_family.MTP_CONFIG_KEY], str(want_rt))
            self.assertEqual(w["cfg"][qwen4_family.MTP_MODE_KEY], "auto")
            self.assertEqual(w["cfg"][qwen4_family.MTP_SIDECAR_CONFIG_KEY], str(sidecar))

    def test_safetensors_sidecar_packs_with_q8_0_experts(self):
        import struct
        with tempfile.TemporaryDirectory() as sd:
            sf = Path(sd) / "mtp-custom.safetensors"
            hdr = json.dumps({"mtp.fc_embedding.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode("utf-8")
            sf.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 4)
            rc, w, _, ran, _, _ = self._run_gguf(mtp_sidecar=str(sf))
            self.assertEqual(rc, 0)
            pack_cmd = next(c for c in ran if Path(c[1]).name == "qwen4_mtp_rt.py")
            self.assertEqual(pack_cmd[pack_cmd.index("--safetensors") + 1], str(sf))
            self.assertEqual(pack_cmd[pack_cmd.index("--experts") + 1], "q8_0")
            self.assertEqual(w["cfg"][qwen4_family.MTP_SIDECAR_CONFIG_KEY], str(sf))

    def test_prebuilt_rt_dir_used_directly_without_packing_or_mutation(self):
        with tempfile.TemporaryDirectory() as sd:
            rt = Path(sd) / "my-mtp-1207-rt"
            rt.mkdir()
            (rt / "dense.bin").write_bytes(b"prepacked")
            rc, w, _, ran, _, _ = self._run_gguf(mtp_sidecar=str(rt))
            self.assertEqual(rc, 0)
            tools = [Path(c[1]).name for c in ran]
            self.assertEqual(tools, ["qwen4_split_gguf.py", "iq_pack.py"])
            self.assertEqual(w["cfg"][qwen4_family.MTP_CONFIG_KEY], str(rt))
            self.assertEqual(w["cfg"][qwen4_family.MTP_SIDECAR_CONFIG_KEY], str(rt))
            self.assertEqual(sorted(p.name for p in rt.iterdir()), ["dense.bin"])

    def test_sidecar_repacks_when_swapped_and_skips_when_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prep = root / "prep"
            prep.mkdir()
            fake_root = root / "src"
            (fake_root / "tools").mkdir(parents=True)
            (fake_root / qwen4_family.GGUF_MTP_FILE_TOOL).write_text("# fake", encoding="utf-8")
            s1 = root / "mtp-1204.gguf"
            s2 = root / "mtp-1207.gguf"
            s1.write_bytes(b"GGUF\x03\x00\x00\x00v1")
            s2.write_bytes(b"GGUF\x03\x00\x00\x00v2")
            calls = []

            def fake_run(cmd, *x, **y):
                calls.append(cmd)
                out = Path(cmd[cmd.index("--out") + 1])
                out.mkdir(parents=True, exist_ok=True)
                (out / "dense.bin").write_bytes(b"rt")

            with mock.patch.multiple(setup, ROOT=fake_root, run=fake_run, say=lambda *x, **y: None, refresh_draft_vocab=lambda rt, *x, **y: None):
                rt1 = setup.qwen4_gguf_sidecar_mtp_rt(prep, s1, "gguf")
                rt1_again = setup.qwen4_gguf_sidecar_mtp_rt(prep, s1, "gguf")
                rt2 = setup.qwen4_gguf_sidecar_mtp_rt(prep, s2, "gguf")
            self.assertEqual(rt1, rt1_again)
            self.assertEqual(rt1, rt2)
            self.assertEqual(len(calls), 2)
            self.assertIn(str(s1), calls[0])
            self.assertIn(str(s2), calls[1])

    def test_precedence_off_beats_cli_beats_env_and_gguf_file_is_not_a_sidecar(self):
        with tempfile.TemporaryDirectory() as sd:
            d = Path(sd)
            rt_cli, rt_env, rt_own = d / "rt-cli", d / "rt-env", d / "rt-own"
            for r in (rt_cli, rt_env, rt_own):
                r.mkdir()
                (r / "dense.bin").write_bytes(b"rt")
            rc, w, _, ran, _, _ = self._run_gguf(mtp="off", mtp_sidecar=str(rt_cli), env={qwen4_family.MTP_SIDECAR_ENV: str(rt_env)})
            self.assertEqual(rc, 0)
            self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, w["cfg"])
            self.assertNotIn(qwen4_family.MTP_SIDECAR_CONFIG_KEY, w["cfg"])
            self.assertFalse(any("mtp" in Path(c[1]).name for c in ran))
            rc, w, _, _, _, _ = self._run_gguf(mtp_sidecar=str(rt_cli), env={qwen4_family.MTP_SIDECAR_ENV: str(rt_env)})
            self.assertEqual(w["cfg"][qwen4_family.MTP_CONFIG_KEY], str(rt_cli))
            rc, w, _, ran, _, _ = self._run_gguf(env={qwen4_family.MTP_SIDECAR_ENV: str(rt_env)})
            self.assertEqual(w["cfg"][qwen4_family.MTP_CONFIG_KEY], str(rt_env))
            self.assertFalse(any("mtp_fetch" in Path(c[1]).name for c in ran))
            own_dir = d / "own-model"
            own_dir.mkdir()
            (own_dir / qwen4_family.GGUF_FILES["shard1"][0]).write_bytes(BLOB)
            (own_dir / qwen4_family.GGUF_FILES["shard2"][0]).write_bytes(BLOB)
            (own_dir / qwen4_family.GGUF_FILES["mmproj"][0]).write_bytes(BLOB)
            own_gguf_mtp = d / "own-mtp.gguf"
            own_gguf_mtp.write_bytes(b"GGUF\x03\x00\x00\x00own")
            # the own-folder scan passes the MTP GGUF it found as --gguf-file mtp=PATH: not a choice of the person, so the pinned drafter stays
            rc, w, _, ran, _, _ = self._run_gguf(gguf_dir=str(own_dir), gguf_file=[f"mtp={own_gguf_mtp}"])
            self.assertEqual(rc, 0)
            self.assertFalse(any(Path(c[1]).name == "qwen4_mtp_rt.py" and str(own_gguf_mtp) in c for c in ran))
            self.assertNotIn(qwen4_family.MTP_SIDECAR_CONFIG_KEY, w["cfg"])
            self.assertNotEqual(w["cfg"].get(qwen4_family.MTP_CONFIG_KEY), str(own_gguf_mtp))
            # named on purpose with --mtp-sidecar, the same file is packed as the drafter
            rc, w, _, ran, _, _ = self._run_gguf(gguf_dir=str(own_dir), gguf_file=[f"mtp={own_gguf_mtp}"], mtp_sidecar=str(own_gguf_mtp))
            self.assertEqual(rc, 0)
            pack_cmd = next(c for c in ran if Path(c[1]).name == "qwen4_mtp_rt.py")
            self.assertEqual(pack_cmd[pack_cmd.index("--gguf") + 1], str(own_gguf_mtp))

    def test_invalid_sidecar_fails_before_download_and_cli_help_lists_flag(self):
        with tempfile.TemporaryDirectory() as sd:
            missing = Path(sd) / "no-such-mtp.gguf"
            with mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
                with self.assertRaises(SystemExit):
                    self._run_gguf(mtp_sidecar=str(missing))
            self.assertIn("does not exist", fail.call_args[0][0])
            bad_strata = Path(sd) / "wrong.strata"
            bad_strata.write_bytes(b"STRATA\x00\x01")
            with mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
                with self.assertRaises(SystemExit):
                    self._run_gguf(mtp_sidecar=str(bad_strata))
            self.assertIn("not a .strata file", fail.call_args[0][0])
        r = subprocess.run([sys.executable, str(HERE.parent / "setup.py"), "--family", "qwen4-35b-a3b", "--help"], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0)
        self.assertIn("--mtp-sidecar", r.stdout)

    def test_tier_sidecar_install(self):
        with tempfile.TemporaryDirectory() as sd:
            custom = Path(sd) / "custom.strata"
            custom.write_bytes(BLOB)
            missing = custom.with_name("missing.strata")
            for backend, main in (("cuda", True), ("cuda", False), ("metal", False)):
                with self.subTest(backend=backend, main=main), mock.patch.object(qwen4_family, "uses_main_converter", return_value=main), \
                        mock.patch.multiple(setup, free_gb=lambda _: 200, qwen4_tokenizer_raw=lambda *a: {}, qwen4_ensure_zstd=lambda: None, qwen4_metal_vision=lambda *a: False), \
                        mock.patch.object(setup, "qwen4_main_prepare", side_effect=lambda *a, **kw: dict(ok=True, mtp_ok=a[4] is not None, vision_ok=False)) as prepare, \
                        mock.patch.object(setup, "qwen4_metal_prepare", side_effect=lambda *a: a[4] is not None) as metal, \
                        mock.patch.object(setup, "qwen4_refresh_sidecar") as refresh:
                    def install(path, mode):
                        return Install().run_install(model="Balanced", backend=backend, mtp_sidecar=str(path), mtp=mode, vision="off")

                    with self.subTest(missing=True), self.assertRaises(SystemExit):
                        install(missing, "on")
                    _, written, _, fetched, _ = install(custom, "on")
                    self.assertNotIn(qwen4_family.MTP_FILE, fetched)
                    self.assertEqual(written["cfg"][qwen4_family.MTP_SIDECAR_CONFIG_KEY], str(custom))
                    if main or backend == "metal":
                        self.assertEqual((prepare if main else metal).call_args.args[4], custom)
                    else:
                        self.assertEqual(written["cfg"][qwen4_family.MTP_CONFIG_KEY], str(custom))
                    _, written, _, fetched, _ = install(missing, "off")
                    self.assertNotIn(qwen4_family.MTP_FILE, fetched)
                    self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, written["cfg"])
                    self.assertNotIn(qwen4_family.MTP_SIDECAR_CONFIG_KEY, written["cfg"])
                    if main or backend == "metal":
                        f = qwen4_family
                        previous = {f.MTP_CONFIG_KEY: "previous/rt", f.MTP_MODE_KEY: "on", f.MTP_SPEC_CONFIG_KEY: 2}
                        prepare.side_effect = metal.side_effect = None
                        prepare.return_value = dict(ok=True, mtp_ok=False, vision_ok=False)
                        metal.return_value = False
                        with mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail, self.assertRaises(SystemExit):
                            Install().run_install(model="Balanced", backend=backend, mtp_sidecar=str(custom), mtp="on", previous=previous)
                        self.assertIn(str(custom), fail.call_args.args[0])
                    refresh.assert_not_called()

    def test_metal_gguf_sidecar_failed_switch_preserves_cached_source(self):
        with tempfile.TemporaryDirectory() as sd, mock.patch.object(setup, "qwen4_ensure_zstd"), \
                mock.patch.object(setup, "qwen4_metal_tool", return_value="convert.py"):
            root = Path(sd)
            a, b = root / "a.strata", root / "b.strata"
            a.write_bytes(b"A")
            mdir = root / "mtp"
            gguf = mdir / qwen4_family.METAL_MTP_GGUF
            marker = mdir / qwen4_family.METAL_MTP_SOURCE_FILE

            def prepare(path):
                return setup.qwen4_gguf_metal_mtp(ns(), root, root, False, None, [], False, strata_override=path)

            def convert(cmd):
                src = Path(cmd[cmd.index("--strata") + 1])
                out = Path(cmd[cmd.index("--out") + 1])
                out.write_bytes(src.read_bytes())
                if src == b and out.stat().st_size:
                    raise OSError("failed after writing B")

            with mock.patch.object(setup, "run", side_effect=convert) as run:
                self.assertEqual(prepare(a), mdir / "rt")
                for data in (b"B", b""):
                    with self.subTest(data=data):
                        b.write_bytes(data)
                        with self.assertRaises(SystemExit):
                            prepare(b)
                        self.assertEqual(prepare(a), mdir / "rt")
                        self.assertEqual(gguf.read_bytes(), b"A")
                        self.assertEqual(marker.read_text(encoding="utf-8"), str(a.resolve()))
                        self.assertEqual(set(mdir.iterdir()), {gguf, marker, mdir / "rt"})
                self.assertEqual(run.call_count, 3)
                b.write_bytes(b"B")
                run.side_effect = lambda cmd: Path(cmd[cmd.index("--out") + 1]).write_bytes(b"B")
                with mock.patch.object(setup.atomic, "write_text", side_effect=OSError(errno.ENOSPC, "disk full")) as write:
                    with self.assertRaises(SystemExit):
                        prepare(b)
                    self.assertEqual(write.call_args.args[0].name, marker.name)
                self.assertEqual(gguf.read_bytes(), b"A")
                self.assertEqual(marker.read_bytes(), str(a.resolve()).encode())
                self.assertEqual(prepare(a), mdir / "rt")
                self.assertEqual(run.call_count, 4)

    def test_metal_gguf_keeps_inputs_and_unrelated_files_inside_mtp(self):
        with tempfile.TemporaryDirectory() as sd, mock.patch.object(setup, "qwen4_ensure_zstd"), \
             mock.patch.object(setup, "qwen4_metal_tool", return_value="convert.py"):
            root = Path(sd)
            mdir = root / "mtp"
            rt = mdir / "rt"
            rt.mkdir(parents=True)
            source = mdir / "my.strata"
            source.write_bytes(b"experts")
            (mdir / "notes").write_bytes(b"notes")
            (rt / "keep").write_bytes(b"keep")
            def convert(cmd):
                Path(cmd[cmd.index("--out") + 1]).write_bytes(b"gguf")
            # Fail publishing the marker after the GGUF replacement, not during conversion.
            gguf = mdir / qwen4_family.METAL_MTP_GGUF
            gguf.write_bytes(b"old")
            marker = mdir / qwen4_family.METAL_MTP_SOURCE_FILE
            marker.write_bytes(b"previous")
            replace = os.replace
            def fail_marker(src, dst):
                if Path(dst) == marker:
                    raise OSError(errno.ENOSPC, "disk full")
                replace(src, dst)
            with mock.patch.object(setup, "run", side_effect=convert), \
                 mock.patch.object(setup.os, "replace", side_effect=fail_marker):
                with self.assertRaises(SystemExit):
                    setup.qwen4_gguf_metal_mtp(ns(), root, root, False, None, [], False, strata_override=source)
            self.assertEqual(gguf.read_bytes(), b"old")
            self.assertEqual(marker.read_bytes(), b"previous")
            with mock.patch.object(setup, "run", side_effect=convert):
                self.assertEqual(setup.qwen4_gguf_metal_mtp(
                    ns(), root, root, False, None, [], False, strata_override=source), rt)
            marker = mdir / qwen4_family.METAL_MTP_SOURCE_FILE
            self.assertEqual(Path(marker.read_text()), source.resolve())
            self.assertEqual(source.read_bytes(), b"experts")
            self.assertEqual((mdir / "notes").read_bytes(), b"notes")
            self.assertEqual((rt / "keep").read_bytes(), b"keep")

    def test_metal_gguf_sidecar_conversion_failure(self):
        with tempfile.TemporaryDirectory() as sd, mock.patch.object(setup, "qwen4_ensure_zstd", side_effect=OSError("conversion failed")), \
                mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
            custom = Path(sd) / "custom.strata"
            custom.write_bytes(BLOB)
            with self.assertRaises(SystemExit):
                setup.qwen4_gguf_metal_mtp(ns(), Path(sd), Path(sd), False, None, [], False, strata_override=custom)
            self.assertIn(str(custom), fail.call_args.args[0])

    def test_tier_sidecar_lazy_main_does_not_substitute_default(self):
        f = qwen4_family
        with tempfile.TemporaryDirectory() as sd, mock.patch.dict(f.FILES, TINY), mock.patch.object(setup, "qwen4_main_prepare", return_value={"ok": False}) as prepare:
            root = Path(sd)
            model, ple = root / f.build_file("Compact"), root / "PLE.gguf"
            for path in (model, ple, root / f.MTP_FILE):
                path.write_bytes(BLOB)
            cfg = {"arch": f.ARCH, "model_name": f.model_key("Compact"), "args": ["--model", str(model), "--ple-gguf", str(ple)]}
            def convert(**choice):
                prepare.reset_mock()
                return setup.qwen4_main_prepare_if_needed({**cfg, **choice}, tok={}, env={f.QWEN4_ON_MAIN_ENV: "1"})

            convert()
            self.assertEqual(prepare.call_args.args[4], root / f.MTP_FILE)
            convert(mtp=False)
            self.assertIsNone(prepare.call_args.args[4])
            custom = root / "custom.strata"
            custom.write_bytes(BLOB)
            choice = {f.MTP_SIDECAR_CONFIG_KEY: str(custom), f.MTP_CONFIG_KEY: str(root / "previous" / "rt")}
            prepare.return_value = dict(ok=True, mtp_ok=True, vision_ok=False)
            converted = convert(**choice)
            self.assertEqual(prepare.call_args.args[4], custom)
            self.assertEqual(converted[f.MTP_CONFIG_KEY], str(f.main_paths(root, "Compact")["mtp_rt"]))
            self.assertEqual(converted[f.MTP_SIDECAR_CONFIG_KEY], str(custom))
            prepare.return_value["mtp_ok"] = False
            self.assertFalse(convert(mtp=False, **choice)["mtp"])
            self.assertIsNone(prepare.call_args.args[4])
            self.assertNotIn(f.MTP_CONFIG_KEY, convert())
            for result in (prepare.return_value, {"ok": False}, OSError("conversion failed")):
                with self.subTest(result=result), mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
                    prepare.side_effect = [result]
                    with self.assertRaises(SystemExit):
                        convert(**choice)
                    self.assertIn(str(custom), fail.call_args.args[0])
            custom.unlink()
            with self.assertRaises(SystemExit):
                convert(**choice)
            prepare.assert_not_called()

    def test_strata_build_accepts_explicit_sidecar_skips_refresh_and_clears_when_off(self):
        with tempfile.TemporaryDirectory() as sd:
            custom = Path(sd) / qwen4_family.MTP_FILE
            custom.write_bytes(BLOB)
            custom.with_name(qwen4_family.MTP_FILE + ".done").write_text(
                "sha256 " + qwen4_family.FILES_EARLIER[qwen4_family.MTP_FILE][0], encoding="utf-8"
            )
            with mock.patch.object(setup, "qwen4_refresh_sidecar", side_effect=AssertionError("must not refresh explicit sidecar")):
                rc, w, _, fetched, _ = Install.run_install(Install(), mtp_sidecar=str(custom))
            self.assertEqual(rc, 0)
            self.assertEqual(w["cfg"][qwen4_family.MTP_CONFIG_KEY], str(custom))
            self.assertEqual(w["cfg"][qwen4_family.MTP_SIDECAR_CONFIG_KEY], str(custom))
            self.assertNotIn(qwen4_family.MTP_FILE, fetched)
            # qwen4_off_cleaner drops qwen4_mtp_sidecar both on --mtp off and when returning to pinned default
            cfg = {"arch": qwen4_family.ARCH, qwen4_family.MTP_CONFIG_KEY: str(custom), qwen4_family.MTP_SIDECAR_CONFIG_KEY: str(custom)}
            setup.qwen4_off_cleaner(ns(mtp="off", loop=None), False, sidecar_used=False)(cfg)
            self.assertNotIn(qwen4_family.MTP_SIDECAR_CONFIG_KEY, cfg)
            cfg2 = {"arch": qwen4_family.ARCH, qwen4_family.MTP_CONFIG_KEY: str(custom), qwen4_family.MTP_SIDECAR_CONFIG_KEY: str(custom)}
            setup.qwen4_off_cleaner(ns(mtp=None, loop=None), False, sidecar_used=False)(cfg2)
            self.assertNotIn(qwen4_family.MTP_SIDECAR_CONFIG_KEY, cfg2)


class UnslothDualHashVerification(unittest.TestCase):
    """#8721: Unsloth 2026-12-07 (252c8a4e) shard 1 hashes are primary while 2026-12-04 (85a51187) hashes remain accepted without re-downloading."""

    def test_qwen4_gguf_fetch_accepts_both_252c8a4e_and_85a51187_and_rejects_corrupt(self):
        new_blob = b"GGUF" + b"N" * 60
        old_blob = b"GGUF" + b"O" * 60
        bad_blob = b"GGUF" + b"X" * 60
        new_sha = hashlib.sha256(new_blob).hexdigest()
        old_sha = hashlib.sha256(old_blob).hexdigest()
        name = qwen4_family.GGUF_QUANTS["UD-IQ4_XS"]["shard1"][0]
        patched_quant = dict(qwen4_family.GGUF_QUANTS["UD-IQ4_XS"], shard1=(name, len(new_blob), new_sha))
        with mock.patch.dict(qwen4_family.GGUF_QUANTS, {"UD-IQ4_XS": patched_quant}), \
                mock.patch.dict(qwen4_family.GGUF_FILES_EARLIER, {name: (old_sha,)}):
            for own in (False, True):
                for label, blob, expect_sha in (("new", new_blob, new_sha), ("old", old_blob, old_sha)):
                    with self.subTest(own=own, label=label), tempfile.TemporaryDirectory() as d:
                        folder = Path(d)
                        dst = folder / name
                        dst.write_bytes(blob)
                        said, warned = [], []
                        with mock.patch.object(setup, "say", said.append), mock.patch.object(setup, "ok", lambda *a: None), \
                                mock.patch.object(setup, "warn", warned.append), \
                                mock.patch.object(setup, "download", side_effect=AssertionError("must not re-download")):
                            got = setup.qwen4_gguf_fetch(ns(gguf_dir=str(folder) if own else None), "shard1", folder, own, "UD-IQ4_XS")
                        self.assertEqual(got, dst)
                        self.assertEqual(warned, [])
                        self.assertIn(f"sha256 {expect_sha}", setup.mark_text(dst) or "")
                        if label == "old":
                            self.assertTrue(any("2026-12-04" in s for s in said), said)
                            self.assertFalse(any("ISTA-DASLab" in s for s in said), said)
            with tempfile.TemporaryDirectory() as d:
                folder = Path(d)
                dst = folder / name
                dst.write_bytes(bad_blob)
                with mock.patch.object(setup, "say", lambda *a: None), mock.patch.object(setup, "ok", lambda *a: None), \
                        mock.patch.object(setup, "fail", side_effect=SystemExit(1)):
                    with self.assertRaises(SystemExit):
                        setup.qwen4_gguf_fetch(ns(gguf_dir=None), "shard1", folder, False, "UD-IQ4_XS")

    def test_verify_sha256_skips_repair_when_digest_matches_also(self):
        old_blob = b"GGUF" + b"M" * 60
        old_sha = hashlib.sha256(old_blob).hexdigest()
        new_sha = hashlib.sha256(b"GGUF" + b"H" * 60).hexdigest()
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            dst.write_bytes(old_blob)
            said = []
            repair = mock.Mock(side_effect=AssertionError("valid alternate hash must not trigger repair"))
            with mock.patch.object(setup, "say", said.append):
                setup.verify_sha256(dst, len(old_blob), new_sha, own=False, repair=repair, also=(old_sha,), also_note="  earlier Unsloth ok")
            repair.assert_not_called()
            self.assertIn("  earlier Unsloth ok", said)
            self.assertIn(f"sha256 {old_sha}", setup.mark_text(dst) or "")


if __name__ == "__main__":
    unittest.main()
