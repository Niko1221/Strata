"""The .strata v3 Compact and Balanced (owner, 2026-12-10): the Control pins v3, an installed v2 file stays a valid, runnable install that is offered the v3 update, and the update is safe.

Verifies:
1. The pins: Compact and Balanced are v3 under the same local names, the -v3 names are where they are fetched from, the v2 pins are kept, and Ultra, MTP, Vision, PLE and Loop are what they were.
2. A v2 install is never "wrong": the size / hash checks of setup, the scan, the file finders, the model state and the file lists accept it, nothing deletes it, nothing fetches v3 on its own.
3. tier_update / update_for_config say "update available: v3" for a v2 file (not for v3, not for the person's own files, not for another file of the same size) and nothing else.
4. apply_update: free disk first, a temporary download beside the old file, the swap, the conversion made again, the old file last; every failure leaves v2 and its conversion exactly as they were; a model that is
   loaded blocks it; an update that was killed half way is put back.
5. setup.qwen4_update_tier: the same through the real setup functions with a fake download; the main-route conversion is never used with another .strata.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

import setup  # noqa: E402
from strata_cli import tier_update_cmd  # noqa: E402
from strata_cli.launch import modelstate  # noqa: E402
from strata_control import model_scan, qwen4_family as F, qwen4_fit as FIT, qwen4_update as U  # noqa: E402

REAL_ENGINE_PLAN = U.engine_plan
_NO_ENGINE_STEP = mock.patch.object(U, "engine_plan", lambda cfg, components=None: None)


def setUpModule():
    _NO_ENGINE_STEP.start()           # the engine step reads this PC's own engine folders and the feed: only UpdateBringsTheEngine has one, with the fakes it names


def tearDownModule():
    _NO_ENGINE_STEP.stop()

COMPACT = "Qwen4-35B-A3B-Compact.strata"
BALANCED = "Qwen4-35B-A3B-Balanced.strata"
V2_BYTES = b"v2" * 500                         # 1000 bytes: the "v2 file" of the tests (the pins are patched to small sizes)
V3_BYTES = b"v3" * 800                         # 1600 bytes
V2_SHA = hashlib.sha256(V2_BYTES).hexdigest()
V3_SHA = hashlib.sha256(V3_BYTES).hexdigest()
SMALL_FILES = {COMPACT: (len(V3_BYTES), V3_SHA), BALANCED: (len(V3_BYTES) + 7, "b" * 64)}
SMALL_V2 = {COMPACT: (len(V2_BYTES), V2_SHA), BALANCED: (len(V2_BYTES) + 7, "a" * 64)}


def small_pins():
    return mock.patch.dict(F.FILES, SMALL_FILES), mock.patch.dict(F.FILES_V2, SMALL_V2)


class Pins(unittest.TestCase):
    def test_compact_and_balanced_are_v3_and_the_rest_is_as_it_was(self):
        self.assertEqual(F.FILES[COMPACT], (15_262_613_504, "8719b8a8062958b26345759020c6f72317ef1a1acd83df2387ca032cf226cbf7"))
        self.assertEqual(F.FILES[BALANCED], (24_869_666_816, "ee776ee9d5603d0c61d8242e536235c908ba99a582a9f1a7527a0044216a8044"))
        self.assertEqual(F.FILES["Qwen4-35B-A3B-Ultra.strata"], (28_078_309_376, "63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438"))
        self.assertEqual(F.FILES[F.MTP_FILE], (375_226_368, "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248"))
        self.assertEqual(F.FILES[F.VISION_FILE][1], "950cf1924f70cc7022d77a8608e2530441c877c4668095571392ded39f2005b0")
        self.assertEqual(F.FILES[F.PLE_FILES["Q4"]][1], "2d98fe1c307fa80497dfc5e10ac47afddee0154a210f420431fe51831cda2c60")
        self.assertEqual(F.FILES[F.PLE_FILES["Q8"]][1], "d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56")
        self.assertEqual(F.FILES[F.LOOP_FILE][1], "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2")
        self.assertEqual(F.FILES_EARLIER, {"Qwen4-35B-A3B-MTP.strata": ("a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2",)})      # the MTP refresh is untouched

    def test_the_v2_pins_are_kept_and_the_fit_sizes_follow_the_pins(self):
        self.assertEqual(F.FILES_V2[COMPACT], (11_489_329_152, "57bd0ebba1813cbbc0677803fe63ea35a09bb6131273da765a8a2dde979a4829"))
        self.assertEqual(F.FILES_V2[BALANCED], (22_636_199_936, "8f2ee55fe78b42653909e2d21caa8a120e7e9cf055b4af30506b2beca1340be7"))
        self.assertEqual(set(F.FILES_V2), {COMPACT, BALANCED})
        for build in ("Compact", "Balanced", "Ultra"):
            self.assertEqual(FIT.BUILD_BYTES[build], F.FILES[F.MODEL_FILES[build]][0], build)
        for build in ("Compact", "Balanced"):
            self.assertEqual(FIT.BUILD_BYTES_V2[build], F.FILES_V2[F.MODEL_FILES[build]][0], build)

    def test_remote_names_are_the_v3_names_and_v2_stays_where_it_is(self):
        self.assertEqual(F.REMOTE_NAMES[COMPACT], "Qwen4-35B-A3B-Compact-v3.strata")
        self.assertEqual(F.REMOTE_NAMES[BALANCED], "Qwen4-35B-A3B-Balanced-v3.strata")
        self.assertEqual(F.REMOTE_NAMES[F.MTP_FILE], "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata")
        src = {"kind": "http", "base": "https://example.invalid/r", "files": {}}
        self.assertEqual(F.urls_for(COMPACT, src), ["https://example.invalid/r/Qwen4-35B-A3B-Compact-v3.strata"])
        self.assertEqual(F.urls_for("Qwen4-35B-A3B-Ultra.strata", src), ["https://example.invalid/r/Qwen4-35B-A3B-Ultra.strata"])

    def test_generation_and_accepted_sizes(self):
        self.assertEqual(F.generation_of(COMPACT, 15_262_613_504), "v3")
        self.assertEqual(F.generation_of(COMPACT, 11_489_329_152), "v2")
        self.assertEqual(F.generation_of("Qwen4-35B-A3B-Ultra.strata", 28_078_309_376), "current")
        self.assertIsNone(F.generation_of(COMPACT, 123))
        self.assertTrue(F.size_matches(BALANCED, 22_636_199_936))
        self.assertFalse(F.size_matches("Qwen4-35B-A3B-Ultra.strata", 11_489_329_152))
        self.assertEqual(F.v2_mark_state(f"sha256 {F.FILES_V2[COMPACT][1]}"), "v2")
        self.assertEqual(F.v2_mark_state("2026-12-01 10:00"), "none")
        self.assertEqual(F.v2_mark_state("sha256 " + "0" * 64), "other")


class V2IsAValidInstall(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.folder = Path(self.td.name) / "qwen4-35b-a3b"
        self.folder.mkdir()
        self.patches = small_pins()
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.td.cleanup()

    def put_v2(self, name=COMPACT, mark=True):
        p = self.folder / name
        p.write_bytes(V2_BYTES)
        if mark:
            p.with_name(p.name + ".done").write_text(f"sha256 {V2_SHA}", encoding="utf-8")
        return p

    def test_setup_takes_the_v2_file_as_it_is_and_never_deletes_it(self):
        p = self.put_v2()
        args = SimpleNamespaceLike()
        self.assertTrue(setup.qwen4_have(args, p))
        setup.qwen4_verify(p, COMPACT, False)
        self.assertTrue(p.is_file())
        self.assertEqual(p.read_bytes(), V2_BYTES)
        with mock.patch.object(setup, "download", side_effect=AssertionError("v2 must never be fetched again")):
            self.assertEqual(setup.qwen4_fetch(args, COMPACT, self.folder, False), p)
        self.assertEqual(p.read_bytes(), V2_BYTES)
        self.assertFalse(p.with_name(p.name + ".bad").exists())

    def test_a_hand_copied_v2_file_without_a_mark_is_checked_against_the_v2_hash(self):
        p = self.put_v2(mark=False)
        self.assertTrue(setup.qwen4_have(SimpleNamespaceLike(), p))
        setup.qwen4_verify(p, COMPACT, False)
        self.assertTrue(p.is_file())
        self.assertIn(V2_SHA, p.with_name(p.name + ".done").read_text(encoding="utf-8"))

    def test_the_finders_and_the_scan_accept_v2(self):
        self.put_v2()
        self.assertEqual(F.find_file(COMPACT, None, [self.folder]), self.folder / COMPACT)
        self.assertIn(COMPACT, F.local_files(self.folder))
        self.assertEqual(F.size_in(self.folder, COMPACT), len(V2_BYTES))
        self.assertEqual(F.size_in(self.folder, BALANCED), SMALL_FILES[BALANCED][0])
        reg = model_scan.Registry(setup=SimpleNamespaceLike())
        pin, how = reg.match(COMPACT, len(V2_BYTES), "model")
        self.assertEqual((pin["name"], pin["sha"], pin.get("generation"), how), (COMPACT, V2_SHA, "v2", "name+size"))
        pin3, _ = reg.match(COMPACT, len(V3_BYTES), "model")
        self.assertEqual((pin3["sha"], pin3.get("generation")), (V3_SHA, None))

    def test_the_family_menu_and_the_model_check_call_v2_an_official_file(self):
        from strata_control import models
        self.assertTrue(models._official_strata("qwen4-35b-a3b", COMPACT, len(V2_BYTES)))
        self.assertTrue(models._official_strata("qwen4-35b-a3b", COMPACT, len(V3_BYTES)))
        self.assertFalse(models._official_strata("qwen4-35b-a3b", COMPACT, 123))

    def test_the_model_state_calls_v2_whole_and_offers_the_update(self):
        self.put_v2()
        cat = SimpleNamespaceLike(model_folder=lambda base, family, model: self.folder, data_dir=lambda: Path(self.td.name), installed_config=lambda tag: None, rows=lambda: [], tag_of=lambda *a, **k: "t")
        st = modelstate.assess(cat, "qwen4-35b-a3b", "Compact", data_dir=Path(self.td.name))
        weights = [p for p in st.parts if p.kind == "weights"]
        self.assertEqual(st.update["to"], "v3")
        self.assertEqual(st.update["from"], "v2")
        # the v2 file counts as on the disk: only the PLE table (not here in this test) is missing, never the model file itself
        self.assertLess(st.remaining_gb * 1e9, F.FILES[F.PLE_FILES["Q4"]][0] + F.FILES[F.PLE_FILES["Q8"]][0])
        self.assertTrue(weights)


class SimpleNamespaceLike:
    """A bare object: every attribute asked for that is not given is a no-op function returning None (the setup.qwen4_have / model_scan calls only read a few)."""
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None


class TierUpdateOffer(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.folder = Path(self.td.name) / "qwen4-35b-a3b"
        self.folder.mkdir()
        self.patches = small_pins()
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.td.cleanup()

    def v2(self, name=COMPACT, mark_text=None):
        p = self.folder / name
        p.write_bytes(V2_BYTES if name == COMPACT else b"x" * SMALL_V2[name][0])
        if mark_text is not None:
            p.with_name(p.name + ".done").write_text(mark_text, encoding="utf-8")
        return p

    def cfg(self, name="qwen4-35b-a3b-compact", **extra):
        build = F.build_of_model_name(name)
        return {"model_name": name, "exe": "component:strata-q4-lite/strata-q4-lite",
                "args": ["--model", str(self.folder / F.MODEL_FILES[build]), "--ple-gguf", str(self.folder / F.PLE_FILES["Q4"]), "--max-ctx", "131072"], **extra}

    def test_a_v2_file_is_offered_v3(self):
        self.v2(mark_text=f"sha256 {V2_SHA}")
        info = F.tier_update(self.folder, "Compact")
        self.assertEqual((info["from"], info["to"], info["old_bytes"], info["new_bytes"], info["sha256"]), ("v2", "v3", len(V2_BYTES), len(V3_BYTES), V3_SHA))
        self.assertEqual(U.update_for_config(self.cfg())["to"], "v3")
        self.assertIs(U.update_for_config(self.cfg())["converted"], False)

    def test_no_mark_still_offers_but_a_mark_of_another_file_does_not(self):
        self.v2()
        self.assertIsNotNone(F.tier_update(self.folder, "Compact"))
        self.v2(mark_text="sha256 " + "0" * 64)
        self.assertIsNone(F.tier_update(self.folder, "Compact"))

    def test_v3_a_partial_file_another_size_ultra_and_the_persons_own_files_are_not_offered(self):
        p = self.folder / COMPACT
        p.write_bytes(V3_BYTES)
        self.assertIsNone(F.tier_update(self.folder, "Compact"))                       # already v3
        p.write_bytes(V2_BYTES)
        p.with_name(p.name + ".part").write_bytes(b"x")
        self.assertIsNone(F.tier_update(self.folder, "Compact"))                       # a download is under way
        p.with_name(p.name + ".part").unlink()
        p.write_bytes(b"other size")
        self.assertIsNone(F.tier_update(self.folder, "Compact"))
        self.assertIsNone(F.tier_update(self.folder, "Ultra"))
        p.write_bytes(V2_BYTES)
        self.assertIsNone(U.update_for_config(self.cfg(own_gguf_dir=str(self.folder))))
        self.assertIsNone(U.update_for_config({"model_name": "qwen4-35b-a3b-ud-q4_k_xl", "args": []}))
        self.assertIsNone(U.update_for_config("not a config"))

    def test_a_main_route_config_is_found_through_the_ple_table_and_says_converted(self):
        self.v2(mark_text=f"sha256 {V2_SHA}")
        mp = F.main_paths(self.folder, "Compact")
        cfg = {"model_name": "qwen4-35b-a3b-compact", "exe": "component:strata-q4-lite", "args": F.main_engine_args(mp, self.folder / F.PLE_FILES["Q4"], ctx=131072, kv="int8", build="Compact", backend="cuda")}
        info = U.update_for_config(cfg)
        self.assertEqual(info["build"], "Compact")
        self.assertIs(info["converted"], True)

    def test_the_amd_line_only_where_v3_no_longer_fits_but_v2_did(self):
        self.assertIsNone(F.tier_update_hint("Compact", "cuda", 15.9))                  # NVIDIA: the main route is there for it
        self.assertIsNone(F.tier_update_hint("Compact", "hip", 48.0))                   # fits both
        self.assertIsNone(F.tier_update_hint("Compact", "hip", 8.0))                    # fits neither
        self.assertIsNone(F.tier_update_hint("Compact", "hip", 15.9))                   # 0.2.34: an AMD tier's update goes to the main route, where v3 is not slower
        with mock.patch.object(F, "uses_main_converter", return_value=False):          # a saved config still on strata-q4-lite (the q4-lite fit numbers)
            self.assertEqual(F.tier_update_hint("Compact", "hip", 15.9), "v3 may run slower on this PC.")
        self.assertIsNone(F.tier_update_hint("Ultra", "hip", 15.9))


def _config(folder: Path, build="Compact") -> dict:
    return {"model_name": F.model_key(build), "exe": "component:strata-q4-lite/strata-q4-lite",
            "args": ["--model", str(folder / F.MODEL_FILES[build]), "--ple-gguf", str(folder / F.PLE_FILES["Q4"]), "--max-ctx", "131072"]}


class ApplyUpdate(unittest.TestCase):
    """The order of the update and what each failure leaves, with a fake download and conversion."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.folder = Path(self.td.name) / "qwen4-35b-a3b"
        self.folder.mkdir()
        self.patches = small_pins()
        for p in self.patches:
            p.start()
        self.path = self.folder / COMPACT
        self.path.write_bytes(V2_BYTES)
        self.done = self.path.with_name(COMPACT + ".done")
        self.done.write_text(f"sha256 {V2_SHA}", encoding="utf-8")
        self.main = F.main_paths(self.folder, "Compact")["dir"]
        self.main.mkdir(parents=True)
        (self.main / "Compact.gguf").write_text("old conversion of v2", encoding="utf-8")
        self.log: list[str] = []

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.td.cleanup()

    def fetch_ok(self, new: Path):
        self.log.append("fetch")
        self.assertEqual(self.path.read_bytes(), V2_BYTES, "the old file is untouched while the new one downloads")
        new.parent.mkdir(parents=True, exist_ok=True)
        new.write_bytes(V3_BYTES)

    def mark_io(self):
        def read_mark(p):
            m = p.with_name(p.name + ".done")
            return m.read_text(encoding="utf-8") if m.is_file() else None

        def write_mark(p, text):
            m = p.with_name(p.name + ".done")
            if text is None:
                m.unlink(missing_ok=True)
            else:
                m.write_text(text, encoding="utf-8")
        return {"read_mark": read_mark, "write_mark": write_mark}

    def run_update(self, **kw):
        kw.setdefault("fetch", self.fetch_ok)
        kw.setdefault("running", lambda p: False)
        kw.setdefault("free_bytes", 10 ** 12)
        return U.apply_update(self.folder, "Compact", **self.mark_io(), **kw)

    def assert_v2_as_it_was(self):
        self.assertEqual(self.path.read_bytes(), V2_BYTES)
        self.assertEqual(self.done.read_text(encoding="utf-8"), f"sha256 {V2_SHA}")
        self.assertEqual((self.main / "Compact.gguf").read_text(encoding="utf-8"), "old conversion of v2")
        self.assertFalse(self.path.with_name(COMPACT + F.UPDATE_OLD_SUFFIX).exists())
        self.assertFalse(Path(str(self.main) + F.UPDATE_OLD_SUFFIX).exists())
        self.assertFalse(self.folder.joinpath(U.LOCK_NAME).exists())

    def test_the_whole_update_in_order(self):
        seen = {}

        def rebuild():
            seen["old_file_kept_beside"] = self.path.with_name(COMPACT + F.UPDATE_OLD_SUFFIX).read_bytes() == V2_BYTES
            seen["old_conversion_kept_beside"] = (Path(str(self.main) + F.UPDATE_OLD_SUFFIX) / "Compact.gguf").is_file()
            seen["new_file_in_place"] = self.path.read_bytes() == V3_BYTES
            seen["old_conversion_not_at_the_place"] = not self.main.exists()
            self.main.mkdir(parents=True)
            (self.main / "Compact.gguf").write_text("conversion of v3", encoding="utf-8")
            self.log.append("rebuild")
            return True

        res = self.run_update(rebuild=rebuild, rebuild_bytes=500, rebuild_wanted=True)
        self.assertEqual((res["updated"], res["rebuilt"], res["failed"], res["note"]), (True, True, False, ""))
        self.assertEqual(self.log, ["fetch", "rebuild"])
        self.assertTrue(all(seen.values()), seen)
        self.assertEqual(self.path.read_bytes(), V3_BYTES)
        self.assertEqual(self.done.read_text(encoding="utf-8"), f"sha256 {V3_SHA}")
        self.assertEqual((self.main / "Compact.gguf").read_text(encoding="utf-8"), "conversion of v3")          # never the old one
        self.assertFalse(self.path.with_name(COMPACT + F.UPDATE_OLD_SUFFIX).exists())                            # v2 deleted only now
        self.assertFalse(Path(str(self.main) + F.UPDATE_OLD_SUFFIX).exists())
        self.assertFalse((self.folder / U.STAGE_NAME).exists())
        self.assertFalse(self.folder.joinpath(U.LOCK_NAME).exists())
        self.assertIsNone(F.tier_update(self.folder, "Compact"))                                                 # nothing left to update

    def test_no_conversion_when_the_tier_runs_on_q4_lite(self):
        shutil_rm = __import__("shutil").rmtree
        shutil_rm(self.main)
        res = self.run_update(rebuild=lambda: self.fail("no conversion exists and none is wanted"), rebuild_wanted=False)
        self.assertTrue(res["updated"])
        self.assertFalse(res["rebuilt"])
        self.assertEqual(self.path.read_bytes(), V3_BYTES)

    def test_a_failed_download_leaves_v2_and_its_conversion_as_they_were(self):
        for failure in (OSError("no connection"), SystemExit("the file there is not the pinned one")):
            def fetch(new, failure=failure):
                new.parent.mkdir(parents=True, exist_ok=True)
                new.with_name(new.name + ".part").write_bytes(b"half")
                raise failure
            res = self.run_update(fetch=fetch)
            self.assertEqual((res["updated"], res["failed"]), (False, True), res)
            self.assertIn("nothing was changed", res["note"].lower())
            self.assert_v2_as_it_was()
            self.assertTrue((self.folder / U.STAGE_NAME / (COMPACT + ".part")).is_file(), "the partial download is kept to continue from")

    def test_a_download_that_is_not_the_pinned_size_is_not_swapped_in(self):
        def fetch(new):
            new.parent.mkdir(parents=True, exist_ok=True)
            new.write_bytes(b"short")
        res = self.run_update(fetch=fetch)
        self.assertEqual((res["updated"], res["failed"]), (False, True))
        self.assert_v2_as_it_was()

    def test_free_disk_is_checked_first_and_nothing_is_downloaded_without_room(self):
        res = self.run_update(fetch=lambda new: self.fail("no download without room"), free_bytes=len(V3_BYTES) + F.UPDATE_DISK_MARGIN_BYTES - 1)
        self.assertEqual((res["updated"], res["failed"], res["needed"]), (False, True, True))
        self.assertIn("free disk space", res["note"])
        self.assert_v2_as_it_was()
        self.assertFalse((self.folder / U.STAGE_NAME).exists())

    def test_what_is_already_downloaded_counts_against_the_need(self):
        stage = self.folder / U.STAGE_NAME
        stage.mkdir()
        (stage / (COMPACT + ".part")).write_bytes(b"p" * 1000)
        res = self.run_update(free_bytes=(len(V3_BYTES) - 1000) + F.UPDATE_DISK_MARGIN_BYTES)
        self.assertTrue(res["updated"], res)

    def test_the_conversion_needs_room_too_when_the_tier_runs_on_the_main_route(self):
        res = self.run_update(rebuild=lambda: True, rebuild_bytes=1000, rebuild_wanted=True, free_bytes=len(V3_BYTES) + F.UPDATE_DISK_MARGIN_BYTES + 999)
        self.assertEqual((res["updated"], res["failed"]), (False, True))
        self.assert_v2_as_it_was()

    def test_a_loaded_model_blocks_the_swap(self):
        res = self.run_update(fetch=lambda new: self.fail("a loaded model: nothing starts"), running=lambda p: True)
        self.assertEqual((res["updated"], res["failed"], res["needed"]), (False, False, True))
        self.assertIn("loaded", res["note"])
        self.assert_v2_as_it_was()

    def test_a_conversion_that_fails_puts_v2_and_its_conversion_back(self):
        def rebuild():
            self.main.mkdir(parents=True)
            (self.main / "half.bin").write_text("half made", encoding="utf-8")
            raise OSError("the converter stopped")
        res = self.run_update(rebuild=rebuild, rebuild_wanted=True)
        self.assertEqual((res["updated"], res["failed"]), (False, True))
        self.assertIn("nothing was changed", res["note"].lower())
        self.assert_v2_as_it_was()
        self.assertFalse((self.main / "half.bin").exists())
        self.assertEqual((self.folder / U.STAGE_NAME / COMPACT).read_bytes(), V3_BYTES, "the checked download is kept for the next try")
        # the next try takes the checked download beside the old file and goes on without fetching it again
        calls = []
        def fetch_again(new):
            calls.append(new.is_file())                         # the checked download is still there: a real fetch finds it "already downloaded"
        self.assertTrue(self.run_update(fetch=fetch_again, rebuild=lambda: (self.main.mkdir(parents=True, exist_ok=True), True)[1], rebuild_wanted=True)["updated"])
        self.assertEqual(calls, [True])

    def test_a_conversion_that_says_no_puts_v2_back(self):
        res = self.run_update(rebuild=lambda: False, rebuild_wanted=True)
        self.assertEqual((res["updated"], res["failed"]), (False, True))
        self.assert_v2_as_it_was()

    def test_a_swap_that_cannot_move_the_new_file_puts_v2_back(self):
        real = os.replace

        def replace(a, b):
            if Path(a).name == COMPACT and Path(a).parent.name == U.STAGE_NAME:
                raise OSError("the file is open")
            return real(a, b)
        with mock.patch.object(U.os, "replace", side_effect=replace):
            res = self.run_update(rebuild=lambda: True, rebuild_wanted=True)
        self.assertEqual((res["updated"], res["failed"]), (False, True))
        self.assert_v2_as_it_was()

    def test_an_update_that_was_killed_half_way_is_put_back(self):
        # the old file and the old conversion are aside, the new file is in place, nothing else happened
        os.replace(self.path, self.path.with_name(COMPACT + F.UPDATE_OLD_SUFFIX))
        os.replace(self.main, Path(str(self.main) + F.UPDATE_OLD_SUFFIX))
        self.path.write_bytes(V3_BYTES)
        self.main.mkdir(parents=True)
        (self.main / "half.bin").write_text("half", encoding="utf-8")
        self.assertTrue(U.recover(self.folder, "Compact"))
        self.assert_v2_as_it_was()
        self.assertFalse((self.main / "half.bin").exists())
        self.assertEqual((self.folder / U.STAGE_NAME / COMPACT).read_bytes(), V3_BYTES)
        # the same when the old file is aside and the new one was never moved in
        os.replace(self.path, self.path.with_name(COMPACT + F.UPDATE_OLD_SUFFIX))
        self.assertTrue(U.recover(self.folder, "Compact"))
        self.assertEqual(self.path.read_bytes(), V2_BYTES)
        self.assertFalse(U.recover(self.folder, "Compact"))                       # nothing more to put back

    def test_a_running_update_is_not_undone_and_a_second_one_waits(self):
        self.assertTrue(U.take_lock(self.folder))
        os.replace(self.path, self.path.with_name(COMPACT + F.UPDATE_OLD_SUFFIX))
        self.assertFalse(U.recover(self.folder, "Compact"), "the lock says an update is running")
        res = U.apply_update(self.folder, "Compact", fetch=lambda new: self.fail("one update at a time"), free_bytes=10 ** 12, running=lambda p: False)
        self.assertEqual((res["updated"], res["needed"]), (False, True))
        U.drop_lock(self.folder)
        self.assertTrue(U.recover(self.folder, "Compact"))
        self.assertEqual(self.path.read_bytes(), V2_BYTES)

    def test_a_dead_updates_lock_does_not_block(self):
        (self.folder / U.LOCK_NAME).write_text(json.dumps({"pid": 2 ** 22 + 12345, "at": 0}), encoding="utf-8")
        res = self.run_update()
        self.assertTrue(res["updated"], res)


class SetupUpdate(unittest.TestCase):
    """setup.qwen4_update_tier: the same through the real functions (fake download, fake conversion)."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.folder = Path(self.td.name) / "qwen4-35b-a3b"
        self.folder.mkdir()
        self.patches = small_pins()
        for p in self.patches:
            p.start()
        self.path = self.folder / COMPACT
        self.path.write_bytes(V2_BYTES)
        self.path.with_name(COMPACT + ".done").write_text(f"sha256 {V2_SHA}", encoding="utf-8")
        (self.folder / F.PLE_FILES["Q4"]).write_bytes(b"ple")
        self.cfg_path = Path(self.td.name) / "strata-qwen4-35b-a3b-compact.json"
        self.cfg_path.write_text(json.dumps(_config(self.folder)), encoding="utf-8")

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.td.cleanup()

    def fetch_ok(self, new: Path):
        new.parent.mkdir(parents=True, exist_ok=True)
        new.write_bytes(V3_BYTES)

    def test_the_update_on_q4_lite_swaps_the_file_and_writes_the_v3_mark(self):
        with mock.patch.object(F, "uses_main_converter", return_value=False):
            res = setup.qwen4_update_tier(self.cfg_path, fetch=self.fetch_ok, free_bytes=10 ** 12, running=lambda p: False)
        self.assertEqual((res["updated"], res["route_changed"]), (True, False), res)
        self.assertEqual(self.path.read_bytes(), V3_BYTES)
        self.assertEqual(self.path.with_name(COMPACT + ".done").read_text(encoding="utf-8"), f"sha256 {V3_SHA}")
        self.assertEqual(json.loads(self.cfg_path.read_text(encoding="utf-8")), _config(self.folder))          # the run config is as it was: same names, same route

    def test_legacy_backend_uses_hip_from_environment_or_saved_choice(self):
        from strata_control import engine_component as ec

        settings = Path(self.td.name) / "settings.json"
        settings.write_text(json.dumps({ec.SAVED_KEY: "hip"}), encoding="utf-8")
        for env in ({ec.ENV_BACKEND: "hip"}, {"STRATA_SETTINGS_FILE": str(settings)}):
            with self.subTest(env=env):
                self.path.write_bytes(V2_BYTES)
                self.path.with_name(COMPACT + ".done").write_text(f"sha256 {V2_SHA}", encoding="utf-8")
                with (mock.patch.object(ec, "gpu_makes_present", return_value={"hip", "cuda"}),
                      mock.patch.object(F, "engine_declares_for", return_value=True),
                      mock.patch.object(F, "route_ram_gib", return_value=64),
                      mock.patch.object(setup, "qwen4_main_prepare_if_needed") as rebuild):
                    result = setup.qwen4_update_tier(self.cfg_path, fetch=self.fetch_ok, free_bytes=10 ** 12,
                                                     running=lambda _: False, vram_gib=1, env=env)
                self.assertEqual((result["updated"], result["rebuilt"], result["route_changed"]), (True, False, False), result)
                rebuild.assert_not_called()
                self.assertEqual(self.path.read_bytes(), V3_BYTES)
                self.assertEqual(json.loads(self.cfg_path.read_text(encoding="utf-8")), _config(self.folder))

    def test_forced_main_rebuild_uses_the_same_hip_backend(self):
        from strata_control import engine_component as ec

        original = self.cfg_path.read_bytes()
        env = {ec.ENV_BACKEND: "hip", F.QWEN4_ON_MAIN_ENV: "1"}
        # Returning the exact input means the prepare step declined the rebuild.
        with mock.patch.object(setup, "qwen4_main_prepare_if_needed", side_effect=lambda cfg, **_: cfg) as rebuild:
            result = setup.qwen4_update_tier(self.cfg_path, fetch=self.fetch_ok, free_bytes=10 ** 12,
                                             running=lambda _: False, env=env)
        self.assertEqual(rebuild.call_args.args[0]["backend"], "hip")
        self.assertTrue(result["failed"], result)
        self.assertEqual(self.path.read_bytes(), V2_BYTES)
        self.assertEqual(self.cfg_path.read_bytes(), original)

    def test_explicit_backend_does_not_run_host_detection(self):
        cfg = {**_config(self.folder), "backend": "hip"}
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        with mock.patch.object(setup.engine_component, "detect_backend", side_effect=AssertionError("explicit backend")):
            result = setup.qwen4_update_tier(self.cfg_path, fetch=self.fetch_ok, free_bytes=10 ** 12,
                                             running=lambda _: False, env={setup.engine_component.ENV_BACKEND: "cuda"})
        self.assertTrue(result["updated"], result)
        self.assertFalse(result["route_changed"], result)
        self.assertEqual(json.loads(self.cfg_path.read_text(encoding="utf-8")), cfg)

    def test_invalid_detected_backend_fails_before_download(self):
        env = {setup.engine_component.ENV_BACKEND: "invalid"}
        with mock.patch.object(self, "fetch_ok") as fetch:
            result = setup.qwen4_update_tier(self.cfg_path, fetch=fetch, free_bytes=10 ** 12,
                                             running=lambda _: False, env=env)
        self.assertTrue(result["failed"], result)
        self.assertIn("STRATA_ENGINE_BACKEND", result["note"])
        fetch.assert_not_called()
        self.assertEqual(self.path.read_bytes(), V2_BYTES)

    def test_a_failed_download_is_a_result_and_v2_runs(self):
        def boom(new):
            raise SystemExit("cannot reach the server")
        res = setup.qwen4_update_tier(self.cfg_path, fetch=boom, free_bytes=10 ** 12, running=lambda p: False)
        self.assertEqual((res["updated"], res["failed"]), (False, True))
        self.assertEqual(self.path.read_bytes(), V2_BYTES)
        self.assertEqual(self.path.with_name(COMPACT + ".done").read_text(encoding="utf-8"), f"sha256 {V2_SHA}")
        self.assertEqual(json.loads(self.cfg_path.read_text(encoding="utf-8")), _config(self.folder))

    def test_a_tier_that_spills_goes_to_the_main_route_with_a_conversion_made_for_the_new_file(self):
        made = {}

        def prepare(cfg, **kw):
            made["file_then"] = (self.folder / COMPACT).read_bytes()
            made["rebuild"] = kw.get("rebuild")
            mp = F.main_paths(self.folder, "Compact")
            mp["dir"].mkdir(parents=True, exist_ok=True)
            mp["gguf"].write_text("conversion of v3", encoding="utf-8")
            return {**cfg, "exe": "component:strata-q4-lite", "args": F.main_engine_args(mp, self.folder / F.PLE_FILES["Q4"], ctx=131072, kv="int8", build="Compact", backend="cuda")}
        with mock.patch.object(F, "uses_main_converter", return_value=True), mock.patch.object(setup, "qwen4_main_prepare_if_needed", side_effect=prepare):
            res = setup.qwen4_update_tier(self.cfg_path, fetch=self.fetch_ok, free_bytes=10 ** 12, running=lambda p: False)
        self.assertEqual((res["updated"], res["rebuilt"], res["route_changed"]), (True, True, True), res)
        self.assertEqual(made, {"file_then": V3_BYTES, "rebuild": True})
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertTrue(F.is_main_converted_config(cfg))

    def test_the_main_rebuild_uses_the_raw_tokenizer_beside_the_runtime_copy(self):
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        runtime = self.folder.parent / "packs" / "compact" / "tokenizer"
        raw = runtime.with_name("tokenizer-hf")
        runtime.mkdir(parents=True)
        raw.mkdir()
        (runtime / "tokenizer.json").write_text("converted tokenizer", encoding="utf-8")
        cfg["tokenizer"] = str(runtime)
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        pins = {}
        expected = {}
        for name in F.TOKENIZER_FILES:
            data = name.encode("ascii")
            pins[name] = (len(data), hashlib.sha256(data).hexdigest())
            expected[name] = raw / name
            expected[name].write_bytes(data)

        outcome = {"ok": True, "mtp_ok": False, "vision_ok": False}
        with mock.patch.dict(F.TOKENIZER_FILES, pins), mock.patch.object(F, "uses_main_converter", return_value=True), mock.patch.object(setup, "qwen4_main_prepare", return_value=outcome) as prepare:
            res = setup.qwen4_update_tier(self.cfg_path, fetch=self.fetch_ok, free_bytes=10 ** 12, running=lambda p: False)
        self.assertEqual((res["updated"], res["rebuilt"], res["route_changed"]), (True, True, True), res)
        self.assertEqual(self.path.read_bytes(), V3_BYTES)
        prepare.assert_called_once()
        self.assertEqual(prepare.call_args.args[3], expected)
        self.assertTrue(F.is_main_converted_config(json.loads(self.cfg_path.read_text(encoding="utf-8"))))

    def test_a_conversion_that_fails_keeps_the_q4_lite_config_and_v2(self):
        with mock.patch.object(F, "uses_main_converter", return_value=True), mock.patch.object(setup, "qwen4_main_prepare_if_needed", side_effect=lambda cfg, **kw: cfg):
            res = setup.qwen4_update_tier(self.cfg_path, fetch=self.fetch_ok, free_bytes=10 ** 12, running=lambda p: False)
        self.assertEqual((res["updated"], res["failed"]), (False, True))
        self.assertEqual(self.path.read_bytes(), V2_BYTES)
        self.assertEqual(json.loads(self.cfg_path.read_text(encoding="utf-8")), _config(self.folder))

    def test_nothing_to_update_is_not_a_failure(self):
        self.path.write_bytes(V3_BYTES)
        res = setup.qwen4_update_tier(self.cfg_path, fetch=lambda new: self.fail("nothing to fetch"))
        self.assertEqual((res["needed"], res["updated"], res["failed"]), (False, False, False))


class UpdateOfARealControl0178Install(unittest.TestCase):
    """W1-1 (issue #9572): the v3 Update of an install made by Control 0.1.78 (the 0.2.29 app and Terminal) on an NVIDIA PC that moves to the main route failed with "could not be prepared for the new file".
    The layout below is what setup.py of v0.2.29 writes (qwen4_tokenizer_dir, setup.py:11634 of that tag): `<data>/models/qwen4-35b-a3b/` with the v2 files, `<data>/packs/<tag>/tokenizer/` the CONVERTED
    runtime copy (vocab.json, merges.txt, its own tokenizer.json and chat_template.jinja: other bytes than the published ones) and `<data>/packs/<tag>/tokenizer-hf/` the four files as published; the
    run config's `tokenizer` names the runtime folder; there is NO main-route conversion folder yet.  Only the pins are small; the files and the folders are the real shape."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.data = Path(self.td.name) / "Strata-data"
        self.folder = self.data / "models" / "qwen4-35b-a3b"
        self.folder.mkdir(parents=True)
        self.patches = small_pins()
        for p in self.patches:
            p.start()
        self.path = self.folder / COMPACT
        self.path.write_bytes(V2_BYTES)
        self.path.with_name(COMPACT + ".done").write_text(f"sha256 {V2_SHA}", encoding="utf-8")
        (self.folder / F.PLE_FILES["Q4"]).write_bytes(b"ple")
        packs = self.data / "packs" / F.model_key("Compact")
        self.runtime, self.raw = packs / "tokenizer", packs / "tokenizer-hf"
        self.runtime.mkdir(parents=True)
        self.raw.mkdir()
        for name, data in (("vocab.json", b"{}"), ("merges.txt", b"a b"), ("tokenizer.json", b"converted tokenizer.json"), (F.CHAT_TEMPLATE_FILE, b"converted template")):
            (self.runtime / name).write_bytes(data)
        self.pins, self.published = {}, {}
        for name in F.TOKENIZER_FILES:
            data = ("published " + name).encode("ascii")
            self.pins[name] = (len(data), hashlib.sha256(data).hexdigest())
            self.published[name] = data
            (self.raw / name).write_bytes(data)
        self.cfg = {**_config(self.folder), "tokenizer": str(self.runtime), "arch": "qwen4exp_q4_lite", "backend": "cuda"}
        self.cfg_path = Path(self.td.name) / "strata-qwen4-35b-a3b-compact.json"
        self.cfg_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        self.assertFalse(F.main_paths(self.folder, "Compact")["dir"].exists(), "no main-route conversion in a 0.2.29 install")

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.td.cleanup()

    def fetch_ok(self, new: Path):
        new.parent.mkdir(parents=True, exist_ok=True)
        new.write_bytes(V3_BYTES)

    def update(self):
        outcome = {"ok": True, "mtp_ok": False, "vision_ok": False}
        with mock.patch.dict(F.TOKENIZER_FILES, self.pins), mock.patch.object(F, "uses_main_converter", return_value=True), \
                mock.patch.object(setup, "qwen4_main_prepare", return_value=outcome) as prepare:
            res = setup.qwen4_update_tier(self.cfg_path, fetch=self.fetch_ok, free_bytes=10 ** 12, running=lambda p: False)
        return res, prepare

    def test_the_rebuild_finds_the_published_tokenizer_files_in_tokenizer_hf(self):
        res, prepare = self.update()
        self.assertEqual((res["updated"], res["rebuilt"], res["route_changed"], res["failed"]), (True, True, True, False), res)
        self.assertEqual(self.path.read_bytes(), V3_BYTES)
        prepare.assert_called_once()
        self.assertEqual(prepare.call_args.args[3], {name: self.raw / name for name in F.TOKENIZER_FILES})        # the four published files, not the converted copy
        self.assertTrue(F.is_main_converted_config(json.loads(self.cfg_path.read_text(encoding="utf-8"))))

    def test_a_missing_tokenizer_file_is_named_and_v2_keeps_running(self):
        (self.raw / "chat_template.jinja").unlink()
        (self.raw / "tokenizer.json").write_bytes(b"not the published bytes")              # a mismatched one counts as missing
        res, prepare = self.update()
        self.assertEqual((res["updated"], res["failed"]), (False, True), res)
        self.assertIn("chat_template.jinja", res["note"])
        self.assertIn("tokenizer.json", res["note"])
        self.assertNotIn("tokenizer_config.json", res["note"])
        prepare.assert_not_called()
        self.assertEqual(self.path.read_bytes(), V2_BYTES)                                  # v2 untouched
        self.assertEqual(self.path.with_name(COMPACT + ".done").read_text(encoding="utf-8"), f"sha256 {V2_SHA}")
        self.assertEqual(json.loads(self.cfg_path.read_text(encoding="utf-8")), self.cfg)    # the q4-lite config is as it was

    def test_no_tokenizer_hf_folder_at_all_names_every_file(self):
        import shutil
        shutil.rmtree(self.raw)
        res, _prepare = self.update()
        self.assertTrue(res["failed"], res)
        for name in F.TOKENIZER_FILES:
            self.assertIn(name, res["note"])
        self.assertEqual(self.path.read_bytes(), V2_BYTES)


class UpdateBringsTheEngine(unittest.TestCase):
    """W1-13 (owner: "Update brings the engine"): the person's Update of an install made by Control 0.1.78 (q4-lite 0.1.77, which does not declare strata_on_main) first installs the newer q4_lite engine from the
    feed, THEN judges the route of the v3 file with it, THEN downloads v3.  A failing engine download leaves the v2 file, the config and the old engine as they were; an engine that is good enough is not downloaded
    again.  Only what leaves the PC is faked (the engine download, the v3 download, the conversion); the plan, the order and the route rule are the real ones."""

    def setUp(self):
        UpdateOfARealControl0178Install.setUp(self)                         # the real 0.2.29 layout (the same fixture, not its tests)
        self.addCleanup(UpdateOfARealControl0178Install.tearDown, self)
        patch = mock.patch.object(U, "engine_plan", REAL_ENGINE_PLAN)         # (the rest of this file runs with no engine step: nothing here may reach the PC's own engine folders or the network)
        patch.start()
        self.addCleanup(patch.stop)
        self.log: list[str] = []
        self.engine = {"version": "0.1.77", "main": False}                  # what is installed: 0.2.29's q4-lite
        self.feed_pkg = mock.Mock(version="0.1.79", size=905_000_000)       # what the kept feed offers this PC (declares strata_on_main)
        patches = [
            mock.patch("strata_control.shape_engine.newest_version", lambda shape, components=None: self.engine["version"]),
            mock.patch("strata_control.shape_engine.planned_package", lambda shape, components=None, hardware=None: self.feed_pkg),
            mock.patch.object(F, "engine_declares", lambda flag, components=None: bool(self.engine["main"]) if flag == "strata_on_main" else False),
            mock.patch.object(F, "planned_features", lambda components=None, backend=None: {"strata_on_main"}),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    fetch_ok = UpdateOfARealControl0178Install.fetch_ok

    def route(self, *args, **kwargs):
        self.log.append("route")
        return bool(self.engine["main"])                                    # the main route needs an engine that declares strata_on_main

    def fetch_v3(self, new: Path):
        self.log.append("v3 download")
        self.fetch_ok(new)

    def refresh_ok(self, plan):
        self.log.append("engine")
        self.engine.update(version="0.1.79", main=True)
        return {"ok": True, "changed": True, "status": "updated", "version": "0.1.79", "note": ""}

    def run_update(self, refresh):
        outcome = {"ok": True, "mtp_ok": False, "vision_ok": False}

        def prepare(*a, **k):
            self.log.append("main conversion")
            return outcome
        with mock.patch.object(F, "uses_main_converter", self.route), mock.patch.object(setup, "qwen4_main_prepare", prepare), \
                mock.patch.dict(F.TOKENIZER_FILES, self.pins):
            return setup.qwen4_update_tier(self.cfg_path, fetch=self.fetch_v3, free_bytes=10 ** 12, running=lambda p: False, engine_refresh=refresh)

    def test_the_plan_names_the_old_engine_the_new_one_and_what_it_lacks(self):
        plan = U.engine_plan(self.cfg)
        self.assertEqual((plan["shape"], plan["from"], plan["to"], plan["bytes"], plan["lacks"]), ("q4_lite", "0.1.77", "0.1.79", 905_000_000, ["strata_on_main"]))
        self.assertEqual(tier_update_cmd.check(self.cfg_path)["engine"], plan)             # the app's card and the Terminal's question read it from the check
        self.engine.update(version="0.1.79", main=True)
        self.assertIsNone(U.engine_plan(self.cfg))                                           # good enough: no step
        self.assertIsNone(tier_update_cmd.check(self.cfg_path)["engine"])
        self.engine.update(version="0.1.79", main=False)
        self.assertEqual(U.engine_plan(self.cfg)["lacks"], ["strata_on_main"])               # as new as the feed's but without what the route needs: the step is still named
        self.assertIsNone(U.engine_plan({**self.cfg, "backend": "metal"}))                   # a Mac has no q4_lite engine step

    def test_the_engine_comes_first_then_the_route_is_judged_with_it_then_v3_then_the_main_route(self):
        res = self.run_update(self.refresh_ok)
        self.assertEqual((res["updated"], res["failed"], res["rebuilt"], res["route_changed"]), (True, False, True, True), res)
        self.assertEqual([x for x in self.log if x != "route"], ["engine", "v3 download", "main conversion"], self.log)
        self.assertEqual(self.log.index("engine"), self.log.index("route") + 1, "the route asked for the disk need before the engine step ...")
        self.assertEqual(self.log[self.log.index("engine") + 1], "route", "... and again right after it, with the new engine")
        self.assertEqual(self.path.read_bytes(), V3_BYTES)
        self.assertTrue(F.is_main_converted_config(json.loads(self.cfg_path.read_text(encoding="utf-8"))))

    def test_the_v3_file_comes_through_the_one_download_function_after_the_engine(self):
        """W1-12 + W1-13: the hosts of the v3 file (Hugging Face, modelscope.ai, modelscope.cn, by the Download source setting) are setup.qwen4_download's; the engine step still comes first."""
        calls = []

        def download(name, dest, label, **kw):
            self.log.append("v3 download")
            calls.append((name, Path(dest).name, kw.get("size"), kw.get("sha")))
            self.fetch_ok(Path(dest))
        outcome = {"ok": True, "mtp_ok": False, "vision_ok": False}
        with mock.patch.object(F, "uses_main_converter", self.route), mock.patch.object(setup, "qwen4_main_prepare", lambda *a, **k: outcome), \
                mock.patch.object(setup, "qwen4_download", download), mock.patch.dict(F.TOKENIZER_FILES, self.pins), mock.patch.object(setup, "verify_sha256", lambda *a, **k: None):
            res = setup.qwen4_update_tier(self.cfg_path, free_bytes=10 ** 12, running=lambda p: False, engine_refresh=self.refresh_ok)
        self.assertEqual((res["updated"], res["failed"]), (True, False), res)
        self.assertEqual([x for x in self.log if x != "route"], ["engine", "v3 download"], self.log)
        self.assertEqual(calls[0][0], COMPACT)
        self.assertEqual(calls[0][2:], F.FILES[COMPACT])

    def test_a_failing_engine_download_leaves_v2_the_config_and_the_old_engine_alone(self):
        def refuse(plan):
            self.log.append("engine")
            return {"ok": False, "changed": False, "status": "failed", "version": "0.1.77", "note": "The engine for Q4 Lite could not be downloaded: no connection"}
        before = self.cfg_path.read_text(encoding="utf-8")
        res = self.run_update(refuse)
        self.assertEqual((res["updated"], res["failed"], res.get("engine_failed")), (False, True, True), res)
        self.assertIn("no connection", res["note"])
        self.assertIn("The v3 update did not start", res["note"])
        self.assertEqual(self.log.count("v3 download"), 0, self.log)
        self.assertNotIn("main conversion", self.log)
        self.assertEqual(self.path.read_bytes(), V2_BYTES)
        self.assertEqual(self.path.with_name(COMPACT + ".done").read_text(encoding="utf-8"), f"sha256 {V2_SHA}")
        self.assertEqual(self.cfg_path.read_text(encoding="utf-8"), before)
        self.assertEqual(self.engine, {"version": "0.1.77", "main": False})                  # the old engine is as it was
        self.assertFalse((self.folder / "update-new").exists() or U.stage_dir(self.folder).exists())

    def test_an_engine_that_raises_is_the_same_failure(self):
        def boom(plan):
            raise OSError("disk full")
        res = self.run_update(boom)
        self.assertEqual((res["updated"], res["failed"], res.get("engine_failed")), (False, True, True), res)
        self.assertEqual(self.path.read_bytes(), V2_BYTES)

    def test_an_engine_that_is_good_enough_downloads_nothing(self):
        self.engine.update(version="0.1.79", main=True)
        res = self.run_update(lambda plan: self.log.append("engine") or {"ok": True})
        self.assertEqual((res["updated"], res["failed"]), (True, False), res)
        self.assertNotIn("engine", self.log)
        self.assertEqual(self.path.read_bytes(), V3_BYTES)

    def test_the_installed_model_row_of_the_app_carries_the_engine_step(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        import strata_mcp
        row = strata_mcp.Strata.tier_update_of(self.cfg)
        self.assertIsNotNone(row)
        self.assertEqual(row["engine"]["to"], "0.1.79")
        self.assertEqual(row["engine"]["bytes"], 905_000_000)
        self.engine.update(version="0.1.79", main=True)
        self.assertIsNone(strata_mcp.Strata.tier_update_of(self.cfg)["engine"])

    def test_the_terminal_says_the_size_includes_the_engine(self):
        from strata_cli.launch import screens
        row = mock.Mock(model="Compact")
        plain = screens.ModelScreen.update_words(None, row)
        with_engine = screens.ModelScreen.update_words(None, row, {"bytes": 905_000_000})
        self.assertIn("newer Qwen4 engine", with_engine)
        self.assertIn("0.9 GB", with_engine)
        self.assertNotIn("engine", plain)
        gb = F.FILES[F.MODEL_FILES["Compact"]][0] / 1e9
        self.assertTrue(with_engine.startswith(f"{gb + 0.905:.0f} GB"), with_engine)

    def test_the_progress_lines_name_the_engine_step_and_then_the_v3_download(self):
        lines = ["  " + setup.QWEN4_ENGINE_STEP_LINE, "  0.45 / 0.90 GB", "  Downloading the new file ...", "  4.00 / 8.00 GB", "UPDATE-RESULT {\"updated\": true}"]

        class Proc:
            stdout = iter(l + "\n" for l in lines)

            def wait(self):
                return 0
        events: list[dict] = []
        with mock.patch.object(tier_update_cmd.subprocess, "Popen", lambda *a, **k: Proc()):
            res = tier_update_cmd.run_update(self.cfg_path, events.append)
        self.assertTrue(res["updated"])
        progress = [(e["step"], e["done"], e["total"]) for e in events if e["event"] == "progress"]
        self.assertEqual(progress, [(tier_update_cmd.ENGINE_STEP, 450_000_000, 900_000_000), (tier_update_cmd.STEP, 4_000_000_000, 8_000_000_000)])
        self.assertIn("Qwen4 engine", tier_update_cmd.ENGINE_STEP)
        self.assertIn("v3", tier_update_cmd.ENGINE_STEP)


class ShapeEngineRefresh(unittest.TestCase):
    """shape_engine.refresh: the explicit engine step as a RESULT (ensure() hides an offline feed behind the installed engine)."""

    def run_refresh(self, **patches):
        from strata_control import shape_engine, feed as feedmod, updater, signing
        with tempfile.TemporaryDirectory() as td, mock.patch.object(signing, "load_trusted_keys", return_value={}), mock.patch.object(updater, "detect_hardware", return_value={"platform": "linux-x86_64"}), \
                mock.patch.object(shape_engine, "newest_version", return_value="0.1.77"):
            ctxmgr = mock.MagicMock()
            with mock.patch.object(updater, "update_lock", return_value=ctxmgr), mock.patch.object(updater, "State"):
                ctxmgr.__enter__.return_value = None
                if "open_feed" in patches:
                    mock.patch.object(updater, "open_feed", patches["open_feed"]).start()
                if "update_one" in patches:
                    mock.patch.object(shape_engine, "update_one", patches["update_one"]).start()
                try:
                    return shape_engine.refresh("q4_lite", "https://example.invalid/feed", components=Path(td), emit=lambda m: None), feedmod
                finally:
                    mock.patch.stopall()

    def test_an_unreadable_feed_is_a_failed_result_not_a_silent_old_engine(self):
        from strata_control import feed as feedmod

        def no_feed(ctx, state):
            raise feedmod.FeedError("no connection")
        got, _ = self.run_refresh(open_feed=no_feed)
        self.assertFalse(got["ok"])
        self.assertIn("no connection", got["note"])

    def test_a_current_engine_is_ok_and_unchanged(self):
        got, _ = self.run_refresh(open_feed=lambda ctx, state: object(), update_one=lambda ctx, feed, shape, **k: {"status": "current", "changed": False, "note": "up to date"})
        self.assertEqual((got["ok"], got["changed"], got["status"]), (True, False, "current"))

    def test_a_refused_package_is_a_failed_result_with_the_reason(self):
        from strata_control import updater

        def refused(ctx, feed, shape, **k):
            exc = updater.UpdateError("package refused", 6)
            exc.refused_why = "it did not start"
            raise exc
        got, _ = self.run_refresh(open_feed=lambda ctx, state: object(), update_one=refused)
        self.assertFalse(got["ok"])
        self.assertIn("it did not start", got["note"])


class MainConversionIsNeverUsedWithAnotherStrata(unittest.TestCase):
    def test_the_conversion_is_current_only_for_the_file_it_was_made_from(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            strata, ple, gguf = d / "t.strata", d / "ple.gguf", d / "Compact.gguf"
            strata.write_bytes(b"A" * 5000)
            ple.write_bytes(b"p")
            gguf.write_bytes(b"conversion")
            now = os.stat(strata).st_mtime
            os.utime(gguf, (now + 10, now + 10))
            os.utime(ple, (now, now))
            from strata_control import prepared_files
            prepared_files.stamp(gguf, "qwen4_main_gguf", version=1, source=prepared_files.source_identity(strata))
            self.assertTrue(setup.qwen4_main_gguf_current(gguf, strata, ple))
            strata.write_bytes(b"B" * 5000)                                          # another file of the same size, an older time than the conversion: the file times say "fresh"
            os.utime(strata, (now - 100, now - 100))
            self.assertFalse(setup.qwen4_main_gguf_current(gguf, strata, ple))
            strata.write_bytes(b"A" * 5000)
            os.utime(strata, (now - 100, now - 100))
            self.assertTrue(setup.qwen4_main_gguf_current(gguf, strata, ple))


class CliAndCatalog(unittest.TestCase):
    def test_the_command_checks_and_updates_through_the_same_functions(self):
        import argparse
        ap = argparse.ArgumentParser()
        sp = ap.add_subparsers(dest="models_command")
        tier_update_cmd.add_parser(sp)
        a = ap.parse_args(["update", "--config", "x.json", "--check", "--output", "json"])
        self.assertEqual((a.models_command, a.config, a.check, a.output), ("update", "x.json", True, "json"))
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(F.FILES, SMALL_FILES), mock.patch.dict(F.FILES_V2, SMALL_V2):
            folder = Path(td) / "qwen4-35b-a3b"
            folder.mkdir()
            (folder / COMPACT).write_bytes(V2_BYTES)
            cfg = Path(td) / "strata-qwen4-35b-a3b-compact.json"
            cfg.write_text(json.dumps(_config(folder)), encoding="utf-8")
            self.assertEqual(tier_update_cmd.check(cfg)["to"], "v3")
            out = []
            with mock.patch("builtins.print", side_effect=lambda *x, **k: out.append(x[0])):
                self.assertEqual(tier_update_cmd.run(a.__class__(**{**vars(a), "config": str(cfg)})), 0)
            payload = json.loads(out[-1])
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["update"]["from"], "v2")
            (folder / COMPACT).write_bytes(V3_BYTES)
            self.assertIsNone(tier_update_cmd.check(cfg))

    def test_the_run_function_relays_the_progress_and_the_result_of_setup(self):
        lines = ["  Downloading the new file ...", "x.strata: 1.00 / 4.00 GB (25%)", f"{setup.UPDATE_RESULT_PREFIX}" + json.dumps({"updated": True, "needed": True, "failed": False, "rebuilt": False, "route_changed": False, "note": ""})]

        class Proc:
            stdout = iter(l + "\n" for l in lines)

            def wait(self):
                return 0
        events = []
        with mock.patch.object(tier_update_cmd.subprocess, "Popen", return_value=Proc()):
            res = tier_update_cmd.run_update(Path("cfg.json"), events.append)
        self.assertTrue(res["updated"])
        self.assertEqual(events[0], {"event": "line", "text": "Downloading the new file ..."})
        self.assertEqual((events[1]["event"], events[1]["done"], events[1]["total"]), ("progress", 10 ** 9, 4 * 10 ** 9))

    def test_a_run_that_prints_no_result_is_a_failure_that_keeps_v2(self):
        class Proc:
            stdout = iter(["Traceback ...\n"])

            def wait(self):
                return 1
        with mock.patch.object(tier_update_cmd.subprocess, "Popen", return_value=Proc()):
            res = tier_update_cmd.run_update(Path("cfg.json"))
        self.assertEqual((res["updated"], res["failed"]), (False, True))
        self.assertIn("nothing was changed", res["note"].lower())


if __name__ == "__main__":
    unittest.main()
