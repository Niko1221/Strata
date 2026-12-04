"""Qwen4-35B-A3B's family data and fit rule (strata_control/qwen4_family.py, qwen4_fit.py): the pinned files, the unreleased source list, the build rule by video memory, the PLE table
choice, and the engine-pick table (RTX 10 to 50, V100, RDNA 2 / 3 / 4, Metal)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import qwen4_family as F
from strata_control import qwen4_fit as T

#: the owner's SHA256SUMS.txt of 2026-12-04 (the files at the model folder), as the brief lists them
SUMS = {
    "Qwen4-35B-A3B-Ultra.strata": (28_078_309_376, "63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438"),
    "Qwen4-35B-A3B-Balanced.strata": (22_636_199_936, "8f2ee55fe78b42653909e2d21caa8a120e7e9cf055b4af30506b2beca1340be7"),
    "Qwen4-35B-A3B-Compact.strata": (11_489_329_152, "57bd0ebba1813cbbc0677803fe63ea35a09bb6131273da765a8a2dde979a4829"),
    "Qwen4-35B-A3B-MTP.strata": (375_226_368, "a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2"),
    "Qwen4-35B-A3B-Vision.strata": (893_190_144, "950cf1924f70cc7022d77a8608e2530441c877c4668095571392ded39f2005b0"),
    "Qwen4-35B-A3B-Loop.safetensors": (147_355_424, "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2"),
    "Qwen4-35B-A3B-PLE-Q8_0.gguf": (21_760_423_792, "d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56"),
    "Qwen4-35B-A3B-PLE-Q4.gguf": (11_520_226_288, "2d98fe1c307fa80497dfc5e10ac47afddee0154a210f420431fe51831cda2c60"),
}


class Files(unittest.TestCase):
    def test_every_file_is_pinned_by_size_and_sha256(self):
        self.assertEqual(dict(F.FILES), SUMS)
        for name, (size, sha) in F.FILES.items():
            self.assertEqual(F.size_of(name), size)
            self.assertEqual(F.sha256_of(name), sha)
            self.assertEqual(len(sha), 64)

    def test_the_fit_module_uses_the_same_sizes(self):
        for build, name in F.MODEL_FILES.items():
            self.assertEqual(T.BUILD_BYTES[build], F.FILES[name][0])
        self.assertEqual(T.PLE_BYTES["Q4"], F.FILES[F.PLE_FILES["Q4"]][0])
        self.assertEqual(T.PLE_BYTES["Q8"], F.FILES[F.PLE_FILES["Q8"]][0])
        self.assertEqual((T.MTP_BYTES, T.VISION_BYTES, T.LOOP_BYTES), (375_226_368, 893_190_144, 147_355_424))

    def test_the_family_names(self):
        self.assertEqual(F.FAMILY, "qwen4-35b-a3b")
        self.assertEqual(F.TITLE, "Qwen Qwen4-35B-A3B")
        self.assertEqual((F.SHAPE, F.COMPONENT), ("q4_lite", "strata-q4-lite"))
        self.assertEqual(F.BUILDS, ("Compact", "Balanced", "Ultra"))
        self.assertEqual(F.model_key("Ultra"), "qwen4-35b-a3b-ultra")
        self.assertEqual(F.build_of_model_name("qwen4-35b-a3b-balanced"), "Balanced")
        self.assertEqual(F.build_of_model_name("qwen4-35b-a3b"), "Compact")
        self.assertIsNone(F.build_of_model_name("ling-3.2-air-sq-96"))
        self.assertEqual(F.build_of_file("C:/m/Qwen4-35B-A3B-Ultra.strata"), "Ultra")
        self.assertIsNone(F.build_of_file("Qwen4-35B-A3B-MTP.strata"))
        self.assertTrue(F.is_qwen4_model_path("/x/Qwen4-35B-A3B-PLE-Q4.gguf"))
        self.assertFalse(F.is_qwen4_model_path("/x/Ling-3.2-Air-SQ-96.strata"))

    def test_the_download_set(self):
        self.assertEqual(F.files_of("Balanced"), ["Qwen4-35B-A3B-Balanced.strata", "Qwen4-35B-A3B-PLE-Q4.gguf", F.VISION_FILE, F.MTP_FILE])
        self.assertNotIn(F.LOOP_FILE, F.files_of("Compact"))                 # Loop is off by default: its file is not in the set
        self.assertIn(F.LOOP_FILE, F.files_of("Compact", loop=True))
        self.assertEqual(F.files_of("Ultra", vision=False, mtp=False, ple="Q8"), ["Qwen4-35B-A3B-Ultra.strata", "Qwen4-35B-A3B-PLE-Q8_0.gguf"])
        with self.assertRaises(KeyError):
            F.files_of("Giant")

    def test_local_files_are_taken_at_their_pinned_size_only(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(F.FILES, {F.MTP_FILE: (5, F.FILES[F.MTP_FILE][1])}):
            (Path(td) / F.MTP_FILE).write_bytes(b"12345")
            (Path(td) / F.VISION_FILE).write_bytes(b"short")
            self.assertEqual(set(F.local_files(td)), {F.MTP_FILE})
            self.assertEqual(F.find_mtp(Path(td) / "Qwen4-35B-A3B-Compact.strata"), Path(td) / F.MTP_FILE)
            self.assertIsNone(F.find_vision(Path(td) / "Qwen4-35B-A3B-Compact.strata"))


class Sources(unittest.TestCase):
    def test_the_shipped_list_is_the_private_hugging_face_repo_and_not_released(self):
        data = json.loads(F.SOURCES_FILE.read_text(encoding="utf-8"))
        self.assertIs(data["released"], False)
        self.assertEqual([s["base"] for s in data["sources"]], ["https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main"])
        for s in data["sources"]:                                                   # never the internal bucket
            self.assertTrue(s["base"].startswith("https://huggingface.co/"))
            self.assertNotIn("r2", s["base"].lower().replace("strata-engine", ""))
        self.assertFalse(F.released())

    def test_unreleased_means_no_shipped_source_and_no_listing(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(F.sources(env={}, cfg={}), [])
            self.assertFalse(F.offered(td, env={}, cfg={}))

    def test_released_true_uses_the_shipped_list(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s.json"
            p.write_text(json.dumps({"released": True, "sources": [{"kind": "http", "base": "https://example.invalid/m"}]}), encoding="utf-8")
            got = F.sources(env={}, cfg={}, shipped=p)
            self.assertEqual(got[0]["base"], "https://example.invalid/m")
            self.assertTrue(F.released(p))
            self.assertEqual(F.urls_for("Qwen4-35B-A3B-Compact.strata", got[0]), ["https://example.invalid/m/Qwen4-35B-A3B-Compact.strata"])

    def test_a_source_set_by_hand_the_show_switch_or_a_file_list_the_family(self):
        self.assertTrue(F.offered(None, env={F.SOURCE_ENV: "https://example.invalid/x"}, cfg={}))
        self.assertTrue(F.offered(None, env={F.SHOW_ENV: "1"}, cfg={}))
        self.assertTrue(F.offered(None, env={}, cfg={"qwen4_source": "https://example.invalid/y"}))
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(F.FILES, {"Qwen4-35B-A3B-Compact.strata": (3, "0" * 64)}):
            self.assertFalse(F.offered(td, env={}, cfg={}))
            (Path(td) / "Qwen4-35B-A3B-Compact.strata").write_bytes(b"abc")
            self.assertTrue(F.offered(td, env={}, cfg={}))


class Efforts(unittest.TestCase):
    def test_the_words(self):
        self.assertEqual(F.EFFORTS, ("off", "low", "high", "xhigh"))
        self.assertEqual(F.DEFAULT_EFFORT, "high")
        self.assertEqual([F.effort_of(w) for w in ("Off", "LOW", "x-high", "extra high", "on", "off", "none")], ["off", "low", "xhigh", "xhigh", "high", "off", "off"])
        self.assertIsNone(F.effort_of("medium"))
        self.assertIsNone(F.effort_of(None))


class Rule(unittest.TestCase):
    def test_the_build_follows_the_video_memory(self):
        self.assertEqual([T.build_for_vram(v) for v in (None, 8, 12, 16, 21.9, 24, 29.9, 32, 48)], ["Compact", "Compact", "Compact", "Compact", "Compact", "Balanced", "Balanced", "Ultra", "Ultra"])
        self.assertEqual(T.VRAM_BUILDS, {"Compact": 0.0, "Balanced": 22.0, "Ultra": 30.0})           # the one table

    def test_a_card_reports_a_little_under_its_name(self):
        self.assertEqual(T.build_for_vram(23.99), "Balanced")         # a 24 GB card
        self.assertEqual(T.build_for_vram(31.8), "Ultra")             # a 32 GB card

    def test_the_ple_table_is_q4_unless_the_ram_holds_q8(self):
        self.assertEqual(T.recommend(12, 32)["ple"], "Q4")
        self.assertEqual(T.recommend(16, 64)["ple"], "Q8")
        self.assertEqual(T.recommend(24, 24)["ple"], "Q4")
        self.assertEqual(T.recommend(32, 128), {"build": "Ultra", "ple": "Q8"})

    def test_a_unified_pool_takes_the_biggest_build_that_fits(self):
        self.assertEqual(T.recommend(24, 24, unified=True)["build"], "Compact")
        self.assertEqual(T.recommend(48, 48, unified=True)["build"], "Balanced")
        self.assertEqual(T.recommend(128, 128, unified=True), {"build": "Ultra", "ple": "Q8"})

    def test_advise_names_files_download_and_warnings(self):
        a = T.advise(24, 64, disk_free_gb=200)
        self.assertEqual((a["build"], a["ple"]), ("Balanced", "Q8"))
        self.assertEqual(a["files"][0], "Qwen4-35B-A3B-Balanced.strata")
        self.assertNotIn("Qwen4-35B-A3B-Loop.safetensors", a["files"])
        self.assertEqual(a["warnings"], [])
        self.assertIn("Qwen4-35B-A3B-Loop.safetensors", T.advise(24, 64, loop=True)["files"])
        self.assertGreater(T.advise(24, 64, loop=True)["download_gb"], a["download_gb"])
        low = T.advise(24, 16)
        self.assertEqual(low["mode"], "short")
        self.assertTrue(low["warnings"])
        small_disk = T.advise(24, 64, disk_free_gb=10)
        self.assertTrue(any("free" in w for w in small_disk["warnings"]))

    def test_the_persons_build_wins_and_a_too_big_one_is_a_warning_not_a_refusal(self):
        a = T.advise(12, 64, build="Ultra")
        self.assertEqual(a["build"], "Ultra")
        self.assertTrue(any("bigger than" in w for w in a["warnings"]))

    def test_loop_counts_only_when_on(self):
        self.assertAlmostEqual(T.disk_gb("Compact", "Q4", True, True, False) + T.LOOP_BYTES / 1e9, T.disk_gb("Compact", "Q4", True, True, True), places=6)
        self.assertGreater(T.vram_need_gib("Compact", loop=True), T.vram_need_gib("Compact"))


class EnginePick(unittest.TestCase):
    """The table covers RTX 10 to 50, the V100 and RDNA 2 / 3 / 4 (and the Mac); Strix Halo and Intel are not offered."""

    def test_nvidia_classes_and_their_toolkit(self):
        want = {61: ("gtx10", 12), 60: ("gtx10", 12), 70: ("v100", 12), 75: ("rtx16_20", 13), 86: ("rtx30", 13), 89: ("rtx40", 13), 120: ("rtx50", 13)}
        for cc, (key, cuda) in want.items():
            row = T.engine_pick("cuda", cc)
            self.assertEqual((row["key"], row["cuda"], row["supported"]), (key, cuda, True), cc)
            self.assertEqual(T.cuda_toolkit(cc), cuda)
        self.assertEqual(T.engine_pick("cuda", 61)["level"], "experimental")
        self.assertEqual(T.engine_pick("cuda", "86")["key"], "rtx30")           # setup hands a number or a string
        self.assertFalse(T.engine_pick("cuda", 52)["supported"])               # Maxwell: nothing
        self.assertFalse(T.engine_pick("cuda", None)["supported"])

    def test_amd_classes(self):
        for gfx, key in (("gfx1030", "rdna2"), ("gfx1100:sramecc-:xnack-", "rdna3"), ("gfx1102", "rdna3"), ("gfx1201", "rdna4"), ("gfx1200", "rdna4")):
            row = T.engine_pick("hip", gfx)
            self.assertEqual((row["key"], row["supported"]), (key, True), gfx)
        for gfx in ("gfx1151", "gfx1150", "gfx1103", "gfx906", ""):
            self.assertFalse(T.engine_pick("hip", gfx)["supported"], gfx)

    def test_the_mac(self):
        self.assertTrue(T.engine_pick("metal")["supported"])

    def test_every_row_has_a_level_and_words(self):
        for row in T.ENGINE_PICK:
            self.assertIn(row["level"], ("tested", "compiled", "experimental", "unverified"))
            self.assertIn(row["backend"], F.BACKENDS)

    def test_the_old_engine_words_exist(self):
        self.assertIn("newer engine", T.ENGINE_TOO_OLD)


class EngineFlags(unittest.TestCase):
    def test_engine_args_come_from_the_one_table(self):
        args = F.engine_args("/m/Q.strata", ple="/m/P.gguf", vision="/m/V.strata", ctx=65536)
        self.assertEqual(args, [F.ENGINE_FILE_FLAGS["model"], "/m/Q.strata", F.ENGINE_FILE_FLAGS["ple"], "/m/P.gguf", F.ENGINE_FILE_FLAGS["vision"], "/m/V.strata", "--ctx", "65536"])
        self.assertEqual(F.engine_args("/m/Q.strata", loop="/m/L.safetensors")[2:], ["--loop-adapter", "/m/L.safetensors", "--loop-passes", "2", "--loop-coda", "universal", "--loop-direct-t1"])
        self.assertEqual(F.engine_args("/m/Qwen4-35B-A3B-Compact.strata", loop="/m/L.safetensors")[2:][4:6], ["--loop-coda", "compact"])
        self.assertEqual(F.engine_args("/m/Q.strata"), [F.ENGINE_FILE_FLAGS["model"], "/m/Q.strata"])        # Loop off: nothing

    def test_the_loop_coda_rule(self):
        self.assertEqual([F.loop_coda(b) for b in ("Compact", "Balanced", "Ultra", "UD-Q4_K_XL", None)], ["compact", "universal", "universal", "universal", "universal"])
        self.assertEqual(F.loop_engine_args(None), [])
        self.assertEqual(F.loop_engine_args("/m/L", "Ultra"), ["--loop-adapter", "/m/L", "--loop-passes", "2", "--loop-coda", "universal", "--loop-direct-t1"])
        self.assertEqual(F.ENGINE_LOOP_FLAGS, ("--loop-adapter", "--loop-passes", "--loop-coda", "--loop-direct-t1"))
        g = F.gguf_engine_args("/t/trunk", "/t/s2", loop="/m/L")
        self.assertEqual(g[g.index("--loop-coda") + 1], "universal")
        self.assertIn("--loop-direct-t1", g)

    def test_the_sidecar_flags_follow_the_mode(self):
        self.assertEqual(F.mtp_engine_args("/m/M.strata", "off"), [])
        self.assertEqual(F.mtp_engine_args(None, "on"), [])
        self.assertEqual(F.mtp_engine_args("/m/M.strata", "auto"), [F.ENGINE_FILE_FLAGS["mtp"], "/m/M.strata"])


if __name__ == "__main__":
    unittest.main()
