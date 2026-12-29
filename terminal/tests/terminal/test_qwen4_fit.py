"""Qwen4-35B-A3B's family data and fit rule (strata_control/qwen4_family.py, qwen4_fit.py): the pinned files, the unreleased source list, the build rule by video memory, the PLE table
choice, and the engine-pick table (RTX 10 to 50, V100, RDNA 2 / 3 / 4, Metal)."""

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import qwen4_family as F
from strata_control import qwen4_fit as QF
STRATA_READY = {k: True for k in F.STRATA_BUILD_FLAG_READY}          # the strata-q4-lite flag table with every flag ready
from strata_control import qwen4_fit as T

#: the owner's SHA256SUMS.txt of 2026-12-04 (the files at the model folder), as the brief lists them
SUMS = {
    "Qwen4-35B-A3B-Ultra.strata": (28_078_309_376, "63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438"),
    "Qwen4-35B-A3B-Balanced.strata": (24_869_666_816, "ee776ee9d5603d0c61d8242e536235c908ba99a582a9f1a7527a0044216a8044"),       # .strata v3 (2026-12-10); the v2 file is F.FILES_V2
    "Qwen4-35B-A3B-Compact.strata": (15_262_613_504, "8719b8a8062958b26345759020c6f72317ef1a1acd83df2387ca032cf226cbf7"),        # .strata v3 (2026-12-10); the v2 file is F.FILES_V2
    "Qwen4-35B-A3B-MTP.strata": (375_226_368, "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248"),       # 2026-12-07: the sidecar of Qwen new draft layer (the 2026-12-04 one was a88c15d2..., F.FILES_EARLIER)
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

    def test_find_mtp_accepts_the_published_name_at_the_pinned_size(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(F.FILES, {F.MTP_FILE: (5, F.FILES[F.MTP_FILE][1])}):
            folder = Path(td)
            model = folder / F.MODEL_FILES["Balanced"]
            published = folder / F.REMOTE_NAMES[F.MTP_FILE]
            published.write_bytes(b"cut")
            self.assertIsNone(F.find_mtp(model))
            published.write_bytes(b"12345")
            self.assertEqual(F.find_mtp(model), published)

            managed = folder / "managed"
            managed.mkdir()
            (managed / F.MTP_FILE).write_bytes(b"12345")
            self.assertEqual(F.find_mtp(model, [managed]), managed / F.MTP_FILE)

class Sources(unittest.TestCase):
    def test_the_shipped_list_is_the_public_hugging_face_repo_and_its_modelscope_copies_and_released(self):
        data = json.loads(F.SOURCES_FILE.read_text(encoding="utf-8"))
        self.assertIs(data["released"], True)                                      # 0.2.26: the file in the repository is released
        self.assertEqual([s["base"] for s in data["sources"]], ["https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main",          # 0.2.31: ModelScope holds every file too (W1-12)
                                                                "https://www.modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata/resolve/master",
                                                                "https://www.modelscope.ai/models/strata-engine/Qwen4-35B-A3B-Strata/resolve/master"])
        for s in data["sources"]:                                                   # never the internal bucket
            self.assertTrue(s["base"].startswith(("https://huggingface.co/", "https://www.modelscope.ai/", "https://www.modelscope.cn/")))
            self.assertNotIn("r2", s["base"].lower().replace("strata-engine", ""))
        self.assertTrue(F.released())
        self.assertEqual([s["base"] for s in F.sources(env={}, cfg={})], [s["base"] for s in data["sources"]])      # so the shipped sources are offered by default

    def test_unreleased_means_no_shipped_source_and_no_listing(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s.json"
            p.write_text(json.dumps({"released": False, "sources": [{"kind": "http", "base": "https://example.invalid/m"}]}), encoding="utf-8")
            self.assertFalse(F.released(p))
            self.assertEqual(F.sources(env={}, cfg={}, shipped=p), [])
            with mock.patch.object(F, "SOURCES_FILE", p):
                self.assertFalse(F.offered(td, env={}, cfg={}))

    def test_released_true_uses_the_shipped_list(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s.json"
            p.write_text(json.dumps({"released": True, "sources": [{"kind": "http", "base": "https://example.invalid/m"}]}), encoding="utf-8")
            got = F.sources(env={}, cfg={}, shipped=p)
            self.assertEqual(got[0]["base"], "https://example.invalid/m")
            self.assertTrue(F.released(p))
            self.assertEqual(F.urls_for("Qwen4-35B-A3B-Compact.strata", got[0]), ["https://example.invalid/m/Qwen4-35B-A3B-Compact-v3.strata"])        # v3 has new names on the repo, the v2 files stay there
            self.assertEqual(F.urls_for("Qwen4-35B-A3B-Balanced.strata", got[0]), ["https://example.invalid/m/Qwen4-35B-A3B-Balanced-v3.strata"])
            self.assertEqual(F.urls_for("Qwen4-35B-A3B-Ultra.strata", got[0]), ["https://example.invalid/m/Qwen4-35B-A3B-Ultra.strata"])         # Ultra stays v2

    def test_rehost_moves_only_the_shipped_list(self):
        # #8039: setup passes a function that puts the shipped URLs on the person's chosen host; a source set by hand is used as written
        mark = lambda u: "X:" + u
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s.json"
            p.write_text(json.dumps({"released": True, "sources": [{"kind": "http", "base": "https://example.invalid/m"},
                                                                   {"kind": "http", "base": "", "files": {"a.strata": "https://example.invalid/a",
                                                                                                         "b.strata": ["https://example.invalid/b1", "https://example.invalid/b2"]}}]}),
                         encoding="utf-8")
            got = F.sources(env={F.SOURCE_ENV: "https://example.invalid/env"}, cfg={"qwen4_source": "https://example.invalid/cfg"}, shipped=p, rehost=mark)
            self.assertEqual([s["base"] for s in got], ["https://example.invalid/cfg", "https://example.invalid/env", "X:https://example.invalid/m", ""])
            self.assertEqual(F.urls_for("a.strata", got[3]), ["X:https://example.invalid/a"])
            self.assertEqual(F.urls_for("b.strata", got[3]), ["X:https://example.invalid/b1", "X:https://example.invalid/b2"])
            self.assertEqual(F.sources(env={}, cfg={}, shipped=p), F.sources(env={}, cfg={}, shipped=p, rehost=None))      # no function: as before

    def test_a_source_set_by_hand_the_show_switch_or_a_file_list_the_family(self):
        self.assertTrue(F.offered(None, env={F.SOURCE_ENV: "https://example.invalid/x"}, cfg={}))
        self.assertTrue(F.offered(None, env={F.SHOW_ENV: "1"}, cfg={}))
        self.assertTrue(F.offered(None, env={}, cfg={"qwen4_source": "https://example.invalid/y"}))
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(F.FILES, {"Qwen4-35B-A3B-Compact.strata": (3, "0" * 64)}):
            unreleased = Path(td) / "s.json"                       # 0.2.26 ships released true: the unreleased case is pinned with a file of its own
            unreleased.write_text(json.dumps({"released": False, "sources": [{"kind": "http", "base": "https://example.invalid/m"}]}), encoding="utf-8")
            with mock.patch.object(F, "SOURCES_FILE", unreleased):
                self.assertFalse(F.offered(td, env={}, cfg={}))
                (Path(td) / "Qwen4-35B-A3B-Compact.strata").write_bytes(b"abc")
                self.assertTrue(F.offered(td, env={}, cfg={}))
            self.assertTrue(F.offered(td, env={}, cfg={}))         # released (the shipped file): offered with or without the file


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

    def test_strix_cap_budget_and_carveout_ple_guard(self):
        # 96/32 BIOS carve-out (probed cap 107.7 GiB -> card budget 103.7 GiB, PLE on SSD, 31.65 GiB Windows RAM < 40 GiB): Ultra + Q4
        self.assertAlmostEqual(T.strix_card_budget_gib(107.7, 107.7), 103.7, places=2)
        self.assertEqual(T.recommend(107.7, 31.65, unified=True, gpu_cap_gib=107.7), {"build": "Ultra", "ple": "Q4"})
        # 64/64 or Auto BIOS split (64..124 GiB Windows RAM >= 40 GiB): Ultra + Q8
        self.assertEqual(T.recommend(107.7, 64.0, unified=True, gpu_cap_gib=107.7), {"build": "Ultra", "ple": "Q8"})
        # Smaller 32 GiB cap (card budget 28 GiB, PLE on SSD): Balanced fits (22.6 GiB + work + KV <= 28 GiB), Ultra does not
        self.assertEqual(T.recommend(32.0, 64.0, unified=True, gpu_cap_gib=32.0)["build"], "Balanced")
        # Pinned UD-Q4_K_XL revision (2026-12-29 Unsloth Dynamic v3.5, #12233), byte sizes, SHA-256 hashes, and earlier 2026-12-07/2026-12-04 fallback pins
        self.assertEqual(F.GGUF_REVISION, "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda")
        self.assertEqual(F.GGUF_FILES["shard1"][1:], (25_096_552_544, "a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce"))
        self.assertEqual(F.GGUF_FILES["shard2"][1:], (11_520_258_240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"))
        self.assertEqual(F.GGUF_FILES["mtp"][1:], (2_006_805_984, "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6"))
        self.assertEqual(F.GGUF_FILES["mmproj"][1:], (902_822_144, "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"))
        expected_unsloth = {
            "UD-Q4_K_XL": ("a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce", "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8"),
            "UD-IQ4_XS": ("9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832", "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c"),
            "UD-IQ3_XXS": ("0a55bfdb706aef740d138c4d1c4c0ac19ca4d715eaf5c37523bb0a028edc20e4", "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb"),
            "UD-Q5_K_XL": ("22db74d363c3e30d1c5d6aee2a73cecbf845cb4d072119bafe2b942cd26639a3", "763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a"),
            "UD-Q6_K_XL": ("106ea147064cf7844dd3c078c294542cdf71280bb71cd9fed33a3cfebbf41f33", "078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d"),
            "UD-Q8_K_XL": ("30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8", "fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7"),
        }
        for b, (new_sha, old_sha) in expected_unsloth.items():
            self.assertEqual(F.GGUF_QUANTS[b]["shard1"][2], new_sha, b)
            self.assertEqual(F.gguf_earlier_shas(b, "shard1"), (old_sha,), b)
            self.assertEqual(F.gguf_earlier_shas(b, "shard2"), (), b)
            self.assertEqual(F.gguf_earlier_shas(b, "mmproj"), (), b)
        self.assertEqual(F.gguf_earlier_shas("UD-Q4_K_XL", "mtp"), ("397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89",))
        for b in F.GSQ_BUILDS:
            self.assertEqual(F.gguf_earlier_shas(b, "shard1"), (), b)

    def test_advise_names_files_download_and_warnings(self):
        a = T.advise(24, 64, disk_free_gb=200)
        self.assertEqual((a["build"], a["ple"]), ("Balanced", "Q8"))
        self.assertEqual(a["files"][0], "Qwen4-35B-A3B-Balanced.strata")
        self.assertNotIn("Qwen4-35B-A3B-Loop.safetensors", a["files"])
        self.assertEqual(a["warnings"], [])
        self.assertIn("Qwen4-35B-A3B-Loop.safetensors", T.advise(24, 64, loop=True)["files"])
        self.assertGreater(T.advise(24, 64, loop=True)["download_gb"], a["download_gb"])
        low = T.advise(8, 16)
        self.assertEqual(low["mode"], "drive")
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

    def test_amd_and_intel_classes(self):
        for gfx, key in (("gfx1030", "rdna2"), ("gfx1100:sramecc-:xnack-", "rdna3"), ("gfx1102", "rdna3"), ("gfx1151", "strix"), ("gfx1150", "strix_point"), ("gfx1201", "rdna4"), ("gfx1200", "rdna4")):
            row = T.engine_pick("hip", gfx)
            self.assertEqual((row["key"], row["supported"]), (key, True), gfx)
        strix = T.engine_pick("hip", "gfx1151:sramecc-:xnack-")
        self.assertEqual((strix["key"], strix["level"], strix["unified"], strix["supported"]), ("strix", "tested", True, True))
        point = T.engine_pick("hip", "gfx1150")                                  # 0.2.34: Strix Point (890M / 880M), the Windows strixpoint package
        self.assertEqual((point["key"], point["unified"], point["supported"]), ("strix_point", True, True))
        self.assertNotIn("gfx1150", T.NOT_OFFERED_GFX)
        intel = T.engine_pick("sycl")
        self.assertEqual((intel["key"], intel["level"], intel["supported"]), ("intel", "tested", True))
        for gfx in ("gfx1152", "gfx1103", "gfx906", ""):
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
    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_engine_args_come_from_the_one_table(self):
        args = F.engine_args("/m/Q.strata", ple="/m/P.gguf", vision="/m/V.strata", ctx=65536)
        S = F.STRATA_BUILD_FLAGS
        self.assertEqual(args, [S["model"], "/m/Q.strata", S["ple"], "/m/P.gguf", S["ctx"], "65536", "--kv", "int8", S["vision"], "/m/V.strata"])
        self.assertEqual(F.engine_args("/m/Q.strata", ctx=8192, device=1), ["--model", "/m/Q.strata", "--max-ctx", "8192", "--device", "1", "--kv", "int8"])
        self.assertEqual(F.engine_args("/m/Q.strata", loop="/m/L.safetensors")[4:], ["--loop-adapter", "/m/L.safetensors", "--loop-passes", "2"])      # a .strata build: the SAME names as the GGUF engine, no coda (auto), no direct-t1 (after --kv int8)
        self.assertEqual(F.engine_args("/m/Q.strata"), [S["model"], "/m/Q.strata", "--kv", "int8"])        # Loop off: nothing but the K/V format
        self.assertEqual(F.model_arg(F.engine_args("/m/Q.strata", ple="/m/P.gguf")), "/m/Q.strata")
        self.assertEqual(F.model_arg(["--native", "/t/trunk40.gguf"]), "/t/trunk40.gguf")

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_the_loop_coda_rule(self):
        self.assertEqual([F.loop_coda(b) for b in ("Compact", "Balanced", "Ultra", "UD-Q4_K_XL", None)], ["compact", "universal", "universal", "universal", "universal"])
        self.assertEqual(F.loop_engine_args(None), [])
        with q4lite_legacy():
            self.assertEqual(F.loop_engine_args("/m/L", "Ultra", "hip"), ["--loop-adapter", "/m/L", "--loop-passes", "2"])             # the standalone strata-q4-lite engine: no coda (it picks compact for the Compact tier itself)
            self.assertEqual(F.loop_engine_args("/m/L", "Compact", "hip"), ["--loop-adapter", "/m/L", "--loop-passes", "2"])
        self.assertEqual(F.loop_engine_args("/m/L", "Compact", "hip"), ["--loop-adapter", "/m/L", "--loop-passes", "2", "--loop-coda", "compact"])          # 0.2.34: an AMD tier runs on main `strata`: the GGUF spelling with the tier's coda
        self.assertEqual(F.loop_engine_args("/m/L", "UD-Q4_K_XL"), ["--loop-adapter", "/m/L", "--loop-passes", "2", "--loop-coda", "universal"])     # the qwen4exp engine; never --loop-direct-t1: no engine takes it (the server's own option)
        self.assertEqual(F.ENGINE_LOOP_FLAGS, ("--loop-adapter", "--loop-passes", "--loop-coda", "--loop-direct-t1"))
        g = F.gguf_engine_args("/t/trunk", "/t/s2", loop="/m/L")
        self.assertEqual(g[g.index("--loop-coda") + 1], "universal")
        self.assertNotIn("--loop-direct-t1", g)

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_the_sidecar_flags_follow_the_mode(self):
        self.assertEqual(F.mtp_engine_args("/m/M.strata", "off"), [])
        self.assertEqual(F.mtp_engine_args(None, "on"), [])
        self.assertEqual(F.mtp_engine_args("/m/M.strata", "auto"), ["--mtp", "/m/M.strata", "--spec", "2"])                  # a .strata build: K = 2 (the lanes' measurements)
        self.assertEqual(F.mtp_engine_args("/m/rt", "auto", gguf=True), ["--mtp", "/m/rt", "--spec", "3", "--spec-min-p", "0.5"])          # K defaults to 3
        self.assertEqual(F.mtp_engine_args("/m/rt", "auto", gguf=True, spec_k=4), ["--mtp", "/m/rt", "--spec", "4", "--spec-min-p", "0.5"])

    def test_the_main_route_drafts_deeper_at_a_short_context_when_the_engine_takes_it(self):
        # ONE-ENG: --spec 3 below a 3072-token prompt, one draft from there (the engine's --spec-long-ctx); same verified tokens as --spec 2
        self.assertEqual(F.mtp_engine_args("/m/rt", "auto", main=True), ["--mtp", "/m/rt", "--spec", "2"])
        self.assertEqual(F.mtp_engine_args("/m/rt", "auto", main=True, main_deep="cuda"), ["--mtp", "/m/rt", "--spec", "3", "--spec-long-ctx", "3072"])
        self.assertEqual(F.mtp_engine_args("/m/rt", "auto", main=True, main_deep="cuda", spec_k=4), ["--mtp", "/m/rt", "--spec", "4"])     # a K of the config's own wins
        self.assertEqual(F.mtp_engine_args("/m/rt", "auto", main=True, main_deep="hip"), ["--mtp", "/m/rt", "--spec", "3"])                 # AMD-ONE: --spec 3 at every context
        self.assertEqual(F.mtp_engine_args("/m/rt", "auto", main=True, main_deep="hip", spec_k=2), ["--mtp", "/m/rt", "--spec", "2"])       # a K of the config's own wins
        word = F.ENGINE_CAPABILITY_FLAGS["spec_long_ctx"]
        with mock.patch.object(F, "engine_declares_for", side_effect=lambda w, c=None, b=None: w == word):
            self.assertEqual(F.main_spec_deep_backend("cuda"), "cuda")
            self.assertEqual(F.main_spec_deep_backend("hip", archs=[]), "hip")
            self.assertIsNone(F.main_spec_deep_backend("sycl"))
        with mock.patch.object(F, "engine_declares_for", return_value=False):                                                               # an engine without --spec-long-ctx (0.1.79)
            self.assertIsNone(F.main_spec_deep_backend("cuda"))
            self.assertEqual(F.main_spec_deep_backend("hip", archs=[]), "hip")                                                           # hip needs no word: no --spec-long-ctx
        from strata_control import drafting, draft_layer
        self.assertTrue(drafting.MTP_ONLY_FLAGS["--spec-long-ctx"] and draft_layer.MTP_FLAGS["--spec-long-ctx"])                           # it goes with the draft layer


def q4lite_legacy():
    """The 0.2.33 AMD route table (a .strata tier on hip runs on the standalone strata-q4-lite): no route reaches that host since 0.2.34 (owner 2026-12-16), but its tables stay tested while a saved
    config that is not moved yet can still start it."""
    import contextlib
    stack = contextlib.ExitStack()
    stack.enter_context(mock.patch.object(F, "Q4LITE_BACKENDS", ("hip",)))
    stack.enter_context(mock.patch.dict(F.PROGRAM_BY_SOURCE_BACKEND, {("strata", "hip"): F.STRATA_PROGRAM}))
    stack.enter_context(mock.patch.dict(F.PACKAGE_PROGRAMS, {"hip": (F.GGUF_PROGRAM, F.STRATA_PROGRAM)}))
    stack.enter_context(mock.patch.object(F, "main_route_default", lambda build=None, backend=None, **kw: build in F.BUILDS and str(backend or "cuda").strip().lower() in ("cuda", "sycl")))
    return stack


class StrataFlagTable(unittest.TestCase):
    """The standalone strata-q4-lite engine's command line (CORE-API.md section 0): --model, --ple-gguf, --max-ctx, --device; an optional flag only when the table says the engine takes it."""

    def test_the_default_table_writes_only_the_flags_the_engine_takes_today(self):
        self.assertEqual(F.STRATA_BUILD_FLAGS["model"], "--model")
        self.assertEqual(F.STRATA_BUILD_FLAGS["ctx"], "--max-ctx")
        self.assertEqual({k: v for k, v in F.STRATA_BUILD_FLAG_READY.items() if k in ("mtp", "vision", "loop")}, {"mtp": True, "vision": False, "loop": True})   # mtp: Q4-CORE's MTP work (#53/#56): `--mtp <MTP.strata> --spec 2`; loop: Q4-LOOP's engine takes it (INT #45); LOOP_READY decides whether it is offered
        with q4lite_legacy():
            args = F.engine_args("/m/Qwen4-35B-A3B-Compact.strata", ple="/m/P.gguf", mtp="/m/M.strata", vision="/m/V.strata", loop="/m/L.safetensors", ctx=8192, device=0, backend="hip")      # the standalone host (0.2.33 AMD; a saved config that is not moved yet)
        self.assertEqual(args, ["--model", "/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "/m/P.gguf", "--max-ctx", "8192", "--device", "0", "--kv", "int8",
                                "--loop-adapter", "/m/L.safetensors", "--loop-passes", "2", "--mtp", "/m/M.strata", "--spec", "2"])      # nothing the engine would reject with exit 2; --kv int8 because its own default is fp16; Loop is Q4-LOOP's (the engine picks the coda); the draft layer K = 2
        for flag in ("--native", "--ctx", "--vision", "--embed-host"):
            self.assertNotIn(flag, args)
        self.assertEqual(F.mtp_engine_args("/m/M.strata", "auto"), ["--mtp", "/m/M.strata", "--spec", "2"])          # a .strata build: the engine takes the draft layer (Q4-CORE #53/#56)
        self.assertEqual(F.mtp_engine_args("/m/rt", "auto", gguf=True), ["--mtp", "/m/rt", "--spec", "3", "--spec-min-p", "0.5"])          # K defaults to 3
        self.assertEqual(F.mtp_engine_args("/m/rt", "auto", gguf=True, spec_k=4), ["--mtp", "/m/rt", "--spec", "4", "--spec-min-p", "0.5"])     # the GGUF build is unchanged

    def test_each_optional_flag_follows_its_own_word(self):
        for role, flag in (("mtp", "--mtp"), ("vision", "--vision"), ("loop", "--loop-adapter")):
            with mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"mtp": role == "mtp", "vision": role == "vision", "loop": role == "loop"}):
                args = F.engine_args("/m/Q.strata", mtp="/m/M", vision="/m/V", loop="/m/L")
                self.assertIn(flag, args, role)
                for other in {"mtp": ("--vision", "--loop-adapter"), "vision": ("--mtp", "--loop-adapter"), "loop": ("--mtp", "--vision")}[role]:
                    self.assertNotIn(other, args, (role, other))


class MillionContext(unittest.TestCase):
    """The model is natively 1,048,576 tokens (Q4-1M proved needles at 256K, 512K and 1M on UD-Q4_K_XL): the menu offers 512K and 1M, the default stays 128K, nothing is blocked, no rope scaling."""

    def test_the_menu_and_the_limit(self):
        self.assertEqual(QF.CONTEXTS, [8192, 32768, 65536, 131072, 262144, 524288, 1048576])
        self.assertEqual(QF.MAX_CONTEXT, 1048576)
        self.assertEqual(QF.DEFAULT_CONTEXT, 131072)
        from strata_control import qwen4_family as F
        self.assertEqual((F.CONTEXTS, F.MAX_CONTEXT), (QF.CONTEXTS, QF.MAX_CONTEXT))
        self.assertFalse([n for n in dir(F) if "yarn" in n.lower() or "rope" in n.lower()], "Qwen4 never gets YaRN or rope scaling")

    def test_one_maximum_per_source(self):
        """One maximum per source, one table (fit, setup, the TUI, the catalog row, the MCP row and the app read it): 0.2.27 lifted the .strata cap (512K in 0.2.26) because the engine's elastic K/V grows to 1M (kvgrow:
        Compact and Ultra 3/3 at 1M), so every build goes up to 1M; a source with a smaller maximum only has to say so in CONTEXTS_STRATA."""
        from strata_control import qwen4_family as F
        self.assertEqual(QF.CONTEXTS_STRATA, [8192, 32768, 65536, 131072, 262144, 524288])          # the released strata-q4-lite (0.1.74) stops at 512K; 1M comes with F.ENGINE_FEATURE_MIN["context_1m"]
        self.assertEqual(QF.MAX_CONTEXT_STRATA, 524288)
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.74"):
            for b in F.BUILDS:
                self.assertEqual(QF.contexts_for(b), QF.CONTEXTS_STRATA, b)
                self.assertEqual(QF.max_context_for(b), 524288, b)
                self.assertEqual(QF.clamp_context(b, 1048576), 524288, b)
                self.assertEqual(QF.clamp_context(b, 262144), 262144, b)
            args = F.engine_args("C:/m/Compact.strata", ple="C:/m/ple.gguf", ctx=1048576, backend="cuda")
            self.assertEqual(args[args.index("--max-ctx") + 1], "524288")
        with mock.patch.object(F, "installed_engine_version", lambda components=None: F.ENGINE_FEATURE_MIN["context_1m"]):
            for b in F.BUILDS:
                self.assertEqual(QF.contexts_for(b), QF.CONTEXTS, b)
                self.assertEqual(QF.max_context_for(b), 1048576, b)
                self.assertEqual(QF.clamp_context(b, 1048576), 1048576, b)
                self.assertEqual(QF.clamp_context(b, 2097152), 1048576, b)
            args = F.engine_args("C:/m/Compact.strata", ple="C:/m/ple.gguf", ctx=1048576, backend="cuda")
            self.assertEqual(args[args.index("--max-ctx") + 1], "1048576")
        for b in F.GGUF_BUILDS:
            self.assertEqual(QF.contexts_for(b), QF.CONTEXTS, b)
            self.assertEqual(QF.max_context_for(b), 1048576, b)
            self.assertEqual(QF.clamp_context(b, 1048576), 1048576, b)
        self.assertIsNone(QF.clamp_context("Compact", None))
        # the engine's flags carry the clamp: more than the maximum does not reach the engine
        with mock.patch.object(F, "installed_engine_version", lambda components=None: F.ENGINE_FEATURE_MIN["context_1m"]):
            args = F.engine_args("C:/m/Compact.strata", ple="C:/m/ple.gguf", ctx=4194304, backend="cuda")
            self.assertEqual(args[args.index("--max-ctx") + 1], "1048576")
        gguf = F.gguf_engine_args("t.gguf", "s2.gguf", ctx=1048576, kv="int8", backend="cuda")
        self.assertEqual(gguf[gguf.index("--max-context") + 1], "1048576")

    def test_the_kv_numbers_at_one_million_tokens(self):
        n = 1048576
        gdn = QF.GDN_STATE_BYTES / QF.GIB
        self.assertAlmostEqual(QF.kv_gib(n, kv="int8") - gdn, 10.3 + 1.25, places=1)         # 10.3 GiB of K/V + the 1.25 GiB indexer (Q4-1M)
        self.assertAlmostEqual(QF.kv_gib(n, kv="fp16") - gdn, 20.0 + 1.25, places=1)
        self.assertLess(QF.kv_gib(n, kv="q4_0"), QF.kv_gib(n, kv="k8v4"))
        self.assertLess(QF.kv_gib(n, kv="k8v4"), QF.kv_gib(n, kv="int8"))

    def test_a_million_tokens_on_a_small_card_warns_and_steps_down_but_never_blocks(self):
        a = QF.advise(12.0, 32.0, ctx=1048576, build="Compact", kv_auto=True)
        self.assertTrue(a["files"] and a["mode"] in ("resident", "hybrid", "drive", "unified"))
        self.assertNotEqual(a["mode"], "short")
        self.assertIn(a["kv"], ("int8", "k8v4", "q4_0"))


class MtpAuto(unittest.TestCase):
    """`--mtp auto` (the default): on for a discrete card of 6 GB or more and for a unified pool, off below; the per-card fallback table; an explicit word always wins."""

    def test_the_threshold(self):
        self.assertEqual(QF.MTP_AUTO_MIN_VRAM_GIB, 6.0)
        for gib, want in ((5.0, False), (5.9, False), (6.0, True), (8.0, True), (11.0, True), (12.0, True), (16.0, True), (32.0, True)):
            self.assertEqual(QF.mtp_auto_on(gib), want, gib)
        self.assertFalse(QF.mtp_auto_on(None))
        self.assertFalse(QF.mtp_auto_on(0))

    def test_a_unified_pool_is_on(self):
        self.assertTrue(QF.mtp_auto_on(None, unified=True))
        self.assertTrue(QF.mtp_auto_on(4.0, unified=True))

    def test_the_words_of_the_person_win(self):
        self.assertEqual(QF.mtp_mode_resolved("on", 4.0), "on")                       # forced on a 4 GB card
        self.assertEqual(QF.mtp_mode_resolved("off", 32.0), "off")                    # forced off on a big one
        self.assertEqual(QF.mtp_mode_resolved(None, 11.0), "auto")
        self.assertEqual(QF.mtp_mode_resolved("auto", 5.0), "off")
        self.assertEqual(QF.mtp_mode_resolved("auto", None, unified=True), "auto")

    def test_the_fallback_table_is_empty_until_a_card_is_measured_and_works_by_name(self):
        self.assertEqual(QF.MTP_AUTO_OFF_CARDS, {})
        self.assertTrue(QF.mtp_auto_on(11.0, False, "Compact", "NVIDIA GeForce RTX 2080 Ti"))
        with mock.patch.dict(QF.MTP_AUTO_OFF_CARDS, {"2080 ti": "64 tok/s without it, 60 with it"}):
            self.assertFalse(QF.mtp_auto_on(11.0, False, "UD-Q4_K_XL", "NVIDIA GeForce RTX 2080 Ti"))
            self.assertTrue(QF.mtp_auto_on(16.0, False, "UD-Q4_K_XL", "NVIDIA GeForce RTX 4060 Ti"))
            self.assertEqual(QF.mtp_mode_resolved("auto", 11.0, False, "UD-Q4_K_XL", "RTX 2080 Ti"), "off")
            self.assertEqual(QF.mtp_mode_resolved("on", 11.0, False, "UD-Q4_K_XL", "RTX 2080 Ti"), "on")      # --mtp on still forces it
            self.assertIn("measured slower", QF.mtp_auto_note(11.0, "RTX 2080 Ti"))

    def test_the_words(self):
        self.assertEqual(QF.AUTO_HELP, "Auto turns the draft layer on for graphics cards of 6 GB or more.")
        self.assertIn("under 6 GB", QF.mtp_auto_note(5.0))


class KvChoice(unittest.TestCase):
    """The K/V cache format: int8 by default for the GGUF build, fp16 only for the .strata builds; only the formats the engine takes are offered; the memory follows the format."""

    def test_the_defaults_per_source(self):
        self.assertEqual(F.kv_default("UD-Q4_K_XL"), "int8")
        for b in ("Compact", "Balanced", "Ultra"):
            self.assertEqual(F.kv_default(b), "int8", b)     # int8 on both engines (test_q4_kv.py has the table both ways)

    def test_only_the_formats_the_engine_takes_are_offered(self):
        for be in (None, "cuda"):
            self.assertEqual(F.kv_choices("UD-Q4_K_XL", be), ["int8", "fp16", "k8v4", "fp8", "q4_0"])
        self.assertEqual(F.kv_choices("UD-Q4_K_XL", "hip"), ["int8", "fp16", "k8v4", "q4_0"])         # fp8: NVIDIA first
        self.assertNotIn("k8v8", F.kv_choices("UD-Q4_K_XL"))
        for b in ("Compact", "Balanced", "Ultra"):
            self.assertEqual(F.kv_choices(b), ["int8", "fp16", "k8v4", "fp8", "q4_0"], b)    # the standalone host takes the same five (its crash on four of them is fixed)
            self.assertEqual(F.kv_choices(b, "hip"), ["int8", "fp16", "k8v4", "q4_0"], b)
        for b in ("UD-Q4_K_XL", "Compact", "Balanced", "Ultra"):
            self.assertEqual(F.kv_choices(b, "metal"), ["int8"], b)                          # a Mac: int8 only, both sources
        with mock.patch.dict(F.KV_READY, {("gguf", "fp8"): False}):
            self.assertNotIn("fp8", F.kv_choices("UD-Q4_K_XL"))                              # each source has its own entries
        with mock.patch.dict(F.KV_READY, {("strata", "fp8"): False, ("strata", "int8"): False}):
            self.assertEqual(F.kv_choices("Compact"), ["fp16", "k8v4", "q4_0"])

    def test_an_unsupported_word_falls_back_with_a_note(self):
        self.assertEqual(F.kv_word(None, "UD-Q4_K_XL"), ("int8", None))
        self.assertEqual(F.kv_word("Q4_0", "UD-Q4_K_XL"), ("q4_0", None))
        kv, note = F.kv_word("k8v8", "UD-Q4_K_XL")
        self.assertEqual(kv, "int8")
        self.assertIn("k8v8", note)
        self.assertEqual(F.kv_word("fp8", "UD-Q4_K_XL"), ("fp8", None))                      # ready on an NVIDIA card (the default backend)
        kv, note = F.kv_word("fp8", "UD-Q4_K_XL", "hip")                                      # NVIDIA first
        self.assertEqual(kv, "int8")
        self.assertIsNotNone(note)
        self.assertEqual(F.kv_word("int8", "Compact"), ("int8", None))                    # a .strata build takes the same formats
        kv, note = F.kv_word("fp8", "Compact", "hip")                                      # fp8 is NVIDIA first
        self.assertEqual(kv, "int8")
        self.assertIn("does not take that K/V format yet", note)
        self.assertEqual(F.kv_word("fp16", "Compact"), ("fp16", None))

    def test_the_memory_follows_the_format(self):
        self.assertEqual(QF.KV_BYTES_PER_TOKEN, {"fp16": 20_480, "int8": 10_560, "fp8": 10_560, "k8v4": 8_160, "q4_0": 5_760})
        gdn = QF.GDN_STATE_BYTES
        for kv, n in QF.KV_BYTES_PER_TOKEN.items():
            self.assertAlmostEqual(QF.kv_gib(32768, kv=kv), (32768 * (n + QF.INDEXER_BYTES_PER_TOKEN) + gdn) / QF.GIB, places=9)      # + the indexer's cache (1,280 B a token, every format)
        self.assertEqual(QF.kv_gib(32768), QF.kv_gib(32768, kv="fp16"))                      # nothing named: fp16, as before
        self.assertLess(QF.kv_gib(262144, kv="q4_0"), QF.kv_gib(262144, kv="k8v4"))
        self.assertLess(QF.kv_gib(262144, kv="k8v4"), QF.kv_gib(262144, kv="int8"))
        self.assertLess(QF.kv_gib(262144, kv="int8"), QF.kv_gib(262144))
        self.assertAlmostEqual((QF.kv_gib(32768, kv="int8") - gdn / QF.GIB - 32768 * QF.INDEXER_BYTES_PER_TOKEN / QF.GIB), 0.35, places=1)     # Q4-KV: 0.35 GB at 32K (the K/V alone)
        self.assertAlmostEqual(QF.kv_gib(262144, kv="fp16") - gdn / QF.GIB - 262144 * QF.INDEXER_BYTES_PER_TOKEN / QF.GIB, 5.0, places=0)
        a16, a8 = QF.advise(24.0, 64.0, ctx=262144, build="Balanced", kv="fp16"), QF.advise(24.0, 64.0, ctx=262144, build="Balanced", kv="q4_0")
        self.assertGreater(a16["vram_need_gib"], a8["vram_need_gib"])

    def test_the_gguf_arguments_carry_the_format(self):
        g = F.gguf_engine_args("/t/trunk", "/t/s2")
        self.assertEqual(g[g.index("--kv") + 1], "int8")                                     # the default
        self.assertEqual(g.count("--kv"), 1)
        for kv in ("fp16", "k8v4", "q4_0"):
            g = F.gguf_engine_args("/t/trunk", "/t/s2", kv=kv)
            self.assertEqual(g[g.index("--kv") + 1], kv)
        g = F.gguf_engine_args("/t/trunk", "/t/s2", kv="k8v8")                               # a word the build does not take
        self.assertEqual(g[g.index("--kv") + 1], "int8")
        a = F.engine_args("/m/Q.strata", ple="/m/P.gguf", ctx=8192)
        self.assertEqual(a[a.index("--kv") + 1], "int8")                                      # the standalone host takes --kv; its own default is fp16, so int8 is passed


class MtpSpecK(unittest.TestCase):
    """`--spec K --spec-min-p 0.5` of the GGUF build's drafter: K = 3 default, K = 4 on D2-measured Blackwell / A4000 cards."""

    def test_k_is_3_everywhere(self):
        self.assertEqual(QF.MTP_SPEC_DEFAULT, 3)
        self.assertEqual(QF.mtp_spec_k(), 3)
        for card in ("NVIDIA GeForce RTX 5090", "RTX 5080", "RTX PRO 6000", "RTX 5070 Ti", "RTX A4000"):
            self.assertEqual(QF.mtp_spec_k(card), 4, card)
        for card in ("RTX 3080", "RTX 3060", "RTX 5060", "Radeon RX 9070", "Apple M4"):
            self.assertEqual(QF.mtp_spec_k(card), 3, card)

    def test_the_per_card_table(self):
        self.assertEqual(QF.MTP_SPEC_BY_CARD, {
            "rtx 5090": 4,
            "rtx pro 6000": 4,
            "rtx 5080": 4,
            "rtx 5070 ti": 4,
            "rtx a4000": 4,
        })
        with mock.patch.dict(QF.MTP_SPEC_BY_CARD, {"3060": 2}):
            self.assertEqual(QF.mtp_spec_k("NVIDIA GeForce RTX 3060"), 2)
            self.assertEqual(QF.mtp_spec_k("NVIDIA GeForce RTX 4060 Ti"), 3)

    def test_the_elastic_kv_of_the_gguf_build(self):
        # Q4-ELASTIC + A7.5 (#11370): --kv-resident applies on <= 16 GB (and 20 GB at >= 128K), NOT forced on >= 24 GB single-chat
        g = F.gguf_engine_args("/t/trunk", "/t/s2", ctx=131072, vram_gb=12, ram_gb=32)
        self.assertEqual(g[g.index("--kv-resident") + 1], "16384")
        self.assertEqual(F.kv_resident_args(16, 64, 131072), ["--kv-resident", "32768"])
        self.assertEqual(F.kv_resident_args(24, 64, 131072), [])                     # A7.5 (#11370): >= 24 GB single-chat does not force --kv-resident 32768
        self.assertEqual(F.kv_resident_args(12, 32, 8192), [])                      # a short context stays on the card
        self.assertEqual(F.kv_resident_args(12, 32, 32768), [])                     # 32K: the KV is 0.67 GiB, streaming it cost 17 % of the prefill (measured)
        self.assertEqual(F.kv_resident_args(12, 8, 131072), [])                     # no room in RAM
        self.assertEqual(F.kv_resident_args(12, 32, 131072, unified=True), [])      # one pool: nothing to gain
        self.assertEqual(F.kv_resident_args(None, 32, 131072), [])
        self.assertNotIn("--kv-resident", F.gguf_engine_args("/t/trunk", "/t/s2", ctx=131072))

    def test_the_arguments(self):
        self.assertEqual(F.gguf_spec_args(), ["--spec", "3", "--spec-min-p", "0.5"])
        self.assertEqual(F.gguf_spec_args(2), ["--spec", "2", "--spec-min-p", "0.5"])
        g = F.gguf_engine_args("/t/trunk", "/t/s2", mtp_rt="/t/rt", spec_k=2)
        self.assertEqual(g[g.index("--spec") + 1], "2")
        self.assertEqual(g[g.index("--spec-min-p") + 1], "0.5")
        g = F.gguf_engine_args("/t/trunk", "/t/s2", mtp_rt="/t/rt")
        self.assertEqual(g[g.index("--spec") + 1], "3")
        self.assertEqual(F.MTP_SPEC_CONFIG_KEY, "qwen4_mtp_spec")
        self.assertEqual(F.MTP_REPO, "Qwen/Qwen4-35B-A3B")                                       # the host name is only in setup.py
        self.assertEqual(F.HF_REVISION, "e45bb9529f2e6c3f4c2c91984926a3e1619f296d")
        self.assertEqual(F.GGUF_MTP_CHAIN, ("tools/mtp_fetch.py", "tools/mtp_pack.py", "tools/mtp_rt.py"))
        self.assertEqual(QF.MTP_AUTO_MIN_VRAM_GIB, 6.0)


class StrataFloors(unittest.TestCase):
    """OWNER RULING: nothing is blocked.  The per-backend floors are only a HINT for the warning text; a build that does not fit the memory it may use is "drive" (the least-used parts are read from the
    drive: slower, never wrong) and every answer stays feasible / enabled."""

    def test_the_table_is_by_backend_and_only_a_hint(self):
        self.assertEqual(QF.STRATA_MIN_VRAM_GIB, {"cuda": {"Compact": 6.0, "Balanced": 6.0, "Ultra": 6.0}, "hip": {"Compact": 13.0, "Balanced": 22.0, "Ultra": 29.0}})
        self.assertEqual((QF.strata_floor("Balanced", None), QF.strata_floor("Balanced", "cuda"), QF.strata_floor("Balanced", "hip")), (6.0, 6.0, 22.0))
        self.assertIsNone(QF.strata_floor("Balanced", "metal"))
        self.assertIsNone(QF.strata_floor("UD-Q4_K_XL", "cuda"))

    def test_no_card_size_is_refused_on_any_backend(self):
        for backend in (None, "cuda", "hip", "metal"):
            for gib in (3.0, 5.0, 6.0, 8.0, 12.0, 16.0, 24.0):
                for ram in (8.0, 16.0, 64.0):
                    for b in QF.ORDER:
                        a = QF.advise(gib, ram, build=b, backend=backend)
                        self.assertNotEqual(a["mode"], "short", (backend, gib, ram, b))
                        self.assertIn(a["mode"], ("resident", "hybrid", "drive", "unified"))
            for r in QF.rows(5.0, 8.0, backend=backend):
                self.assertTrue(r["fits"])

    def test_cuda_streams_from_ram_and_the_drive(self):
        self.assertEqual(QF.mode_of("Balanced", 12.0, 64.0, backend="cuda"), "hybrid")              # a 12 GB card, 64 GB RAM: part of the experts in RAM
        self.assertEqual(QF.mode_of("Balanced", 12.0, 16.0, backend="cuda"), "drive")               # little RAM: the least-used parts are read from the drive
        self.assertEqual(QF.mode_of("Compact", 6.0, 64.0), "hybrid")
        a = QF.advise(12.0, 16.0, build="Balanced")
        self.assertEqual(a["mode"], "drive")
        self.assertTrue(any(re.fullmatch(r"Balanced needs about \d+ GB; this PC has \d+ GB\.", w) for w in a["warnings"]), a["warnings"])        # one short factual line
        self.assertFalse(any("never wrong" in w or "least-used" in w for w in a["warnings"]), a["warnings"])
        self.assertNotIn("never wrong", QF.MODE_WORDS["drive"])
        self.assertIn("drive", QF.MODE_WORDS)

    def test_a_small_card_is_a_hint_not_a_block(self):
        for vram in (5.0, 12.0):                                                                      # 0.2.34: AMD reads the main route's numbers, as NVIDIA and Intel do (one engine)
            a = QF.advise(vram, 64.0, build="Compact", backend="hip")
            self.assertNotEqual(a["mode"], "short")
            c = QF.advise(vram, 64.0, build="Compact", backend="cuda")
            self.assertEqual((a["mode"], a["warnings"]), (c["mode"], c["warnings"]), vram)
        with mock.patch.object(QF, "main_by_default", lambda backend=None: str(backend or "cuda") in ("cuda", "sycl")):       # the q4-lite floor hint (0.2.33 AMD numbers)
            a = QF.advise(5.0, 64.0, build="Compact", backend="hip")
            self.assertTrue(any("holds only a small part of Compact" in w for w in a["warnings"]), a["warnings"])

    def test_the_floor_helper(self):
        self.assertFalse(QF.strata_below_floor("Compact", None))
        self.assertFalse(QF.strata_below_floor("Compact", 4.0, unified=True))
        self.assertFalse(QF.strata_below_floor("UD-Q4_K_XL", 4.0))
        self.assertTrue(QF.strata_below_floor("Compact", 4.0))
        self.assertFalse(QF.strata_below_floor("Compact", 8.0))
        self.assertTrue(QF.strata_below_floor("Compact", 12.0, backend="hip"))
        self.assertEqual(QF.recommend(12.0, 64.0)["build"], "Compact")                              # recommend() is unchanged


class MtpSidecarSelectionAndValidation(unittest.TestCase):
    """Explicit standalone MTP sidecar precedence, validation, and packing flags (#8644)."""

    def test_precedence_cli_over_env_over_gguf_file(self):
        p, src = F.mtp_sidecar_choice("/cli/mtp.gguf", env={F.MTP_SIDECAR_ENV: "/env/mtp.gguf"}, own_mtp="/own/mtp.gguf")
        self.assertEqual((p, src), (Path("/cli/mtp.gguf"), "cli"))
        p, src = F.mtp_sidecar_choice(None, env={F.MTP_SIDECAR_ENV: "/env/mtp.gguf"}, own_mtp="/own/mtp.gguf")
        self.assertEqual((p, src), (Path("/env/mtp.gguf"), "env"))
        p, src = F.mtp_sidecar_choice("   ", env={F.MTP_SIDECAR_ENV: "  "}, own_mtp="/own/mtp.gguf")
        self.assertEqual((p, src), (Path("/own/mtp.gguf"), "gguf-file"))
        self.assertEqual(F.mtp_sidecar_choice(None, env={}, own_mtp=None), (None, None))

    def test_validate_supported_and_invalid_sidecars(self):
        import json
        import struct
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            good_gguf = d / "mtp-1207.gguf"
            good_gguf.write_bytes(b"GGUF\x03\x00\x00\x00rest")
            self.assertEqual(F.validate_mtp_sidecar(good_gguf, gguf=True, metal=False), ("gguf", None))
            self.assertIsNotNone(F.validate_mtp_sidecar(good_gguf, gguf=False, metal=False)[1])
            self.assertIsNotNone(F.validate_mtp_sidecar(good_gguf, gguf=True, metal=True)[1])
            bad_gguf = d / "bad.gguf"
            bad_gguf.write_bytes(b"NOPE1234")
            self.assertIn("GGUF magic", F.validate_mtp_sidecar(bad_gguf, gguf=True)[1])
            empty_gguf = d / "empty.gguf"
            empty_gguf.write_bytes(b"")
            self.assertIn("empty", F.validate_mtp_sidecar(empty_gguf, gguf=True)[1])
            good_sf = d / "mtp-head.safetensors"
            hdr = json.dumps({"mtp.fc_embedding.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode("utf-8")
            good_sf.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 4)
            self.assertEqual(F.validate_mtp_sidecar(good_sf, gguf=True, metal=False), ("safetensors", None))
            self.assertIsNotNone(F.validate_mtp_sidecar(good_sf, gguf=False, metal=False)[1])
            bad_sf = d / "bad.safetensors"
            bad_sf.write_bytes(struct.pack("<Q", 9999) + b"{}")
            self.assertIn("invalid header length", F.validate_mtp_sidecar(bad_sf, gguf=True)[1])
            empty_hdr_sf = d / "empty_hdr.safetensors"
            empty_hdr_sf.write_bytes(struct.pack("<Q", 2) + b"{}")
            self.assertIn("empty tensor header", F.validate_mtp_sidecar(empty_hdr_sf, gguf=True)[1])
            rt = d / "custom-rt"
            rt.mkdir()
            self.assertIn("dense.bin", F.validate_mtp_sidecar(rt, gguf=True)[1])
            (rt / "dense.bin").write_bytes(b"rt")
            self.assertEqual(F.validate_mtp_sidecar(rt, gguf=True, metal=False), ("rt", None))
            self.assertIsNotNone(F.validate_mtp_sidecar(rt, gguf=False, metal=False)[1])
            self.assertIn(F.METAL_MTP_GGUF, F.validate_mtp_sidecar(rt, gguf=True, metal=True)[1])
            (d / F.METAL_MTP_GGUF).write_bytes(b"m")
            self.assertEqual(F.validate_mtp_sidecar(rt, gguf=True, metal=True), ("rt", None))
            strata = d / "custom-mtp.strata"
            strata.write_bytes(b"STRATA\x00\x01")
            self.assertEqual(F.validate_mtp_sidecar(strata, gguf=False, metal=False), ("strata", None))
            self.assertEqual(F.validate_mtp_sidecar(strata, gguf=True, metal=True), ("strata", None))
            self.assertIn("not a .strata file", F.validate_mtp_sidecar(strata, gguf=True, metal=False)[1])
            self.assertIn("does not exist", F.validate_mtp_sidecar(d / "missing.gguf", gguf=True)[1])
            txt = d / "notes.txt"
            txt.write_bytes(b"hello")
            self.assertIn("unsupported", F.validate_mtp_sidecar(txt, gguf=True)[1])

    def test_pack_args_select_native_for_gguf_and_q8_for_safetensors(self):
        self.assertEqual(F.mtp_sidecar_pack_args("/a/mtp.gguf", "/o/rt", "gguf"), ["--gguf", "/a/mtp.gguf", "--out", "/o/rt", "--experts", "native"])
        self.assertEqual(F.mtp_sidecar_pack_args("/a/mtp.safetensors", "/o/rt", "safetensors"), ["--safetensors", "/a/mtp.safetensors", "--out", "/o/rt", "--experts", "q8_0"])
        with self.assertRaises(ValueError):
            F.mtp_sidecar_pack_args("/a/rt", "/o/rt", "rt")


if __name__ == "__main__":
    unittest.main()
