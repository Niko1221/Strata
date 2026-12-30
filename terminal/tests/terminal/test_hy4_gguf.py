"""AngelSlim's Hy4.1-Flash GGUF builds in the Models catalog, the install plan and the setup branch (strata_control/hy4_gguf.py)."""
from __future__ import annotations

import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))

import setup  # noqa: E402
import strata_mcp as M  # noqa: E402
from strata_control import hy4_flash, hy4_gguf  # noqa: E402

NV = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vram_gb": 32.0, "usable": True, "vendor": "nvidia"}
AMD = {"index": 0, "name": "AMD Radeon RX 9070", "vram_gb": 16.0, "usable": True, "vendor": "amd"}
INTEL = {"index": 0, "name": "Intel Arc B580", "vram_gb": 12.0, "usable": True, "vendor": "intel"}
MAC = {"index": 0, "name": "Apple M4 Max", "vram_gb": 0.0, "unified_gb": 128.0, "usable": True, "vendor": "apple"}


class Data(unittest.TestCase):
    def test_the_pins_are_the_repositorys(self):
        self.assertEqual(hy4_gguf.REPO, "AngelSlim/Hy4.1-flash-GGUF")
        self.assertEqual(hy4_gguf.REVISION, "6e4532ba75ed34cb38480222dc72836f37a4693e")
        self.assertTrue(re.fullmatch(r"[0-9a-f]{40}", hy4_gguf.REVISION))
        self.assertEqual(hy4_gguf.COMPANION_REPO, "strata-engine/Hy4.1-Flash-Strata")
        self.assertEqual(hy4_gguf.COMPANION_REVISION, "6b6d5cd2c49537889a02722ad0efda13324aa856")
        self.assertTrue(re.fullmatch(r"[0-9a-f]{40}", hy4_gguf.COMPANION_REVISION))
        for name, (size, sha) in hy4_gguf.FILES.items():
            self.assertTrue(re.fullmatch(r"[0-9a-f]{64}", sha), name)
            self.assertGreater(size, 10**9, name)
        self.assertEqual(hy4_gguf.files_of("IQ2_CH"), [
            "Hy4.1-flash-IQ2_CH-00001-of-00002.gguf",
            "Hy4.1-flash-IQ2_CH-00002-of-00002.gguf",
            hy4_gguf.DFLY_FILE,
            hy4_gguf.VISION_FILE,
        ])
        self.assertEqual(hy4_gguf.files_of("IQ2_AH"), [
            "Hy4.1-flash-IQ2_AH-00001-of-00002.gguf",
            "Hy4.1-flash-IQ2_AH-00002-of-00002.gguf",
            hy4_gguf.DFLY_FILE,
            hy4_gguf.VISION_FILE,
        ])
        self.assertEqual(hy4_gguf.files_of("Q4_K_M", vision=False), [
            "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
            "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf",
            hy4_gguf.DFLY_FILE,
        ])
        self.assertEqual(hy4_gguf.files_of("Q4_K_M", vision=False, dfly=False), [
            "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
            "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf",
        ])
        self.assertTrue(all(n in hy4_gguf.pins() for b in hy4_gguf.ORDER for n in hy4_gguf.files_of(b)))
        # All 3 live AngelSlim builds share the exact same Hy4.1 FP8 Shard-2 SHA-256
        for b in hy4_gguf.ANGELSLIM_ORDER:
            s2 = hy4_gguf.second_shard_name(b)
            self.assertEqual(hy4_gguf.FILES[s2], (hy4_gguf.SHARD2_BYTES, hy4_gguf.SHARD2_SHA256))
        # All 4 official ISTA-DASLab GSQ-RCO builds share the exact same BF16 Engram + Q8 DFly2.1 + zero-collision Vision
        self.assertEqual(hy4_gguf.GSQ_RCO_REPO, "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF")
        self.assertEqual(hy4_gguf.GSQ_RCO_REVISION, "d889a8ef40bc02a08db0719920607c095de81541")
        for b in hy4_gguf.GSQ_RCO_ORDER:
            self.assertEqual(hy4_gguf.files_of(b), [
                hy4_gguf.GSQ_RCO_BUILDS[b]["file"],
                hy4_gguf.GSQ_RCO_ENGRAM_FILE,
                hy4_gguf.GSQ_RCO_DFLY_FILE,
                hy4_gguf.VISION_FILE,
            ])
            self.assertEqual(
                hy4_gguf.url_of(hy4_gguf.GSQ_RCO_BUILDS[b]["file"]),
                f"https://huggingface.co/{hy4_gguf.GSQ_RCO_REPO}/resolve/{hy4_gguf.GSQ_RCO_REVISION}/{hy4_gguf.GSQ_RCO_BUILDS[b]['file']}",
            )
        self.assertEqual(
            hy4_gguf.url_of(hy4_gguf.GSQ_RCO_ENGRAM_FILE),
            f"https://huggingface.co/{hy4_gguf.GSQ_RCO_REPO}/resolve/{hy4_gguf.GSQ_RCO_REVISION}/{hy4_gguf.GSQ_RCO_ENGRAM_FILE}",
        )
        self.assertEqual(
            hy4_gguf.url_of(hy4_gguf.GSQ_RCO_DFLY_FILE),
            f"https://huggingface.co/{hy4_gguf.GSQ_RCO_REPO}/resolve/{hy4_gguf.GSQ_RCO_REVISION}/{hy4_gguf.GSQ_RCO_DFLY_FILE}",
        )
        # Q8 DFly ONLY: BF16 DFly must never appear in GSQ_RCO_FILES or pins()
        self.assertFalse(any("bf16" in k.lower() and "dfly" in k.lower() for k in hy4_gguf.pins()))
        self.assertEqual(
            hy4_gguf.url_of("Hy4.1-flash-IQ2_CH-00001-of-00002.gguf"),
            f"https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF/resolve/{hy4_gguf.REVISION}/Hy4.1-flash-IQ2_CH-00001-of-00002.gguf",
        )
        self.assertEqual(
            hy4_gguf.url_of(hy4_gguf.VISION_FILE),
            f"https://huggingface.co/{hy4_gguf.GSQ_RCO_REPO}/resolve/{hy4_gguf.GSQ_RCO_REVISION}/{hy4_gguf.VISION_FILE}",
        )
        for comp in (hy4_gguf.DFLY_FILE, hy4_gguf.VISION_BF16_FILE):
            self.assertEqual(
                hy4_gguf.url_of(comp),
                f"https://huggingface.co/{hy4_gguf.COMPANION_REPO}/resolve/{hy4_gguf.COMPANION_REVISION}/{comp}",
            )

    def test_sizes_and_the_default(self):
        self.assertEqual(hy4_gguf.ANGELSLIM_ORDER, ("IQ2_CH", "IQ2_AH", "Q4_K_M"))
        self.assertEqual(hy4_gguf.GSQ_RCO_ORDER, ("GSQ-RCO-IQ2_XXS", "GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-Q3_K_S"))
        self.assertEqual(hy4_gguf.ORDER, (*hy4_gguf.GSQ_RCO_ORDER, *hy4_gguf.ANGELSLIM_ORDER, *hy4_gguf.XYLOLABS_ORDER))
        self.assertEqual(hy4_gguf.DEFAULT_BUILD, "IQ2_CH")
        comp_bytes = hy4_gguf.DFLY_BYTES + hy4_gguf.VISION_BYTES
        gsq_comp_bytes = hy4_gguf.GSQ_RCO_ENGRAM_BYTES + hy4_gguf.GSQ_RCO_DFLY_BYTES + hy4_gguf.VISION_BYTES
        self.assertEqual(hy4_gguf.download_gb("GSQ-RCO-IQ2_XXS"), round((44_406_053_824 + gsq_comp_bytes) / 1e9, 1))
        self.assertEqual(hy4_gguf.download_gb("GSQ-RCO-IQ2_S"), round((54_102_711_232 + gsq_comp_bytes) / 1e9, 1))
        self.assertEqual(hy4_gguf.download_gb("GSQ-RCO-Q2_K_XL"), round((58_929_880_000 + gsq_comp_bytes) / 1e9, 1))
        self.assertEqual(hy4_gguf.download_gb("GSQ-RCO-Q3_K_S"), round((68_667_235_264 + gsq_comp_bytes) / 1e9, 1))
        self.assertEqual(hy4_gguf.download_gb("IQ2_CH"), round((62_736_392_224 + 63_360_616_128 + comp_bytes) / 1e9, 1))
        self.assertEqual(hy4_gguf.download_gb("IQ2_AH"), round((71_635_656_736 + 63_360_616_128 + comp_bytes) / 1e9, 1))
        self.assertEqual(hy4_gguf.download_gb("Q4_K_M"), round((104_986_517_536 + 63_360_616_128 + comp_bytes) / 1e9, 1))
        self.assertEqual(hy4_gguf.DEFAULT_CONTEXT, 131072)
        self.assertEqual(hy4_gguf.canonical("gsq-rco-iq2_xxs"), "GSQ-RCO-IQ2_XXS")
        self.assertEqual(hy4_gguf.canonical("GSQ-RCO-2.25"), "GSQ-RCO-IQ2_XXS")
        self.assertEqual(hy4_gguf.canonical("GSQ-RCO-2.75"), "GSQ-RCO-IQ2_S")
        self.assertEqual(hy4_gguf.canonical("GSQ-RCO-3.0"), "GSQ-RCO-Q2_K_XL")
        self.assertEqual(hy4_gguf.canonical("GSQ-RCO-Q3_K_XXS"), "GSQ-RCO-Q2_K_XL")
        self.assertEqual(hy4_gguf.canonical("GSQ-RCO-3.5"), "GSQ-RCO-Q3_K_S")
        self.assertEqual(hy4_gguf.canonical("GSQ-RCO-Q3_K"), "GSQ-RCO-Q3_K_S")
        self.assertEqual(hy4_gguf.canonical("iq2_ch"), "IQ2_CH")
        self.assertEqual(hy4_gguf.canonical("iq2_ah"), "IQ2_AH")
        self.assertEqual(hy4_gguf.canonical("q4_k_m"), "Q4_K_M")
        self.assertEqual(hy4_gguf.canonical("iq3_s"), "IQ3_S")
        self.assertIsNone(hy4_gguf.canonical("SQ-64"))
        self.assertIsNone(hy4_gguf.canonical("Q3_K"))  # pending until AngelSlim uploads shard 1

    def test_the_ram_words_and_recommendations(self):
        self.assertEqual(hy4_gguf.fit_words("Q4_K_M", 192)["level"], "ok")
        self.assertEqual(hy4_gguf.fit_words("Q4_K_M", 128)["level"], "ok")
        self.assertEqual(hy4_gguf.fit_words("Q4_K_M", None)["level"], "unknown")
        tight = hy4_gguf.fit_words("Q4_K_M", 64)
        self.assertEqual((tight["level"], tight["suggest"]), ("tight", "IQ2_CH"))
        self.assertEqual(hy4_gguf.fit_words("IQ2_CH", 64)["level"], "ok")
        self.assertEqual(hy4_gguf.fit_words("IQ2_AH", 96)["level"], "ok")
        self.assertEqual(hy4_gguf.recommend(192, 32), "Q4_K_M")
        self.assertEqual(hy4_gguf.recommend(128, 32), "Q4_K_M")
        self.assertEqual(hy4_gguf.recommend(96, None, unified=True), "IQ2_AH")
        # X2: 128 GB unified Macs prefer resident IQ2_AH / GSQ-RCO-Q2_K_XL over non-resident Q4_K_M
        self.assertEqual(hy4_gguf.recommend(128, None, unified=True), "IQ2_AH")
        self.assertEqual(hy4_gguf.recommend(192, None, unified=True), "Q4_K_M")
        self.assertEqual(hy4_gguf.recommend_v4(128, None, unified=True)["build"], "GSQ-RCO-Q2_K_XL")
        self.assertEqual(hy4_gguf.recommend_v4(192, None, unified=True)["build"], "Q4_K_M")
        mac128_q4 = hy4_gguf.fit_words("Q4_K_M", 128, unified=True)
        self.assertEqual((mac128_q4["level"], mac128_q4["suggest"]), ("tight", "IQ2_AH"))
        self.assertEqual(hy4_gguf.recommend(64, 16), "IQ2_CH")

    def test_unified_warning_does_not_offer_another_streaming_build(self):
        for ram in (32, 64):
            for build in ("GSQ-RCO-IQ2_XXS", "GSQ-RCO-IQ2_S", "IQ2_CH"):
                with self.subTest(ram=ram, build=build):
                    fit = hy4_gguf.fit_words(build, ram, unified=True)
                    self.assertEqual(fit["level"], "tight")
                    self.assertIn("stream", fit["text"])
                    self.assertIsNone(fit["suggest"])
                    self.assertNotIn("stays resident", fit["text"])

        # At 96 GiB only Q2_K_XL of these two alternatives fits the estimated budget.
        fit = hy4_gguf.fit_words("GSQ-RCO-Q3_K_S", 96, unified=True)
        self.assertEqual(fit["suggest"], "GSQ-RCO-Q2_K_XL")
        self.assertIn(fit["suggest"], fit["text"])
        self.assertIsNone(hy4_gguf.fit_words("IQ2_AH", 96, unified=True)["suggest"])

        # Metal reserves more than 12 GiB beyond 128K. Do not promise a fallback there.
        long_fit = hy4_gguf.fit_words("GSQ-RCO-Q3_K_S", 80, unified=True, context=524288)
        self.assertIsNone(long_fit["suggest"])

    def test_local_files_need_the_exact_size_and_no_part_file(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            name = hy4_gguf.VISION_FILE
            (folder / name).write_bytes(b"short")
            self.assertEqual(hy4_gguf.local_files(folder), {})
            with mock.patch.dict(hy4_gguf.COMPANION_FILES, {name: (5, "0" * 64)}):
                self.assertEqual(list(hy4_gguf.local_files(folder)), [name])
                (folder / (name + ".part")).write_bytes(b"x")
                self.assertEqual(hy4_gguf.local_files(folder), {})


class Setup(unittest.TestCase):
    def test_the_family_table_and_the_pins(self):
        models = setup.HY4_FAMILIES["hy4-flash"]["models"]
        self.assertEqual([b for b in models if models[b]["format"] == "gguf"], list(hy4_gguf.ORDER))
        self.assertEqual([b for b in models if models[b]["format"] == "strata"], [])  # no public .strata quants for Hy4.1
        self.assertEqual(models["IQ2_CH"]["ram_gb"], 64)
        self.assertEqual(models["IQ2_AH"]["ram_gb"], 80)
        self.assertEqual(models["Q4_K_M"]["ram_gb"], 128)
        self.assertEqual(setup.REPO_PINS[hy4_gguf.GSQ_RCO_REPO], hy4_gguf.GSQ_RCO_FILES)
        self.assertEqual(setup.HF_REVISIONS[hy4_gguf.GSQ_RCO_REPO], hy4_gguf.GSQ_RCO_REVISION)
        self.assertIn(hy4_gguf.GSQ_RCO_REPO, setup.MS_UNAVAILABLE_REPOS)
        self.assertEqual(setup.REPO_PINS[hy4_gguf.REPO], hy4_gguf.FILES)
        self.assertEqual(setup.REPO_PINS[hy4_gguf.XYLOLABS_REPO], hy4_gguf.XYLOLABS_FILES)
        self.assertEqual(setup.HF_REVISIONS[hy4_gguf.XYLOLABS_REPO], hy4_gguf.XYLOLABS_REVISION)
        self.assertEqual(setup.REPO_PINS[hy4_gguf.COMPANION_REPO], hy4_gguf.COMPANION_FILES)
        self.assertEqual(setup.HF_REVISIONS[hy4_gguf.COMPANION_REPO], hy4_gguf.COMPANION_REVISION)
        self.assertTrue(setup.sizes_of_family(setup.HY4_FAMILIES["hy4-flash"]).keys() >= set(hy4_gguf.ORDER))

    def test_the_run_config_of_a_gguf_install_is_read_back_as_its_size(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "strata-hy4-flash-iq2_ah.json"
            cfg.write_text('{"arch": "hy4-flash", "args": ["--native", "x.gguf", "--context", "131072", "--vision-shard", "m.gguf"], "port": 18500}', encoding="utf-8")
            got = setup.choices_from_config(cfg)
        self.assertEqual((got["family"], got["model"], got["context"], got["vision"]), ("hy4-flash", "IQ2_AH", 131072, "yes"))

    def test_setup_refuses_a_gguf_build_without_any_usable_gpu_before_fetching(self):
        a = types.SimpleNamespace(model="IQ2_CH", vision=None, gguf_dir=None, models_dir=None, backend=None, gpus=None, context=None)
        with mock.patch.object(setup, "download", side_effect=AssertionError("nothing is downloaded")), mock.patch.object(setup, "fail", side_effect=SystemExit(2)) as failed:
            with self.assertRaises(SystemExit):
                setup.install_hy4_flash(a, "hy4-flash", None, False, [], None, [], 18500, 128.0, None)
        self.assertIn("no usable GPU", failed.call_args.args[0])


class Catalog(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.dict(os.environ, {"STRATA_HY4_SHOW": "0"})
        patch.start()
        self.addCleanup(patch.stop)
        self.s = M.Strata(HERE)

    def rows(self, hw):
        fams = {f["family"]: f for f in self.s.model_table(hw)}
        if "hy4-flash" not in fams:
            return {}
        return {x["model"]: x for x in fams["hy4-flash"]["sizes"] if x.get("format") == "gguf"}

    def test_all_four_gpu_vendors_get_all_eleven_hy41_builds(self):
        for hw in (
            {"ram_gb": 192.0, "gpus": [NV]},
            {"ram_gb": 192.0, "gpus": [AMD]},
            {"ram_gb": 192.0, "gpus": [INTEL]},
            {"ram_gb": 128.0, "gpus": [MAC], "mac": {"chip": "Apple M4 Max", "macos": "15.4", "unified_gb": 128.0}},
        ):
            by = self.rows(hw)
            self.assertEqual(list(by), list(hy4_gguf.ORDER), hw)
            self.assertEqual(by["GSQ-RCO-IQ2_XXS"]["id"], "hy4-flash-gsq-rco-iq2_xxs")
            self.assertEqual(by["GSQ-RCO-IQ2_S"]["id"], "hy4-flash-gsq-rco-iq2_s")
            self.assertEqual(by["GSQ-RCO-Q2_K_XL"]["id"], "hy4-flash-gsq-rco-q2_k_xl")
            self.assertEqual(by["GSQ-RCO-Q3_K_S"]["id"], "hy4-flash-gsq-rco-q3_k_s")
            self.assertTrue(by["GSQ-RCO-IQ2_XXS"]["hy4"]["gsq_rco"])
            self.assertEqual(by["GSQ-RCO-IQ2_XXS"]["hy4"]["engram_gb"], 126.7)
            self.assertEqual(by["GSQ-RCO-IQ2_XXS"]["hy4"]["dfly_file"], hy4_gguf.GSQ_RCO_DFLY_FILE)
            self.assertEqual(by["IQ2_CH"]["id"], "hy4-flash-iq2_ch")
            self.assertEqual(by["IQ2_AH"]["id"], "hy4-flash-iq2_ah")
            self.assertEqual(by["Q4_K_M"]["id"], "hy4-flash-q4_k_m")
            self.assertEqual(by["IQ3_S"]["id"], "hy4-flash-iq3_s")
            self.assertEqual(by["IQ2_CH"]["hy4"]["context"], 131072)
            self.assertTrue(by["IQ2_CH"]["images"])

    def test_a_pc_with_64_gb_ram_recommends_iq2_ch_and_warns_on_q4_k_m(self):
        by = self.rows({"ram_gb": 64.0, "gpus": [{"index": 0, "name": "NVIDIA RTX 4060", "vram_gb": 8.0, "usable": True, "vendor": "nvidia"}]})
        self.assertEqual(by["IQ2_CH"]["on_this_pc"], "fits")
        self.assertTrue(by["IQ2_CH"]["hy4"]["recommended"])
        self.assertEqual(by["Q4_K_M"]["on_this_pc"], "may run slower")
        self.assertEqual(by["Q4_K_M"]["hy4"]["fit"]["suggest"], "IQ2_CH")

    def test_no_gpu_gets_no_gguf_build_unless_installed(self):
        self.assertEqual(self.rows({"ram_gb": 192.0, "gpus": []}), {})
        with mock.patch.object(self.s, "configs", return_value=[Path("strata-hy4-flash-iq2_ch.json")]):
            by = self.rows({"ram_gb": 192.0, "gpus": []})
        self.assertEqual(list(by), ["IQ2_CH"])
        self.assertTrue(by["IQ2_CH"]["installed"])


class Plan(unittest.TestCase):
    def plan(self, model, hw, **kw):
        s = M.Strata(HERE)
        tools = M.Tools(s)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(s, "hardware", return_value=hw), mock.patch.object(s, "disk_free", return_value=900.0), \
                mock.patch.object(s, "engine_gpus", return_value=[NV]):
            return tools.install_plan("hy4-flash", model, kw.pop("context", None), kw.pop("vision", None), kw.pop("kv", None), None, None, "cuda", None, None,
                                      data_dir=str(Path(d) / "Strata-data"), **kw)

    HW = {"ram_gb": 192.0, "gpus": [NV], "os": "Windows"}

    def test_no_context_asked_leaves_the_engines_own_fit_and_images_are_on(self):
        plan, args = self.plan("IQ2_CH", self.HW)
        self.assertNotIn("--context", args)
        self.assertEqual(args[:6], ["--yes", "--no-start", "--family", "hy4-flash", "--model", "IQ2_CH"])
        self.assertEqual(plan["images"], "yes")
        self.assertEqual(plan["download_gb"], hy4_gguf.download_gb("IQ2_CH"))

    def test_choices_reach_setup(self):
        _plan, args = self.plan("Q4_K_M", self.HW, context=65536, kv="fp16", drafter="mtp", mtp="on", vision="no")
        self.assertEqual(args[args.index("--context") + 1], "65536")
        self.assertEqual(args[args.index("--kv") + 1], "fp16")
        self.assertEqual(args[args.index("--drafter") + 1], "mtp")
        self.assertEqual(args[args.index("--mtp") + 1], "on")
        self.assertEqual(args[args.index("--vision") + 1], "no")

    def test_expected_files_are_the_two_hy41_shards_and_companions(self):
        out = M.expected_files(setup, "hy4-flash", "IQ2_CH", Path("/models"), True)
        self.assertEqual([(Path(x["path"]).name, x["role"]) for x in out], [
            ("Hy4.1-flash-IQ2_CH-00001-of-00002.gguf", "model"),
            ("Hy4.1-flash-IQ2_CH-00002-of-00002.gguf", "model"),
            (hy4_gguf.DFLY_FILE, "model"),
            (hy4_gguf.VISION_FILE, "vision"),
        ])
        self.assertEqual(out[0]["bytes"], 62_736_392_224)
        self.assertEqual(out[1]["bytes"], 63_360_616_128)
        self.assertEqual(out[2]["bytes"], hy4_gguf.DFLY_BYTES)
        self.assertEqual(out[3]["bytes"], hy4_gguf.VISION_BYTES)

    def test_gsq_rco_install_plan_aliases_and_expected_files(self):
        plan, args = self.plan("GSQ-RCO-IQ2_XXS", self.HW)
        self.assertEqual(args[:6], ["--yes", "--no-start", "--family", "hy4-flash", "--model", "GSQ-RCO-IQ2_XXS"])
        self.assertEqual(plan["images"], "yes")
        self.assertEqual(plan["download_gb"], hy4_gguf.download_gb("GSQ-RCO-IQ2_XXS"))
        # Legacy alias GSQ-RCO-2.25 resolves cleanly to GSQ-RCO-IQ2_XXS in install_plan
        plan_alias, args_alias = self.plan("GSQ-RCO-2.25", self.HW)
        self.assertEqual(args_alias[5], "GSQ-RCO-IQ2_XXS")
        self.assertEqual(plan_alias["download_gb"], plan["download_gb"])
        # Xylolabs IQ3_S also passes install_plan cleanly
        plan_x, args_x = self.plan("IQ3_S", self.HW)
        self.assertEqual(args_x[5], "IQ3_S")
        self.assertEqual(plan_x["download_gb"], hy4_gguf.download_gb("IQ3_S"))
        # expected_files for GSQ-RCO lists trunk + shared BF16 Engram + Q8 DFly + zero-collision Vision
        out = M.expected_files(setup, "hy4-flash", "GSQ-RCO-IQ2_XXS", Path("/models"), True)
        self.assertEqual([(Path(x["path"]).name, x["role"]) for x in out], [
            ("Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf", "model"),
            ("Hy4.1-flash-Engram-BF16.gguf", "model"),
            ("dfly-Hy4.1-flash-Q8_0.gguf", "model"),
            ("mmproj-Hy4.1-flash-Q8_0.gguf", "vision"),
        ])
        self.assertEqual(out[0]["bytes"], 44_406_053_824)
        self.assertEqual(out[1]["bytes"], 126_721_232_160)
        self.assertEqual(out[2]["bytes"], 910_535_456)
        self.assertEqual(out[3]["bytes"], 784_523_840)


class MtpSwitch(unittest.TestCase):
    """A Hy4.1-Flash GGUF config has `--mtp --draft-tokens 3`: --mtp is a switch there, not a folder."""

    CFG = {"arch": "hy4-flash", "exe": "component:strata-engine",
           "args": ["--native", "/nowhere/m-00001-of-00002.gguf", "--pack", "/nowhere/pack", "--context", "131072", "--mtp", "--draft-tokens", "3"]}

    def test_the_footprint_names_no_draft_folder(self):
        from strata_control import discovery
        fp = discovery.footprint(self.CFG)
        self.assertIsNone(fp.mtp)
        self.assertEqual(discovery.footprint({"args": ["--pack", "p", "--mtp", "/m/mtp"]}).mtp, Path("/m/mtp"))
        self.assertIsNone(discovery.footprint({"args": ["--mtp", "2"]}).mtp)

    def test_the_doctor_checks_no_draft_folder(self):
        from strata_control import doctor
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "strata-x.json"
            cfg.write_text(__import__("json").dumps({**self.CFG, "tokenizer": str(Path(d) / "tok")}), encoding="utf-8")
            found = doctor.inspect(cfg)
        names = [c.get("name") for c in found.get("components", [])]
        self.assertNotIn("mtp", names)

    def test_the_models_paths_name_no_draft_folder(self):
        s = M.Strata(HERE)
        files, dirs = s.model_paths(self.CFG)
        self.assertEqual([p.name for p in dirs], ["pack"])
        self.assertEqual(s.model_paths({"args": ["--mtp", "/m/mtp"]})[1], [Path("/m/mtp")])


class AppConfig(unittest.TestCase):
    def test_effort_position_end_is_not_sent_to_the_hy4_gguf_engine(self):
        from serve import server
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "strata"
            exe.write_bytes(b"\0--tail-role-token\0")
            tok = types.SimpleNamespace(encode=lambda text, parse_special=False: [7])
            self.assertEqual(server.effort_end_args({"effort_position": "end"}, str(exe), tok), ["--tail-role-token", "7"])
            self.assertIsNone(server.effort_end_args({"effort_position": "end", "arch": "hy4-flash"}, str(exe), tok))


class EngineWords(unittest.TestCase):
    def test_cuda12_is_no_longer_refused_with_stale_cuda13_message(self):
        self.assertFalse(hy4_flash.cuda12_without_gguf())
        self.assertFalse(hasattr(hy4_flash, "NO_GGUF_CUDA12"))


if __name__ == "__main__":
    unittest.main()
