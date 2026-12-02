"""AngelSlim's Hy4-Flash GGUF builds in the Models catalog, the install plan and the setup branch (strata_control/hy4_gguf.py)."""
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


class Data(unittest.TestCase):
    def test_the_pins_are_the_repositorys(self):
        self.assertEqual(hy4_gguf.REPO, "AngelSlim/Hy4-flash-GGUF")
        self.assertTrue(re.fullmatch(r"[0-9a-f]{40}", hy4_gguf.REVISION))
        for name, (size, sha) in hy4_gguf.FILES.items():
            self.assertTrue(re.fullmatch(r"[0-9a-f]{64}", sha), name)
            self.assertGreater(size, 10**9, name)
        self.assertEqual(hy4_gguf.files_of("Q4_K_M_MTP_Q8_0"), ["Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf",
                                                                  "Hy4-flash-Q4_K_M_MTP_Q8_0-00002-of-00002.gguf", "mmproj-Hy4-flash-bf16.gguf"])
        self.assertEqual(hy4_gguf.files_of("Q4_K_M_MTP_Q8_0_Prune25", vision=False), ["Hy4-flash-Q4_K_M_MTP_Q8_0_Prune25-00001-of-00002.gguf",
                                                                                       "Hy4-flash-Q4_K_M_MTP_Q8_0_Prune25-00002-of-00002.gguf"])
        self.assertTrue(all(n in hy4_gguf.FILES for b in hy4_gguf.ORDER for n in hy4_gguf.files_of(b)))
        self.assertEqual(hy4_gguf.url_of("mmproj-Hy4-flash-bf16.gguf"), f"https://huggingface.co/AngelSlim/Hy4-flash-GGUF/resolve/{hy4_gguf.REVISION}/mmproj-Hy4-flash-bf16.gguf")

    def test_sizes_and_the_default(self):
        self.assertEqual(hy4_gguf.ORDER[0], hy4_gguf.DEFAULT_BUILD, "Q4_K_M_MTP_Q8_0 is the default")
        self.assertEqual(hy4_gguf.download_gb("Q4_K_M_MTP_Q8_0"), 165.9)
        self.assertEqual(hy4_gguf.download_gb("Q4_K_M_MTP_Q8_0_Prune25"), 142.5)
        self.assertEqual(hy4_gguf.download_gb("Q4_K_M_MTP_Q8_0", vision=False), 164.8)
        self.assertEqual(hy4_gguf.DEFAULT_CONTEXT, 131072)
        self.assertEqual(hy4_gguf.canonical("q4_k_m_mtp_q8_0_prune25"), "Q4_K_M_MTP_Q8_0_Prune25")
        self.assertIsNone(hy4_gguf.canonical("SQ-64"))
        self.assertIsNone(hy4_gguf.canonical("Q4_K_M"))

    def test_the_ram_words(self):
        full, less = hy4_gguf.DEFAULT_BUILD, hy4_gguf.LESS_RAM_BUILD
        self.assertEqual(hy4_gguf.fit_words(full, 192)["level"], "ok")
        self.assertEqual(hy4_gguf.fit_words(full, 128)["level"], "ok")
        self.assertEqual(hy4_gguf.fit_words(full, None)["level"], "unknown")
        tight = hy4_gguf.fit_words(full, 100)
        self.assertEqual((tight["level"], tight["suggest"]), ("tight", less))
        self.assertIn("about 128 GB", tight["text"])
        self.assertIn(less, tight["text"])
        very = hy4_gguf.fit_words(full, 64)
        self.assertEqual((very["level"], very["suggest"]), ("tight", None))
        self.assertEqual(hy4_gguf.fit_words(less, 96)["level"], "ok")
        self.assertEqual(hy4_gguf.fit_words(less, 64)["level"], "tight")
        self.assertEqual(hy4_gguf.recommend(192), full)
        self.assertEqual(hy4_gguf.recommend(100), less)
        self.assertEqual(hy4_gguf.recommend(64), full)

    def test_local_files_need_the_exact_size_and_no_part_file(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            name = hy4_gguf.VISION_FILE
            (folder / name).write_bytes(b"short")
            self.assertEqual(hy4_gguf.local_files(folder), {})
            with mock.patch.dict(hy4_gguf.FILES, {name: (5, "0" * 64)}):
                self.assertEqual(list(hy4_gguf.local_files(folder)), [name])
                (folder / (name + ".part")).write_bytes(b"x")
                self.assertEqual(hy4_gguf.local_files(folder), {})


class Setup(unittest.TestCase):
    def test_the_family_table_and_the_pins(self):
        models = setup.HY4_FAMILIES["hy4-flash"]["models"]
        self.assertEqual([b for b in models if models[b]["format"] == "gguf"], list(hy4_gguf.ORDER))
        self.assertEqual(models["Q4_K_M_MTP_Q8_0"]["ram_gb"], 128)
        self.assertEqual(models["Q4_K_M_MTP_Q8_0_Prune25"]["ram_gb"], 96)
        self.assertEqual(setup.REPO_PINS[hy4_gguf.REPO], hy4_gguf.pins())
        self.assertEqual(setup.sizes_of_family(setup.HY4_FAMILIES["hy4-flash"]).keys() >= set(hy4_gguf.ORDER), True)

    def test_the_run_config_of_a_gguf_install_is_read_back_as_its_size(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "strata-hy4-flash-q4_k_m_mtp_q8_0_prune25.json"
            cfg.write_text('{"arch": "hy4-flash", "args": ["--native", "x.gguf", "--context", "131072", "--vision-shard", "m.gguf"], "port": 18500}', encoding="utf-8")
            got = setup.choices_from_config(cfg)
        self.assertEqual((got["family"], got["model"], got["context"], got["vision"]), ("hy4-flash", "Q4_K_M_MTP_Q8_0_Prune25", 131072, "yes"))

    def test_setup_refuses_a_gguf_build_without_an_nvidia_card_before_anything_is_fetched(self):
        a = types.SimpleNamespace(model="Q4_K_M_MTP_Q8_0", vision=None, gguf_dir=None, models_dir=None, backend=None, gpus=None, context=None)
        with mock.patch.object(setup, "download", side_effect=AssertionError("nothing is downloaded")), mock.patch.object(setup, "fail", side_effect=SystemExit(2)) as failed:
            with self.assertRaises(SystemExit):
                setup.install_hy4_flash(a, "hy4-flash", {"index": 0, "name": "AMD", "vram_gb": 16}, True, [], None, [], 18500, 192.0, None)
        self.assertIn("NVIDIA", failed.call_args.args[0])
        self.assertIn("no usable NVIDIA GPU", failed.call_args.args[0])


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
        return {x["model"]: x for x in fams["hy4-flash"]["sizes"] if x.get("format") == "gguf"}      # the `.strata` builds follow their own rule (sources and files here)

    def test_nvidia_gets_both_builds_with_download_size_and_ram_words(self):
        by = self.rows({"ram_gb": 192.0, "gpus": [NV]})
        self.assertEqual(list(by), ["Q4_K_M_MTP_Q8_0", "Q4_K_M_MTP_Q8_0_Prune25"])
        full, less = by["Q4_K_M_MTP_Q8_0"], by["Q4_K_M_MTP_Q8_0_Prune25"]
        self.assertEqual((full["format"], full["gpu_vendor"], full["download_gb"], full["id"]), ("gguf", "nvidia", 165.9, "hy4-flash-q4_k_m_mtp_q8_0"))
        self.assertEqual((less["format"], less["download_gb"], less["id"]), ("gguf", 142.5, "hy4-flash-q4_k_m_mtp_q8_0_prune25"))
        self.assertTrue(full["images"] and less["images"])
        self.assertEqual((full["on_this_pc"], full["hy4"]["recommended"], less["hy4"]["recommended"]), ("fits", True, False))
        self.assertEqual(full["hy4"]["context"], 131072)

    def test_a_pc_with_less_ram_is_warned_and_pointed_at_the_less_ram_build(self):
        by = self.rows({"ram_gb": 100.0, "gpus": [NV]})
        self.assertEqual(by["Q4_K_M_MTP_Q8_0"]["on_this_pc"], "may run slower")
        self.assertEqual(by["Q4_K_M_MTP_Q8_0"]["hy4"]["fit"]["suggest"], "Q4_K_M_MTP_Q8_0_Prune25")
        self.assertEqual((by["Q4_K_M_MTP_Q8_0_Prune25"]["on_this_pc"], by["Q4_K_M_MTP_Q8_0_Prune25"]["hy4"]["recommended"]), ("fits", True))
        by64 = self.rows({"ram_gb": 64.0, "gpus": [NV]})
        self.assertEqual({k: v["on_this_pc"] for k, v in by64.items()}, {"Q4_K_M_MTP_Q8_0": "may run slower", "Q4_K_M_MTP_Q8_0_Prune25": "may run slower"})

    def test_other_makes_and_the_mac_get_no_gguf_build(self):
        self.assertEqual(self.rows({"ram_gb": 192.0, "gpus": [AMD]}), {})
        self.assertEqual(self.rows({"ram_gb": 192.0, "gpus": [{**AMD, "vendor": "intel"}]}), {})
        self.assertEqual(self.rows({"ram_gb": 192.0, "gpus": []}), {})
        self.assertEqual(self.rows({"ram_gb": 192.0, "gpus": [NV], "engine_vendor": "amd"}), {})

    def test_an_installed_gguf_build_stays_listed_off_nvidia(self):
        with mock.patch.object(self.s, "configs", return_value=[Path("strata-hy4-flash-q4_k_m_mtp_q8_0.json")]):
            by = self.rows({"ram_gb": 192.0, "gpus": [AMD]})
        self.assertEqual(list(by), ["Q4_K_M_MTP_Q8_0"])
        self.assertTrue(by["Q4_K_M_MTP_Q8_0"]["installed"])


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
        plan, args = self.plan("Q4_K_M_MTP_Q8_0", self.HW)
        self.assertNotIn("--context", args)
        self.assertEqual(args[:6], ["--yes", "--no-start", "--family", "hy4-flash", "--model", "Q4_K_M_MTP_Q8_0"])
        self.assertEqual(plan["images"], "yes")
        self.assertEqual(plan["download_gb"], 165.9)

    def test_choices_reach_setup(self):
        _plan, args = self.plan("Q4_K_M_MTP_Q8_0_Prune25", self.HW, context=65536, kv="fp16", drafter="mtp", mtp="on", vision="no")
        self.assertEqual(args[args.index("--context") + 1], "65536")
        self.assertEqual(args[args.index("--kv") + 1], "fp16")
        self.assertEqual(args[args.index("--drafter") + 1], "mtp")
        self.assertEqual(args[args.index("--mtp") + 1], "on")
        self.assertEqual(args[args.index("--vision") + 1], "no")

    def test_expected_files_are_the_shards_and_the_reader(self):
        out = M.expected_files(setup, "hy4-flash", "Q4_K_M_MTP_Q8_0", Path("/models"), True)
        self.assertEqual([(Path(x["path"]).name, x["role"]) for x in out], [("Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf", "model"),
                                                                              ("Hy4-flash-Q4_K_M_MTP_Q8_0-00002-of-00002.gguf", "model"),
                                                                              ("mmproj-Hy4-flash-bf16.gguf", "vision")])
        self.assertEqual(out[0]["bytes"], 101_480_367_104)


class MtpSwitch(unittest.TestCase):
    """A Hy4-Flash GGUF config has `--mtp --draft-tokens 3`: --mtp is a switch there, not a folder (found by the real-model run, 2026-12-02: models list said a part named
    "--draft-tokens" was missing)."""

    CFG = {"arch": "hy4-flash", "exe": "component:strata-engine",
           "args": ["--native", "/nowhere/m-00001-of-00002.gguf", "--pack", "/nowhere/pack", "--context", "131072", "--mtp", "--draft-tokens", "3"]}

    def test_the_footprint_names_no_draft_folder(self):
        from strata_control import discovery
        fp = discovery.footprint(self.CFG)
        self.assertIsNone(fp.mtp)
        self.assertEqual(discovery.footprint({"args": ["--pack", "p", "--mtp", "/m/mtp"]}).mtp, Path("/m/mtp"))       # a Flash-Next --mtp folder is still one
        self.assertIsNone(discovery.footprint({"args": ["--mtp", "2"]}).mtp)                                           # Qwen3.6's draft depth, as before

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
        """The app's Load writes effort_position "end" for every model; the Strata engine knows --tail-role-token, but its Hy4-Flash GGUF engine has no trailing effort turn."""
        from serve import server
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "strata"
            exe.write_bytes(b"\0--tail-role-token\0")
            tok = types.SimpleNamespace(encode=lambda text, parse_special=False: [7])
            self.assertEqual(server.effort_end_args({"effort_position": "end"}, str(exe), tok), ["--tail-role-token", "7"])        # a Qwen config: as before
            self.assertIsNone(server.effort_end_args({"effort_position": "end", "arch": "hy4-flash"}, str(exe), tok))


class EngineWords(unittest.TestCase):
    def test_the_installed_engine_without_the_marker_is_named_in_the_setup_refusal(self):
        self.assertIn("CUDA 13", hy4_flash.NO_GGUF_CUDA12)


if __name__ == "__main__":
    unittest.main()
