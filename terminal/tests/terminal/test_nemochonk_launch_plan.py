"""`strata launch` for NemoChonk-Nano-95B-A7B: its engine is the component strata-nemochonk (shape "nemochonk"); the choices (context, KV format, tier, drafting, pictures, effort) reach the run config as
flags the engine parses and as keys serve reads (strata_cli/launch/{runner,settings,adopt}.py, strata_control/nemochonk_fit.py); the catalog and adopt know the packs; the setup installer writes the
run config of the plan for 8 GB / 24 GB / 96 GB machines."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from sparse_sized import sparse_sized
from launch_support import HW_24, Home, catalog
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_cli.launch import adopt, runner as R, settings as S
from strata_control import nemochonk_family as F
from strata_control import nemochonk_fit, tune_knobs

PACK = "C:/m/" + F.MODEL_FILES["Ultra"]
DM = "C:/m/" + F.DMTP5_FILE
VIS = "C:/m/" + F.VISION_FILE
#: a start of one of our packs: ncx's flags (nemochonk_fit.PACK_ENGINE_FLAGS)
BASE = {"exe": "component:strata-nemochonk", "arch": "nemochonk", "model_name": "nemochonk-ultra", "port": 8095, "drafting": "off",
        "args": ["--model", PACK, "--ctx", "131072", "--vision", VIS, "--vision-mode", "cpu", "--dmtp5", DM],
        F.DMTP5_CONFIG_KEY: DM, F.VISION_CONFIG_KEY: VIS}
#: a start of a community GGUF: the PR #10138 engine's flags (nemochonk_fit.ENGINE_FLAGS)
GGUF = "C:/m/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL.gguf"
GGUF_BASE = {"exe": "component:strata-nemochonk", "arch": "nemochonk", "model_name": "nemochonk-ud-q4_k_xl", "port": 8095, "drafting": "off",
             "args": ["--model", GGUF, "--gpus", "1", "--gpu-ids", "0", "--ctx", "131072", "--promote", "3", "--mtp", "0", "--mmproj", "C:/m/mmproj.gguf"]}


def runner_for(family, **kw):
    r = object.__new__(R.Runner)
    r.s = S.LaunchSettings(family=family, **kw)
    return r


def value(args, flag):
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def derive(**kw):
    return R.derive_config(BASE, S.LaunchSettings(family="nemochonk", port=8123, **kw), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")


class DraftingWord(unittest.TestCase):
    """`--drafting mtp|off` (the Docker image's DRAFTING) is --mtp on|off for NemoChonk: in the run config, in the plan line and in what setup is asked to download."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="strata-nemo-draft-")
        self.addCleanup(tmp.cleanup)
        self.pack = Path(tmp.name) / F.MODEL_FILES["Ultra"]
        self.shard = Path(tmp.name) / F.DMTP5_FILE
        self.pack.write_text("x", encoding="utf-8")
        with open(self.shard, "wb") as f:
            sparse_sized(f, F.FILES[F.DMTP5_FILE][0])                                            # companion_of checks the pinned size

    def start(self, backend, *more, **kw):
        base = {"arch": "nemochonk", "backend": backend, "drafting": "off", "args": ["--model", str(self.pack), "--ctx", "131072", *more]}
        return R.derive_config(base, S.LaunchSettings(family="nemochonk", **kw), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")

    def test_the_run_config(self):
        for kw, on in (({}, False), ({"drafting": "auto"}, False), ({"drafting": "mtp"}, True), ({"mtp": "on"}, True), ({"mtp": "on", "drafting": "off"}, True), ({"mtp": "off", "drafting": "mtp"}, False)):
            with self.subTest(**kw):
                self.assertEqual(value(self.start("hip", **kw)["args"], "--dmtp5"), str(self.shard) if on else None)
        self.assertNotIn("--dmtp5", self.start("hip", "--dmtp5", str(self.shard), drafting="off")["args"])
        self.assertIn(F.DMTP5_CONFIG_KEY, self.start("metal"))                                  # the Mac's default stays on
        self.assertNotIn(F.DMTP5_CONFIG_KEY, self.start("metal", drafting="off"))

    def test_setup_is_asked_for_the_shard_and_the_plan_says_so(self):
        for kw, word in (({}, None), ({"drafting": "auto"}, None), ({"drafting": "mtp"}, "on"), ({"mtp": "on"}, "on"), ({"drafting": "off"}, "off")):
            with self.subTest(**kw), Home():
                r = R.Runner(S.LaunchSettings(family="nemochonk", model="Ultra", context=131072, vision="off", **kw), catalog=catalog(HW_24))
                self.assertEqual(value([str(a) for a in r.setup_args()], "--mtp"), word)
                self.assertEqual(r.drafting_plan_line().startswith("Drafting: DMTP5 (on"), word == "on")

    def test_an_installed_pack_without_the_shard_runs_setup_again_only_when_it_is_named(self):
        cfg = self.pack.parent / "run.json"
        cfg.write_text(json.dumps({"arch": "nemochonk", "args": ["--model", str(self.pack)]}), encoding="utf-8")
        self.assertFalse(runner_for("nemochonk", drafting="mtp").layer_back(cfg))                # the shard is there
        self.shard.unlink()
        for kw, again in (({"drafting": "mtp"}, True), ({"mtp": "on"}, True), ({}, False), ({"drafting": "auto"}, False), ({"drafting": "off"}, False)):
            with self.subTest(**kw):
                self.assertEqual(runner_for("nemochonk", **kw).layer_back(cfg), again)


class Which(unittest.TestCase):
    def test_the_family_and_its_engine(self):
        r = runner_for("nemochonk")
        self.assertEqual(r.model_shape(), "nemochonk")
        self.assertTrue(r.is_nemochonk())
        self.assertTrue(r.is_native_strata_family())
        self.assertFalse(runner_for("ling-3.2-air").is_nemochonk())
        with mock.patch.object(R.Runner, "catalog", create=True) as cat:
            cat.strata.setup_module.return_value = mock.Mock(FAMILIES={"qwen": {}}, NEMOCHONK_FAMILIES={"nemochonk": {"title": "Mistral 5 Nano NemoChonk"}}, HY4_FAMILIES={}, INKLING_FAMILIES={}, LING32_FAMILIES={}, QWEN4_FAMILIES={})
            self.assertEqual(runner_for("nemochonk").model_title(), "Mistral 5 Nano NemoChonk")

    def test_maximum_parallel_is_one_request(self):
        self.assertEqual(S.max_parallel("nemochonk"), 1)
        notes = S.check_parallel(S.LaunchSettings(family="nemochonk", parallel=4), vram_gb=24, ram_gb=64)
        self.assertTrue(any("one request at a time" in n.text for n in notes))


class ApplyChoices(unittest.TestCase):
    def test_a_pack_takes_the_context_and_no_pr_engine_flag(self):
        out = R.apply_choices(BASE, S.LaunchSettings(family="nemochonk", context=262144, kv="q8_0"))
        a = out["args"]
        self.assertEqual(value(a, "--ctx"), "262144")
        for bad in ("--kv", "--elastic", "--promote", "--gpus", "--mtp", "--mmproj"):
            self.assertNotIn(bad, a)                                       # ncx plans the KV and the tiers itself
        self.assertEqual(BASE["args"][BASE["args"].index("--ctx") + 1], "131072")      # the input is not touched

    def test_a_pack_config_of_an_earlier_build_loses_the_pr_engine_flags(self):
        old = {**BASE, "args": ["--model", PACK, "--gpus", "1", "--gpu-ids", "0", "--ctx", "131072", "--promote", "3", "--mtp", "1", "--mtp-depth", "2", "--mtp-dir", DM, "--elastic", "1", "--mmproj", VIS]}
        a = R.apply_choices(old, S.LaunchSettings(family="nemochonk", context=65536))["args"]
        self.assertEqual(a, ["--model", PACK, "--ctx", "65536"])

    def test_context_kv_and_elastic_of_a_community_gguf(self):
        cfg = {**GGUF_BASE}
        out = R.apply_choices(cfg, S.LaunchSettings(family="nemochonk", context=262144, kv="q8_0"))
        a = out["args"]
        self.assertEqual(value(a, "--ctx"), "262144")
        self.assertEqual(value(a, "--kv"), "q8_0")
        self.assertIn("--elastic", a)
        small = R.apply_choices(out, S.LaunchSettings(family="nemochonk", context=8192, kv="bf16"))
        self.assertEqual(value(small["args"], "--ctx"), "8192")
        self.assertNotIn("--kv", small["args"])                          # bf16 is the engine's own default
        off = R.apply_choices(GGUF_BASE, S.LaunchSettings(family="nemochonk", vision="off"))
        self.assertNotIn("--mmproj", off["args"])
        self.assertEqual(GGUF_BASE["args"][GGUF_BASE["args"].index("--ctx") + 1], "131072")      # the input is not touched

    def test_a_flag_the_engine_does_not_parse_is_never_written(self):
        out = R.apply_choices(BASE, S.LaunchSettings(family="nemochonk", context=65536, kv="q4_0", tier="C", parallel=4, mtp="on"))
        a = out["args"]
        for bad in ("--tier", "--max-running", "--kv-host", "--ep", "--max-context", "--tokenizer", "--script-filter", "--kv", "--mtp"):
            self.assertNotIn(bad, a)
        self.assertEqual(out["nemochonk_tier"], "nvme")                  # asked for: kept as a key, the engine has no flag for it yet

    def test_drafting_off_takes_the_shard_out(self):
        out = R.apply_choices(BASE, S.LaunchSettings(family="nemochonk", mtp="off"))
        a = out["args"]
        self.assertNotIn("--dmtp5", a)                                 # no drafting flag at all: ncx's own default is off
        self.assertNotIn(DM, a)
        self.assertNotIn(F.DMTP5_CONFIG_KEY, out)

    def test_pictures_off_takes_the_projector_out(self):
        out = R.apply_choices(BASE, S.LaunchSettings(family="nemochonk", vision="off"))
        for gone in ("--vision", "--vision-mode"):
            self.assertNotIn(gone, out["args"])
        self.assertNotIn(VIS, out["args"])
        self.assertNotIn(F.VISION_CONFIG_KEY, out)


class Vision(unittest.TestCase):
    def test_a_chosen_device_reaches_the_config(self):
        cpu = R.apply_choices(BASE, S.LaunchSettings(family="nemochonk", vision="cpu"))
        self.assertEqual((cpu[F.VISION_DEVICE_KEY], cpu[F.VISION_RAM_KEY]), ("cpu", 1.62))
        gpu = R.apply_choices(BASE, S.LaunchSettings(family="nemochonk", vision="gpu"))
        self.assertEqual((gpu[F.VISION_DEVICE_KEY], gpu[F.VISION_RAM_KEY]), ("gpu", 0.0))
        self.assertEqual(value(gpu["args"], "--vision-mode"), "gpu")           # ncx takes the mode explicitly: the owner rule's word, or the person's
        self.assertEqual(value(cpu["args"], "--vision-mode"), "cpu")
        off = R.apply_choices({**BASE, F.VISION_DEVICE_KEY: "cpu"}, S.LaunchSettings(family="nemochonk", vision="off"))
        self.assertNotIn(F.VISION_DEVICE_KEY, off)

    def test_the_rule_by_computer(self):
        for gb, unified, want in ((8, False, "cpu"), (12, False, "cpu"), (16, False, "cpu"), (20, False, "cpu"), (24, False, "gpu"), (32, False, "gpu"), (0, True, "gpu")):
            r = runner_for("nemochonk")
            comp = mock.Mock(main_vram_gb=gb, usable_gpus=[{"vram_gb": gb, "unified_gb": 64.0 if unified else None}], gpus=[])
            r._catalog = mock.Mock()
            r._catalog.computer.return_value = comp
            with mock.patch.object(R.Runner, "catalog", new=r._catalog, create=True):
                self.assertEqual(r.nemochonk_vision_device(), want, (gb, unified))

    def test_nothing_chosen_resolves_to_the_rule_and_setup_is_told(self):
        r = runner_for("nemochonk", vision="on")
        with mock.patch.object(R.Runner, "nemochonk_vision_device", return_value="cpu"):
            self.assertEqual(r.resolved_vision(), "cpu")
            self.assertEqual(r.vision_word(), "cpu")
        r2 = runner_for("nemochonk", vision="gpu")
        self.assertEqual(r2.vision_word(), "gpu")
        self.assertEqual(runner_for("nemochonk", vision="off").vision_word(), "no")


class PlanLine(unittest.TestCase):
    def test_drafting_line_is_off_unless_asked_for(self):
        self.assertEqual(runner_for("nemochonk").drafting_plan_line(), "Drafting: off (--mtp on turns it on)")
        self.assertTrue(runner_for("nemochonk", mtp="on").drafting_plan_line().startswith("Drafting: DMTP5 (on"))
        with mock.patch.object(R.Runner, "nemochonk_on_mac", return_value=True):          # the Mac: DMTP5 drafting ON by default (F.DEFAULT_DMTP5_METAL), --mtp off turns it off
            self.assertIn("on by default on a Mac", runner_for("nemochonk").drafting_plan_line())
            self.assertEqual(runner_for("nemochonk", mtp="off").drafting_plan_line(), "Drafting: off (--mtp on turns it on)")


class Derive(unittest.TestCase):
    def test_effort_and_config_keys(self):
        cfg = derive(effort="xhigh")
        self.assertEqual(cfg["reasoning_effort"], "max")
        self.assertEqual(derive(effort="off")["reasoning_effort"], "none")
        self.assertEqual(derive(effort="low")["reasoning_effort"], "low")
        self.assertEqual(derive(thinking="on")["reasoning_effort"], "high")
        self.assertEqual(cfg["port"], 8123)
        self.assertEqual(cfg["arch"], "nemochonk")
        self.assertNotIn("mtp", cfg)

    def test_no_flash_next_flags_reach_the_engine(self):
        a = derive(context=65536, kv="int8")["args"]
        for bad in ("--prompt-cache-spread", "--mtp-gguf", "--draft", "--max-context"):
            self.assertNotIn(bad, a)
        self.assertEqual(value(a, "--ctx"), "65536")


class AdoptAndModelFiles(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)

    def sparse(self, name):
        with open(self.dir / name, "wb") as f:
            sparse_sized(f, F.FILES[name][0])
        return self.dir / name

    def tokenizer(self):
        d = self.dir / "tokenizer"
        d.mkdir(exist_ok=True)
        for n in F.TOKENIZER_NEEDED:
            (d / n).write_text("{}", encoding="utf-8")
        return d

    def test_model_files_never_return_a_companion(self):
        ultra = self.sparse(F.MODEL_FILES["Ultra"])
        self.sparse(F.DMTP5_FILE)
        self.sparse(F.VISION_FILE)
        self.assertEqual(adopt.model_files(self.dir, "nemochonk"), [ultra])
        self.assertEqual(adopt.model_files(ultra, "nemochonk"), [ultra])
        self.assertEqual(adopt.model_files(self.dir / "nowhere", "nemochonk"), [])

    def test_adopt_plan_for_a_pack_with_its_shards(self):
        pack = self.sparse(F.MODEL_FILES["Compact"])
        self.sparse(F.DMTP5_FILE)
        self.sparse(F.VISION_FILE)
        self.tokenizer()
        cfg, problems = adopt.plan(family="nemochonk", model="Compact", model_dir=self.dir, data_dir=self.dir / "data", src=self.dir, context=65536, kv=None, model_name="nemochonk-compact",
                                   family_def={}, log=self.dir / "x.log", backend="cuda", vram_gb=24.0, ram_gb=64.0, drafting="on")      # drafting is opt-in (F.DEFAULT_DMTP5 is False)
        self.assertEqual(problems, [])
        self.assertEqual(cfg["exe"], "component:strata-nemochonk")
        self.assertEqual(cfg["arch"], "nemochonk")
        a = cfg["args"]
        self.assertEqual(a[:2], ["--model", str(pack)])
        self.assertEqual(value(a, "--ctx"), "65536")
        self.assertEqual(value(a, "--dmtp5"), str(self.dir / F.DMTP5_FILE))
        self.assertEqual(value(a, "--vision"), str(self.dir / F.VISION_FILE))
        self.assertEqual(value(a, "--vision-mode"), "gpu")                    # a 24 GB card: the pictures are read on the card
        for bad in ("--mtp", "--mmproj", "--gpus", "--promote", "--elastic"):
            self.assertNotIn(bad, a)
        self.assertEqual(cfg[F.DMTP5_CONFIG_KEY], str(self.dir / F.DMTP5_FILE))
        self.assertEqual((cfg[F.VISION_DEVICE_KEY], cfg[F.VISION_RAM_KEY]), ("gpu", 0.0))      # a 24 GB card
        self.assertEqual(cfg["tokenizer"], str(self.dir / F.SERVE_TOKENIZER_DIR))          # serve reads (and writes) its own folder; the download folder tokenizer/ keeps the Hugging Face files
        self.assertEqual(cfg["backend"], "cuda")

    def test_adopt_names_a_missing_tokenizer_and_a_missing_pack(self):
        self.sparse(F.MODEL_FILES["Ultra"])
        cfg, problems = adopt.plan(family="nemochonk", model="Ultra", model_dir=self.dir, data_dir=self.dir / "data", src=self.dir, context=32768, kv=None, model_name="m", family_def={},
                                   log=self.dir / "x.log", backend=None)
        self.assertIsNone(cfg)
        self.assertTrue(any("tokenizer" in p for p in problems))
        empty = self.dir / "empty"
        empty.mkdir()
        cfg, problems = adopt.plan(family="nemochonk", model="Ultra", model_dir=empty, data_dir=self.dir, src=self.dir, context=32768, kv=None, model_name="m", family_def={}, log=self.dir / "x.log", backend=None)
        self.assertIsNone(cfg)
        self.assertTrue(any("not in" in p for p in problems))

    def test_adopt_with_no_card_known_still_plans(self):
        self.sparse(F.MODEL_FILES["Ultra"])
        self.tokenizer()
        cfg, problems = adopt.plan(family="nemochonk", model="Ultra", model_dir=self.dir, data_dir=self.dir / "data", src=self.dir, context=32768, kv=None, model_name="m", family_def={},
                                   log=self.dir / "x.log", backend=None)
        self.assertEqual(problems, [])
        self.assertNotIn("--mtp", cfg["args"])                                      # nothing asked for: no drafter flag


class CatalogRows(unittest.TestCase):
    def test_the_model_table_lists_both_builds_and_the_placement(self):
        import os
        os.environ[F.SHOW_ENV] = "1"
        self.addCleanup(os.environ.pop, F.SHOW_ENV, None)
        from tools import strata_mcp
        S_ = strata_mcp.Strata(ROOT, ROOT)
        hw = {"ram_gb": 32.0, "gpus": [{"vendor": "nvidia", "name": "RTX 3070", "vram_gb": 8.0, "usable": True, "arch": "86"}], "mac": False}
        table = S_.model_table(hw)
        fam = next(f for f in table if f["family"] == "nemochonk")
        sizes = {s["model"]: s for s in fam["sizes"]}
        self.assertEqual(set(sizes), {"Ultra", "Compact"})
        self.assertEqual(sizes["Compact"]["nemochonk"]["tier"], "C")                    # an 8 GB card with 32 GB of RAM: part of the experts is read from the SSD
        self.assertTrue(sizes["Compact"]["nemochonk"]["recommended"])
        self.assertEqual(sizes["Compact"]["on_this_pc"], "may run slower")
        self.assertGreater(sizes["Ultra"]["download_gb"], sizes["Compact"]["download_gb"])
        big = S_.model_table({"ram_gb": 128.0, "gpus": [{"vendor": "nvidia", "name": "RTX PRO 6000", "vram_gb": 96.0, "usable": True, "arch": "120"}], "mac": False})
        sizes2 = {s["model"]: s for f in big if f["family"] == "nemochonk" for s in f["sizes"]}
        self.assertEqual(sizes2["Ultra"]["on_this_pc"], "fits")
        self.assertEqual(sizes2["Ultra"]["nemochonk"]["tier"], "A")
        self.assertTrue(sizes2["Ultra"]["nemochonk"]["recommended"])


if __name__ == "__main__":
    unittest.main()
