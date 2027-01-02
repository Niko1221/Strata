"""`strata launch` for NemoChonk-Nano-95B-A7B: its engine is the component strata-nemochonk (shape "nemochonk"); the choices (context, KV format, tier, drafting, pictures, effort) reach the run config as
flags the engine parses and as keys serve reads (strata_cli/launch/{runner,settings,adopt}.py, strata_control/nemochonk_fit.py); the catalog and adopt know the packs; the setup installer writes the
run config of the plan for 8 GB / 24 GB / 96 GB machines."""

from __future__ import annotations

import sys
import tempfile
import unittest
from sparse_sized import sparse_sized
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_cli.launch import adopt, runner as R, settings as S
from strata_control import nemochonk_family as F
from strata_control import tune_knobs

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

    def test_parallel_is_opt_in_for_ncx_on_one_cuda_card(self):
        settings = S.LaunchSettings(family="nemochonk", parallel=4)
        self.assertEqual(R.fit_parallel_for(None, settings, 48, "cuda"), 1)
        self.assertEqual(S.max_parallel("nemochonk", "nvidia"), 4)
        for vendor in ("amd", "apple", "intel"):
            self.assertEqual(S.max_parallel("nemochonk", vendor), 1)
        notes = S.check_parallel(settings, vram_gb=24, ram_gb=64, vendor="nvidia")
        self.assertTrue(any("turn off drafting" in n.text for n in notes))

    def test_concurrency_requires_a_known_discrete_cuda_card(self):
        from strata_control import nemochonk_fit as fit
        s = S.LaunchSettings(family="nemochonk", parallel=2)
        self.assertEqual(S.max_parallel(s.family, None), 1)
        card = {"index": 0, "vendor": "nvidia", "vram_gb": 24}
        for cards in ([], [card, dict(card, index=1)], [dict(card, uma=True)]):
            notes = S.check_parallel(s, vram_gb=24, vendor="nvidia", cards=cards)
            self.assertIn("error", [n.level for n in notes])
            plan = fit.plan("Ultra", [c["vram_gb"] for c in cards], 64, slots=2,
                            unified=any(c.get("uma") for c in cards))
            self.assertEqual(plan["slots"], 1)
        s.gpus = [1]
        self.assertNotIn("error", [n.level for n in S.check_parallel(
            s, vram_gb=24, vendor="nvidia", cards=[card, dict(card, index=1)])])

    def test_concurrent_slots_require_growing_gpu_kv(self):
        from strata_control import nemochonk_fit as fit
        for options in (dict(kv_grow=False), dict(kv_resident=16384)):
            s = S.LaunchSettings(family="nemochonk", parallel=2, **options)
            notes = S.check_parallel(s, vram_gb=12, vendor="nvidia")
            self.assertTrue(any(n.level == "error" and "KV" in n.text for n in notes))
        p = fit.plan("Ultra", [12], 96, slots=2, ctx=131072)
        self.assertIsNone(p["kv_resident_auto"])
        self.assertTrue(p["elastic"])

    def test_concurrent_drafting_and_explicit_cache_format(self):
        from strata_control import nemochonk_fit as fit
        r = runner_for("nemochonk", parallel=4, mtp="on")
        self.assertIn("off", r.drafting_plan_line())
        p = fit.plan("Ultra", [48], 96, slots=4, vision=True, vision_device_choice="gpu", kv="Q8_0")
        self.assertEqual((p["vram_hold_gib"], p["kv"]), (0, "q8_0"))
        self.assertEqual(value(fit.pack_args(65536, kv="Q8_0"), "--kv"), "q8_0")
        fp8 = fit.plan("Ultra", [48], 96, slots=2, ctx=65536, kv="e4m3")
        self.assertEqual(fp8["kv"], "fp8")
        self.assertEqual(fp8["kv_max_gib"], 2 * 8 * 65536 * 776 / 2**30)

    def test_each_slot_needs_state_and_context_space(self):
        from strata_control import nemochonk_fit as fit
        one = fit.plan("Ultra", [24], 96, ctx=65536, vision=False, dmtp5="off")
        four = fit.plan("Ultra", [24], 96, ctx=65536, vision=False, slots=4, dmtp5="on")
        self.assertEqual((four["slots"], four["dmtp5"]), (4, False))
        self.assertLess(four["experts_vram_gib"], one["experts_vram_gib"])
        self.assertEqual(fit.plan("Ultra", [24], 96, slots=4, backend="hip")["slots"], 1)
        self.assertEqual(fit.plan("Ultra", [24, 24], 96, slots=4)["slots"], 1)


class ApplyChoices(unittest.TestCase):
    def test_a_pack_takes_the_context_kv_and_no_pr_engine_flag(self):
        out = R.apply_choices(BASE, S.LaunchSettings(family="nemochonk", context=262144, kv="q8_0"))
        a = out["args"]
        self.assertEqual(value(a, "--ctx"), "262144")
        self.assertEqual(value(a, "--kv"), "q8_0")
        for bad in ("--elastic", "--promote", "--gpus", "--mtp", "--mmproj"):
            self.assertNotIn(bad, a)
        for choice, expected in ((None, "q8_0"), ("bf16", "bf16")):
            again = R.apply_choices(out, S.LaunchSettings(family="nemochonk", kv=choice))["args"]
            self.assertEqual(again.count("--kv"), 1)
            self.assertEqual(value(again, "--kv"), expected)
        out_i8 = R.apply_choices(BASE, S.LaunchSettings(family="nemochonk", context=262144, kv="int8"))
        self.assertEqual(value(out_i8["args"], "--kv"), "q8_0")            # #12280: int8 alias maps cleanly to q8_0
        self.assertEqual(BASE["args"][BASE["args"].index("--ctx") + 1], "131072")      # the input is not touched

    def test_gsqrco_uses_the_pack_runtime_in_choices_and_drafting_notes(self):
        model = "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf"
        cfg = {"arch": "nemochonk", "backend": "cuda", "args": ["--model", model, "--ctx", "8192"]}
        s = S.LaunchSettings(family="nemochonk", kv="Q8_0")
        out = R.apply_choices(cfg, s)
        self.assertEqual(value(out["args"], "--kv"), "q8_0")
        self.assertEqual(R.dmtp5_default_note(cfg, out, s, True), F.DRAFT_NOT_DOWNLOADED_WORDS)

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
        self.assertEqual(value(a, "--kv"), "q4_0")
        for bad in ("--tier", "--max-running", "--kv-host", "--ep", "--max-context", "--tokenizer", "--script-filter", "--mtp"):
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
        for gb, unified, want in ((0, False, "cpu"), (8, False, "gpu"), (12, False, "gpu"), (16, False, "gpu"), (20, False, "gpu"), (22, False, "gpu"), (24, False, "gpu"), (32, False, "gpu"), (48, False, "gpu"), (96, False, "gpu"), (0, True, "gpu")):
            r = runner_for("nemochonk")
            comp = mock.Mock(main_vram_gb=gb, usable_gpus=[{"vram_gb": gb, "unified_gb": 64.0 if unified else None}], gpus=[])
            r._catalog = mock.Mock()
            r._catalog.computer.return_value = comp
            with mock.patch.object(R.Runner, "catalog", new=r._catalog, create=True):
                self.assertEqual(r.nemochonk_vision_device(), want, (gb, unified))

    def test_vision_mode_cli_flag_overrides_default(self):
        import argparse
        from strata_cli.launch import cmd as C
        ap = argparse.ArgumentParser()
        C.add_parsers(ap.add_subparsers())
        a = ap.parse_args(["launch", "--family", "nemochonk", "--model", "Compact", "--vision-mode", "gpu"])
        self.assertEqual(a.vision_mode, "gpu")
        a2 = ap.parse_args(["launch", "--family", "nemochonk", "--model", "Compact", "--vision-mode", "cpu"])
        self.assertEqual(a2.vision_mode, "cpu")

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
        self.assertEqual(value(a, "--vision-mode"), "gpu")                    # 24 GB discrete card: Vision defaults to GPU (unified >=24 GB policy)
        for bad in ("--mtp", "--mmproj", "--gpus", "--promote", "--elastic"):
            self.assertNotIn(bad, a)
        self.assertEqual(cfg[F.DMTP5_CONFIG_KEY], str(self.dir / F.DMTP5_FILE))
        self.assertEqual((cfg[F.VISION_DEVICE_KEY], cfg[F.VISION_RAM_KEY]), ("gpu", 0.0))      # 24 GB discrete card: GPU vision (0 GiB RAM)
        self.assertEqual(cfg["tokenizer"], str(self.dir / F.SERVE_TOKENIZER_DIR))          # serve reads (and writes) its own folder; the download folder tokenizer/ keeps the Hugging Face files
        self.assertEqual(cfg["backend"], "cuda")

    def test_adopt_preserves_automatic_and_explicit_kv(self):
        self.sparse(F.MODEL_FILES["Ultra"])
        self.tokenizer()
        for kv in (None, "Q8_0", "bf16"):
            with self.subTest(kv=kv):
                cfg, problems = adopt.plan(family="nemochonk", model="Ultra", model_dir=self.dir, data_dir=self.dir / "data",
                                           src=self.dir, context=32768, kv=kv, model_name="m", family_def={},
                                           log=self.dir / "x.log", backend="cuda", vram_gb=16.0, ram_gb=64.0)
                self.assertEqual(problems, [])
                if kv is None:
                    self.assertNotIn("--kv", cfg["args"])
                else:
                    self.assertEqual(value(cfg["args"], "--kv"), kv.lower())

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

    def test_adopt_refuses_nemochonk_gguf_early(self):
        gguf = self.dir / "NemoChonk-Nano-95B-A7B-IQ2_XXS.gguf"
        gguf.write_bytes(b"GGUF")
        cfg, problems = adopt.plan(family="nemochonk", model="IQ2_XXS", model_dir=gguf, data_dir=self.dir / "data", src=self.dir, context=32768, kv=None, model_name="m", family_def={},
                                   log=self.dir / "x.log", backend="cuda", vram_gb=24.0, ram_gb=64.0)
        self.assertIsNone(cfg)
        self.assertEqual(problems, [F.GGUF_UNSUPPORTED_WORDS])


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
        self.assertEqual(set(sizes), set(F.offered_builds()))
        self.assertEqual(sizes["Compact"]["nemochonk"]["tier"], "C")                    # an 8 GB card with 32 GB of RAM: part of the experts is read from the SSD
        self.assertTrue(sizes["GSQ-RCO-IQ2_XXS"]["nemochonk"]["recommended"])          # recommended GGUF on tight 8 GB + 32 GB RAM
        self.assertEqual(sizes["Compact"]["on_this_pc"], "may run slower")
        self.assertGreater(sizes["Ultra"]["download_gb"], sizes["Compact"]["download_gb"])
        big = S_.model_table({"ram_gb": 128.0, "gpus": [{"vendor": "nvidia", "name": "RTX PRO 6000", "vram_gb": 96.0, "usable": True, "arch": "120"}], "mac": False})
        sizes2 = {s["model"]: s for f in big if f["family"] == "nemochonk" for s in f["sizes"]}
        self.assertEqual(sizes2["Ultra"]["on_this_pc"], "fits")
        self.assertEqual(sizes2["Ultra"]["nemochonk"]["tier"], "A")
        self.assertTrue(sizes2["GSQ-RCO-IQ3_S"]["nemochonk"]["recommended"])            # smartest recommended GGUF on 96 GB card
        # Live ram_available_gb in hw drives recommendation in strata_mcp.model_table (GSQ-RCO-IQ3_S fits 24 GB + 32 GB live RAM; tight 16 GB live RAM drops to smaller GSQ-RCO)
        tight = S_.model_table({"ram_gb": 48.0, "ram_available_gb": 32.0,
                                "gpus": [{"vendor": "nvidia", "name": "RTX 3090", "vram_gb": 24.0, "usable": True, "arch": "86"}], "mac": False})
        sizes3 = {s["model"]: s for f in tight if f["family"] == "nemochonk" for s in f["sizes"]}
        self.assertTrue(sizes3["GSQ-RCO-IQ3_S"]["nemochonk"]["recommended"])
        self.assertFalse(sizes3["Ultra"]["nemochonk"]["recommended"])


class DraftingDefaultAtLaunch(unittest.TestCase):
    """0.2.35.1: a model installed by 0.2.35 has no DMTP5 key.  On a card where drafting is on by default the launch uses the shard when it sits beside the pack, else it starts plain with one
    line (nemochonk_family.DRAFT_NOT_DOWNLOADED_WORDS); `--mtp off` and the app's Off win; it never fails."""

    OLD = {k: v for k, v in BASE.items() if k != F.DMTP5_CONFIG_KEY}
    OLD = {**OLD, "args": ["--model", PACK, "--ctx", "131072", "--vision", VIS, "--vision-mode", "cpu"]}

    def derive_old(self, base=None, dmtp5_default=True, **kw):
        s = S.LaunchSettings(family="nemochonk", port=8123, **kw)
        return R.derive_config(base or self.OLD, s, bool_flags=tune_knobs.BOOL_FLAGS, log="x.log", dmtp5_default=dmtp5_default), s

    def test_no_shard_starts_plain_with_one_line(self):
        cfg, s = self.derive_old()
        self.assertNotIn("--dmtp5", cfg["args"])
        self.assertNotIn(F.DMTP5_CONFIG_KEY, cfg)
        self.assertEqual(R.dmtp5_default_note(self.OLD, cfg, s, True), F.DRAFT_NOT_DOWNLOADED_WORDS)
        self.assertIn("--mtp on", F.DRAFT_NOT_DOWNLOADED_WORDS)

    def test_a_shard_beside_the_pack_is_not_brought_in_by_a_start(self):
        # after an Off (or a 0.2.35 install) the shard may sit beside the pack: only setup (install, --mtp on) puts the drafter in, a start never does by itself (live-qa-winmac: Off after On)
        with tempfile.TemporaryDirectory() as td:
            pack = Path(td) / F.MODEL_FILES["Ultra"]
            pack.write_bytes(b"x")
            with open(Path(td) / F.DMTP5_FILE, "wb") as f:
                sparse_sized(f, F.FILES[F.DMTP5_FILE][0])
            base = {**self.OLD, "args": ["--model", str(pack), "--ctx", "131072"]}
            cfg, s = self.derive_old(base)
            self.assertNotIn(F.DMTP5_CONFIG_KEY, cfg)
            self.assertNotIn("--dmtp5", cfg["args"])
            self.assertEqual(R.dmtp5_default_note(base, cfg, s, True), F.DRAFT_NOT_DOWNLOADED_WORDS)
            on, s_on = self.derive_old(base, mtp="on")
            self.assertEqual(value(on["args"], "--dmtp5"), str(Path(td) / F.DMTP5_FILE))        # asked for: the shard beside the pack is used
            off, s_off = self.derive_old(base, mtp="off")
            self.assertNotIn("--dmtp5", off["args"])
            self.assertNotIn(F.DMTP5_CONFIG_KEY, off)
            app_off, s2 = self.derive_old({**base, "mtp": False})
            self.assertNotIn(F.DMTP5_CONFIG_KEY, app_off)              # the app's Draft layer: Off wins
            self.assertEqual(R.dmtp5_default_note({**base, "mtp": False}, app_off, s2, True), "")
            small, s3 = self.derive_old(base, dmtp5_default=False)
            self.assertNotIn(F.DMTP5_CONFIG_KEY, small)                # a small card / Intel: no default drafting

    def test_no_line_when_off_asked_or_not_the_default(self):
        cfg, s = self.derive_old(mtp="off")
        self.assertEqual(R.dmtp5_default_note(self.OLD, cfg, s, True), "")
        cfg, s = self.derive_old(dmtp5_default=False)
        self.assertEqual(R.dmtp5_default_note(self.OLD, cfg, s, False), "")
        cfg, s = self.derive_old(BASE)                                  # installed with the default: the key is there
        self.assertEqual(R.dmtp5_default_note(BASE, cfg, s, True), "")
        self.assertEqual(value(cfg["args"], "--dmtp5"), DM)

    def runner_on(self, gpus, vendor="nvidia", ram=128.0, **kw):
        comp = mock.Mock(main_vram_gb=max([g.get("vram_gb", 0) for g in gpus] or [0]), engine_vendor=vendor, usable_gpus=gpus, gpus=[], ram_gb=ram)
        cat = mock.Mock(computer=mock.Mock(return_value=comp), is_mac=mock.Mock(return_value=False))
        patch = mock.patch.object(R.Runner, "catalog", new_callable=mock.PropertyMock, return_value=cat)
        return runner_for("nemochonk", model="Compact", **kw), patch

    def test_the_runner_default_follows_the_card_class(self):
        cases = (([{"name": "NVIDIA GeForce RTX 5090", "arch": "120", "vram_gb": 31.4}], "nvidia", {"args": ["--model", "C:/m/" + F.MODEL_FILES["Compact"]]}, True),
                 ([{"name": "NVIDIA GeForce RTX 5090", "arch": "120", "vram_gb": 31.4}], "nvidia", {"args": ["--model", PACK]}, True),
                 ([{"name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "arch": "120", "vram_gb": 95.0}], "nvidia", {"args": []}, True),
                 ([{"name": "AMD Radeon AI PRO R9700", "arch": "gfx1201", "vram_gb": 31.9}], "amd", {"backend": "hip"}, True),
                 ([{"name": "NVIDIA GeForce RTX 5090", "arch": "120", "vram_gb": 31.4}], "nvidia", None, True),
                 ([{"name": "NVIDIA GeForce RTX 3090", "arch": "86", "vram_gb": 23.6}], "nvidia", {"args": []}, True),
                 ([{"name": "NVIDIA GeForce RTX 4090", "arch": "89", "vram_gb": 23.5}], "nvidia", {"args": []}, True),
                 ([{"name": "NVIDIA GeForce RTX 5080", "arch": "120", "vram_gb": 15.5}], "nvidia", {"args": []}, True),
                 ([{"name": "AMD Radeon RX 9070 XT", "arch": "gfx1201", "vram_gb": 15.9}], "amd", {"backend": "hip"}, True),
                 ([{"name": "AMD Radeon RX 7900 XT", "arch": "gfx1100", "vram_gb": 19.6}], "amd", {"backend": "hip"}, True),
                 ([{"name": "AMD Radeon 8060S", "arch": "gfx1151", "uma": True}], "amd", {"backend": "hip"}, True),              # Strix Halo
                 ([{"name": "NVIDIA GB10", "arch": "121", "uma": True}], "nvidia", {"args": []}, True),                         # DGX Spark
                 ([{"name": "Intel Arc Pro B70", "vram_gb": 31.0}], "intel", {"backend": "sycl"}, True),                        # B70 SYCL Fast Partial-MTP
                 ([{"name": "NVIDIA GeForce RTX 3060", "arch": "86", "vram_gb": 11.8}], "nvidia", {"args": []}, False),         # 12 GB Ampere: below 24 GB default floor
                 ([{"name": "NVIDIA GeForce RTX 2080 Ti", "arch": "75", "vram_gb": 11.0}], "nvidia", {"args": []}, False),      # Turing: unsupported
                 ([{"name": "AMD Radeon RX 6700 XT", "arch": "gfx1031", "vram_gb": 11.9}], "amd", {"backend": "hip"}, False))   # RDNA2: unsupported
        for gpus, vendor, base, want in cases:
            r, patch = self.runner_on(gpus, vendor)
            with patch:
                self.assertEqual(r.nemochonk_dmtp5_default(base), want, gpus[0]["name"])

    def test_the_card_this_start_runs_on_decides(self):
        """Two cards of one make: the drafting default and "drafts here" follow the card this start runs on (--gpu, else the installed config's "gpu"), not the biggest card of the
        computer.  An RX 7900 XTX drafts by default with the HIP engine, an RX 6900 XT does not draft."""
        xtx = {"index": 0, "name": "AMD Radeon RX 7900 XTX", "arch": "gfx1100", "vram_gb": 24.0}
        r6900 = {"index": 1, "name": "AMD Radeon RX 6900 XT", "arch": "gfx1030", "vram_gb": 16.0}
        for kw, base, want in (({}, {"backend": "hip"}, True), ({"gpus": [0]}, {"backend": "hip"}, True), ({"gpus": [1]}, {"backend": "hip"}, False),
                               ({}, {"backend": "hip", "gpu": 1}, False), ({}, {"backend": "hip", "gpu": [0]}, True), ({"gpus": [0]}, {"backend": "hip", "gpu": 1}, True),
                               ({"gpus": [1, 0]}, {"backend": "hip"}, True), ({}, {"backend": "hip", "gpu": [1, 0]}, True)):          # both cards, named or saved: the biggest of them, whichever is listed first
            with self.subTest(kw=kw, base=base):
                r, patch = self.runner_on([xtx, r6900], "amd")
                r.s.gpus = kw.get("gpus")
                with patch:
                    self.assertIs(r.nemochonk_dmtp5_default(base), want)
                    self.assertIs(r.nemochonk_drafts_here(base), want)

    def test_mtp_on_is_refused_where_the_card_does_not_draft(self):
        r, patch = self.runner_on([{"name": "NVIDIA GeForce RTX 2080 Ti", "arch": "75", "vram_gb": 11.0}], mtp="on")
        with patch:
            self.assertFalse(r.nemochonk_drafts_here({"args": []}))
            self.assertEqual(r.drafting_plan_line(), F.DRAFT_NOT_ON_THIS_CARD_WORDS)
        r, patch = self.runner_on([{"name": "NVIDIA GeForce RTX 5090", "arch": "120", "vram_gb": 31.4}], mtp="on")
        with patch:
            self.assertTrue(r.nemochonk_drafts_here({"args": []}))
            self.assertEqual(r.drafting_plan_line(), "Drafting: DMTP5 (on; downloads a 1 GiB file)")
        r, patch = self.runner_on([{"name": "NVIDIA GeForce RTX 5090", "arch": "120", "vram_gb": 31.4}])
        with patch:
            self.assertIn("on by default on this card", r.drafting_plan_line())
        r, patch = self.runner_on([{"name": "NVIDIA GeForce RTX 3090", "arch": "86", "vram_gb": 23.6}])
        with patch:
            self.assertIn("on by default on this card", r.drafting_plan_line())
        r, patch = self.runner_on([{"name": "NVIDIA GeForce RTX 2080 Ti", "arch": "75", "vram_gb": 11.0}])
        with patch:
            self.assertEqual(r.drafting_plan_line(), "Drafting: off (this card does not draft with DMTP-5)")
        with tempfile.TemporaryDirectory() as td:                     # the shard beside the pack is not loaded on such a card, even when asked
            pack = Path(td) / F.MODEL_FILES["Ultra"]
            pack.write_bytes(b"x")
            with open(Path(td) / F.DMTP5_FILE, "wb") as f:
                sparse_sized(f, F.FILES[F.DMTP5_FILE][0])
            base = {**self.OLD, "args": ["--model", str(pack), "--ctx", "131072", "--dmtp5", str(Path(td) / F.DMTP5_FILE)], F.DMTP5_CONFIG_KEY: str(Path(td) / F.DMTP5_FILE)}
            s = S.LaunchSettings(family="nemochonk", port=8123, mtp="on")
            cfg = R.derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS, log="x.log", dmtp5_allowed=False)
            self.assertNotIn("--dmtp5", cfg["args"])
            self.assertNotIn(F.DMTP5_CONFIG_KEY, cfg)
            ok = R.derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS, log="x.log", dmtp5_allowed=True)
            self.assertEqual(value(ok["args"], "--dmtp5"), str(Path(td) / F.DMTP5_FILE))


class MtpOnAnInstalledModel(unittest.TestCase):
    """Live 0.2.35 (live-qa-lin B1): `strata launch --mtp on` on an installed NemoChonk said "already installed with these choices": describe_config names no "mtp", so desc_matches
    never saw the difference.  with_installed_mtp reads it from the run config's DMTP5 key."""

    DESC = {"model": "nemochonk-compact", "context": 131072, "kv": None, "images": "on"}

    def test_the_installed_drafter_is_read_from_the_key(self):
        plain = {"args": ["--model", PACK], "arch": "nemochonk"}
        drafted = {**plain, F.DMTP5_CONFIG_KEY: DM}
        self.assertEqual(R.with_installed_mtp(self.DESC, plain, "nemochonk")["mtp"], "off")
        self.assertEqual(R.with_installed_mtp(self.DESC, drafted, "nemochonk")["mtp"], "on")
        self.assertNotIn("mtp", self.DESC)                                         # the input is not touched
        self.assertIs(R.with_installed_mtp(self.DESC, plain, "qwen"), self.DESC)     # other families: as they were
        self.assertIsNone(R.with_installed_mtp(None, plain, "nemochonk"))
        self.assertEqual(R.with_installed_mtp({**self.DESC, "mtp": "on"}, plain, "nemochonk")["mtp"], "on")

    def test_mtp_on_or_off_runs_setup_again_and_a_plain_launch_does_not(self):
        plain = {"args": ["--model", PACK], "arch": "nemochonk"}
        drafted = {**plain, F.DMTP5_CONFIG_KEY: DM}

        def matches(installed, **kw):
            s = S.LaunchSettings(family="nemochonk", model="Compact", context=131072, vision="on", **kw)
            return R.desc_matches(R.with_installed_mtp(self.DESC, installed, "nemochonk"), s, arch="nemochonk")
        self.assertFalse(matches(plain, mtp="on"))                                 # installed without the shard: `--mtp on` runs setup (which fetches it and writes the key)
        self.assertTrue(matches(drafted, mtp="on"))                                # once installed with it: no setup run on the next `--mtp on`
        self.assertFalse(matches(drafted, mtp="off"))                              # `--mtp off` takes it out through setup
        self.assertTrue(matches(plain, mtp="off"))
        self.assertTrue(matches(plain))                                            # nothing said: never runs setup again
        self.assertTrue(matches(drafted))


class OwnFolderTokenizer(unittest.TestCase):
    """Live 0.2.35 (live-qa-lin B3): a pack in the person's folder had no tokenizer and the plan never said so; the plan now lists it (setup fetches it into Strata's folder)."""

    def test_the_plan_lists_the_tokenizer_when_it_is_nowhere(self):
        from strata_cli.launch import modelstate
        with tempfile.TemporaryDirectory() as td:
            own, data = Path(td) / "predl", Path(td) / "data"
            own.mkdir()
            part = modelstate.nemochonk_tokenizer_part(own, [data])
            self.assertIsNotNone(part)
            self.assertEqual(part.kind, "tokenizer")
            self.assertAlmostEqual(part.gb, 0.06, places=2)
            (own / F.TOKENIZER_DIR).mkdir()
            for n in F.TOKENIZER_NEEDED:
                (own / F.TOKENIZER_DIR / n).write_text("{}", encoding="utf-8")
            self.assertIsNone(modelstate.nemochonk_tokenizer_part(own, [data]))         # beside the pack
            for n in F.TOKENIZER_NEEDED:
                (own / F.TOKENIZER_DIR / n).unlink()
            kept = data / "models" / F.FAMILY / F.TOKENIZER_DIR
            kept.mkdir(parents=True)
            for n in F.TOKENIZER_NEEDED:
                (kept / n).write_text("{}", encoding="utf-8")
            self.assertIsNone(modelstate.nemochonk_tokenizer_part(own, [data]))         # Strata's own copy (setup fetched it there before)

    def test_adopt_finds_stratas_own_tokenizer(self):
        with tempfile.TemporaryDirectory() as td:
            own, data = Path(td) / "predl", Path(td) / "data"
            own.mkdir()
            with open(own / F.MODEL_FILES["Compact"], "wb") as f:
                sparse_sized(f, F.FILES[F.MODEL_FILES["Compact"]][0])
            kept = data / "models" / F.FAMILY / F.TOKENIZER_DIR
            kept.mkdir(parents=True)
            for n in F.TOKENIZER_NEEDED:
                (kept / n).write_text("{}", encoding="utf-8")
            cfg, problems = adopt.plan(family="nemochonk", model="Compact", model_dir=own, data_dir=data, src=Path(td), context=65536, kv=None, model_name="nemochonk-compact",
                                       family_def={}, log=Path(td) / "x.log", backend="cuda", vram_gb=8.0, ram_gb=64.0)
            self.assertEqual(problems, [])
            self.assertEqual(Path(cfg["tokenizer"]), kept.parent / F.SERVE_TOKENIZER_DIR)

    def test_the_scan_lists_the_tokenizer_as_prepared(self):
        from strata_control import model_scan
        sets = [s for s in model_scan.build_sets() if s["family"] == F.FAMILY]
        self.assertTrue(sets)
        for s in sets:
            self.assertEqual([p["name"] for p in s["prepared"]], [F.TOKENIZER_DIR + "/"])
            self.assertGreater(s["prepared"][0]["bytes"], 50_000_000)


class FamilyWithoutModel(unittest.TestCase):
    """`strata launch --family nemochonk` with no `--model` keeps the family and picks Compact or Ultra from nemochonk_fit.recommend (never falling through to Qwen)."""

    def _run(self, hw: dict):
        import argparse
        from strata_cli.launch import cmd as C
        gpus = list(hw.get("gpus") or [])
        comp = mock.Mock(raw=hw, ram_gb=hw.get("ram_gb"), gpus=gpus,
                         usable_gpus=[g for g in gpus if g.get("usable", True)],
                         main_vram_gb=max((float(g.get("vram_gb") or 0) for g in gpus), default=0.0),
                         engine_vendor="nvidia", other_vendor_note=None, new_card_note=None)
        cat = mock.Mock()
        cat.computer.return_value = comp
        cat.max_context.return_value = F.DEFAULT_CONTEXT
        cat.rows.return_value = []
        cat.recommendation.side_effect = AssertionError("must not fall back to generic recommendation (Qwen)")
        ap = argparse.ArgumentParser()
        C.add_parsers(ap.add_subparsers())
        args = ap.parse_args(["launch", "--family", "nemochonk"])
        s, _ = C.settings_from_args(args, cat)
        self.assertEqual((s.family, s.model), ("nemochonk", None))
        s, _ = C.apply_defaults(s, cat)
        return s

    def test_picks_compact_on_small_pc_and_ultra_on_big_pc(self):
        small = self._run({"ram_gb": 32.0, "gpus": [{"vendor": "nvidia", "vram_gb": 8.0, "usable": True}], "mac": False})
        self.assertEqual((small.family, small.model), ("nemochonk", "Compact"))
        big = self._run({"ram_gb": 128.0, "gpus": [{"vendor": "nvidia", "vram_gb": 96.0, "usable": True}], "mac": False})
        self.assertEqual((big.family, big.model), ("nemochonk", "Ultra"))

    def test_uses_live_available_ram_when_present(self):
        # 64 GB total + 24 GB GPU would pick Ultra when idle, but with only 20 GiB free RAM it picks Compact
        tight = self._run({"ram_gb": 64.0, "ram_available_gb": 20.0,
                           "gpus": [{"vendor": "nvidia", "vram_gb": 24.0, "usable": True}], "mac": False})
        self.assertEqual((tight.family, tight.model), ("nemochonk", "Compact"))


class DraftingFlagAlias(unittest.TestCase):
    """PR #10370: --drafting mtp (and Docker DRAFTING=mtp) / --drafting off control NemoChonk DMTP-5 just like --mtp on|off, while explicit --mtp still wins."""

    def test_nemochonk_mtp_choice_maps_drafting(self):
        self.assertEqual(S.nemochonk_mtp_choice(S.LaunchSettings(family="nemochonk", drafting="mtp")), "on")
        self.assertEqual(S.nemochonk_mtp_choice(S.LaunchSettings(family="nemochonk", drafting="off")), "off")
        self.assertEqual(S.nemochonk_mtp_choice(S.LaunchSettings(family="nemochonk", drafting="mtp", mtp="off")), "off")
        self.assertEqual(S.nemochonk_mtp_choice(S.LaunchSettings(family="nemochonk", drafting="off", mtp="on")), "on")
        self.assertIsNone(S.nemochonk_mtp_choice(S.LaunchSettings(family="nemochonk")))

    def test_drafting_mtp_and_off_in_derive_config_and_setup_cmd(self):
        with tempfile.TemporaryDirectory() as td:
            pack = Path(td) / F.MODEL_FILES["Ultra"]
            pack.write_bytes(b"x")
            with open(Path(td) / F.DMTP5_FILE, "wb") as f:
                sparse_sized(f, F.FILES[F.DMTP5_FILE][0])
            base = {**BASE, "args": ["--model", str(pack), "--ctx", "131072"]}
            base.pop(F.DMTP5_CONFIG_KEY, None)
            cfg_on = R.derive_config(base, S.LaunchSettings(family="nemochonk", drafting="mtp", port=8123), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
            self.assertEqual(value(cfg_on["args"], "--dmtp5"), str(Path(td) / F.DMTP5_FILE))
            self.assertEqual(cfg_on.get(F.DMTP5_CONFIG_KEY), str(Path(td) / F.DMTP5_FILE))
            self.assertNotEqual(cfg_on.get("drafting"), "on")
            cfg_off = R.derive_config(cfg_on, S.LaunchSettings(family="nemochonk", drafting="off", port=8123), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
            self.assertNotIn("--dmtp5", cfg_off["args"])
            self.assertNotIn(F.DMTP5_CONFIG_KEY, cfg_off)
            self.assertFalse(R.desc_matches({"context": 131072, "mtp": "off"}, S.LaunchSettings(family="nemochonk", drafting="mtp")))
            self.assertTrue(R.desc_matches({"context": 131072, "mtp": "on"}, S.LaunchSettings(family="nemochonk", drafting="mtp")))
        cat = mock.Mock()
        cat.computer.return_value = mock.Mock(main_vram_gb=31.4, engine_vendor="nvidia", usable_gpus=[{"name": "NVIDIA GeForce RTX 5090", "arch": "120", "vram_gb": 31.4}], gpus=[], ram_gb=128.0)
        cat.is_mac.return_value = False
        cat.row.return_value = None
        cat.rows.return_value = []
        for d, want in (("mtp", "on"), ("off", "off")):
            r = runner_for("nemochonk", model="Compact", drafting=d)
            r._catalog = cat
            r.state_dir = Path(tempfile.gettempdir())
            r.feed = None
            r.move_data = False
            with mock.patch.object(R.Runner, "existing_data_dir", return_value=None), mock.patch.object(R.Runner, "layer_back", return_value=False), \
                    mock.patch.object(R.Runner, "intel_chosen", return_value=False):
                cmd = r.setup_args()
            self.assertEqual(cmd[cmd.index("--mtp") + 1], want, d)
        # PR #10370: layer_back triggers setup again when --drafting mtp is given on an installed pack missing DMTP5
        import json
        with tempfile.TemporaryDirectory() as td:
            pack = Path(td) / F.MODEL_FILES["Ultra"]
            pack.write_bytes(b"x")
            cfg_file = Path(td) / "run.json"
            cfg_file.write_text(json.dumps({"arch": "nemochonk", "args": ["--model", str(pack)]}), encoding="utf-8")
            r_need = runner_for("nemochonk", model="Ultra", drafting="mtp")
            r_need._catalog = cat
            self.assertTrue(r_need.layer_back(cfg_file))
            r_off = runner_for("nemochonk", model="Ultra", drafting="off")
            r_off._catalog = cat
            self.assertFalse(r_off.layer_back(cfg_file))

    def test_check_nemochonk_derives_unified_from_strix_halo_uma_cards(self):
        """#10561: Strix Halo 128 GB UMA (gfx1151) must not emit 'does not fit' or plan nvme tier in check_nemochonk."""
        s = S.LaunchSettings(family="nemochonk", model="Ultra", context=131072, vision="cpu", mtp="on")
        strix = [{"index": 0, "name": "AMD Radeon 8060S Graphics", "vendor": "amd", "vram_gb": 124.0, "uma": True, "usable": True}]
        notices = S.check_nemochonk(s, vram_gb=124.0, ram_gb=115.0, vendor="amd", cards=strix)
        texts = " ".join(n.line() for n in notices)
        self.assertNotIn("does not fit", texts)
        self.assertNotIn("SSD", texts)
        self.assertTrue(S._cards_unified(strix, "amd"))

    def test_keep_saved_off_does_not_drop_nemochonk_dmtp5_on_placeholder_off(self):
        """#12332: placeholder 'drafting': 'off' beside nemochonk_dmtp5 / --dmtp5 must not disable DMTP-5 on recreate."""
        import json
        with tempfile.TemporaryDirectory() as td:
            ldir = Path(td) / "launch"
            ldir.mkdir()
            cat = mock.Mock()
            cat.tag_of.return_value = "nemochonk-ultra"
            cat.installed_config.return_value = None  # install config gone / recreated
            r = runner_for("nemochonk", model="Ultra")
            r._catalog = cat
            # Legacy launch config written with placeholder "drafting": "off" while DMTP-5 was active
            (ldir / f"{r.name}.json").write_text(json.dumps({
                "arch": "nemochonk", "drafting": "off",
                "args": ["--model", PACK, "--ctx", "131072", "--dmtp5", DM],
                F.DMTP5_CONFIG_KEY: DM,
            }), encoding="utf-8")
            with mock.patch.object(R, "launch_dir", return_value=ldir):
                r.keep_saved_off()
            self.assertIsNone(r.s.drafting)

            # Explicit off (no drafter shard/flag) is still preserved
            r2 = runner_for("nemochonk", model="Ultra")
            r2._catalog = cat
            (ldir / f"{r2.name}.json").write_text(json.dumps({
                "arch": "nemochonk", "drafting": "off", "mtp": False,
                "args": ["--model", PACK, "--ctx", "131072"],
            }), encoding="utf-8")
            with mock.patch.object(R, "launch_dir", return_value=ldir):
                r2.keep_saved_off()
            self.assertEqual(r2.s.drafting, "off")
        # Discrete card beside an iGPU is not treated as UMA
        mixed = [
            {"index": 0, "name": "Ryzen iGPU", "vendor": "amd", "vram_gb": 0.5, "integrated": True, "usable": False},
            {"index": 1, "name": "RTX 4090", "vendor": "nvidia", "vram_gb": 24.0, "usable": True},
        ]
        self.assertFalse(S._cards_unified(mixed, "nvidia"))

    def test_trained_context_allows_1m_for_nemochonk_and_qwen4_without_rope_warning(self):
        # PR #10736: NemoChonk and Qwen4 are trained to 1M context, not 256K rope-scaling.
        for fam in ("nemochonk", "qwen4-35b-a3b"):
            s = S.LaunchSettings(family=fam, context=524288)
            self.assertEqual(S.trained_context(s), 1048576)
            self.assertEqual(S.check_context(s), [])
        s_legacy = S.LaunchSettings(family="qwen3.8-flash-next", context=524288)
        self.assertIsNone(S.trained_context(s_legacy))
        self.assertTrue(any("rope scaling" in n.next for n in S.check_context(s_legacy)))


if __name__ == "__main__":
    unittest.main()
