"""Qwen4-35B-A3B in Control and `strata launch`: its engine is the shape component strata-q4-lite (a compile of the Strata engine), the Flash-Next drafter and tuner steps leave it alone,
and --effort / --thinking / --loop / --ple / --mtp / --vision reach the run config the way serve reads them (strata_cli/launch/*, strata_control/qwen4_family.py and qwen4_fit.py).
Ling, Inkling, Hy4 and the Qwen lists are checked unchanged at the end."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_cli.launch import adopt
from strata_cli.launch import cmd as C
from strata_cli.launch import modelstate
from strata_cli.launch import runner as R
from strata_cli.launch import settings as S
from strata_control import qwen4_family as F
ALL_READY = {k: True for k in F.LOOP_READY}          # the table with every (source, backend) supported: the behaviour of Loop on
STRATA_READY = {k: True for k in F.STRATA_BUILD_FLAG_READY}          # the strata-q4-lite flag table with every flag ready
from strata_control import qwen4_fit, tune_knobs

FAM = "qwen4-35b-a3b"
BASE = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "port": 8095, "drafting": "off", "thinking": "off",
        "args": ["--native", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--vision", "C:/m/Qwen4-35B-A3B-Vision.strata", "--ctx", "32768"]}


def runner_for(family: str | None, **kw) -> R.Runner:
    r = object.__new__(R.Runner)
    r.s = S.LaunchSettings(family=family, **kw)
    return r


def derive(base=None, **kw) -> dict:
    return R.derive_config(base or BASE, S.LaunchSettings(family=FAM, port=8123, **kw), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")


def value(args, flag):
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


class Which(unittest.TestCase):
    def test_the_shape_is_q4_lite_only_for_qwen4(self):
        self.assertEqual(runner_for(FAM).model_shape(), "q4_lite")
        self.assertTrue(runner_for(FAM).is_qwen4())
        self.assertTrue(runner_for(FAM).is_native_strata_family())
        for other in ("qwen", "ling-3.2-air", "hy4-flash", "inkling-2-mini"):
            self.assertFalse(runner_for(other).is_qwen4(), other)
        with mock.patch.object(R.Runner, "catalog", create=True) as cat:
            cat.strata.setup_module.return_value = mock.Mock(FAMILIES={"qwen": {}}, QWEN4_FAMILIES={FAM: {"title": "Qwen Qwen4-35B-A3B"}}, HY4_FAMILIES={}, INKLING_FAMILIES={}, LING32_FAMILIES={})
            self.assertEqual(runner_for(FAM).model_title(), "Qwen Qwen4-35B-A3B")

    def test_the_component_is_the_generic_shape_one(self):
        from strata_control import shape_engine, updater
        self.assertEqual(shape_engine.component_id("q4_lite"), "strata-q4-lite")
        self.assertEqual(shape_engine.family_of("q4_lite"), "qwen4exp_q4_lite")
        self.assertEqual(shape_engine.reference("q4_lite"), "component:strata-q4-lite")
        self.assertNotIn("q4_lite", shape_engine.CUSTOM_SHAPES)                      # a compile of the Strata engine: its program is `strata`, checked by its geometry
        self.assertEqual(shape_engine.exe_name("q4_lite", target="linux-x86_64"), "strata")
        self.assertEqual(updater._config_component_id(BASE), "strata-q4-lite")
        self.assertEqual(updater._config_component_id({"exe": "component:strata-engine", "arch": "qwen4exp_q4_lite", "args": []}), "strata-q4-lite")
        self.assertEqual(updater._config_component_id({"args": ["--native", "C:/m/Qwen4-35B-A3B-Ultra.strata"]}), "strata-q4-lite")
        self.assertEqual(updater._config_component_id({"args": ["--native", "C:/m/Hy4-Flash-SQ-64.strata"]}), "strata-hy4")
        self.assertEqual(updater._config_component_id({"args": ["--model", "C:/m/Ling-3.2-Air-SQ-96.strata"]}), "strata-ling32")

    def test_the_flash_next_steps_are_skipped(self):
        r = runner_for(FAM)
        self.assertIsNone(r.ensure_drafter(Path("x.json")))
        self.assertEqual(r.fetch_missing_drafter(Path("x.json")), Path("x.json"))
        self.assertTrue(r.drafting_plan_line().startswith("Drafting: MTP sidecar"))

    def test_the_setup_arguments_name_the_choices_setup_reads(self):
        for plat in ("linux", "win32", "darwin"):
            r = runner_for(FAM, model="Balanced", context=32768, vision="off", ple="q8", loop="on", mtp="off")
            r._catalog = mock.Mock()
            r._catalog.resolve.side_effect = lambda model, fam: (fam, model)
            r.feed = None
            r.move_data = False
            r.existing_data_dir = lambda: None
            r.installed_card_args = lambda: []
            with (
                mock.patch.object(R.sys, "platform", plat),
                mock.patch.object(R.Runner, "intel_chosen", return_value=False),
                mock.patch.object(R.Runner, "intel_route_here", return_value=False),
            ):
                args = r.setup_args()
            self.assertEqual(value(args, "--family"), FAM, plat)
            self.assertEqual(value(args, "--model"), "Balanced", plat)
            if plat == "darwin":
                self.assertIsNone(value(args, "--ple"), plat)
                self.assertIsNone(value(args, "--loop"), plat)
            else:
                self.assertEqual(value(args, "--ple"), "q8", plat)
                self.assertEqual(value(args, "--loop"), "on", plat)
            self.assertEqual(value(args, "--mtp"), "off", plat)
            for flag in ("--drafter", "--draft-vocab", "--kv", "--backend"):
                self.assertNotIn(flag, args, plat)

    def test_the_drafting_word_is_the_mtp_question_at_a_first_install(self):
        """Docker's DRAFTING=mtp (`--drafting mtp`) with no --mtp and no run config yet: setup must hear --mtp on, or it reads auto and defers the draft layer
        of a model whose main files are already on the disk (the start then said "Drafting: MTP" and ran with no drafter). Off is the same question the other way."""
        def args_for(**kw):
            r = runner_for(FAM, model="UD-Q4_K_XL", context=32768, vision="off", **kw)
            r._catalog = mock.Mock()
            r._catalog.resolve.side_effect = lambda model, fam: (fam, model)
            r._catalog.installed_config.return_value = None
            r.feed = None
            r.move_data = False
            r.existing_data_dir = lambda: None
            r.installed_card_args = lambda: []
            with mock.patch.object(R.Runner, "intel_chosen", return_value=False), mock.patch.object(R.Runner, "intel_route_here", return_value=False):
                return r.setup_args()
        self.assertEqual(value(args_for(drafting="mtp"), "--mtp"), "on")
        self.assertEqual(value(args_for(drafting="off"), "--mtp"), "off")
        self.assertIsNone(value(args_for(drafting="auto"), "--mtp"))            # Auto stays setup's own rule
        self.assertEqual(value(args_for(drafting="mtp", mtp="off"), "--mtp"), "off")      # an explicit --mtp wins

    def test_the_safety_net_fetch_of_a_missing_draft_layer_asks_setup_for_mtp_on_for_an_installed_qwen4(self):
        """W1-8, the `layer_fetch` clause of #9407: the start's safety net (Runner.fetch_missing_drafter sets `_layer_fetch`) runs setup to fetch a draft layer that is gone from an INSTALLED Qwen4 model;
        setup must hear --mtp on, or it reads auto and defers the very layer the net is there to fetch.  Without the net a start of an installed model sends no --mtp (every start would run setup again)."""
        def args_for(layer_fetch, **kw):
            r = runner_for(FAM, model="UD-Q4_K_XL", context=32768, vision="off", **kw)
            r._catalog = mock.Mock()
            r._catalog.resolve.side_effect = lambda model, fam: (fam, model)
            r._catalog.installed_config.return_value = Path("strata-qwen4-35b-a3b-ud-q4_k_xl.json")          # installed: not a first install
            r.feed = None
            r.move_data = False
            r.existing_data_dir = lambda: None
            r.installed_card_args = lambda: []
            r._layer_fetch = layer_fetch
            with mock.patch.object(R.Runner, "intel_chosen", return_value=False), mock.patch.object(R.Runner, "intel_route_here", return_value=False):
                return r.setup_args()
        self.assertEqual(value(args_for(True), "--mtp"), "on")                      # the net: fetch the layer
        self.assertEqual(value(args_for(True, drafting="off"), "--mtp"), "on")      # (the net runs only when the layer is wanted: it names it)
        self.assertIsNone(value(args_for(False), "--mtp"))                          # no net, installed, nothing said: no word
        self.assertIsNone(value(args_for(False, drafting="mtp"), "--mtp"))          # an installed model is left alone by the drafting word
        self.assertEqual(value(args_for(True, mtp="off"), "--mtp"), "off")          # an explicit --mtp wins over the net


class InstalledGguf(unittest.TestCase):
    def setUp(self):
        from strata_cli.launch.catalog import Catalog
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.data = root / "Strata"
        self.own = root / "my files"
        self.own.mkdir()
        self.build = "GSQ-RCO-IQ3_XXS"
        tag = F.model_key(self.build)
        pack = self.data / "packs" / tag
        pack.mkdir(parents=True)
        trunk = self.data / "models" / FAM / "prepared" / self.build / F.gguf_trunk_view(self.build)
        trunk.parent.mkdir(parents=True)
        trunk.touch()
        self.files = {role: str(self.own / (role + ".gguf")) for role in ("shard1", "shard2", "mmproj")}
        for path in self.files.values():
            Path(path).touch()
        self.cfg = {**BASE, "model_name": tag, "own_gguf_dir": str(self.own), "own_gguf_files": self.files,
                    "args": ["--native", str(trunk), "--ple-gguf", self.files["shard2"], "--pack", str(pack), "--max-context", "131072", "--kv", "int8"],
                    "vision": {"mmproj": self.files["mmproj"], "gpu": False}}
        self.path = root / f"strata-{tag}.json"
        self.path.write_text(json.dumps(self.cfg), encoding="utf-8")
        cat = Catalog(src=Path(__file__).resolve().parents[2], root=root, hardware={"gpus": []})
        cat.rows = lambda: []
        self.r = R.Runner(S.LaunchSettings(family=FAM, model=self.build, context=98304, kv="int8", vision="cpu", mtp="off"), catalog=cat)
        self.r.intel_chosen = lambda: False

    def test_new_context_sends_the_original_files_and_separate_pack_location_to_setup(self):
        with mock.patch.object(self.r, "_spawn", side_effect=InterruptedError) as spawn, self.assertRaises(InterruptedError):
            self.r.ensure_model()
        args = spawn.call_args.args[0]
        self.assertEqual(value(args, "--context"), "98304")
        self.assertEqual(value(args, "--data-dir"), str(self.data))
        self.assertEqual(value(args, "--gguf-dir"), str(self.own))
        self.assertCountEqual([args[i + 1] for i, a in enumerate(args) if a == "--gguf-file"], [f"{k}={v}" for k, v in self.files.items()])

    def test_explicit_folders_win_over_the_installed_files(self):
        self.r.s.model_path = str(self.data)
        args = self.r.setup_args()
        self.assertEqual(value(args, "--gguf-dir"), str(self.data))
        self.assertNotIn("--gguf-file", args)
        self.r.s.model_path = None
        self.r.s.data_dir = str(self.data / "elsewhere")
        args = self.r.setup_args()
        self.assertNotIn("--gguf-dir", args)
        self.assertNotIn("--gguf-file", args)

    def test_a_folder_without_a_file_map_is_still_used(self):
        del self.cfg["own_gguf_files"]
        self.path.write_text(json.dumps(self.cfg), encoding="utf-8")
        args = self.r.setup_args()
        self.assertEqual(value(args, "--gguf-dir"), str(self.own))
        self.assertNotIn("--gguf-file", args)

    def test_a_managed_install_or_a_stale_folder_does_not_turn_into_own_files(self):
        del self.cfg["own_gguf_dir"], self.cfg["own_gguf_files"]
        for extra in ({}, {"own_gguf_dir": str(self.own / "gone")}, {"own_gguf_dir": str(self.own), "model_name": F.model_key("UD-IQ3_XXS")}):
            with self.subTest(extra=extra):
                self.path.write_text(json.dumps({**self.cfg, **extra}), encoding="utf-8")
                args = self.r.setup_args()
                self.assertNotIn("--gguf-dir", args)
                self.assertNotIn("--gguf-file", args)


class Config(unittest.TestCase):
    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_derive_config_keeps_the_engine_and_its_arguments(self):
        cfg = derive()
        self.assertEqual((cfg["exe"], cfg["arch"], cfg["port"]), ("component:strata-q4-lite", "qwen4exp_q4_lite", 8123))
        for flag in ("--native", "--ple-gguf", "--vision", "--ctx"):
            self.assertIn(flag, cfg["args"])
        for flag in ("--prompt-cache-spread", "--mtp", "--draft", "--tier"):
            self.assertNotIn(flag, cfg["args"])
        self.assertNotIn("mtp", cfg)
        self.assertEqual(cfg["thinking"], "off")
        self.assertNotIn(F.EFFORT_CONFIG_KEY, cfg)                                  # nothing said: nothing written, the model's default (off) stays

    def test_effort_goes_to_the_config_and_thinking_is_its_alias(self):
        for word in F.EFFORTS:
            cfg = derive(effort=word)
            self.assertEqual(cfg[F.EFFORT_CONFIG_KEY], word)
            self.assertEqual(cfg["thinking"], "off" if word == "off" else "on")
            self.assertNotIn("--effort", cfg["args"])
        self.assertEqual(derive(thinking="on")[F.EFFORT_CONFIG_KEY], "high")
        self.assertEqual(derive(thinking="off")[F.EFFORT_CONFIG_KEY], "off")
        self.assertEqual(derive(effort="low", thinking="on")[F.EFFORT_CONFIG_KEY], "low")        # --effort wins

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_the_ple_and_vision_stay_and_off_takes_the_shard_out(self):
        self.assertEqual(value(derive(vision="on")["args"], "--vision"), "C:/m/Qwen4-35B-A3B-Vision.strata")
        off = derive(vision="off")
        self.assertNotIn("--vision", off["args"])
        self.assertEqual(value(off["args"], "--ple-gguf"), "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf")

    def test_apply_choices_uses_ctx_and_the_vision_flag(self):
        cfg = R.apply_choices(BASE, S.LaunchSettings(family=FAM, context=65536, vision="off"))
        self.assertEqual(value(cfg["args"], "--max-ctx"), "65536")                  # a .strata build: the standalone engine's own flag
        self.assertEqual(value(cfg["args"], "--kv"), "int8")                         # the engine's own default is fp16: int8 is passed on both engines
        self.assertNotIn("--vision", cfg["args"])
        self.assertNotIn("--max-context", cfg["args"])

    def test_other_families_ignore_the_qwen4_choices(self):
        base = {"exe": "component:strata-hy4", "arch": "hy4flash", "model_name": "hy4-flash-sq-64", "port": 8095, "drafting": "off", "args": ["--native", "a.strata"]}
        cfg = R.derive_config(base, S.LaunchSettings(family="hy4-flash", effort="high", loop="on", ple="q8"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
        for key in (F.EFFORT_CONFIG_KEY, F.LOOP_CONFIG_KEY, F.MTP_CONFIG_KEY):
            self.assertNotIn(key, cfg)
        self.assertEqual(cfg["args"], ["--native", "a.strata"])


class Sidecars(unittest.TestCase):
    """The MTP sidecar and the Loop file are run config keys (serve makes the engine flags at the start), never kept in the arguments; Loop is off unless asked."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.td = Path(self._td.name)
        sizes = {n: (1, sha) for n, (_s, sha) in F.FILES.items()}
        patcher = mock.patch.dict(F.FILES, sizes)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.model = self.td / "Qwen4-35B-A3B-Compact.strata"
        for name in (self.model.name, F.MTP_FILE, F.LOOP_FILE, F.VISION_FILE):
            (self.td / name).write_bytes(b"x")
        self.base = {**BASE, "args": ["--native", str(self.model), "--ctx", "32768"]}

    def d(self, **kw):
        return R.derive_config(self.base, S.LaunchSettings(family=FAM, **kw), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_mtp_on_and_auto_write_the_path_and_the_mode_and_off_takes_both_out(self):
        on = self.d(mtp="on")
        self.assertEqual((on[F.MTP_CONFIG_KEY], on[F.MTP_MODE_KEY]), (str(self.td / F.MTP_FILE), "on"))
        auto = self.d(mtp="auto")
        self.assertEqual(auto[F.MTP_MODE_KEY], "auto")
        for flag in ("--mtp", "--spec"):
            self.assertNotIn(flag, on["args"])
        saved = {**self.base, F.MTP_CONFIG_KEY: str(self.td / F.MTP_FILE), F.MTP_MODE_KEY: "auto"}
        off = R.derive_config(saved, S.LaunchSettings(family=FAM, mtp="off"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
        self.assertNotIn(F.MTP_CONFIG_KEY, off)
        self.assertNotIn(F.MTP_MODE_KEY, off)
        self.assertNotIn(F.MTP_CONFIG_KEY, self.d())                                  # nothing said: no sidecar is looked for

    def test_custom_gguf_keeps_its_saved_mtp_sidecar(self):
        custom = {**self.base, "model_name": "qwen4-35b-a3b-custom-test", "backend": "cuda",
                  "args": ["--model", str(self.td / "trunk40-GSQ-RCO-IQ3_XXS.gguf")],
                  F.MTP_CONFIG_KEY: str(self.td / "mtp-rt"), F.MTP_MODE_KEY: "on"}
        on = R.derive_config(custom, S.LaunchSettings(family=FAM, mtp="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
        self.assertEqual(on[F.MTP_CONFIG_KEY], custom[F.MTP_CONFIG_KEY])
        self.assertEqual(on[F.MTP_MODE_KEY], "on")
        off = R.derive_config(custom, S.LaunchSettings(family=FAM, mtp="off"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
        self.assertNotIn(F.MTP_CONFIG_KEY, off)
        self.assertNotIn(F.MTP_MODE_KEY, off)

    @mock.patch.dict(F.LOOP_READY, ALL_READY)          # the engine supports Loop: the behaviour of the switch on
    def test_loop_is_off_unless_asked(self):
        self.assertNotIn(F.LOOP_CONFIG_KEY, self.d())
        self.assertEqual(self.d(loop="on")[F.LOOP_CONFIG_KEY], str(self.td / F.LOOP_FILE))
        saved = {**self.base, F.LOOP_CONFIG_KEY: str(self.td / F.LOOP_FILE)}
        self.assertNotIn(F.LOOP_CONFIG_KEY, R.derive_config(saved, S.LaunchSettings(family=FAM, loop="off"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log"))
        self.assertNotIn("--loop", self.d(loop="on")["args"])                         # a key, not an argument: serve makes the flags
        self.assertIs(self.d(loop="on")[F.LOOP_DIRECT_CONFIG_KEY], True)             # the server's own option as a config key, never an engine flag
        self.assertNotIn("--loop-direct-t1", self.d(loop="on")["args"])
        self.assertNotIn(F.LOOP_DIRECT_CONFIG_KEY, self.d())
        with_args = {**self.base, "args": [*self.base["args"], "--loop-adapter", str(self.td / F.LOOP_FILE), "--loop-passes", "2", "--loop-coda", "universal", "--loop-direct-t1"], F.LOOP_CONFIG_KEY: str(self.td / F.LOOP_FILE)}
        off = R.derive_config(with_args, S.LaunchSettings(family=FAM, loop="off"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")      # setup writes the flags into the arguments too: off takes them out
        for flag in F.ENGINE_LOOP_FLAGS:
            self.assertNotIn(flag, off["args"])
        self.assertIn("--ctx", off["args"])

    def test_a_changed_mtp_choice_runs_setup_again(self):
        self.assertFalse(R.desc_matches({"context": 32768, "mtp": "on", "images": "off"}, S.LaunchSettings(family=FAM, context=32768, mtp="off", vision="off")))
        self.assertTrue(R.desc_matches({"context": 32768, "mtp": "off", "images": "off"}, S.LaunchSettings(family=FAM, context=32768, mtp="off", vision="off")))


class Adopt(unittest.TestCase):
    """adopt.plan writes the run config for Qwen4-35B-A3B files that are already on the disk (the fallback for a card setup cannot handle)."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.td = Path(self._td.name)
        sizes = {n: (1, sha) for n, (_s, sha) in F.FILES.items()}
        patcher = mock.patch.dict(F.FILES, sizes)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.folder = self.td / "models" / FAM
        self.folder.mkdir(parents=True)
        for name in ("Qwen4-35B-A3B-Balanced.strata", F.PLE_FILES["Q4"], F.PLE_FILES["Q8"], F.MTP_FILE, F.VISION_FILE, F.LOOP_FILE):
            (self.folder / name).write_bytes(b"x")
        tok = self.td / "packs" / "qwen4-35b-a3b-balanced" / "tokenizer"
        tok.mkdir(parents=True)
        (tok / "tokenizer.json").write_text("{}", encoding="utf-8")

    def plan(self, **kw):
        return adopt.plan(family=FAM, model="Balanced", model_dir=self.folder, data_dir=self.td, src=self.td, context=65536, kv=None, model_name="qwen4-35b-a3b-balanced",
                          family_def={}, log=self.td / "x.log", backend="cuda", pack_name="qwen4-35b-a3b-balanced", **kw)

    def test_adopt_writes_the_sidecar_key_for_a_strata_build(self):
        (self.folder / F.MTP_FILE).write_bytes(b"m")
        cfg, problems = self.plan()
        self.assertEqual(problems, [])
        self.assertEqual(cfg[F.MTP_CONFIG_KEY], str(self.folder / F.MTP_FILE))            # the engine takes the draft layer since Q4-CORE's MTP work: the key, never a flag in "args"
        self.assertNotIn("--mtp", cfg["args"])
        self.assertEqual(value(cfg["args"], "--model"), str(self.folder / "Qwen4-35B-A3B-Balanced.strata"))
        self.assertNotIn("--vision", cfg["args"])

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_the_config_names_the_files_the_engine_and_the_defaults(self):
        cfg, problems = self.plan()
        self.assertEqual(problems, [])
        self.assertEqual((cfg["exe"], cfg["arch"], cfg["backend"]), ("component:strata-q4-lite/strata-q4-lite", "qwen4exp_q4_lite", "cuda"))      # a .strata build: the standalone host in the component folder
        self.assertEqual((cfg[F.EFFORT_CONFIG_KEY], cfg["thinking"]), (F.DEFAULT_EFFORT, "on"))                  # the model's own default: high
        self.assertEqual(value(cfg["args"], F.STRATA_BUILD_FLAGS["model"]), str(self.folder / "Qwen4-35B-A3B-Balanced.strata"))
        self.assertEqual(value(cfg["args"], F.STRATA_BUILD_FLAGS["ple"]), str(self.folder / F.PLE_FILES["Q4"]))
        self.assertEqual(value(cfg["args"], F.STRATA_BUILD_FLAGS["vision"]), str(self.folder / F.VISION_FILE))
        self.assertEqual(value(cfg["args"], "--max-ctx"), "65536")
        self.assertEqual(cfg[F.MTP_CONFIG_KEY], str(self.folder / F.MTP_FILE))
        self.assertNotIn(F.LOOP_CONFIG_KEY, cfg)                                       # Loop is off unless asked

    @mock.patch.dict(F.LOOP_READY, ALL_READY)          # the engine supports Loop: the behaviour of the switch on
    def test_ple_q8_and_loop_on_are_taken_from_the_folder(self):
        cfg, _ = self.plan(ple="q8", loop="on")
        self.assertEqual(value(cfg["args"], F.STRATA_BUILD_FLAGS["ple"]), str(self.folder / F.PLE_FILES["Q8"]))
        self.assertEqual(cfg[F.LOOP_CONFIG_KEY], str(self.folder / F.LOOP_FILE))

    def test_what_is_missing_is_said_in_plain_words(self):
        (self.folder / "Qwen4-35B-A3B-Balanced.strata").unlink()
        cfg, problems = self.plan()
        self.assertIsNone(cfg)
        self.assertIn("Qwen4-35B-A3B-Balanced.strata", problems[0])
        (self.folder / "Qwen4-35B-A3B-Balanced.strata").write_bytes(b"x")
        (self.folder / F.PLE_FILES["Q4"]).unlink()
        (self.folder / F.PLE_FILES["Q8"]).unlink()
        self.assertIn("PLE table", self.plan()[1][0])

    def test_model_files_finds_the_one_build_and_not_the_sidecar(self):
        self.assertEqual([p.name for p in adopt.model_files(self.folder, FAM)], ["Qwen4-35B-A3B-Balanced.strata"])
        (self.folder / "Qwen4-35B-A3B-Compact.strata").write_bytes(b"x")
        self.assertEqual(adopt.model_files(self.folder, FAM), [])                      # two builds: the person names one


class Flags(unittest.TestCase):
    def parse(self, *argv):
        ap = argparse.ArgumentParser()
        C.add_parsers(ap.add_subparsers(dest="cmd"))
        return ap.parse_args(["launch", *argv])

    def test_the_flags_parse(self):
        a = self.parse("--family", FAM, "--effort", "X-High", "--loop", "ON", "--ple", "Q8", "--mtp", "auto")
        self.assertEqual((a.effort, a.loop, a.ple, a.mtp), ("xhigh", "on", "q8", "auto"))
        self.assertEqual(self.parse("--thinking", "on").thinking, "on")
        for word, want in (("off", "off"), ("low", "low"), ("high", "high"), ("none", "off")):
            self.assertEqual(self.parse("--effort", word).effort, want)
        none = self.parse()
        self.assertEqual((none.effort, none.loop, none.ple), (None, None, None))

    def test_bad_values_are_refused_in_plain_words(self):
        for argv in (("--effort", "medium"), ("--effort", "lots"), ("--loop", "maybe"), ("--ple", "q5")):
            with self.assertRaises(SystemExit):
                with mock.patch("sys.stderr"):
                    self.parse(*argv)

    def test_flags_text_is_copyable_and_the_preset_round_trips(self):
        s = S.LaunchSettings(family=FAM, model="Ultra", effort="high", loop="on", ple="q8")
        text = S.flags_text(s)
        for part in ("--effort high", "--loop on", "--ple q8"):
            self.assertIn(part, text)
        self.assertNotIn("--effort", S.flags_text(S.LaunchSettings(family=FAM, model="Ultra")))
        back = S.LaunchSettings.from_dict(s.to_dict())
        self.assertEqual((back.effort, back.loop, back.ple), ("high", "on", "q8"))
        self.assertIsNone(S.LaunchSettings.from_dict({"family": "qwen"}).effort)

    def test_the_setting_words_match_the_family_module(self):
        self.assertEqual(S.EFFORT_MODES, F.EFFORTS)
        self.assertEqual(S.PLE_MODES, tuple(k.lower() for k in F.PLE_KINDS) + tuple(F.PLE_CHOICES))
        self.assertEqual(S.QWEN4_FAMILY, F.FAMILY)
        self.assertEqual(S.MTP_MODES, ("on", "off", "auto"))


class ExtendedKv(unittest.TestCase):
    base = dict(BASE, model_name="qwen4-35b-a3b-ud-iq4_xs", args=["--native", "trunk.gguf", "--max-context", "32768",
                                                                   "--kv", "int8", "--kv-resident", "16384"])

    def settings(self, *args):
        s, _ = C.settings_from_args(Flags().parse(*args))
        return s.copy(family=FAM, model="UD-IQ4_XS", context=65536)

    def test_flags_preset_and_final_args(self):
        s = self.settings("--kv", "kvarn4", "--kv-tail-tokens", "0", "--kv-kvarn-iters", "8")
        self.assertEqual(S.LaunchSettings.from_dict(s.to_dict()), s)
        self.assertIn("--kv kvarn4 --kv-tail 0 --kv-kvarn-iters 8", S.flags_text(s))
        self.assertNotIn("kv_tail", S.LaunchSettings().to_dict())
        for cfg in (R.apply_choices(self.base, s), R.derive_config(self.base, s, bool_flags=tune_knobs.BOOL_FLAGS)):
            for flag, want in (("--kv", "kvarn4"), ("--kv-tail", "0"), ("--kv-kvarn-iters", "8"),
                               ("--max-context", "65536"), ("--kv-resident", "0")):
                self.assertEqual(cfg["args"].count(flag), 1)
                self.assertEqual(value(cfg["args"], flag), want)
        self.assertEqual(value(self.base["args"], "--kv"), "int8")
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.settings("--kv-tail", "0", "--kv-tail-tokens", "128")

    def test_side_overrides_inherit_the_base_and_keep_legacy_words(self):
        for flags, expected in (("--v q4", "k8v4"), ("--k int8 --v q4_0", "k8v4"), ("--kv q4 --k int8", "k8v4"),
                                ("--k q4 --kv k8v4", "q4_0"), ("--kv k8v4 --v int8", "int8"),
                                ("--k fp16 --v fp16", "fp16"), ("--kv kvarn4 --k kvarn4", "kvarn4")):
            with self.subTest(flags=flags):
                s = self.settings(*flags.split())
                self.assertEqual(s.kv, expected)
                self.assertEqual(S.kv_args(s.kv), ["--kv", expected])
                self.assertEqual(S.extended_kv(s), expected == "kvarn4")
        for flags in ("--k kvarn6", "--kv q4_0 --v int8", "--k fp8 --v int8", "--kv k8v8 --k int8"):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                self.settings(*flags.split())

    def test_legacy_side_overrides_clear_saved_pair_in_both_layers(self):
        from strata_control import user_args
        base = dict(self.base, args=self.base["args"] + ["--k", "kvarn5", "--v", "kvarn4"],
                    user_args=["--k", "kvarn2", "--v", "kvarn3", "--kv", "kvarn2", "--keep", "1"])
        for flags, want in (("--k int8 --v q4", "k8v4"), ("--kv q4_0", "q4_0")):
            s = self.settings(*flags.split())
            for cfg in (R.apply_choices(base, s), R.derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS)):
                for layer in ("args", "user_args"):
                    self.assertNotIn("--k", cfg.get(layer, []))
                    self.assertNotIn("--v", cfg.get(layer, []))
                argv = user_args.merge(cfg["args"], cfg.get("user_args"))
                self.assertEqual(argv.count("--kv"), 1)
                self.assertEqual(value(argv, "--kv"), want)
                self.assertEqual(value(argv, "--keep"), "1")

    def test_legacy_kv_precedence_without_saved_side_flags(self):
        from strata_control import user_args
        for flags, saved, want in (("--k int8 --v q4", "int8", "k8v4"),
                                   ("--kv q4_0", None, "q4_0"),
                                   ("--kv q4_0", "int8", "q4_0"),
                                   ("", "int8", "int8"), ("", None, "k8v4")):
            with self.subTest(flags=flags, saved=saved):
                args = self.base["args"].copy()
                args[args.index("--kv") + 1] = "k8v4"
                base = dict(self.base, args=args)
                if saved:
                    base["user_args"] = ["--kv", saved, "--keep", "1"]
                s = self.settings(*flags.split())
                for cfg in (R.apply_choices(base, s), R.derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS)):
                    argv = user_args.merge(cfg["args"], cfg.get("user_args"))
                    self.assertEqual(argv.count("--kv"), 1)
                    self.assertEqual(value(argv, "--kv"), want)
                    if saved:
                        self.assertEqual(value(argv, "--keep"), "1")

    def test_mixed_plan_preset_fit_and_engine_config(self):
        s = self.settings("--v", "kvarn4", "--kv", "kvarn6", "--kv-tail", "0", "--kv-kvarn-iters", "8")
        self.assertEqual(s.kv, "kvarn6/kvarn4")
        self.assertEqual(S.LaunchSettings.from_dict(s.to_dict()), s)
        with mock.patch("strata_cli.launch.store.load", return_value=s.copy()):
            self.assertEqual(self.settings("--preset", "mixed", "--k", "kvarn5").kv, "kvarn5/kvarn4")
        self.assertIn("--k kvarn6 --v kvarn4 --kv-tail 0", S.flags_text(s))
        self.assertEqual(qwen4_fit.kv_bytes_per_token(s.kv), 6880)
        self.assertEqual(S.extended_kv_bytes(s), 435 * (1 << 20))
        notes = S.check_qwen4(s, vram_gb=24, ram_gb=64, vendor="nvidia")
        self.assertIn("kvarn6/kvarn4 cache and exact ring (fully resident) use 435.00 MiB", notes[0].text)
        base = dict(self.base, user_args=["--k", "kvarn2", "--v", "kvarn3", "--kv", "k8v4"])
        for cfg in (R.apply_choices(base, s), R.derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS)):
            self.assertNotIn("--kv", cfg["args"])
            self.assertFalse(cfg.get("user_args"))
            for flag, want in (("--k", "kvarn6"), ("--v", "kvarn4"), ("--kv-tail", "0"), ("--kv-kvarn-iters", "8")):
                self.assertEqual(cfg["args"].count(flag), 1)
                self.assertEqual(value(cfg["args"], flag), want)
        with self.assertRaises(ValueError):
            S.extended_kv_bytes(s.copy(extra={"--k": "kvarn4"}))

    def test_mixed_streaming_split_requires_one_ordered_route(self):
        s = self.settings("--k", "kvarn6", "--v", "kvarn4", "--kv-resident", "4096",
                          "--parallel", "4", "--mtp", "on").copy(gpus=[0, 1])
        row = dict(formats=["kvarn4", "kvarn6"], streaming=True, batch=True, split=True, mtp=True)
        caps = dict(formats=row["formats"], pairs=["6/4"], routes=[row])
        R._check_kv_route(caps, s)
        cfg = R.apply_choices(self.base, s)
        self.assertEqual(value(cfg["args"], "--k"), "kvarn6")
        self.assertEqual(value(cfg["args"], "--v"), "kvarn4")
        self.assertEqual(value(cfg["args"], "--kv-resident"), "4096")
        self.assertEqual(cfg["parallel"], 4)
        with self.assertRaisesRegex(R.LaunchError, "4/6"):
            R._check_kv_route(caps, s.copy(kv="kvarn4/kvarn6"))
        for rows in ([dict(row, formats=[name]) for name in row["formats"]],
                     [dict(row, streaming=False), dict(row, batch=False)], [dict(row, pairs=["4/6"])]):
            with self.assertRaisesRegex(R.LaunchError, "together"):
                R._check_kv_route(dict(caps, routes=rows), s)

    def test_mixed_resident_advertised_routes_must_cover_both_sides(self):
        s = self.settings("--k", "kvarn6", "--v", "kvarn4")
        caps = dict(formats=["kvarn6", "kvarn4"], pairs=["6/4"])
        row = dict(formats=caps["formats"], split=True, mtp=True)
        R._check_kv_route(caps, s)  # resident-only legacy engine
        for rows in ([], [dict(row, formats=["kvarn6"])], [dict(row, pairs=["4/6"])]):
            with self.assertRaisesRegex(R.LaunchError, "together"):
                R._check_kv_route(dict(caps, routes=rows), s)
        split = s.copy(gpus=[0, 1], mtp="on")
        R._check_kv_route(dict(caps, routes=[row]), split)
        for bad in (caps, dict(caps, routes=[dict(row, formats=["kvarn6"])]),
                    dict(caps, routes=[dict(row, split=False), dict(row, mtp=False)])):
            with self.assertRaisesRegex(R.LaunchError, "split, mtp together"):
                R._check_kv_route(bad, split)

    def test_layout_for_grouped_and_legacy(self):
        mib = 1 << 20
        self.assertEqual(qwen4_fit.kv_bytes_per_token("kvarn2"), 3040)
        self.assertEqual(qwen4_fit.kv_bytes_per_token("kvarn8"), 10720)
        self.assertEqual(S.extended_kv_bytes(self.settings("--kv", "kvarn4")), 511 * 80 * 8960 + 10 * mib)
        self.assertEqual(qwen4_fit.kv_cache_bytes(65536, "kvarn4", 0), 355 * mib)
        self.assertEqual(qwen4_fit.kv_cache_bytes(65537, "kvarn4", 0), 355 * mib)
        self.assertEqual(qwen4_fit.kv_cache_bytes(32768, "kvarn4", 32768), 640 * mib)
        self.assertEqual(S.extended_kv_bytes(self.settings("--kv-tail", "128")), 65536 * 10560 + 5 * mib)
        self.assertEqual(qwen4_fit.kv_cache_bytes(65536, "q4_0", 2048), 65536 * 5760 + 80 * mib)
        notes = S.check_qwen4(self.settings("--kv", "kvarn4"), vram_gb=24, ram_gb=64, vendor="nvidia")
        self.assertIn("359.32 MiB", notes[0].text)
        self.assertFalse(any("int8 is used" in n.text for n in notes))

    def test_streamed_cache_budget_counts_the_main_session_and_all_slots(self):
        from strata_cli.launch.catalog import Catalog
        s = self.settings("--kv", "kvarn4", "--kv-resident", "196608", "--parallel", "4").copy(context=524288)
        # 49152 packed pages, 4095 sets of affine records and validity words, four counters and exact ring.
        expected = 10 * (49152 * 512 * 4 + 4095 * 6148 + 32 + 1048576)
        self.assertEqual(S.extended_kv_bytes(s), expected)
        self.assertEqual(Catalog.kv_gb(None, s.context, s.kv, FAM, resident=s.kv_resident), expected / 1e9)
        detail = S.check_qwen4(s, vram_gb=24, ram_gb=64, vendor="nvidia")[0].text
        for part in ("524,288 tokens", "196,608 GPU cells", "1,210.10 MiB", "4 slots", "6,050.49 MiB",
                     "13,996.58 MiB of pinned RAM", "Excludes other state, drafts and staging"):
            self.assertIn(part, detail)

    def test_rounded_windows_and_environment_in_the_estimate(self):
        s = self.settings("--kv", "kvarn4", "--kv-resident", "1").copy(context=8192)
        with mock.patch.dict(os.environ, STRATA_KV_RESIDENT_MIN="5025"):
            self.assertIn("5,028 GPU cells", S.kvarn_memory(s))
            override = s.copy(extra={"STRATA_KV_RESIDENT_MIN": "2048"})
            self.assertIn("2,048 GPU cells", S.kvarn_memory(override))
            self.assertLess(S.extended_kv_bytes(override), S.extended_kv_bytes(s))
            full = s.copy(kv_resident=8190)
            self.assertEqual(S.extended_kv_bytes(full), S.extended_kv_bytes(s.copy(kv_resident=0)))
            self.assertIn("fully resident", S.kvarn_memory(full))
            self.assertNotIn("pinned RAM", S.kvarn_memory(full))
            self.assertNotIn("slots total", S.kvarn_memory(full))

    def test_unsupported_routes_cannot_silently_drop_the_request(self):
        s = self.settings("--kv", "kvarn4")
        for changes in (dict(family="qwen"), dict(model="Compact"), dict(kv_tail=3), dict(kv_tail=-128), dict(kv_tail=65664),
                        dict(parallel=2, kv="int8", kv_tail=128), dict(loop="on", kv="int8", kv_tail=128),
                        dict(loop="on", parallel=2), dict(extra={"--loop-adapter": "adapter"}), dict(extra={"--batch=1": ""}),
                        dict(kv="int8", kv_kvarn_iters=8), dict(kv="fp16", kv_tail=128)):
            with self.subTest(**changes), self.assertRaises(ValueError):
                S.extended_kv_bytes(s.copy(**changes))
        for cfg in (BASE, dict(self.base, backend="hip"), dict(self.base, exe="another.exe")):
            with self.assertRaises(R.LaunchError):
                R.derive_config(cfg, s, bool_flags=tune_knobs.BOOL_FLAGS)

    def test_existing_component_must_advertise_the_format(self):
        r = runner_for(FAM, model="UD-IQ4_XS", context=65536, kv="kvarn4")
        r.emit = mock.Mock()
        r.components_dir = None
        with mock.patch("strata_control.shape_engine.find") as find, mock.patch("strata_control.shape_engine.ensure") as fetch, \
                mock.patch.object(R.subprocess, "run") as run:
            find.return_value = mock.Mock(exe=Path("fake"), backend="cuda")
            for output in ("old engine", "{}", '{"version":2,"formats":["kvarn4"]}', '{"version":1,"formats":["int8"]}'):
                run.return_value.stdout = output
                with self.assertRaises(R.LaunchError):
                    r.ensure_engine()
            run.return_value.stdout = '{"version":1,"formats":["kvarn4"],"pairs":[]}'
            r.ensure_engine()
            self.assertEqual(run.call_args.args[0], [str(Path("fake").resolve()), "--kv-capabilities"])
            self.assertTrue(find.call_args.kwargs["full"])
            r.s = self.settings("--k", "kvarn6", "--v", "kvarn4")
            for pairs in ([], ["4/6"], "6/4", None):
                run.return_value.stdout = json.dumps({"version": 1, "formats": ["kvarn4", "kvarn6"], "pairs": pairs})
                with self.assertRaisesRegex(R.LaunchError, "6/4"):
                    r.ensure_engine()
            run.return_value.stdout = '{"version":1,"formats":["kvarn4","kvarn6"],"pairs":["6/4"]}'
            r.ensure_engine()
            fetch.assert_not_called()

    def test_streamed_parallel_preset_and_effective_argv(self):
        from serve import server
        from strata_control import arg_layers
        s = self.settings("--kv", "kvarn4", "--kv-resident", "196608", "--parallel", "4").copy(context=524288)
        self.assertNotIn("kv_resident", S.LaunchSettings().to_dict())
        self.assertIn("--kv-resident 196608", S.flags_text(s))
        self.assertEqual(S.LaunchSettings.from_dict(s.to_dict()), s)
        with mock.patch("strata_cli.launch.store.load", return_value=s.copy()):
            reset, _ = C.settings_from_args(Flags().parse("--preset", "test", "--kv-resident", "0"))
        self.assertEqual((reset.kv_resident, reset.parallel), (0, 4))
        self.assertFalse(S.kv_streaming(reset))
        self.assertIn("--kv-resident 0", S.flags_text(reset))
        self.assertFalse(any("not used" in n.text for n in S.check_parallel(s, vram_gb=24, vendor="nvidia")))
        for name in (self.base["model_name"], "my-custom-gguf"):
            base = dict(self.base, model_name=name, parallel=3, gpu=[0, 1], layer_split="22",
                        args=self.base["args"] + ["--slots", "3", "--kv-resident=0"],
                        user_args=["--kv-resident", "4096", "--batch", "2", "--prefill", "256"])
            for cfg in (R.apply_choices(base, s), R.derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS)):
                self.assertEqual(cfg["parallel"], 4)
                arg_layers.stamp(cfg)
                with mock.patch.object(server.drafting, "hardware_for", return_value=("cuda", [86, 86])), \
                        mock.patch.object(server, "drafting_vram_mib", return_value=24576):
                    args = server.engine_args(cfg, announce=False)
                for flag, want in (("--kv", "kvarn4"), ("--kv-resident", "196608"), ("--max-context", "524288"),
                                   ("--batch", "4"), ("--layer-split", "22"), ("--prefill", "256")):
                    self.assertEqual(args.count(flag), 1, (name, args))
                    self.assertEqual(value(args, flag), want)
                self.assertNotIn("--slots", args)
                self.assertNotIn("--kv-resident=0", args)

    def test_bad_windows_and_advanced_conflicts(self):
        s = self.settings("--kv", "kvarn3")
        for window in (-1, 1 << 48, True, "16384"):
            with self.subTest(window=window), self.assertRaisesRegex(ValueError, "kv-resident"):
                S.extended_kv_bytes(s.copy(kv_resident=window))
        with self.assertRaisesRegex(ValueError, "kv-resident"):
            S.extended_kv_bytes(s.copy(kv="int8", kv_tail=128, kv_resident=4096))
        for flag in ("--kv-resident", "--max-ctx", "--batch", "--slots", "--parallel"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "duplicate"):
                S.extended_kv_bytes(s.copy(extra={flag: "2"}))
        bypass = self.settings("--set", "kv=kvarn4")
        self.assertTrue(S.extended_kv(bypass))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            S.extended_kv_bytes(bypass)
        self.assertFalse(S.extended_kv(self.settings("--kv", "int8", "--set", "kv-resident=8192")))

    def test_extended_choices_are_applied_after_setup(self):
        s = self.settings("--kv", "kvarn4", "--kv-resident", "4096", "--parallel", "4", "--vision", "off")
        cat = mock.Mock()
        cat.resolve.side_effect = lambda model, fam: (fam, model)
        r = R.Runner(s, catalog=cat)
        with mock.patch.object(r, "intel_chosen", return_value=False), mock.patch.object(r, "intel_route_here", return_value=False), \
                mock.patch.object(r, "existing_data_dir", return_value=None), mock.patch.object(r, "installed_card_args", return_value=[]):
            args = r.setup_args()
        self.assertEqual(value(args, "--model"), s.model)
        self.assertEqual(value(args, "--context"), str(s.context))
        for flag in ("--kv", "--kv-resident", "--parallel"):
            self.assertNotIn(flag, args)

    def test_capabilities_must_advertise_the_combination_on_one_route(self):
        r = runner_for(FAM, model="UD-IQ4_XS", context=65536, kv="kvarn4")
        r.emit = mock.Mock()
        r.components_dir = None
        caps = {"version": 1, "formats": ["kvarn4"]}
        stream = {"formats": ["kvarn4"], "streaming": True, "split": True, "mtp": True}
        batch = {"formats": ["kvarn4"], "batch": True}
        with mock.patch("strata_control.shape_engine.find", return_value=mock.Mock(exe=Path("fake"), backend="cuda")), \
                mock.patch.object(R.subprocess, "run") as run:
            run.return_value.stdout = json.dumps(caps)
            r.s = r.s.copy(kv_resident=65536)
            r.ensure_engine()
            resident = r.s
            for changes in (dict(parallel=2), dict(kv_resident=4096), dict(extra={"--pipeline-windows": "1"})):
                r.s = resident.copy(**changes)
                with self.assertRaises(R.LaunchError):
                    r.ensure_engine()
            r.s = resident.copy(kv_resident=4096)
            run.return_value.stdout = json.dumps(dict(caps, routes=[stream]))
            r.ensure_engine()
            r.s = r.s.copy(parallel=4, gpus=[0, 1], mtp="on")
            full = dict(stream, batch=True)
            for routes in ([stream, batch], [dict(full, formats=["kvarn5"])], [dict(full, batch=1)],
                           [dict(full, split=False)], [dict(full, mtp=False)], [None], "yes"):
                run.return_value.stdout = json.dumps(dict(caps, routes=routes))
                with self.subTest(routes=routes), self.assertRaises(R.LaunchError):
                    r.ensure_engine()
            run.return_value.stdout = json.dumps(dict(caps, routes=[full]))
            r.ensure_engine()

    def test_loop_requires_a_single_advertised_route_even_when_resident(self):
        s = self.settings("--kv", "kvarn4", "--loop", "on", "--mtp", "on", "--parallel", "1")
        self.assertEqual(S.LaunchSettings.from_dict(s.to_dict()), s)
        caps = {"version": 1, "formats": ["kvarn4"]}
        stream = {"formats": ["kvarn4"], "streaming": True, "split": True, "mtp": True}
        loop = dict(stream, loop=True, mtp=False, batch=False, pipeline_windows=False)
        for routes in ([], [stream], [dict(loop, loop=1)]):
            with self.subTest(routes=routes), self.assertRaisesRegex(R.LaunchError, "loop"):
                R._check_kv_route(dict(caps, routes=routes), s)
        R._check_kv_route(dict(caps, routes=[loop]), s)
        s = s.copy(kv_resident=4096, gpus=[0, 1])
        for missing in ("streaming", "split"):
            with self.subTest(missing=missing), self.assertRaises(R.LaunchError):
                R._check_kv_route(dict(caps, routes=[stream, {**loop, missing: False}]), s)
        R._check_kv_route(dict(caps, routes=[loop]), s)
        with self.assertRaisesRegex(R.LaunchError, "adapter"):
            R._check_kv_route(dict(caps, routes=[loop]), s, self.base)

    def test_saved_loop_uses_plain_gguf_speculation_and_no_batch_flag(self):
        from serve import qwen4_kind
        from serve.server_parts.engines import parallel_args
        from strata_control import user_args
        s = self.settings("--kv", "kvarn4", "--kv-resident", "4096", "--parallel", "1")
        caps = {"formats": ["kvarn4"], "routes": [{"formats": ["kvarn4"], "streaming": True, "loop": True}]}
        with tempfile.TemporaryDirectory() as td:
            adapter = Path(td) / F.LOOP_FILE
            adapter.touch()
            explicit = s.copy(loop="on", mtp="on")
            with mock.patch.object(F, "find_file", return_value=adapter):
                fresh = R.derive_config(dict(self.base, qwen4_mtp="draft"), explicit, bool_flags=tune_knobs.BOOL_FLAGS)
            self.assertEqual(fresh[F.LOOP_CONFIG_KEY], str(adapter))
            R._check_kv_route(caps, explicit, fresh)
            plain = explicit.copy(kv="int8", kv_tail=0, kv_resident=None)
            legacy = R.derive_config(dict(self.base, qwen4_loop=str(adapter)), plain, bool_flags=tune_knobs.BOOL_FLAGS)
            R._check_kv_route({"formats": ["int8"]}, plain, legacy)
            base = dict(self.base, qwen4_loop=str(adapter), qwen4_mtp="draft", parallel=4,
                        args=[*self.base["args"], "--batch", "1", "--mtp", "draft", "--spec", "3"],
                        user_args=["--batch-mtp", "--slots", "2", "--loop-adapter", "obsolete"])
            cfg = R.derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS)
            R._check_kv_route(caps, s, cfg)
            args = user_args.merge(cfg["args"], cfg.get("user_args"))
            args = qwen4_kind.extra_args(cfg, args, announce=False) + parallel_args(cfg, args)
            self.assertEqual(value(args, "--loop-adapter"), str(adapter))
            self.assertEqual(value(args, "--spec"), "2")
            for flag in ("--batch", "--parallel", "--slots", "--mtp", "--batch-mtp"):
                self.assertNotIn(flag, args)
            with self.assertRaisesRegex(R.LaunchError, "loop"):
                R._check_kv_route({"formats": ["kvarn4"]}, s, cfg)
            with self.assertRaisesRegex(R.LaunchError, "batch"):
                R._check_kv_route(caps, s, cfg, parallel=2)
            for flags in (["--batch", "1"], ["--pipeline-windows", "1"], ["--pipeline-windows=1"]):
                with self.subTest(flags=flags), self.assertRaisesRegex(R.LaunchError, "Loop"):
                    R._check_kv_route(caps, s, dict(cfg, user_args=flags))
            with self.assertRaisesRegex(R.LaunchError, "tail"):
                R.derive_config(base, s.copy(kv="int8", kv_tail=128, kv_resident=None), bool_flags=tune_knobs.BOOL_FLAGS)
            off = R.derive_config(base, s.copy(loop="off"), bool_flags=tune_knobs.BOOL_FLAGS)
            self.assertNotIn(F.LOOP_CONFIG_KEY, off)
        with self.assertRaisesRegex(R.LaunchError, "adapter"):
            R._check_kv_route(caps, s, cfg)

    def test_pipeline_windows_need_a_split_and_mtp_before_and_after_setup(self):
        s = self.settings("--kv", "kvarn4").copy(extra={"--pipeline-windows": "1"})
        row = {"formats": ["kvarn4"], "streaming": True, "batch": False, "split": True, "mtp": True, "pipeline_windows": True}
        caps = {"version": 1, "formats": row["formats"], "routes": [row]}
        R._check_kv_route(caps, s)  # the installed card order and draft layer are not known yet
        for key in ("split", "mtp"):
            with self.subTest(key=key), self.assertRaisesRegex(R.LaunchError, key):
                R._check_kv_route(dict(caps, routes=[{**row, key: False}]), s)
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "dense.bin").touch()
            for gpus in ([0], [0, 1]):
                for mtp in ("off", "on"):
                    explicit = s.copy(gpus=gpus, mtp=mtp)
                    cfg = dict(self.base, gpu=gpus, qwen4_mtp=td if mtp == "on" else None, user_args=["--pipeline-windows", "1"])
                    for settings, final in ((explicit, None), (s, cfg)):
                        with self.subTest(gpus=gpus, mtp=mtp, final=bool(final)):
                            if len(gpus) == 2 and mtp == "on":
                                R._check_kv_route(caps, settings, final)
                            else:
                                with self.assertRaisesRegex(R.LaunchError, "pipeline-windows"):
                                    R._check_kv_route(caps, settings, final)
            cfg = R.derive_config(dict(self.base, qwen4_mtp=td), s, gpus=[0, 1], bool_flags=tune_knobs.BOOL_FLAGS)
            R._check_kv_route(caps, s, cfg)
            self.assertIn("--pipeline-windows", cfg["args"] + cfg.get("user_args", []))
            for change in ({"qwen4_mtp_mode": "off"}, {"mtp": False}, {"qwen4_mtp_spec": 1}, {"gpu": [0, 1, 2]},
                           {"gpu": []}, {"user_args": ["--pipeline-windows=1", "--peer-device", "1"]}):
                with self.subTest(change=change), self.assertRaisesRegex(R.LaunchError, "pipeline-windows"):
                    R._check_kv_route(caps, s, dict(cfg, **change))
            R._check_kv_route(caps, s, dict(cfg, gpu=[0, 1, 2], user_args=["--pipeline-windows", "2"]))
            with self.assertRaisesRegex(R.LaunchError, "batch"):
                R._check_kv_route(caps, s, cfg, parallel=2)
        with self.assertRaisesRegex(R.LaunchError, "MTP"):  # sidecar disappeared
            R._check_kv_route(caps, s, cfg)

    def test_pipeline_native_argv_from_saved_and_explicit_options(self):
        from serve import server
        from strata_control import arg_layers, drafting
        s = self.settings("--kv", "kvarn4")
        row = {"formats": ["kvarn4"], "split": True, "mtp": True, "pipeline_windows": True}
        caps = {"formats": row["formats"], "routes": [row]}
        base = dict(self.base, drafting="mtp", gpu=[0, 1], layer_split=22)

        def forwarded(settings, saved, **changes):
            R._check_kv_route(caps, settings)
            cfg = R.derive_config(dict(base, user_args=saved, **changes), settings, bool_flags=tune_knobs.BOOL_FLAGS)
            R._check_kv_route(caps, settings, cfg)
            arg_layers.stamp(cfg)
            return server.engine_args(cfg, announce=False)

        with mock.patch.object(drafting, "hardware_for", return_value=("cuda", [89, 89])), \
                mock.patch.object(server, "drafting_vram_mib", return_value=24576), \
                mock.patch.object(F, "mtp_files_missing", return_value=None):
            explicit = self.settings("--kv", "kvarn4", "--set", "pipeline-windows=2")
            for settings, saved in ((s, ["--pipeline-windows", "2"]), (explicit, [])):
                args = forwarded(settings, saved, qwen4_mtp="draft")
                for flag, expected in (("--pipeline-windows", "2"), ("--layer-split", "22"), ("--spec", "3"), ("--mtp", "draft")):
                    self.assertEqual(args.count(flag), 1)
                    self.assertEqual(value(args, flag), expected)
            raw = forwarded(explicit, ["--mtp", "draft", "--spec", "2"])
            self.assertEqual(value(raw, "--spec"), "2")
            self.assertEqual(value(raw, "--mtp"), "draft")
            self.assertEqual(raw.count("--mtp"), 1)
            window = forwarded(s, ["--mtp-window", "4096", "--pipeline-windows", "2"], qwen4_mtp="draft")
            self.assertEqual(value(window, "--mtp-window"), "4096")
            self.assertEqual(value(window, "--pipeline-windows"), "2")
            for draft in ("mtp", "auto"):
                args = forwarded(explicit, ["--draft", draft, "--mtp-hnorm", "stream", "--mtp-q4", "proj"], qwen4_mtp="draft")
                self.assertEqual(value(args, "--draft"), draft)
                self.assertEqual(value(args, "--mtp"), "draft")
            for flag, invalid in (("--draft", "off"), ("--draft", "dflash2"), ("--draft", "MTP"),
                                  ("--mtp-hnorm", "auto"), ("--mtp-q4", "none"), ("--draft-fallback", "off"),
                                  ("--draft-tap", "unknown")):
                with self.subTest(flag=flag, invalid=invalid), self.assertRaisesRegex(R.LaunchError, flag):
                    forwarded(explicit, [flag, invalid], qwen4_mtp="draft")
            with self.assertRaisesRegex(R.LaunchError, "--draft-fallback"):
                forwarded(explicit, ["--draft", "auto", "--draft-fallback", "none"], qwen4_mtp="draft")
            for flag in ("--mtp", "--mtp-window", "--mtp-hnorm", "--mtp-q4", "--mtp-draft-vocab",
                         "--draft-tap", "--draft-fallback", "--draft-rule", "--draft-model", "--draft-conf", "--draft-cap",
                         "--draft-mtp-spec", "--draft-mtp-min-p", "--spec-oracle", "--spec-corrupt", "--spec-follow",
                         "--lookup-sizes", "--lookup-chain", "--lookup-chain-min",
                         "--spec", "--spec-min-p", "--pipeline-windows", "--layer-split", "--split-device",
                         "--peer-device", "--adapt-async", "--expert-cache-device1", "--expert-cache-device2",
                         "--expert-cache-device3", "--draft", "--lookup-max-t", "--mtp-max-t", "--suffix-draft"):
                with self.subTest(flag=flag), self.assertRaisesRegex(R.LaunchError, flag):
                    forwarded(s, [flag, "--pipeline-windows", "2"], qwen4_mtp="draft")
            for saved in (["--mtp", "stale"], ["--mtp", ""], ["--mtp", "stale", "--mtp", "draft"]):
                with self.subTest(saved=saved), self.assertRaisesRegex(R.LaunchError, "--mtp"):
                    forwarded(explicit, saved, qwen4_mtp="draft")
            with self.assertRaisesRegex(R.LaunchError, "Duplicate --mtp"):
                forwarded(explicit, ["--mtp", "stale", "--mtp", "draft", "--spec", "2"])
            three = dict(gpu=[0, 1, 2], qwen4_mtp="draft")
            for saved, expected in (("12, 24", "12,24"), ("AUTO", "auto"), ([12, 24], "12,24")):
                with self.subTest(saved=saved):
                    args = forwarded(explicit, [], layer_split=saved, **three)
                    self.assertEqual(value(args, "--layer-split"), expected)
            with self.assertRaisesRegex(R.LaunchError, "layer_split"):
                forwarded(explicit, [], layer_split="12", **three)
            for raw_cut in ("12, 24", "AUTO"):
                with self.subTest(raw_cut=raw_cut), self.assertRaisesRegex(R.LaunchError, "--layer-split"):
                    forwarded(explicit, ["--layer-split", raw_cut], layer_split="auto", **three)
            args = forwarded(explicit, ["--layer-split", "12,24"], layer_split="12", **three)
            self.assertEqual(value(args, "--layer-split"), "12,24")
            for saved in (["--pipeline-windows=2", "--spec", "2"], ["--pipeline-windows", "2", "--spec=1e1"]):
                with self.subTest(saved=saved), self.assertRaisesRegex(R.LaunchError, "pipeline-windows|spec"):
                    forwarded(s, saved, qwen4_mtp="draft")
            for spec in ("２", "2147483648", "1e1", "2" * 5000, "9"):
                with self.subTest(spec=spec[:12]), self.assertRaisesRegex(R.LaunchError, "spec"):
                    forwarded(s, ["--pipeline-windows", "2", "--mtp", "draft", "--spec", spec])
            with self.assertRaisesRegex(R.LaunchError, "spec"):
                forwarded(s, ["--pipeline-windows", "2"], qwen4_mtp="draft", qwen4_mtp_spec=2147483648)
            for lookup in ([], ["--lookup-max-t", "12", "--suffix-draft", "3"]):
                args = forwarded(explicit, [*lookup, "--mtp", "draft", "--spec", "8"])
                self.assertEqual(value(args, "--spec"), "8")
                with self.assertRaisesRegex(R.LaunchError, "spec"):
                    forwarded(explicit, lookup, qwen4_mtp="draft", qwen4_mtp_spec=9)
                with self.assertRaisesRegex(R.LaunchError, "spec"):
                    forwarded(explicit, [*lookup, "--mtp", "draft", "--spec", "9"])
            for raw_k in ("0", "1", "9", "2147483647", "2147483648", "２", "1e1"):
                requested = self.settings("--kv", "kvarn4", "--set", "pipeline-windows=2", "--set", f"spec={raw_k}").copy(gpus=[0, 1])
                for settings, saved in ((explicit, ["--spec", raw_k]), (requested, [])):
                    with self.subTest(raw_k=raw_k, saved=bool(saved)):
                        with self.assertRaisesRegex(R.LaunchError, "spec"):
                            forwarded(settings, [*saved, "--mtp", "draft"])
                        if raw_k in ("2147483648", "２", "1e1"):
                            with self.assertRaisesRegex(R.LaunchError, "spec"):
                                forwarded(settings, saved, qwen4_mtp="draft", qwen4_mtp_spec=8)
                            continue
                        replaced = forwarded(settings, saved, qwen4_mtp="draft", qwen4_mtp_spec=8)
                        self.assertEqual(value(replaced, "--spec"), "8")
                        self.assertEqual(replaced.count("--spec"), 1)
                        self.assertEqual(value(replaced, "--mtp"), "draft")
            with self.assertRaisesRegex(R.LaunchError, "8 stages"):
                forwarded(explicit, [], gpu=list(range(9)), layer_split=list(range(2, 10)), qwen4_mtp="draft")

    def test_pipeline_mode_and_stage_count(self):
        s = self.settings("--kv", "kvarn4").copy(gpus=[0, 1, 2], mtp="on")
        row = {"formats": ["kvarn4"], "split": True, "mtp": True, "pipeline_windows": True}
        caps = {"formats": row["formats"], "routes": [row]}
        R._check_kv_route({"formats": row["formats"]}, s.copy(extra={"--pipeline-windows": "0"}))
        with self.assertRaisesRegex(R.LaunchError, "two stages"):
            R._check_kv_route(caps, s.copy(extra={"--pipeline-windows": "1"}))
        s = s.copy(extra={"--pipeline-windows": "2"})
        R._check_kv_route(caps, s)
        for overrides in ({}, {"--layer-split": "2,3,4,5,6,7,8,9"}, {"--split-device": "1,2,3,4,5,6,7,8"}):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(R.LaunchError, "8 stages"):
                R._check_kv_route(caps, s.copy(gpus=list(range(9)), extra={**s.extra, **overrides}))
        R._check_kv_route(caps, s.copy(gpus=list(range(8)), extra={**s.extra, "--layer-split": "2,3,4,5,6,7,8"}))
        R._check_kv_route(caps, s.copy(gpus=[0], extra={"--spec": "12", "--lookup-max-t": "12"}))
        for extra in ({"--adapt-async": "1"}, {"--expert-cache-device1": "auto"}, {"--peer-device": "1"},
                      {"--split-device": "0"}, {"--split-device": "1,1"}, {"--pipeline-windows": "3"},
                      {"--split-device": "１"}, {"--layer-split": "２"}, {"--layer-split": "1,3"},
                      {"--layer-split": "22,21"}, {"--layer-split": "22,22"}, {"--layer-split": "40"},
                      {"--layer-split": "2,2147483648"}):
            with self.subTest(extra=extra), self.assertRaisesRegex(R.LaunchError, "pipeline-windows"):
                R._check_kv_route(caps, s.copy(extra={**s.extra, **extra}))
        with self.assertRaisesRegex(R.LaunchError, "MTP"):
            R._check_kv_route(caps, s.copy(mtp=None, drafting="off"))

    def test_final_route_checks_installed_gpu_list_mtp_and_user_options(self):
        s = self.settings("--kv", "kvarn4", "--kv-resident", "4096")
        stream = {"formats": ["kvarn4"], "streaming": True}
        caps = {"version": 1, "formats": ["kvarn4"], "routes": [stream]}
        R._check_kv_route(caps, s)
        for changes in ({"gpu": [1, 0]}, {F.MTP_CONFIG_KEY: "mtp/rt"}, {"user_args": ["--pipeline-windows", "1"]}):
            with self.subTest(changes=changes), self.assertRaises(R.LaunchError):
                R._check_kv_route(caps, s, dict(self.base, **changes))
        with self.assertRaisesRegex(R.LaunchError, "STRATA_KV_MAIN_OFF"):
            R._check_kv_route(caps, s, dict(self.base, env={"STRATA_KV_MAIN_OFF": "1"}))

    def test_implicit_and_hand_set_profile_slots(self):
        from strata_control import profiles
        from tests.terminal.launch_support import Home, catalog
        from tests.terminal.test_qwen4_parallel_backend import HW_NVIDIA
        s = self.settings("--kv", "kvarn4")
        self.assertEqual(R.fit_parallel_for(None, s, 48, "cuda"), 1)
        self.assertEqual(C._parallel_word({}, s), "1")
        with Home() as home:
            events = []
            r = R.Runner(s, catalog=catalog(HW_NVIDIA), emit=events.append)
            r._extended_kv_caps = {"version": 1, "formats": ["kvarn4"]}
            cfg = Path(home.base) / "cfg.json"
            cfg.write_text(json.dumps(R.apply_choices(dict(self.base, parallel=4, tokenizer="tokenizer"), s)), encoding="utf-8")
            r.ensure_profile(cfg)
            self.assertEqual(profiles.load(r.profile)[0]["overrides"]["parallel"], 1)
            profiles.set_values(r.profile, ["parallel=4"])
            with self.assertRaisesRegex(R.LaunchError, "batch"):
                r.ensure_profile(cfg)
            r._extended_kv_caps["routes"] = [{"formats": ["kvarn4"], "batch": True}]
            r.ensure_profile(cfg)
            self.assertEqual(profiles.load(r.profile)[0]["overrides"]["parallel"], 4)
            self.assertIn("Main session plus 4 slots", events[-1].text)


class Notices(unittest.TestCase):
    def test_a_qwen4_flag_on_another_model_is_said(self):
        out = S.check_qwen4(S.LaunchSettings(family="qwen", ple="q8", effort="high"), vram_gb=24, ram_gb=64)
        self.assertEqual(len(out), 1)
        self.assertIn("--ple", out[0].text)
        self.assertIn("Qwen4-35B-A3B only", out[0].text)
        self.assertEqual(S.check_qwen4(S.LaunchSettings(family="qwen"), vram_gb=24, ram_gb=64), [])
        again = S.check_ling32(S.LaunchSettings(family=FAM, effort="high", thinking="on"), vram_gb=24, ram_gb=64)      # Ling's check says nothing about Qwen4's own thinking
        self.assertEqual(again, [])

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_a_fitting_pc_says_nothing(self):
        cards = [{"vendor": "nvidia", "arch": 89, "vram_gb": 24}]
        self.assertEqual(S.check_qwen4(S.LaunchSettings(family=FAM, model="Balanced", context=32768), vram_gb=23.9, ram_gb=128, vendor="nvidia", cards=cards), [])

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)
    def test_own_files_on_disk_are_not_a_download_the_disk_must_hold(self):
        """#8261: --model-path with every file there said "The download is 44.8 GB and the disk has 48.1 GB free" next to "Nothing to download"."""
        cards = [{"vendor": "nvidia", "arch": 89, "vram_gb": 24}]
        kw = dict(vram_gb=24, ram_gb=128, vendor="nvidia", cards=cards, disk_free_gb=48.1)
        disk = lambda out: [n.text for n in out if n.text.startswith("The download is")]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            adv = qwen4_fit.advise(24, 128, build="Balanced", ple="Q8", vision=True, mtp=True)
            for n in adv["files"]:
                (folder / n).write_bytes(b"x")
            mine = folder / "Qwen4-35B-A3B-Balanced.strata"
            s = S.LaunchSettings(family=FAM, model="Balanced", ple="q8", model_path=str(mine))
            self.assertEqual(disk(S.check_qwen4(s, **kw)), [])
            # the same files without --model-path are a download: the warning stays
            self.assertEqual(len(disk(S.check_qwen4(S.LaunchSettings(family=FAM, model="Balanced", ple="q8"), **kw))), 1)
            # only what is missing counts: no Vision shard beside the file, and 5 GB free is less than its 0.9 GB plus the margin
            (folder / "Qwen4-35B-A3B-Vision.strata").unlink()
            self.assertEqual(disk(S.check_qwen4(s, **dict(kw, disk_free_gb=5.5))), ["The download is 0.9 GB and the disk has 5.5 GB free; free some space first."])
            self.assertEqual(disk(S.check_qwen4(s, **kw)), [])

    def test_a_short_pc_and_a_too_big_build_are_warnings(self):
        out = S.check_qwen4(S.LaunchSettings(family=FAM, model="Ultra"), vram_gb=12, ram_gb=16, vendor="nvidia", cards=[{"vendor": "nvidia", "arch": 86, "vram_gb": 12}])
        self.assertTrue(all(n.level == "warn" for n in out))                                 # never an error; 0.2.26.1: no memory-plan or fit paragraph for a short PC
        self.assertFalse(any("memory" in n.text.lower() and "needs" in n.text.lower() for n in out))

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)          # the strata-q4-lite engine takes every optional flag: the older behaviour
    def test_the_engine_table_speaks_for_old_and_new_cards(self):
        old = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact"), vram_gb=16, ram_gb=64, vendor="nvidia", cards=[{"vendor": "nvidia", "arch": 70, "vram_gb": 16}])
        self.assertFalse(any("plain kernels" in n.text for n in old))                       # 0.2.26.1: no slower-kernels paragraph
        none = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact"), vram_gb=16, ram_gb=64, vendor="amd", cards=[{"vendor": "amd", "arch": "gfx1103", "vram_gb": 16}])
        self.assertTrue(any("not offered" in n.text for n in none))
        strix = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact"), vram_gb=96, ram_gb=32, unified=True, vendor="amd", cards=[{"vendor": "amd", "arch": "gfx1151", "vram_gb": 96}])
        self.assertEqual(strix, [])                                                         # Strix Halo (gfx1151) is tested and offered
        rdna = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact"), vram_gb=16, ram_gb=64, vendor="amd", cards=[{"vendor": "amd", "arch": "gfx1100", "vram_gb": 16}])
        self.assertEqual(rdna, [])                                                          # an RDNA 3 card has an engine build: nothing to warn about

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)
    def test_intel_sycl_engine_is_offered(self):
        out = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact"), vram_gb=16, ram_gb=64, vendor="intel", cards=[{"vendor": "intel", "vram_gb": 16}])
        self.assertEqual(out, [])

    @mock.patch.dict(F.LOOP_READY, ALL_READY)          # the engine supports Loop: the behaviour of the switch on
    def test_loop_says_what_it_costs_and_not_for_custom_files(self):
        on = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact", loop="on"), vram_gb=24, ram_gb=64, vendor="nvidia", cards=[{"vendor": "nvidia", "arch": 89, "vram_gb": 24}])
        self.assertTrue(any(n.text == F.LOOP_HELP for n in on))                            # "... It has no effect while Effort is Off."
        custom = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact", loop="on", model_path="C:/mine/my-quant.strata"), vram_gb=24, ram_gb=64, vendor="nvidia",
                               cards=[{"vendor": "nvidia", "arch": 89, "vram_gb": 24}])
        self.assertFalse(any(n.text == F.LOOP_HELP for n in custom))
        self.assertTrue(any("own Qwen4-35B-A3B builds only" in n.text for n in custom))


class GgufBuild(unittest.TestCase):
    """The fourth build, Unsloth's UD-Q4_K_XL GGUF: the same engine, two shards (shard 2 holds the PLE table), its own sidecar and picture reader files, never recommended."""
    G = F.GGUF_FILES

    @mock.patch.dict(F.LOOP_READY, ALL_READY)          # the engine supports Loop: the behaviour of the switch on
    def test_the_notices_name_the_build_and_ignore_ple(self):
        cards = [{"vendor": "nvidia", "arch": 89, "vram_gb": 24}]
        out = S.check_qwen4(S.LaunchSettings(family=FAM, model="UD-Q4_K_XL", ple="q8", loop="on"), vram_gb=24, ram_gb=64, vendor="nvidia", cards=cards)
        texts = [n.text for n in out]
        self.assertFalse(any("community-supported" in t for t in texts))                    # 0.2.26.1: no paragraph about the build
        self.assertTrue(any("--ple is not used" in t for t in texts))
        self.assertIn(F.LOOP_HELP, texts)
        short = S.check_qwen4(S.LaunchSettings(family=FAM, model="UD-Q4_K_XL"), vram_gb=12, ram_gb=16, vendor="nvidia", cards=[{"vendor": "nvidia", "arch": 89, "vram_gb": 12}])
        self.assertFalse(any("needs about" in n.text for n in short))                       # no fit paragraph
        self.assertFalse(any("needs about" in n.text for n in out))

    def test_adopt_writes_the_gguf_arguments(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            folder = td / "models" / FAM
            folder.mkdir(parents=True)
            for name in (F.GGUF_TRUNK_VIEW, self.G["shard2"][0], self.G["mmproj"][0]):
                (folder / name).write_bytes(b"x")
            (folder / F.GGUF_MTP_RT).mkdir()
            tok = td / "packs" / "qwen4-35b-a3b-ud-q4_k_xl" / "tokenizer"
            tok.mkdir(parents=True)
            (tok / "tokenizer.json").write_text("{}", encoding="utf-8")
            cfg, problems = adopt.plan(family=FAM, model="UD-Q4_K_XL", model_dir=folder, data_dir=td, src=td, context=32768, kv=None, model_name="qwen4-35b-a3b-ud-q4_k_xl",
                                       family_def={}, log=td / "x.log", backend="cuda", pack_name="qwen4-35b-a3b-ud-q4_k_xl")
            self.assertEqual(problems, [])
            self.assertEqual(cfg["exe"], "component:strata-q4-lite")                 # the GGUF build runs on the component's own program (`strata`): the reference is the plain one, byte for byte as before
            self.assertEqual(value(cfg["args"], "--native"), str(folder / F.GGUF_TRUNK_VIEW))
            self.assertEqual(value(cfg["args"], "--native-dense-gguf"), str(folder / F.GGUF_TRUNK_VIEW))
            self.assertEqual(value(cfg["args"], "--ple-gguf"), str(folder / self.G["shard2"][0]))
            self.assertNotIn("--vision", cfg["args"])            # pictures need the engine package's strata-vision: only setup writes the "vision" section
            self.assertEqual(value(cfg["args"], "--expert-profile"), str(folder / F.GGUF_PROFILE_FILE))
            self.assertEqual(value(cfg["args"], "--spec"), "2")
            self.assertEqual(cfg[F.MTP_CONFIG_KEY], str(folder / F.GGUF_MTP_RT))
            self.assertNotIn("--mtp", cfg["args"])
            (folder / F.GGUF_TRUNK_VIEW).unlink()
            cfg2, problems2 = adopt.plan(family=FAM, model="UD-Q4_K_XL", model_dir=folder, data_dir=td, src=td, context=32768, kv=None, model_name="m", family_def={}, log=td / "x.log",
                                         backend="cuda", pack_name="qwen4-35b-a3b-ud-q4_k_xl")
            self.assertIsNone(cfg2)
            self.assertIn(F.GGUF_TRUNK_VIEW, problems2[0])

    @mock.patch.dict(F.LOOP_READY, ALL_READY)          # the engine supports Loop: the behaviour of the switch on
    def test_the_plan_counts_the_shards_the_sidecar_and_the_reader(self):
        with tempfile.TemporaryDirectory() as td:
            cat = mock.Mock()
            cat.data_dir.return_value = td
            folder = Path(td) / "models" / FAM
            folder.mkdir(parents=True)
            cat.model_folder.return_value = folder
            cat.rows.return_value = []
            cat.installed_config.return_value = None
            st = modelstate.assess(cat, FAM, "UD-Q4_K_XL", vision="on", data_dir=td, rows=[], mtp="auto", use_installed=False)
            kinds = [p.kind for p in st.parts]
            self.assertEqual(kinds, ["weights", "mtp", "mmproj"])
            for name in (self.G["shard1"][0], self.G["shard2"][0], self.G["mmproj"][0]):
                (folder / name).write_bytes(b"x")
            (folder / F.GGUF_MTP_RT).mkdir()                                      # the drafter is the runtime built at install, not Unsloth's sidecar file
            (folder / F.GGUF_MTP_RT / "dense.bin").write_bytes(b"x")
            self.assertEqual(modelstate.assess(cat, FAM, "UD-Q4_K_XL", vision="on", data_dir=td, rows=[], mtp="auto", use_installed=False).parts, [])
            off = modelstate.assess(cat, FAM, "UD-Q4_K_XL", vision="off", data_dir=td, rows=[], mtp="off", use_installed=False, loop="on")
            self.assertEqual([p.kind for p in off.parts], ["loop"])

    def test_discovery_reads_the_gguf_footprint(self):
        from strata_control import discovery
        cfg = {"arch": "qwen4exp_q4_lite", "args": ["--native", "C:/m/trunk40.gguf", "--native-dense-gguf", "C:/m/trunk40.gguf", "--ple-gguf", "C:/m/shard2.gguf",
                                                    "--vision", "C:/m/mmproj-BF16.gguf", "--mtp", "C:/m/mtp-rt", "--spec", "4"]}
        fp = discovery.footprint(cfg)
        self.assertEqual([p.name for p in fp.weights], ["trunk40.gguf", "shard2.gguf"])
        self.assertEqual(fp.mmproj.name, "mmproj-BF16.gguf")
        self.assertIsNone(fp.mtp)                                                      # the rt folder is not a Flash-Next draft layer

    def test_the_three_strata_builds_are_unchanged(self):
        self.assertEqual(F.BUILDS, ("Compact", "Balanced", "Ultra"))
        self.assertEqual(qwen4_fit.ORDER, ("Compact", "Balanced", "Ultra"))
        self.assertNotEqual(qwen4_fit.recommend(32, 128)["build"], "UD-Q4_K_XL")        # never recommended


class Quants(unittest.TestCase):
    """The three Unsloth GGUF quants (UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS) in `strata launch`: one flow, and the TUI offers the same Loop (2 steps) and 512K / 1M context as the app's table for the
    .strata builds AND the GGUF builds (the app's side is app/host/tests/qwen4-family.test.mjs)."""
    ALL = ("Compact", "Balanced", "Ultra") + F.GGUF_BUILDS
    CARD = [{"vendor": "nvidia", "arch": 89, "vram_gb": 24}]

    def test_the_model_list_and_the_context_menu_reach_512k_and_1m_for_every_build(self):
        from strata_cli.launch.catalog import Catalog
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {F.SHOW_ENV: "1"}):
            cat = Catalog(src=Path(__file__).resolve().parents[2], root=Path(d))
            for b in self.ALL:
                menu = cat.contexts_for(FAM, b)
                self.assertIn(524288, menu, b)                                              # 512K
                self.assertEqual(menu, qwen4_fit.contexts_for(b), b)                              # one maximum per source: 1M for the GGUF builds, 512K for the .strata builds
                self.assertEqual(1048576 in menu, b in F.GGUF_BUILDS, b)                    # 1M for the GGUF builds; the .strata tiers stop at 512K with the released engines (qwen4_family.ENGINE_FEATURE_MIN)
                self.assertEqual(cat.model_name_of(FAM, b), "qwen4-35b-a3b-" + b.lower())
                self.assertEqual(cat.model_folder(Path(d), FAM, b), Path(d) / "models" / FAM)   # one folder for every build: the shared shard 2 and picture reader are found
            self.assertEqual(S.context_label(524288), "512K")
            self.assertEqual(S.context_label(1048576), "1M")

    def test_every_build_offers_loop_two_steps_on_cuda_and_says_the_same_line(self):
        for b in self.ALL:
            for backend_vendor in ("nvidia", "apple"):
                out = S.check_qwen4(S.LaunchSettings(family=FAM, model=b, loop="on", context=1048576), vram_gb=48, ram_gb=128, vendor=backend_vendor, unified=backend_vendor == "apple",
                                    cards=[{"vendor": backend_vendor, "arch": 89, "vram_gb": 48}])
                texts = [n.text for n in out]
                self.assertIn(F.LOOP_HELP, texts, (b, backend_vendor))                       # Loop (2 steps) is offered, not "coming soon"
                self.assertFalse(any("coming" in t.lower() and "Loop" in t for t in texts), (b, backend_vendor, texts))
                self.assertTrue(F.loop_ready(b, "metal" if backend_vendor == "apple" else "cuda"), b)
            self.assertFalse(any(n.level == "error" for n in out), b)

    def setUp(self):
        patcher = mock.patch.dict(F.FILES, {n: (1, sha) for n, (_s, sha) in F.FILES.items()})          # the fixtures are one byte: the real pins would not match them
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_launch_writes_the_context_and_loop_for_every_quant_at_1m(self):
        for b in F.GGUF_BUILDS:
            with self.subTest(build=b), tempfile.TemporaryDirectory() as td:
                td = Path(td)
                trunk = td / F.gguf_trunk_view(b)
                for name in (trunk.name, F.LOOP_FILE, F.gguf_files(b)["shard2"][0]):
                    (td / name).write_bytes(b"x")
                base = {**BASE, "model_name": F.model_key(b), "args": ["--native", str(trunk), "--native-dense-gguf", str(trunk), "--ple-gguf", str(td / F.gguf_files(b)["shard2"][0]), "--kv", "int8",
                                                                      "--max-context", "131072", "--spec", "2"]}
                for ctx in (524288, 1048576):
                    chosen = S.LaunchSettings(family=FAM, model=b, port=8123, context=ctx, loop="on")
                    args = R.apply_choices(base, chosen)["args"]                                  # the engine command of this launch
                    self.assertEqual(value(args, "--max-context"), str(ctx), b)
                    self.assertEqual(value(args, "--kv"), "int8", b)
                    self.assertNotIn("--max-ctx", args)
                    cfg = R.derive_config(base, chosen, bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
                    self.assertEqual(cfg[F.LOOP_CONFIG_KEY], str(td / F.LOOP_FILE), b)         # Loop on: the key (serve writes --loop-adapter F --loop-passes 2 --loop-coda universal)
                self.assertEqual(F.loop_engine_args(td / F.LOOP_FILE, b), ["--loop-adapter", str(td / F.LOOP_FILE), "--loop-passes", "2", "--loop-coda", "universal"])
                off = R.derive_config(base, S.LaunchSettings(family=FAM, model=b, port=8123, context=1048576, loop="off"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
                self.assertNotIn(F.LOOP_CONFIG_KEY, off)                                    # off by default, off when asked

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)
    def test_launch_writes_the_context_and_loop_for_the_strata_builds_at_1m(self):
        for b in F.BUILDS:
            with self.subTest(build=b), tempfile.TemporaryDirectory() as td:
                td = Path(td)
                model = td / f"Qwen4-35B-A3B-{b}.strata"
                for name in (model.name, F.LOOP_FILE):
                    (td / name).write_bytes(b"x")
                base = {**BASE, "model_name": F.model_key(b), "args": ["--native", str(model), "--ctx", "32768"]}
                for ctx in (524288, 1048576):                   # one maximum per source: the .strata tiers stop at 512K with the released engines (qwen4_fit.max_context_for)
                    chosen = S.LaunchSettings(family=FAM, model=b, port=8123, context=ctx, loop="on")
                    self.assertEqual(value(R.apply_choices(base, chosen)["args"], "--max-ctx"), str(min(ctx, qwen4_fit.max_context_for(b))), b)
                    cfg = R.derive_config(base, chosen, bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
                    self.assertEqual(cfg[F.LOOP_CONFIG_KEY], str(td / F.LOOP_FILE), b)

    def test_adopt_finds_each_quant_by_its_own_trunk_view_and_the_shared_shard_2(self):
        for b in F.GGUF_BUILDS:
            with self.subTest(build=b), tempfile.TemporaryDirectory() as td:
                td = Path(td)
                folder = td / "models" / FAM
                folder.mkdir(parents=True)
                for name in (F.gguf_trunk_view(b), F.gguf_files(b)["shard2"][0], F.GGUF_FILES["mmproj"][0]):
                    (folder / name).write_bytes(b"x")
                (folder / F.GGUF_MTP_RT).mkdir()
                tag = F.model_key(b)
                tok = td / "packs" / tag / "tokenizer"
                tok.mkdir(parents=True)
                (tok / "tokenizer.json").write_text("{}", encoding="utf-8")
                cfg, problems = adopt.plan(family=FAM, model=b, model_dir=folder, data_dir=td, src=td, context=1048576, kv=None, model_name=tag, family_def={}, log=td / "x.log", backend="cuda",
                                           pack_name=tag)
                self.assertEqual(problems, [], b)
                self.assertEqual(value(cfg["args"], "--native"), str(folder / F.gguf_trunk_view(b)))
                self.assertEqual(value(cfg["args"], "--ple-gguf"), str(folder / F.gguf_files(b)["shard2"][0]))
                self.assertEqual(value(cfg["args"], "--max-context"), "1048576")
                self.assertEqual(cfg["model_name"], tag)
                self.assertEqual(cfg["exe"], "component:strata-q4-lite")
                self.assertEqual(F.build_of_model_name(cfg["model_name"]), b)
                (folder / F.gguf_trunk_view(b)).unlink()
                cfg2, problems2 = adopt.plan(family=FAM, model=b, model_dir=folder, data_dir=td, src=td, context=32768, kv=None, model_name=tag, family_def={}, log=td / "x.log", backend="cuda",
                                             pack_name=tag)
                self.assertIsNone(cfg2)
                self.assertIn(F.gguf_trunk_view(b), problems2[0])

    def test_the_notices_name_the_quant_and_size_the_memory_per_quant(self):
        for b in F.GGUF_BUILDS:
            out = S.check_qwen4(S.LaunchSettings(family=FAM, model=b, ple="q8"), vram_gb=24, ram_gb=64, vendor="nvidia", cards=self.CARD)
            texts = [n.text for n in out]
            self.assertFalse(any("community-supported" in t for t in texts), (b, texts))
            self.assertTrue(any("--ple is not used" in t and (b in t or F.gguf_title(b) in t) for t in texts), b)          # the notice names the build by its title (SC117's abliterated builds are titled "... uncensored (SC117 GGUF)")
            short = S.check_qwen4(S.LaunchSettings(family=FAM, model=b), vram_gb=8, ram_gb=16, vendor="nvidia", cards=[{"vendor": "nvidia", "arch": 89, "vram_gb": 8}])
            self.assertFalse(any("needs about" in n.text for n in short), b)                              # no fit paragraph; never an error
            self.assertTrue(all(n.level == "warn" for n in short), b)
        small = S.check_qwen4(S.LaunchSettings(family=FAM, model="UD-IQ3_XXS", context=131072), vram_gb=12, ram_gb=64, vendor="nvidia", cards=[{"vendor": "nvidia", "arch": 89, "vram_gb": 12}])
        self.assertFalse(any("needs about" in n.text for n in small))                                    # 12 GB with 64 GB of RAM: the smallest quant fits the memory plan

    def test_the_modelstate_counts_each_quants_own_shard_1(self):
        for b in F.GGUF_BUILDS:
            with self.subTest(build=b), tempfile.TemporaryDirectory() as td:
                cat = mock.Mock()
                cat.data_dir.return_value = td
                folder = Path(td) / "models" / FAM
                folder.mkdir(parents=True)
                cat.model_folder.return_value = folder
                cat.rows.return_value = []
                cat.installed_config.return_value = None
                st = modelstate.assess(cat, FAM, b, vision="on", data_dir=td, rows=[], mtp="auto", use_installed=False)
                self.assertEqual([p.kind for p in st.parts], ["weights", "mmproj"] if F.gguf_mtp_in_file(b) else ["weights", "mtp", "mmproj"], b)      # a draft layer in the file: nothing to download
                (folder / F.gguf_files(b)["shard2"][0]).write_bytes(b"x")                              # a shard 2 alone does not complete this quant
                (folder / F.GGUF_FILES["mmproj"][0]).write_bytes(b"x")
                self.assertIn("weights", [p.kind for p in modelstate.assess(cat, FAM, b, vision="on", data_dir=td, rows=[], mtp="off", use_installed=False).parts], b)
                (folder / F.gguf_files(b)["shard1"][0]).write_bytes(b"x")
                self.assertNotIn("weights", [p.kind for p in modelstate.assess(cat, FAM, b, vision="on", data_dir=td, rows=[], mtp="off", use_installed=False).parts], b)


class ControlHooks(unittest.TestCase):
    def test_a_qwen4_file_is_named_by_its_manifest_words_or_its_name(self):
        from strata_control import strata_manifest as M
        self.assertEqual(M.family_of_manifest({"model_type": "qwen4_moe"}), FAM)
        self.assertEqual(M.family_of_manifest({"config": {"model_type": "qwen4_moe"}}), FAM)
        self.assertEqual(M.family_from_hints("Qwen4-35B-A3B-Ultra.strata", 28_078_309_376), FAM)
        self.assertEqual(M.family_from_hints("Qwen4-35B-A3B-Compact.strata", 11_489_329_152), FAM)        # 11 GB would be read as Inkling by its size alone
        self.assertIsNone(M.family_of_manifest({"model_type": "qwen4exp"}))                                # Flash-Next's own GGUF architecture is not a .strata family
        self.assertEqual(M.family_from_hints("Ling-3.2-Air-SQ-96.strata", 86_845_456_384), "ling-3.2-air")
        self.assertEqual(M.family_from_hints("Inkling-2-Mini-SQ-20.strata", 20 * 10 ** 9), "inkling-2-mini")

    def test_the_import_planner_knows_the_family(self):
        from strata_control import custom_models, models
        self.assertEqual(custom_models.FAMILY_TAGS[FAM], "qwen4-35b-a3b-")
        self.assertEqual(custom_models.DISPLAY_FAMILY[FAM], "Qwen4-35B-A3B")
        self.assertIn(FAM, custom_models.SUPPORTED_FAMILIES)
        self.assertEqual(models._strata_build_for(FAM, 22_636_199_936, "mystery.strata"), "Balanced")
        self.assertEqual(models._strata_build_for(FAM, 0, "Qwen4-35B-A3B-Ultra.strata"), "Ultra")
        self.assertTrue(models._official_strata(FAM, "Qwen4-35B-A3B-Compact.strata", 11_489_329_152))
        self.assertFalse(models._official_strata(FAM, "Qwen4-35B-A3B-Compact.strata", 11_489_329_153))

    def test_a_folder_with_a_build_and_the_sidecar_is_one_model(self):
        from strata_control import models
        with tempfile.TemporaryDirectory() as td:
            for name in ("Qwen4-35B-A3B-Compact.strata", F.MTP_FILE, F.VISION_FILE):
                (Path(td) / name).write_bytes(b"x")
            shards, visions = models._list_strata(Path(td))
            self.assertEqual([p.name for p in shards], ["Qwen4-35B-A3B-Compact.strata"])
            self.assertEqual(visions, [F.VISION_FILE])

    def test_discovery_counts_the_ple_table_as_a_weight(self):
        from strata_control import discovery
        fp = discovery.footprint(BASE)
        self.assertEqual([p.name for p in fp.weights], ["Qwen4-35B-A3B-Compact.strata", "Qwen4-35B-A3B-PLE-Q4.gguf"])
        self.assertEqual(fp.mmproj.name, F.VISION_FILE)
        ling = discovery.footprint({"arch": "ling32", "args": ["--model", "C:/m/Ling-3.2-Air-SQ-96.strata"]})
        self.assertEqual([p.name for p in ling.weights], ["Ling-3.2-Air-SQ-96.strata"])

    def test_the_picture_step_finds_the_family(self):
        from strata_control import pictures
        self.assertEqual(pictures.family_of(BASE, None), FAM)
        self.assertEqual(pictures.family_of({"exe": "component:strata-q4-lite"}, None), FAM)
        self.assertEqual(pictures.family_of({"model_name": "qwen4-35b-a3b-ultra"}, None), FAM)
        self.assertEqual(pictures.family_of({}, None, FAM), FAM)
        self.assertEqual(pictures.family_of({"arch": "ling32"}, None), "ling-3.2-air")

    def test_the_vision_file_and_the_download_plan(self):
        self.assertEqual(modelstate.mmproj_name(mock.Mock(), FAM), F.VISION_FILE)
        self.assertEqual(modelstate.drafting_for_family("dflash2", FAM), None)
        self.assertEqual(modelstate.drafting_for_family("off", FAM), "off")

    @mock.patch.dict(F.LOOP_READY, ALL_READY)          # the engine supports Loop: the behaviour of the switch on
    def test_the_plan_counts_loop_only_when_it_is_on(self):
        with tempfile.TemporaryDirectory() as td:
            cat = mock.Mock()
            cat.data_dir.return_value = td
            cat.model_folder.return_value = Path(td) / "models" / FAM
            cat.rows.return_value = []
            (Path(td) / "models" / FAM).mkdir(parents=True)
            cat.installed_config.return_value = None
            plain = modelstate.assess(cat, FAM, "Compact", vision="off", data_dir=td, rows=[], mtp="off", use_installed=False)
            with_loop = modelstate.assess(cat, FAM, "Compact", vision="off", data_dir=td, rows=[], mtp="off", use_installed=False, loop="on")
            self.assertAlmostEqual(with_loop.remaining_gb - plain.remaining_gb, F.size_of(F.LOOP_FILE) / 1e9, places=6)
            ple8 = modelstate.assess(cat, FAM, "Compact", vision="off", data_dir=td, rows=[], mtp="off", use_installed=False, ple="q8")
            self.assertAlmostEqual(ple8.remaining_gb - plain.remaining_gb, (F.size_of(F.PLE_FILES["Q8"]) - F.size_of(F.PLE_FILES["Q4"])) / 1e9, places=6)


class Unchanged(unittest.TestCase):
    """Ling, Inkling, Hy4 and the Qwen families behave as before: nothing they read changed."""

    def test_ling_config_has_no_qwen4_keys_and_keeps_its_thinking(self):
        base = {"exe": "component:strata-ling32", "arch": "ling32", "model_name": "ling-3.2-air-sq-96", "port": 8095, "drafting": "off", "thinking": "off",
                "args": ["--model", "C:/m/Ling-3.2-Air-SQ-96.strata", "--ctx", "32768"]}
        cfg = R.derive_config(base, S.LaunchSettings(family="ling-3.2-air", thinking="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
        self.assertEqual(cfg["thinking"], "on")
        for key in (F.EFFORT_CONFIG_KEY, F.LOOP_CONFIG_KEY, F.MTP_CONFIG_KEY):
            self.assertNotIn(key, cfg)

    def test_flash_next_still_gets_its_prompt_cache_spread(self):
        base = {"exe": "component:strata-engine", "model_name": "qwen3.8-flash-next", "port": 8095, "args": ["--gguf", "x.gguf"]}
        cfg = R.derive_config(base, S.LaunchSettings(family="qwen"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
        self.assertIn("--prompt-cache-spread", cfg["args"])

    def test_the_other_families_still_say_their_own_things(self):
        self.assertEqual(runner_for("ling-3.2-air").model_shape(), "ling32")
        self.assertEqual(runner_for("inkling-2-mini").model_shape(), "inkling2")
        self.assertEqual(runner_for("hy4-flash").model_shape(), "hy4")
        self.assertIn("ling-3.2-air", adopt.FAMILIES)
        self.assertEqual(S.max_parallel("qwen", "nvidia"), 16)
        self.assertEqual(S.max_parallel("ling-3.2-air"), 1)


class LoopComing(unittest.TestCase):
    """Loop (2 steps) is shown as coming until qwen4_family.LOOP_READY says the engine supports it for the model's source (strata | gguf) and the backend (cuda | hip | metal)."""

    GGUF_CUDA = {(s, b): (s, b) == ("gguf", "cuda") for s in ("strata", "gguf") for b in ("cuda", "hip", "metal")}   # the whole table, only gguf/cuda ready

    def test_every_combination_but_gguf_hip_is_ready_in_this_release(self):
        self.assertEqual(set(F.LOOP_READY), {(s, b) for s in ("strata", "gguf") for b in ("cuda", "hip", "metal")})
        self.assertEqual({k for k, v in F.LOOP_READY.items() if v}, {("gguf", "cuda"), ("gguf", "metal"), ("strata", "cuda"), ("strata", "hip"), ("strata", "metal")})
        for build in F.ALL_BUILDS:
            for be in (None, "cuda", "hip", "metal"):
                want = (F.loop_source(build) == "gguf" and be in (None, "cuda", "metal")) or (F.loop_source(build) == "strata" and be in (None, "cuda", "hip", "metal"))    # no backend means cuda
                self.assertEqual(F.loop_ready(build, be), want, (build, be))
        self.assertEqual((F.loop_source("UD-Q4_K_XL"), F.loop_source("Compact"), F.loop_source("Ultra")), ("gguf", "strata", "strata"))
        self.assertFalse(F.loop_ready("Nope", "cuda"))
        self.assertFalse(F.loop_ready("Compact", "sycl"))                   # Intel Arc: the tiers run on the main strata now (one engine, owner 2026-12-14), which has no Loop row for sycl (STRATA_SYCL_READY["loop"] is only for a saved config that still names the q4-lite port)
        self.assertFalse(F.loop_ready("UD-Q4_K_XL", "sycl"))
        self.assertIn("coming", F.LOOP_COMING_NOTE)
        self.assertIn("coming soon", F.LOOP_COMING_LABEL.lower())

    def test_only_the_patched_combination_is_ready(self):
        with mock.patch.dict(F.LOOP_READY, self.GGUF_CUDA):
            self.assertTrue(F.loop_ready("UD-Q4_K_XL"))                      # no backend means cuda
            self.assertTrue(F.loop_ready("UD-Q4_K_XL", "cuda"))
            for build in ("Compact", "Balanced", "Ultra"):
                self.assertTrue(F.loop_ready(build, "cuda"), build)             # a tier on NVIDIA runs on the main strata (one engine, owner 2026-12-14): it follows the gguf/cuda row
                self.assertFalse(F.loop_ready(build, "hip"), build)             # AMD keeps the standalone host: the strata/hip row
            for be in ("hip", "metal"):
                self.assertFalse(F.loop_ready("UD-Q4_K_XL", be), be)

    def test_the_note_names_the_combination_when_it_is_known(self):
        self.assertIn("UD-Q4_K_XL on an NVIDIA card", F.loop_coming_note("UD-Q4_K_XL", "cuda"))
        self.assertIn("Compact on an AMD card", F.loop_coming_note("Compact", "hip"))
        self.assertEqual(F.loop_coming_note(), F.LOOP_COMING_NOTE)

    def test_launch_keeps_the_choice_and_says_coming_for_the_model_and_the_card(self):
        ap = argparse.ArgumentParser()
        C.add_parsers(ap.add_subparsers(dest="cmd"))
        a = ap.parse_args(["launch", "--family", FAM, "--loop", "on"])
        s, notes = C.settings_from_args(a)
        self.assertEqual(s.loop, "on")                                       # whether it counts is decided per build and backend (check_qwen4, derive_config)
        cards = [{"vendor": "nvidia", "arch": 89, "vram_gb": 24}]
        amd_cards = [{"vendor": "amd", "arch": "gfx1100", "vram_gb": 24}]
        out = S.check_qwen4(S.LaunchSettings(family=FAM, model="UD-Q4_K_XL", loop="on"), vram_gb=24, ram_gb=64, vendor="amd", cards=amd_cards)
        self.assertTrue(any(n.text == F.loop_coming_note("UD-Q4_K_XL", "hip") for n in out), "UD-Q4_K_XL on AMD")      # the GGUF build on HIP: Loop is not ready (the qwen4exp engine has it on CUDA and Metal)
        compact_amd = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact", loop="on"), vram_gb=24, ram_gb=64, vendor="amd", cards=amd_cards)
        self.assertTrue(any(n.text == F.LOOP_HELP for n in compact_amd), "Compact on AMD: the standalone host takes the Loop (INT #55)")
        self.assertFalse(any(n.text == F.LOOP_HELP for n in out))
        strata = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact", loop="on"), vram_gb=24, ram_gb=64, vendor="nvidia", cards=cards)
        self.assertTrue(any(n.text == F.LOOP_HELP for n in strata), "Compact on CUDA: the standalone host takes the Loop (INT #48)")
        ready = S.check_qwen4(S.LaunchSettings(family=FAM, model="UD-Q4_K_XL", loop="on"), vram_gb=24, ram_gb=64, vendor="nvidia", cards=cards)
        self.assertTrue(any(n.text == F.LOOP_HELP for n in ready), "UD-Q4_K_XL on CUDA is ready in this release")
        self.assertFalse(any(n.text == F.loop_coming_note("UD-Q4_K_XL", "cuda") for n in ready))
        with mock.patch.dict(F.LOOP_READY, self.GGUF_CUDA):
            gguf = S.check_qwen4(S.LaunchSettings(family=FAM, model="UD-Q4_K_XL", loop="on"), vram_gb=24, ram_gb=64, vendor="nvidia", cards=cards)
            self.assertTrue(any(n.text == F.LOOP_HELP for n in gguf))        # ready here: the help line, not "coming"
            compact = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact", loop="on"), vram_gb=24, ram_gb=64, vendor="nvidia", cards=cards)
            self.assertTrue(any(n.text == F.LOOP_HELP for n in compact))          # a tier on NVIDIA follows the gguf/cuda row (main route)
            compact_amd_patched = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact", loop="on"), vram_gb=24, ram_gb=64, vendor="amd", cards=[{"vendor": "amd", "arch": "gfx1100", "vram_gb": 24}])
            self.assertTrue(any(n.text == F.loop_coming_note("Compact", "hip") for n in compact_amd_patched))
            amd = S.check_qwen4(S.LaunchSettings(family=FAM, model="UD-Q4_K_XL", loop="on"), vram_gb=24, ram_gb=64, vendor="amd", cards=[{"vendor": "amd", "arch": "gfx1100", "vram_gb": 24}])
            self.assertTrue(any(n.text == F.loop_coming_note("UD-Q4_K_XL", "hip") for n in amd))

    def test_an_old_configs_loop_key_and_flags_are_stripped_and_nothing_is_downloaded(self):
        flags = ["--loop-adapter", "C:/m/Loop.safetensors", "--loop-passes", "2", "--loop-coda", "universal", "--loop-direct-t1"]
        saved = {"exe": "component:strata-q4-lite/strata-q4-lite", "backend": "hip", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact", F.LOOP_CONFIG_KEY: "C:/m/Loop.safetensors", "args": ["--native", "C:/m/Q.strata", *flags]}          # AMD: the only backend whose tiers still run on the standalone host (owner 2026-12-14)
        for word in (None, "on"):
            with mock.patch.dict(F.LOOP_READY, self.GGUF_CUDA):                  # the .strata builds "coming" (the table as before #48): an old config's key and flags go
                cfg = R.derive_config(saved, S.LaunchSettings(family=FAM, loop=word), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
            self.assertNotIn(F.LOOP_CONFIG_KEY, cfg)
            for flag in F.ENGINE_LOOP_FLAGS:
                self.assertNotIn(flag, cfg["args"])
        gguf = {**saved, "exe": "component:strata-q4-lite", "backend": "cuda", "model_name": "qwen4-35b-a3b-ud-q4_k_xl"}
        with mock.patch.dict(F.LOOP_READY, self.GGUF_CUDA):
            kept = R.derive_config(gguf, S.LaunchSettings(family=FAM, loop="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
            self.assertIn(F.LOOP_CONFIG_KEY, kept)                           # UD-Q4_K_XL on CUDA: ready, kept
            self.assertIn("--loop-adapter", kept["args"])
            for cfg in (R.derive_config(saved, S.LaunchSettings(family=FAM, loop="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log"),          # Compact on CUDA (not ready in this patched table)
                        R.derive_config({**gguf, "backend": "hip"}, S.LaunchSettings(family=FAM, loop="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log"),     # UD-Q4_K_XL on AMD
                        R.derive_config({**gguf, "backend": "metal"}, S.LaunchSettings(family=FAM, loop="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")):  # on a Mac
                self.assertNotIn(F.LOOP_CONFIG_KEY, cfg)
                self.assertNotIn("--loop-adapter", cfg["args"])


class StrataFlagsComing(unittest.TestCase):
    """A .strata build while the engine takes no --mtp, --vision or --loop: the launcher writes no key and no flag for them, and says so."""

    def setUp(self):
        self.base = {"exe": "component:strata-q4-lite/strata-q4-lite", "backend": "hip", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact", "port": 8080, "drafting": "off", "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--max-ctx", "32768"]}

    def test_no_sidecar_key_and_no_vision_flag(self):
        with_keys = {**self.base, F.MTP_CONFIG_KEY: "C:/m/M.strata", F.MTP_MODE_KEY: "auto", "args": [*self.base["args"], "--vision", "C:/m/V.strata", "--mtp", "C:/m/M.strata"]}
        cfg = R.derive_config(with_keys, S.LaunchSettings(family=FAM, mtp="on", vision="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
        self.assertEqual(cfg[F.MTP_CONFIG_KEY], "C:/m/M.strata")                  # the draft layer is ready on the standalone host: the key stays
        self.assertNotIn("--vision", cfg["args"])                                 # pictures are not
        with mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"mtp": False}):
            old = R.derive_config(with_keys, S.LaunchSettings(family=FAM, mtp="on", vision="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
        for key in (F.MTP_CONFIG_KEY, F.MTP_MODE_KEY):
            self.assertNotIn(key, old)                                            # an engine without it: no key
        with mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY):
            kept = R.derive_config({**with_keys, F.MTP_CONFIG_KEY: "C:/m/M.strata"}, S.LaunchSettings(family=FAM, mtp="on", vision="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
        self.assertEqual(kept[F.MTP_CONFIG_KEY], "C:/m/M.strata")
        self.assertIn("--vision", kept["args"])

    def test_the_notices_say_it_is_coming(self):
        cards = [{"vendor": "amd", "arch": "gfx1100", "vram_gb": 24}]          # AMD: the only backend whose tiers run on the standalone host (owner 2026-12-14)
        out = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact"), vram_gb=24, ram_gb=64, vendor="amd", cards=cards)
        note = F.coming_note("Compact", "hip")
        self.assertIn("picture reading", note)
        self.assertNotIn("draft layer", note)                                               # the draft layer is ready: only pictures are coming
        self.assertFalse(any(n.text == note for n in out))                                   # 0.2.26.1: not said in the launcher (the model starts, pictures off)
        gguf = S.check_qwen4(S.LaunchSettings(family=FAM, model="UD-Q4_K_XL"), vram_gb=24, ram_gb=64, vendor="amd", cards=cards)
        self.assertFalse(any(n.text in (note, F.STRATA_COMING_NOTE) for n in gguf))        # the GGUF build is unchanged
        with mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY):
            ready = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact"), vram_gb=24, ram_gb=64, vendor="amd", cards=cards)
        self.assertFalse(any(n.text in (note, F.STRATA_COMING_NOTE) for n in ready))


if __name__ == "__main__":
    unittest.main()
