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

    def test_explicit_mtp_prepares_an_installed_main_tier_without_a_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "models" / FAM
            paths = F.main_paths(folder, "Compact")
            paths["pack"].mkdir(parents=True)
            paths["gguf"].touch()
            config = Path(tmp) / "compact.json"
            base = {**BASE, "args": ["--native", str(paths["gguf"]), "--pack", str(paths["pack"]), "--kv-grow"],
                    "backend": "cuda"}
            config.write_text(json.dumps(base), encoding="utf-8")
            with mock.patch.object(R.Runner, "catalog", create=True) as cat:
                cat.installed_config.return_value = config
                cat.resolve.side_effect = lambda model, family: (family, model)
                for choices in ({"mtp": "on"}, {"drafting": "mtp"}):
                    with self.subTest(**choices):
                        r = runner_for(FAM, model="Compact", vision="off", **choices)
                        r.feed = None
                        r.move_data = False
                        r.existing_data_dir = lambda: None
                        r.installed_card_args = lambda: []
                        self.assertTrue(r.layer_back(config))
                        with mock.patch.object(R.Runner, "intel_chosen", return_value=False):
                            self.assertEqual(value(r.setup_args(), "--mtp"), "on")
                self.assertFalse(runner_for(FAM, model="Compact", mtp="auto").layer_back(config))
                self.assertFalse(runner_for(FAM, model="Compact", mtp="off", drafting="mtp").layer_back(config))
                cat.rows.return_value = []
                plan = modelstate.assess(cat, FAM, "Compact", config=config, mtp="on")
                self.assertEqual([(part.kind, part.gb) for part in plan.parts],
                                 [("mtp", F.size_of(F.MTP_FILE) / 1e9)])
                raw = paths["dir"] / F.MTP_FILE
                raw.touch()
                with raw.open("r+b") as f:
                    f.truncate(F.size_of(F.MTP_FILE))
                self.assertEqual(modelstate.assess(cat, FAM, "Compact", config=config, mtp="on").parts, [])
                config.write_text(json.dumps({**base, F.MTP_CONFIG_KEY: str(raw)}), encoding="utf-8")
                self.assertTrue(runner_for(FAM, model="Compact", mtp="on").layer_back(config))
                with mock.patch.object(F, "find_mtp", return_value=raw):
                    self.assertNotIn(F.MTP_CONFIG_KEY, derive(base, mtp="on"))
                runtime = paths["mtp_rt"]
                runtime.mkdir(parents=True)
                for name in ("dense.bin", "dense.txt", "experts.txt"):
                    (runtime / name).touch()
                config.write_text(json.dumps({**base, F.MTP_CONFIG_KEY: str(runtime)}), encoding="utf-8")
                self.assertFalse(runner_for(FAM, model="Compact", mtp="on").layer_back(config))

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
    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)
    def test_renamed_native_model_uses_its_custom_tier_for_vision(self):
        args = ["--model", "C:/m/My-Balanced.strata", "--vision", "C:/m/Qwen4-35B-A3B-Vision.strata"]
        base = {**BASE, "model_name": "qwen4-35b-a3b-custom-my-balanced", "args": args, "backend": "cuda",
                "custom": True, "base_family": FAM, "base_model": "Balanced"}
        self.assertEqual(value(derive(base, vision="cpu")["args"], "--vision"), args[-1])
        self.assertNotIn("--vision", derive(base, vision="off")["args"])
        for metadata in ({"custom": False}, {"base_model": "unknown"}, {"base_family": "ling-3.2-air"}, {"backend": "sycl"}):
            with self.subTest(metadata=metadata), mock.patch.dict(F.STRATA_SYCL_READY, {"vision": False}), \
                    mock.patch.object(F, "main_route_reads_pictures", return_value=False):
                self.assertNotIn("--vision", derive({**base, **metadata}, vision="cpu")["args"])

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

    def test_vision_off_keeps_the_server_from_restoring_the_reader(self):
        from serve import server

        with tempfile.TemporaryDirectory() as folder:
            paths = F.main_paths(Path(folder), "Compact")
            paths["vision_dir"].mkdir(parents=True)
            paths["mmproj"].touch()
            base = {**BASE, "backend": "cuda",
                    "args": F.main_engine_args(paths, "ple.gguf", vision=True, build="Compact", backend="cuda"),
                    "vision": F.main_vision_section("strata-vision", paths, 1024)}
            for choice in ("off", "no", "on", "cpu", "gpu", None):
                with self.subTest(vision=choice):
                    enabled = choice not in ("off", "no")
                    cfg = derive(base, vision=choice)
                    self.assertEqual("--vision" in cfg["args"], enabled)
                    args = server.engine_args(cfg, announce=False)
                    self.assertEqual("--vision" in args, enabled)
                    self.assertEqual("vision" in cfg, enabled)
                    if not enabled:
                        self.assertNotIn("--vram-reserve-mib", args)

    def test_vision_off_overrides_saved_arguments(self):
        from strata_control import arg_layers

        base = {**BASE, "args": ["--native", "model.gguf"], "user_args": ["--prefill", "512"]}
        saved = derive({**base, "user_args": ["--vision", *base["user_args"]]}, vision="off")
        prev = {"args": list(base["args"])}
        arg_layers.stamp(prev)
        prev["args"].extend(["--vision", "Vision.strata"])
        settings = S.LaunchSettings(family=FAM, port=8123, vision="off")
        edited = R.derive_config(base, settings, bool_flags=tune_knobs.BOOL_FLAGS, prev=prev)
        for source, cfg in (("installed", saved), ("previous", edited)):
            with self.subTest(source=source):
                self.assertNotIn("--vision", cfg["args"])
                self.assertNotIn("Vision.strata", cfg["args"])
                self.assertEqual(value(cfg["args"], "--prefill"), "512")
                self.assertEqual(cfg["user_args"], ["--prefill", "512"])

    def test_apply_choices_uses_ctx_and_the_vision_flag(self):
        cfg = R.apply_choices(BASE, S.LaunchSettings(family=FAM, context=65536, vision="off"))
        self.assertEqual(value(cfg["args"], "--max-context"), "65536")              # 0.2.34: every Qwen4 build runs on the main engine, which takes --max-context and exits 2 on --max-ctx (QA0234 GHV-N-9766)
        self.assertEqual(value(cfg["args"], "--kv"), "int8")                         # the engine's own default is fp16: int8 is passed on both engines
        self.assertNotIn("--vision", cfg["args"])
        self.assertNotIn("--max-ctx", cfg["args"])

    def test_other_families_ignore_the_qwen4_choices(self):
        base = {"exe": "component:strata-hy4", "arch": "hy4flash", "model_name": "hy4-flash-sq-64", "port": 8095, "drafting": "off", "args": ["--native", "a.strata"]}
        cfg = R.derive_config(base, S.LaunchSettings(family="hy4-flash", effort="high", loop="on", ple="q8"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
        for key in (F.EFFORT_CONFIG_KEY, F.LOOP_CONFIG_KEY, F.MTP_CONFIG_KEY):
            self.assertNotIn(key, cfg)
        self.assertEqual(cfg["args"], ["--native", "a.strata"])

    def test_written_config_keeps_custom_gguf_vision_unless_disabled(self):
        from tests.terminal.launch_support import Home, catalog

        base = {**BASE, "backend": "hip", "model_name": "qwen4-35b-a3b-custom-local", "custom": True,
                "base_model": "UD-Q4_K_XL", "args": ["--native", "/models/trunk40.gguf", "--vision", "/models/mmproj.gguf"]}
        with Home() as home:
            installed = home.base / "installed.json"
            installed.write_text(json.dumps(base), encoding="utf-8")
            for choice, expected in ((None, "/models/mmproj.gguf"), ("off", None)):
                with self.subTest(vision=choice):
                    settings = S.LaunchSettings(family=FAM, name="custom", vision=choice)
                    runner = R.Runner(settings, catalog=catalog())
                    cfg = json.loads(runner.build_config(installed).read_text(encoding="utf-8"))
                    for key in ("args", "args_written", "args_derived"):
                        self.assertEqual(value(cfg[key], "--vision"), expected, key)


class LoopAdapterSetup(unittest.TestCase):
    """#10126: a launch naming --loop on while the installed run config has no Loop adapter runs setup again (setup is the only place that fetches
    the adapter); the "already installed with these choices" skip must not swallow it. (--loop off and --ple are handled by the base / by #10130.)"""

    def test_loop_on_without_adapter_runs_setup_again(self):
        with mock.patch.dict(F.LOOP_READY, ALL_READY), tempfile.TemporaryDirectory() as td:          # the engine supports Loop: the behaviour of the switch on
            base = {"model_name": "qwen4-35b-a3b-balanced", "args": [], "backend": "cuda"}
            self.assertTrue(R.qwen4_loop_adapter_missing(base, S.LaunchSettings(family=FAM, loop="on")))     # installed off, launch asks on
            self.assertFalse(R.qwen4_loop_adapter_missing(base, S.LaunchSettings(family=FAM, loop="off")))   # not asked: nothing to fetch
            self.assertFalse(R.qwen4_loop_adapter_missing(base, S.LaunchSettings(family=FAM)))                # no word: the installed adapter stays
            loop_path = Path(td) / F.LOOP_FILE
            loop_path.write_bytes(b"x")
            on = {**base, F.LOOP_CONFIG_KEY: str(loop_path)}
            with mock.patch.dict(F.FILES, {F.LOOP_FILE: (1, "0" * 64)}):
                self.assertFalse(R.qwen4_loop_adapter_missing(on, S.LaunchSettings(family=FAM, loop="on")))  # adapter already installed and intact

    def test_other_families_never_match(self):
        base = {"model_name": "qwen4-35b-a3b-balanced", "args": [], "backend": "cuda"}
        self.assertFalse(R.qwen4_loop_adapter_missing(base, S.LaunchSettings(family="hy4-flash", loop="on")))   # not Qwen4-35B-A3B

    def test_cached_adapter_beside_the_pack_is_reused(self):
        # MarrasFederico's edge case: a properly-sized adapter already beside the installed pack, no Loop key in the saved config.
        # build_config activates it (find_file), so setup must NOT run again; only a missing adapter needs setup.
        with mock.patch.dict(F.LOOP_READY, ALL_READY):
            pack = {"model_name": "qwen4-35b-a3b-compact", "args": ["--model", "/x/Qwen4-35B-A3B-Compact.strata"], "backend": "cuda"}
            ask = S.LaunchSettings(family=FAM, loop="on")
            with mock.patch.object(F, "find_file", return_value=Path("/x/Qwen4-35B-A3B-Loop.safetensors")):
                self.assertFalse(R.qwen4_loop_adapter_missing(pack, ask))      # adapter beside the pack: reused, no setup
            with mock.patch.object(F, "find_file", return_value=None):
                self.assertTrue(R.qwen4_loop_adapter_missing(pack, ask))       # adapter missing: setup fetches it

    @mock.patch.dict(F.LOOP_READY, ALL_READY)
    def test_installed_plan_counts_the_missing_loop_adapter(self):
        # The report on #10047: a saved config without Loop, requesting --loop on. The plan (download_plan) must count the
        # missing Loop file, and reuse a properly-sized adapter already beside the model (the cache check counts here too).
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "Qwen4-35B-A3B-Compact.strata"
            model.write_bytes(b"x")
            cfg = {"model_name": "qwen4-35b-a3b-compact", "args": ["--native", str(model)], "backend": "cuda"}
            cfg_path = Path(td) / "run.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            cat = mock.Mock()
            cat.data_dir.return_value = td
            cat.model_folder.return_value = Path(td) / "models" / FAM
            cat.rows.return_value = []
            cat.installed_config.return_value = cfg_path
            cat.tag_of.return_value = "qwen4-35b-a3b/Compact"
            missing = modelstate.assess(cat, FAM, "Compact", vision="off", data_dir=td, rows=[], mtp="off", loop="on", backend="cuda")
            self.assertIn("loop", [p.kind for p in missing.parts])            # adapter absent: the plan counts it
            (Path(td) / F.LOOP_FILE).write_bytes(b"x" * F.size_of(F.LOOP_FILE))  # a properly-sized adapter beside the model
            cached = modelstate.assess(cat, FAM, "Compact", vision="off", data_dir=td, rows=[], mtp="off", loop="on", backend="cuda")
            self.assertNotIn("loop", [p.kind for p in cached.parts])           # adapter present: reused, not counted


class PictureReader(unittest.TestCase):
    """#11143: `--vision gpu|cpu` was sent to setup as "yes", and an installed CPU reader counted as "already installed with these choices" for `--vision gpu`."""

    def test_setup_is_told_the_reader_that_was_asked_for(self):
        for vision, want in (("gpu", "gpu"), ("cpu", "cpu"), ("on", "yes"), ("off", "no")):
            self.assertEqual(runner_for(FAM, vision=vision).vision_word(), want, vision)
        for family in ("hy4-flash", "inkling-2-mini"):                                 # their setup is still told "yes"
            self.assertEqual(runner_for(family, vision="gpu").vision_word(), "yes", family)

    def setup_runs(self, asked, *, gpu, backend=None, build="Balanced"):
        """Does a launch with `--vision asked` run setup over an installed `build` whose reader is on the GPU (`gpu`) or the CPU?  The word setup gets, or None."""
        from strata_cli.launch.catalog import Catalog
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model, ple, mmproj = root / "model.gguf", root / "ple.gguf", root / "mmproj.gguf"
            for f in (model, ple, mmproj):
                f.touch()
            tag = F.model_key(build)
            cfg = {**BASE, "exe": "component:strata-q4-lite", "model_name": tag, "args": ["--native", str(model), "--ple-gguf", str(ple), "--max-context", "32768", "--kv", "int8", "--vision"],
                   "vision": {"exe": "strata-vision", "mmproj": str(mmproj), "gpu": gpu}, **({"backend": backend} if backend else {})}
            path = root / f"strata-{tag}.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            cat = Catalog(src=Path(__file__).resolve().parents[2], root=root, hardware={"gpus": []})
            cat.rows = lambda: []
            r = R.Runner(S.LaunchSettings(family=FAM, model=build, context=32768, vision=asked, mtp="off"), catalog=cat)
            r.intel_chosen = lambda: False
            with mock.patch.object(r, "_spawn", side_effect=InterruptedError) as spawn:
                try:
                    self.assertEqual(r.ensure_model(), path)
                except InterruptedError:
                    return value(spawn.call_args.args[0], "--vision")
            return None

    def test_asking_for_the_gpu_reader_over_an_installed_cpu_one_runs_setup_once(self):
        for build in ("Balanced", "UD-Q4_K_XL"):                                       # a .strata tier and a GGUF build
            with self.subTest(build=build):
                self.assertEqual(self.setup_runs("gpu", gpu=False, build=build), "gpu")
                self.assertIsNone(self.setup_runs("gpu", gpu=True, build=build))       # what setup wrote: the next launch starts right away
                self.assertIsNone(self.setup_runs("on", gpu=False, build=build))
                self.assertIsNone(self.setup_runs("cpu", gpu=True, build=build))       # derive_config reads on the CPU for this launch

    def test_a_card_whose_setup_may_keep_the_cpu_reader_does_not_run_setup_at_every_launch(self):
        for backend in ("hip", "sycl"):
            for build in ("Balanced", "UD-Q4_K_XL"):
                self.assertIsNone(self.setup_runs("gpu", gpu=False, backend=backend, build=build), (backend, build))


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
        self.assertEqual(off[F.MTP_MODE_KEY], "off")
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
        self.assertEqual(off[F.MTP_MODE_KEY], "off")

    def test_cli_effort_medium_refused_for_qwen4_and_set_typo_warns(self):
        ap = argparse.ArgumentParser()
        C.add_parsers(ap.add_subparsers(dest="cmd"))
        # #11387: --effort medium is refused for Qwen4 (exit code 2), accepted for Muse-Glimmer
        ns = ap.parse_args(["launch", "--family", FAM, "--effort", "medium"])
        with self.assertRaises(ValueError) as cm:
            C.settings_from_args(ns)
        self.assertIn("off, low, high, xhigh", str(cm.exception))
        ns_glimmer = ap.parse_args(["launch", "--family", "glimmer", "--effort", "medium"])
        s_glimmer, _ = C.settings_from_args(ns_glimmer)
        self.assertEqual(s_glimmer.effort, "medium")
        # #8069: CLI --set typo warns with suggestion via params.check_name
        ns_typo = ap.parse_args(["launch", "--family", FAM, "--set", "prefil=8192"])
        _, notices = C.settings_from_args(ns_typo)
        self.assertTrue(any("--prefill" in str(n.text) for n in notices), notices)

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

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, STRATA_READY)
    def test_adopted_renamed_pack_keeps_vision_when_the_launch_config_is_written(self):
        renamed = self.folder / "Custom-Balanced.strata"
        (self.folder / "Qwen4-35B-A3B-Balanced.strata").rename(renamed)
        cfg, problems = adopt.plan(family=FAM, model="Balanced", model_dir=renamed, data_dir=self.td, src=self.td,
                                   context=65536, kv=None, model_name="qwen4-35b-a3b-custom-balanced",
                                   family_def={}, log=self.td / "x.log", backend="cuda")
        self.assertEqual(problems, [])
        cfg.update(custom=True, base_family=FAM, base_model="Balanced")
        launch = derive(cfg, vision="cpu")
        self.assertEqual(value(launch["args"], "--model"), str(renamed))
        self.assertEqual(value(launch["args"], "--vision"), str(self.folder / F.VISION_FILE))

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

    def test_setup_finds_relative_model_paths_from_the_launch_directory(self):
        from tests.terminal.launch_support import HW_12, Home, catalog

        with Home() as home:
            models = home.base / "models" / "local model"
            models.mkdir(parents=True)
            shard = models / F.gguf_files("GSQ-RCO-IQ3_XXS")["shard1"][0]
            shard.touch()
            setup_cwd = home.base / "installer"
            setup_cwd.mkdir()
            cat = catalog(HW_12, root=setup_cwd)
            previous = Path.cwd()
            try:
                os.chdir(home.base)
                for path in (models.relative_to(home.base), shard.relative_to(home.base), models, shard):
                    with self.subTest(path=path):
                        args = self.parse("--model-path", str(path), "--family", FAM, "--model", "gsq-rco-iq3_xxs")
                        s, _ = C.settings_from_args(args, cat)
                        directory = Path(value(R.Runner(s, catalog=cat).setup_args(), "--gguf-dir"))
                        self.assertTrue((setup_cwd / directory / shard.name).is_file())
            finally:
                os.chdir(previous)

    def test_bad_values_are_refused_in_plain_words(self):
        for argv in (("--effort", "lots"), ("--loop", "maybe"), ("--ple", "q5")):
            with self.assertRaises(SystemExit):
                with mock.patch("sys.stderr"):
                    self.parse(*argv)
        # #11387: --effort medium is parsed for Muse-Glimmer, and refused once Qwen4 family is known
        with self.assertRaises(ValueError) as cm:
            C.settings_from_args(self.parse("--family", FAM, "--effort", "medium"))
        self.assertIn("off, low, high, xhigh", str(cm.exception))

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

    def test_the_plan_counts_missing_gsq_shards_independently_of_the_installed_table(self):
        build = "GSQ-RCO-Q3_K_XXS"
        files = F.gguf_files(build)
        cases = (
            ("default", ("shard2",), [("weights", 14.5)]),
            ("bf16", ("ple_bf16",), [("weights", 14.5)]),
            ("default", ("ple_bf16",), [("weights", 36.2)]),
            ("default", ("shard1",), [("weights", 21.8)]),
            ("default", (), [("weights", 36.2)]),
            ("default", ("shard1", "shard2"), []),
            ("bf16", ("shard1", "shard2"), [("ple", 41.0)]),
        )
        row = mock.Mock(family=FAM, model=build, custom=False, download_gb=37.1)
        path_stat = Path.stat
        for choice, present, expected in cases:
            with self.subTest(choice=choice, present=present), tempfile.TemporaryDirectory() as td:
                folder = Path(td)
                cat = mock.Mock()
                cat.model_folder.return_value = folder
                sizes = {}
                for role in present:
                    name, size = files[role][:2]
                    path = folder / name
                    path.touch()
                    sizes[path] = size

                def pinned_stat(path, *args, **kwargs):
                    info = path_stat(path, *args, **kwargs)
                    if path not in sizes:
                        return info
                    fields = list(info)
                    fields[6] = sizes[path]
                    return os.stat_result(fields)

                with mock.patch.object(Path, "stat", pinned_stat):
                    state = modelstate.assess(cat, FAM, build, data_dir=folder, rows=[row], mtp="off", ple=choice, use_installed=False)
                self.assertEqual([(p.kind, p.gb) for p in state.parts], expected)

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
                    self.assertEqual(value(R.apply_choices(base, chosen)["args"], "--max-context"), str(min(ctx, qwen4_fit.max_context_for(b))), b)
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

    def test_every_combination_is_ready_in_this_release(self):
        self.assertEqual(set(F.LOOP_READY), {(s, b) for s in ("strata", "gguf") for b in ("cuda", "hip", "metal")})
        self.assertEqual({k for k, v in F.LOOP_READY.items() if v}, {("gguf", "cuda"), ("gguf", "hip"), ("gguf", "metal"), ("strata", "cuda"), ("strata", "hip"), ("strata", "metal")})
        for build in F.ALL_BUILDS:
            for be in (None, "cuda", "hip", "metal"):
                want = be in (None, "cuda", "hip", "metal")    # no backend means cuda; every source is ready on every backend with an engine Loop row (sycl has none)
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
                self.assertTrue(F.loop_ready(build, "hip"), build)              # AMD (0.2.34): the main route's own row (MAIN_TIER_LOOP_READY), not the patched table
            with mock.patch.dict(F.MAIN_TIER_LOOP_READY, {"hip": False}):
                self.assertFalse(F.loop_ready("Compact", "hip"))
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
        self.assertTrue(any(n.text == F.LOOP_HELP for n in out), "UD-Q4_K_XL on AMD: the main engine's HIP q4_lite build carries the Loop")
        self.assertFalse(any(n.text == F.loop_coming_note("UD-Q4_K_XL", "hip") for n in out))
        compact_amd = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact", loop="on"), vram_gb=24, ram_gb=64, vendor="amd", cards=amd_cards)
        self.assertTrue(any(n.text == F.LOOP_HELP for n in compact_amd), "Compact on AMD: main `strata` takes the Loop (MAIN_TIER_LOOP_READY)")
        strata = S.check_qwen4(S.LaunchSettings(family=FAM, model="Compact", loop="on"), vram_gb=24, ram_gb=64, vendor="nvidia", cards=cards)
        self.assertTrue(any(n.text == F.LOOP_HELP for n in strata), "Compact on CUDA: the standalone host takes the Loop (INT #48)")
        ready = S.check_qwen4(S.LaunchSettings(family=FAM, model="UD-Q4_K_XL", loop="on"), vram_gb=24, ram_gb=64, vendor="nvidia", cards=cards)
        self.assertTrue(any(n.text == F.LOOP_HELP for n in ready), "UD-Q4_K_XL on CUDA is ready in this release")
        self.assertFalse(any(n.text == F.loop_coming_note("UD-Q4_K_XL", "cuda") for n in ready))
        with mock.patch.dict(F.LOOP_READY, self.GGUF_CUDA), mock.patch.dict(F.MAIN_TIER_LOOP_READY, {"hip": False}):          # (the AMD main route's own row, "coming" in this patched table too)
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
            with mock.patch.dict(F.LOOP_READY, self.GGUF_CUDA), mock.patch.dict(F.MAIN_TIER_LOOP_READY, {"hip": False}):          # the .strata builds "coming" (the table as before #48, the AMD main route's row too): an old config's key and flags go
                cfg = R.derive_config(saved, S.LaunchSettings(family=FAM, loop=word), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
            self.assertNotIn(F.LOOP_CONFIG_KEY, cfg)
            for flag in F.ENGINE_LOOP_FLAGS:
                self.assertNotIn(flag, cfg["args"])
        gguf = {**saved, "exe": "component:strata-q4-lite", "backend": "cuda", "model_name": "qwen4-35b-a3b-ud-q4_k_xl"}
        with mock.patch.dict(F.LOOP_READY, self.GGUF_CUDA), mock.patch.dict(F.MAIN_TIER_LOOP_READY, {"hip": False}):
            kept = R.derive_config(gguf, S.LaunchSettings(family=FAM, loop="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
            self.assertIn(F.LOOP_CONFIG_KEY, kept)                           # UD-Q4_K_XL on CUDA: ready, kept
            self.assertIn("--loop-adapter", kept["args"])
            for cfg in (R.derive_config(saved, S.LaunchSettings(family=FAM, loop="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log"),          # Compact on CUDA (not ready in this patched table)
                        R.derive_config({**gguf, "backend": "hip"}, S.LaunchSettings(family=FAM, loop="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log"),     # UD-Q4_K_XL on AMD
                        R.derive_config({**gguf, "backend": "metal"}, S.LaunchSettings(family=FAM, loop="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")):  # on a Mac
                self.assertNotIn(F.LOOP_CONFIG_KEY, cfg)
                self.assertNotIn("--loop-adapter", cfg["args"])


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


class StrataFlagsComing(unittest.TestCase):
    """A .strata build while the engine takes no --mtp, --vision or --loop: the launcher writes no key and no flag for them, and says so."""

    def setUp(self):
        self.base = {"exe": "component:strata-q4-lite/strata-q4-lite", "backend": "hip", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-compact", "port": 8080, "drafting": "off", "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--max-ctx", "32768"]}

    def setUp_legacy(self):
        stack = q4lite_legacy()
        self.addCleanup(stack.close)

    def test_no_sidecar_key_and_no_vision_flag(self):
        self.setUp_legacy()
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
        self.setUp_legacy()
        cards = [{"vendor": "amd", "arch": "gfx1100", "vram_gb": 24}]          # AMD as it was until 0.2.33: the tiers on the standalone host (q4lite_legacy)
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
