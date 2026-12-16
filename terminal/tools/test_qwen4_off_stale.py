"""Off means off (owner: "why cant loop be turned off????"; APP-QA's drafting twin): the Loop and the draft layer (MTP) that a person turned Off in the app start the engine again.

Cause: setup writes the Loop keys (qwen4_loop, loop_direct_t1) and the draft-layer keys (qwen4_mtp, qwen4_mtp_mode, qwen4_mtp_spec) only when they are ON, and setup.carry_over keeps every key it does not
write, so `--loop off` / `--mtp off` brought the earlier On back from the old file; and the app keeps the Loop flags in "user_args" (either spelling), which setup and every start put back over the generated
arguments.  Fixed twice, at the source and at the start:

* setup (`qwen4_off_cleaner`, the `after_carry` of the three Qwen4 installs, and Ling's for its sidecar): what the run says is off is off in the file: the keys, the flags in "args" and "user_args", and an
  explicit `--mtp off` also writes the app's own switch "mtp": false.  Nothing said: the earlier choice stays.
* serve (serve/qwen4_kind.py, both engines): no Loop key = no Loop flag of either spelling reaches the engine, whoever wrote it; "mtp": false (or the mode word off) = no sidecar and no --mtp / --spec-min-p,
  over any stale key or flag.

    python -m pytest tools/test_qwen4_off_stale.py
"""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
import test_setup_qwen4 as T  # noqa: E402
from serve import qwen4_kind as K  # noqa: E402
from serve import server  # noqa: E402
from strata_control import ling32_family, qwen4_family as F, user_args  # noqa: E402

LOOP = "C:/m/Qwen4-35B-A3B-Loop.safetensors"
MTP = "C:/m/mtp.strata"
BOTH_SPELLINGS = ["--loop-adapter", LOOP, "--loop-passes", "2", "--loop-coda", "universal", "--loop", "2", "--loop-file", LOOP, "--loop-direct-t1"]
EXE = "C:/engine/strata-q4-lite.exe"


def old_on(build_args: list, *, mtp_mode: str = "on", hand: bool = True) -> dict:
    """The run config of a model whose Loop and draft layer were On: setup's keys, the flags in "args", and the app's copy of the Loop flags in "user_args"."""
    args = list(build_args) + BOTH_SPELLINGS + ["--mtp", MTP, "--spec", "3", "--spec-min-p", "0.5"]
    cfg = {"arch": F.ARCH, "model_name": "x", "args": args, "args_written": list(args), F.LOOP_CONFIG_KEY: LOOP, F.LOOP_DIRECT_CONFIG_KEY: True,
           F.MTP_CONFIG_KEY: MTP, F.MTP_MODE_KEY: mtp_mode, F.MTP_SPEC_CONFIG_KEY: 3}
    if hand:
        cfg["user_args"] = ["--loop-adapter", LOOP, "--loop-passes", "2", "--loop", "2", "--loop-file", LOOP]
    return cfg


def run_setup_over(old: dict, run_install, **kw) -> dict:
    """Run a real Qwen4 install (a harness of tools/test_setup_qwen4.py: the outside world replaced) and write its config over `old` as setup does: carry_over, then the `after_carry` it passed."""
    cleaners = []
    real = setup.qwen4_off_cleaner

    def spy(a, loop_on, **kw):
        cleaners.append(real(a, loop_on, **kw))
        return cleaners[-1]
    with mock.patch.object(setup, "qwen4_off_cleaner", side_effect=spy):
        rc, written, *_ = run_install(**kw)
    assert rc == 0 and cleaners, "the install must hand its after_carry to write_setup_config"
    new = copy.deepcopy(written["cfg"])
    setup.carry_over(copy.deepcopy(old), new, [])
    cleaners[-1](new)
    user_args.stamp(new)                                              # write_setup_config stamps args_written after the cleaner
    return new


def flags_of(args) -> set:
    return {a for a in (args or []) if str(a).startswith("--")}


class SetupOff(unittest.TestCase):
    """Off in setup, for the GGUF build, from every earlier state.  (The .strata build's standalone-host install is gone since 0.2.34: a tier installs on the main route, whose own tests are tests/terminal/test_qwen4_on_main.py.)"""

    def gguf(self, old, **kw):
        with mock.patch.dict(F.FILES, T.TINY):
            return run_setup_over(old, lambda **k: T.GgufBuild().run_install(source=True, **k), model="UD-Q4_K_XL", **kw)

    def builds(self):
        yield "gguf", self.gguf, ["--native", "C:/m/trunk40.gguf"]

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, T.STRATA_READY)
    @mock.patch.dict(F.LOOP_READY, T.ALL_READY)
    def test_loop_on_then_off_leaves_nothing_in_any_spelling(self):
        for name, run, base in self.builds():
            with self.subTest(build=name):
                cfg = run(old_on(base), loop="off")
                self.assertNotIn(F.LOOP_CONFIG_KEY, cfg)
                self.assertNotIn(F.LOOP_DIRECT_CONFIG_KEY, cfg)
                for flag in F.ALL_LOOP_FLAGS:
                    self.assertNotIn(flag, cfg["args"], flag)
                    self.assertNotIn(flag, cfg.get("user_args") or [], flag)
                self.assertNotIn(LOOP, " ".join(map(str, cfg["args"])))
                self.assertEqual(flags_of(cfg["args_written"]) & set(F.ALL_LOOP_FLAGS), set())

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, T.STRATA_READY)
    @mock.patch.dict(F.LOOP_READY, T.ALL_READY)
    def test_mtp_on_or_auto_then_off_leaves_no_sidecar_and_the_switch_says_off(self):
        for name, run, base in self.builds():
            for mode in ("on", "auto"):
                with self.subTest(build=name, was=mode):
                    cfg = run(old_on(base, mtp_mode=mode), mtp="off")
                    for key in (F.MTP_CONFIG_KEY, F.MTP_MODE_KEY, F.MTP_SPEC_CONFIG_KEY):
                        self.assertNotIn(key, cfg, key)
                    self.assertIs(cfg["mtp"], False)
                    self.assertNotIn("--mtp", cfg["args"])
                    self.assertNotIn("--spec-min-p", cfg["args"])

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, T.STRATA_READY)
    @mock.patch.dict(F.LOOP_READY, T.ALL_READY)
    def test_off_then_setup_again_with_nothing_said_stays_off_and_on_again_turns_on(self):
        for name, run, base in self.builds():
            with self.subTest(build=name):
                off = run(old_on(base), loop="off", mtp="off")
                again = run(off)                                           # the next setup says nothing about either
                self.assertNotIn(F.LOOP_CONFIG_KEY, again)
                for flag in F.ALL_LOOP_FLAGS:
                    self.assertNotIn(flag, again["args"])
                self.assertNotIn("mtp", again, "a setup run with no --mtp word is Drafting Auto: the Off the person wrote earlier is cleared (the host sends no word for Auto)")
                self.assertTrue(again[F.MTP_CONFIG_KEY], "and Auto's sidecar is written, so it can decide at the start")
                self.assertEqual(again[F.MTP_MODE_KEY], "auto")
                self.assertNotIn("--mtp", again["args"])
                still = run(off, mtp="off")                                       # an explicit Off survives a re-setup that passes it
                self.assertIs(still["mtp"], False)
                self.assertNotIn(F.MTP_CONFIG_KEY, still)
                back = run(again, loop="on", mtp="on")                     # and On again really is On
                self.assertTrue(str(back[F.LOOP_CONFIG_KEY]).endswith("Loop.safetensors"))
                self.assertIn("--loop-adapter", back["args"])
                self.assertNotIn("mtp", back)
                self.assertEqual(back[F.MTP_MODE_KEY], "on")

    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, T.STRATA_READY)
    @mock.patch.dict(F.LOOP_READY, T.ALL_READY)
    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, T.STRATA_READY)
    @mock.patch.dict(F.LOOP_READY, T.ALL_READY)
    def test_loop_is_opt_in_a_setup_without_loop_leaves_it_off_and_the_draft_layer_keeps_its_choice(self):
        """what the 0.2.26 / 0.2.27 app and `strata setup` in the Terminal send for Off: no --loop at all.  The key, both spellings in args and user_args go; `--loop on` keeps it on; the draft layer is not touched"""
        for name, run, base in self.builds():
            with self.subTest(build=name, said="nothing"):
                cfg = run(old_on(base))
                self.assertNotIn(F.LOOP_CONFIG_KEY, cfg)
                self.assertNotIn(F.LOOP_DIRECT_CONFIG_KEY, cfg)
                for flag in F.ALL_LOOP_FLAGS:
                    self.assertNotIn(flag, cfg["args"], flag)
                    self.assertNotIn(flag, cfg.get("user_args") or [], flag)
                self.assertTrue(cfg[F.MTP_CONFIG_KEY])                            # (this run writes its own sidecar path)
            with self.subTest(build=name, said="--loop on"):
                on = run(old_on(base), loop="on")
                self.assertTrue(str(on[F.LOOP_CONFIG_KEY]).endswith("Loop.safetensors"))
                self.assertIn("--loop-adapter", on["args"])
                again = run(on, loop="on")                                        # a re-setup that passes it keeps it
                self.assertTrue(str(again[F.LOOP_CONFIG_KEY]).endswith("Loop.safetensors"))
            with self.subTest(build=name, said="a host-written config (key only, no flags)"):
                key_only = {"arch": F.ARCH, "model_name": "x", "args": list(base), "args_written": list(base), F.LOOP_CONFIG_KEY: LOOP, F.LOOP_DIRECT_CONFIG_KEY: True}
                self.assertNotIn(F.LOOP_CONFIG_KEY, run(key_only))                # APP-QA lx3: key present, no flags anywhere, setup run without --loop

    def test_the_cleaner_alone_for_every_spelling_and_a_loop_that_is_asked_for_where_there_is_none(self):
        a = T.ns(loop="on")
        cfg = old_on(["--model", "m"])
        setup.qwen4_off_cleaner(a, False)(cfg)                            # --loop on, but the engine has none for this build: nothing of it stays
        self.assertNotIn(F.LOOP_CONFIG_KEY, cfg)
        for flag in F.ALL_LOOP_FLAGS:
            self.assertNotIn(flag, cfg["args"])
        other = {"arch": "qwen3_next", "args": ["--loop", "2"], F.LOOP_CONFIG_KEY: LOOP}
        setup.qwen4_off_cleaner(T.ns(loop="off", mtp="off"), False)(other)
        self.assertEqual(other["args"], ["--loop", "2"], "only a Qwen4 config is touched")
        self.assertIn(F.LOOP_CONFIG_KEY, other)

    def test_ling_mtp_off(self):
        cfg = {ling32_family.MTP_CONFIG_KEY: "C:/m/l.mtp", ling32_family.MTP_MODE_KEY: "on", "args": []}
        setup.ling32_off_cleaner(T.ns(mtp="off"))(cfg)
        self.assertNotIn(ling32_family.MTP_CONFIG_KEY, cfg)
        self.assertNotIn(ling32_family.MTP_MODE_KEY, cfg)
        kept = {ling32_family.MTP_CONFIG_KEY: "C:/m/l.mtp", "args": []}
        setup.ling32_off_cleaner(T.ns(mtp=None))(kept)
        self.assertIn(ling32_family.MTP_CONFIG_KEY, kept)
        for word in (None, "on"):                                                       # Off -> Auto / On: the app's Off switch an earlier run saved does not stay
            stuck = {"mtp": False, "args": []}
            setup.ling32_off_cleaner(T.ns(mtp=word))(stuck)
            self.assertNotIn("mtp", stuck, word)


class ServeOff(unittest.TestCase):
    """The start: whatever is stale in the file, Off is Off."""

    def setUp(self):
        patch = mock.patch.object(F, "mtp_files_missing", return_value=None)         # the fixtures name files that are not on this disk: the draft layer counts as whole here (test_qwen4_missing_files covers the missing case)
        patch.start()
        self.addCleanup(patch.stop)

    STRATA = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-balanced", "backend": "cuda", "drafting": "off",
              "args": ["--model", "C:/m/Qwen4-35B-A3B-Balanced.strata", "--ple-gguf", "C:/m/ple.gguf", "--max-ctx", "32768"]}
    GGUF = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "backend": "cuda", "drafting": "off",
            "args": ["--native", "C:/m/trunk40.gguf", "--native-dense-gguf", "C:/m/trunk40.gguf", "--ple-gguf", "C:/m/shard2.gguf", "--spec", "2", "--max-context", "32768"]}

    def start(self, cfg, exe=EXE):
        with mock.patch.object(K, "probe", return_value=None), mock.patch("builtins.print"), \
                mock.patch.dict(F.STRATA_BUILD_FLAG_READY, T.STRATA_READY), mock.patch.dict(F.LOOP_READY, T.ALL_READY):
            cfg = copy.deepcopy(cfg)
            if K.needs_move_before_start(cfg):                                       # a saved strata-q4-lite config: its own start options (0.2.34: serve moves it first; server.engine_args refuses it)
                return K.strata_engine_args(cfg, exe, announce=True)
            return server.engine_args(cfg, exe, announce=True)

    def with_files(self, base, **extra):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        loop, mtp = Path(d.name) / F.LOOP_FILE, Path(d.name) / F.MTP_FILE
        loop.write_bytes(b"l")
        mtp.write_bytes(b"m")
        return {**base, **extra}, str(loop), str(mtp)

    def test_stale_loop_flags_without_the_key_never_reach_the_engine(self):
        for base in (self.STRATA, self.GGUF):
            for flags in (["--loop-adapter", LOOP, "--loop-passes", "2"], ["--loop", "2", "--loop-file", LOOP], BOTH_SPELLINGS):
                with self.subTest(model=base["model_name"], flags=flags[:2]):
                    cfg = {**base, "args": base["args"] + flags, "user_args": flags}
                    args = self.start(cfg)
                    for flag in F.ALL_LOOP_FLAGS:
                        self.assertNotIn(flag, args, flag)
                    self.assertNotIn(LOOP, args)

    def test_loop_on_still_starts_with_the_loop(self):
        for base in (self.STRATA, self.GGUF):
            with self.subTest(model=base["model_name"]):
                cfg, loop, _ = self.with_files(base)
                cfg[F.LOOP_CONFIG_KEY] = loop
                args = self.start(cfg)
                self.assertEqual(args[args.index("--loop-adapter") + 1], loop)
                self.assertEqual(args[args.index("--loop-passes") + 1], "2")

    def test_the_sidecar_key_and_flags_never_start_the_draft_layer_when_the_switch_is_off(self):
        for base in (self.STRATA, self.GGUF):
            for off in ({"mtp": False}, {F.MTP_MODE_KEY: "off"}):
                with self.subTest(model=base["model_name"], off=list(off)):
                    cfg, _, mtp = self.with_files(base, **off)
                    cfg[F.MTP_CONFIG_KEY] = mtp
                    cfg.setdefault(F.MTP_MODE_KEY, "on")
                    cfg["args"] = base["args"] + ["--mtp", mtp, "--spec", "3", "--spec-min-p", "0.5"]
                    args = self.start(cfg)
                    for flag in ("--mtp", "--spec-min-p", "--batch-mtp"):
                        self.assertNotIn(flag, args, flag)
                    self.assertNotIn(mtp, args)
                    if base is self.GGUF:
                        self.assertEqual(args[args.index("--spec") + 1], "2", "the GGUF build keeps its plain --spec 2")
                    else:
                        self.assertNotIn("--spec", args)

    def test_the_draft_layer_on_still_starts_with_the_sidecar(self):
        for base in (self.STRATA, self.GGUF):
            with self.subTest(model=base["model_name"]):
                cfg, _, mtp = self.with_files(base)
                cfg[F.MTP_CONFIG_KEY] = mtp
                cfg[F.MTP_MODE_KEY] = "on"
                args = self.start(cfg)
                self.assertEqual(args[args.index("--mtp") + 1], mtp)

    def test_off_after_on_after_off_after_restart(self):
        """the same file read again by a new start (an app restart): the keys decide, never an earlier start"""
        for base in (self.STRATA, self.GGUF):
            with self.subTest(model=base["model_name"]):
                cfg, loop, mtp = self.with_files(base)
                on = {**cfg, F.LOOP_CONFIG_KEY: loop, F.MTP_CONFIG_KEY: mtp, F.MTP_MODE_KEY: "on"}
                off = {**on, "mtp": False}
                off.pop(F.LOOP_CONFIG_KEY)
                self.assertIn("--loop-adapter", self.start(on))
                for _ in range(2):
                    args = self.start(off)
                    self.assertNotIn("--loop-adapter", args)
                    self.assertNotIn("--mtp", args)
                self.assertIn("--mtp", self.start({**off, "mtp": True}))


class LaunchOff(unittest.TestCase):
    """`strata launch --loop off` (what the Docker image's LOOP=off, the app and the Terminal pass): off clears the key, the flags in both spellings, and the person's copy in user_args, even when the
    installed config and the earlier launch config both still hold them."""

    def derive(self, base, **kw):
        from strata_cli.launch import runner as R
        from strata_cli.launch import settings as S
        from strata_control import tune_knobs
        return R.derive_config(base, S.LaunchSettings(family="qwen4-35b-a3b", port=8123, **kw), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")

    def stale(self, model_args):
        flags = ["--loop-adapter", LOOP, "--loop-passes", "2", "--loop", "2", "--loop-file", LOOP, "--loop-direct-t1"]
        return {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-balanced", "port": 8095, "drafting": "off", "thinking": "off",
                "args": model_args + flags, "user_args": flags, "args_written": model_args, F.LOOP_CONFIG_KEY: LOOP, F.LOOP_DIRECT_CONFIG_KEY: True}

    @mock.patch.dict(F.LOOP_READY, T.ALL_READY)
    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, T.STRATA_READY)
    def test_loop_off_leaves_no_flag_anywhere_and_loop_on_still_works(self):
        for args in (["--model", "C:/m/Qwen4-35B-A3B-Balanced.strata", "--ple-gguf", "C:/m/ple.gguf", "--max-ctx", "32768"],
                     ["--native", "C:/m/trunk40.gguf", "--ple-gguf", "C:/m/shard2.gguf", "--max-context", "32768"]):
            with self.subTest(args=args[0]):
                off = self.derive(self.stale(args), loop="off")
                for flag in F.ALL_LOOP_FLAGS:
                    self.assertNotIn(flag, off["args"], flag)
                    self.assertNotIn(flag, off.get("user_args") or [], flag)
                self.assertNotIn(F.LOOP_CONFIG_KEY, off)
                self.assertNotIn(F.LOOP_DIRECT_CONFIG_KEY, off)
                again = self.derive(off, loop="off")                    # the next launch reads the file just written
                for flag in F.ALL_LOOP_FLAGS:
                    self.assertNotIn(flag, again["args"], flag)
                    self.assertNotIn(flag, again.get("user_args") or [], flag)
                keep = {**self.stale(args), F.LOOP_CONFIG_KEY: LOOP}
                with tempfile.TemporaryDirectory() as d:
                    loop_file = Path(d) / F.LOOP_FILE
                    loop_file.write_bytes(b"l")
                    on = self.derive({**keep, F.LOOP_CONFIG_KEY: str(loop_file)}, loop="on")
                self.assertTrue(on[F.LOOP_CONFIG_KEY].endswith(F.LOOP_FILE))


    @mock.patch.dict(F.STRATA_BUILD_FLAG_READY, T.STRATA_READY)
    def test_drafting_off_is_mtp_off_for_qwen4_the_docker_variable(self):
        """Docker DRAFTING=off reaches `launch --drafting off`; for Qwen4 that is the MTP layer, and the saved sidecar key and mode must not survive it (APP-QA: DRAFTING=off at container start kept --mtp)"""
        for args in (["--model", "C:/m/Qwen4-35B-A3B-Balanced.strata", "--ple-gguf", "C:/m/ple.gguf", "--max-ctx", "32768"],
                     ["--native", "C:/m/trunk40.gguf", "--ple-gguf", "C:/m/shard2.gguf", "--max-context", "32768"]):
            with self.subTest(args=args[0]):
                saved = {**self.stale(args), F.MTP_CONFIG_KEY: MTP, F.MTP_MODE_KEY: "on"}
                off = self.derive(saved, drafting="off")
                self.assertNotIn(F.MTP_CONFIG_KEY, off)
                self.assertNotIn(F.MTP_MODE_KEY, off)
                with tempfile.TemporaryDirectory() as d:
                    mtp = Path(d) / F.MTP_FILE
                    mtp.write_bytes(b"m")
                    on = self.derive({**saved, F.MTP_CONFIG_KEY: str(mtp)}, drafting="mtp")
                self.assertEqual(on[F.MTP_MODE_KEY], "on")
                kept = self.derive(saved)                              # nothing said: the earlier choice stays
                self.assertEqual(kept[F.MTP_CONFIG_KEY], MTP)


class PresetKeepsTheOff(unittest.TestCase):
    """Docker: `docker exec ... strata launch --preset docker --loop off` turned Loop off for the running engine, and after `docker restart` the preset said `loop on` again (APP-QA).  A Loop / draft-layer choice given next to
    --preset on a Qwen4 preset now stays in it; the entrypoint's LOOP / DRAFTING go through `--save-preset` as before."""

    def setUp(self):
        sys.path.insert(0, str(HERE.parent / "tests" / "terminal"))
        from launch_support import Home
        from strata_cli.launch import settings as S
        from strata_cli.launch import store
        self.S, self.store = S, store
        self.home = Home()
        self.home.__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)

    def preset(self, name="docker", family="qwen4-35b-a3b", **kw):
        return self.store.save(self.S.LaunchSettings(name=name, family=family, model="Balanced", **kw), name)

    def args(self, **kw):
        import argparse
        base = dict(preset="docker", loop=None, mtp=None, drafting=None)
        base.update(kw)
        return argparse.Namespace(**base)

    def test_off_given_next_to_the_preset_is_kept_for_the_restart(self):
        from strata_cli.launch import cmd as C
        self.preset(loop="on", mtp="on")
        self.assertTrue(C.keep_drafter_choices(self.args(loop="off")))
        saved = self.store.load("docker")
        self.assertEqual((saved.loop, saved.mtp), ("off", "on"), "only what was given changes")
        self.assertTrue(C.keep_drafter_choices(self.args(drafting="off", mtp="off")))
        saved = self.store.load("docker")
        self.assertEqual((saved.loop, saved.mtp, saved.drafting), ("off", "off", "off"))
        self.assertFalse(C.keep_drafter_choices(self.args(loop="off")), "nothing to change the second time")
        self.assertTrue(C.keep_drafter_choices(self.args(loop="on")))                       # On is kept the same way
        self.assertEqual(self.store.load("docker").loop, "on")

    def test_nothing_else_and_no_other_family_changes(self):
        from strata_cli.launch import cmd as C
        self.assertFalse(C.keep_drafter_choices(self.args(loop="off")))                      # no such preset: nothing, no error
        self.preset(name="other", family="qwen", loop="on")
        self.assertFalse(C.keep_drafter_choices(self.args(preset="other", loop="off")))
        self.assertEqual(self.store.load("other").loop, "on")
        self.preset(context=65536)
        self.assertFalse(C.keep_drafter_choices(self.args()))                                # no Loop / draft-layer flag given
        self.assertEqual(self.store.load("docker").context, 65536)

    def test_the_restart_reads_what_was_kept(self):
        """the preset a container restarts from (`launch --preset docker`) derives a config without Loop, and with the draft layer off"""
        from strata_cli.launch import cmd as C
        from strata_cli.launch import runner as R
        from strata_control import tune_knobs
        self.preset(loop="on", mtp="on")
        C.keep_drafter_choices(self.args(loop="off", drafting="off", mtp="off"))
        s = self.store.load("docker")
        base = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": "qwen4-35b-a3b-balanced", "port": 8095, "drafting": "off", "thinking": "off",
                "args": ["--model", "C:/m/Qwen4-35B-A3B-Balanced.strata", "--ple-gguf", "C:/m/ple.gguf", "--max-ctx", "32768"], F.LOOP_CONFIG_KEY: LOOP, F.MTP_CONFIG_KEY: MTP, F.MTP_MODE_KEY: "on"}
        with mock.patch.dict(F.LOOP_READY, T.ALL_READY), mock.patch.dict(F.STRATA_BUILD_FLAG_READY, T.STRATA_READY):
            cfg = R.derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
        for key in (F.LOOP_CONFIG_KEY, F.MTP_CONFIG_KEY, F.MTP_MODE_KEY):
            self.assertNotIn(key, cfg, key)

    def test_the_entrypoint_variables_reach_launch_with_save_preset(self):
        text = (HERE.parents[1] / "tools" / "docker" / "entrypoint.sh").read_text(encoding="utf-8")
        if '${LOOP:-}' in text:                                                              # (the LOOP variable ships with the image; a Control-only branch may not have it yet)
            self.assertIn('set -- "$@" --loop "$loop_word"; have=1', text)                    # LOOP=on|off
        self.assertIn('set -- "$@" --drafting "$DRAFTING"; have=1', text)                    # DRAFTING=...: Qwen4's --drafting off is --mtp off (the runner)
        self.assertIn('[ -n "$have" ] && set -- "$@" --save-preset "$PRESET"', text)         # what the variables said is saved into the preset the restart reads


if __name__ == "__main__":
    unittest.main()
