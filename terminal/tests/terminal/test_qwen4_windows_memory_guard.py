"""#8413: the GGUF build on a Windows PC with a discrete card keeps memory free for the system.

A 16 GB Radeon with 31 GB of RAM froze twice with the Terminal's start of UD-IQ3_XXS: the start line carried `--vram-reserve-mib 512` (a number on the command line turns the engine's own Windows reserve
off; the engine keeps 1280 MiB on a 16 GB display card by itself) and no RAM to keep (the engine then pins its whole expert arena whenever it fits, and parks conversations down to 2.5 GiB free).  The Windows
start now (a) raises setup's 512 to the engine's own floor for the card, (b) sets STRATA_RAM_KEEP_GIB (a fifth of the RAM, 5 to 8 GiB) and (c) raises the conversation cache's RAM floor to the same number.
Linux, a Mac, an integrated GPU, the .strata builds, a number or RAM mode of the person's and `"memory_guard": false` are as they were.

    python -m pytest tests/terminal/test_qwen4_windows_memory_guard.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind as K  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

#: the start line of the issue (Windows, RX 7600 XT 16 GB, 31 GB RAM), as setup writes it
ISSUE_ARGS = ["--pack", "C:/m/pack", "--native", "C:/m/trunk40.gguf", "--native-dense-gguf", "C:/m/trunk40.gguf", "--ple-gguf", "C:/m/ple.gguf", "--expert-profile", "C:/m/profile.bin",
              "--expert-cache", "auto", "--prefill", "4096", "--vram-reserve-mib", "512", "--kv", "int8", "--vision", "--spec", "2", "--max-context", "131072", "--kv-resident", "32768"]


def gguf_cfg(**more) -> dict:
    cfg = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "backend": "hip", "model_name": F.model_key("UD-IQ3_XXS"),
           "args": list(ISSUE_ARGS)}
    cfg.update(more)
    return cfg


def value(args, flag):
    return args[args.index(flag) + 1] if flag in args[:-1] else None


class TheNumbers(unittest.TestCase):
    def test_a_fifth_of_the_ram_between_five_and_eight_gib(self):
        for ram, want in ((31.1, 7), (32, 7), (24, 5), (16, 5), (8, 5), (4, 5), (48, 8), (64, 8), (128, 8), (25, 5), (26, 6)):
            self.assertEqual(F.ram_keep_gib(ram), want, ram)
        for unknown in (0, None, -1, "x"):
            self.assertEqual(F.ram_keep_gib(unknown), 0, unknown)

    def test_the_app_and_the_terminal_use_one_rule(self):
        src = (TERMINAL.parent / "app" / "host" / "server" / "native-resources.mjs").read_text(encoding="utf-8")
        self.assertIn("Math.min(8,Math.max(5,Math.ceil((Number(ram)||0)*.2)))", src)
        self.assertEqual((F.RAM_KEEP_MIN_GIB, F.RAM_KEEP_MAX_GIB), (5, 8))

    def test_setup_still_writes_512_and_the_constant_says_so(self):
        i = F.GGUF_RUN_ARGS.index("--vram-reserve-mib")
        self.assertEqual(F.GGUF_RUN_ARGS[i + 1], str(F.GGUF_VRAM_RESERVE_MIB))


class DefaultReserve(unittest.TestCase):
    def test_the_floor_by_card_size_is_the_engines_own_table(self):
        for gib, want in ((16.0, 1280), (15.9, 1280), (24.0, 1280), (12.0, 960), (10.0, 960), (8.0, 640), (6.0, 640), (4.0, None), (0, None), (None, None), ("x", None)):
            self.assertEqual(F.wddm_reserve_floor_mib(gib), want, gib)
        src = (TERMINAL.parent / "engine" / "include" / "strata" / "core" / "low_vram_rules.hpp").read_text(encoding="utf-8")
        for name, number in (("kWddmFloor16GPlusMib", 1280), ("kWddmFloor10To12GMib", 960), ("kWddmFloor6To8GMib", 640)):
            self.assertRegex(src, rf"constexpr int {name}\s*=\s*{number};")

    def test_only_the_512_of_setup_is_raised(self):
        out, mib = F.raised_default_vram_reserve(ISSUE_ARGS, 16.0)
        self.assertEqual(mib, 1280)
        self.assertEqual(value(out, "--vram-reserve-mib"), "1280")
        self.assertEqual(len(out), len(ISSUE_ARGS))
        self.assertEqual([a for a, b in zip(out, ISSUE_ARGS) if a != b], ["1280"])
        self.assertEqual(F.raised_default_vram_reserve(ISSUE_ARGS, 12.0)[1], 960)
        self.assertEqual(F.raised_default_vram_reserve(ISSUE_ARGS, 8.0)[1], 640)

    def test_another_number_a_small_card_and_an_unknown_card_stay(self):
        for n in ("0", "700", "1536", "2048", "2560"):
            args = ["--expert-cache", "auto", "--vram-reserve-mib", n, "--spec", "2"]
            self.assertEqual(F.raised_default_vram_reserve(args, 16.0), (args, None), n)
        self.assertEqual(F.raised_default_vram_reserve(ISSUE_ARGS, 4.0), (ISSUE_ARGS, None))
        self.assertEqual(F.raised_default_vram_reserve(ISSUE_ARGS, None), (ISSUE_ARGS, None))

    def test_the_persons_own_512_stays(self):
        args = ["--vram-reserve-mib", "512"]
        self.assertEqual(F.raised_default_vram_reserve(args, 16.0, ["--vram-reserve-mib", "512"]), (args, None))
        self.assertEqual(F.raised_default_vram_reserve(["--spec", "2"], 16.0), (["--spec", "2"], None))


class WindowsStart(unittest.TestCase):
    def test_the_issue_start_gets_1280_not_512(self):
        out = K.with_windows_vram_rule(gguf_cfg(), list(ISSUE_ARGS), windows=True, discrete=True, vram_gib=16.0, announce=False)
        self.assertEqual(value(out, "--vram-reserve-mib"), "1280")
        self.assertEqual(value(out, "--expert-cache"), "auto")
        self.assertEqual(value(out, "--kv-resident"), "32768")

    def test_the_line_says_what_happened_once(self):
        with mock.patch("builtins.print") as printed:
            K.with_windows_vram_rule(gguf_cfg(), list(ISSUE_ARGS), windows=True, discrete=True, vram_gib=16.0)
        self.assertEqual(printed.call_count, 1)
        self.assertIn("1280 MiB", printed.call_args[0][0])
        with mock.patch("builtins.print") as printed:                 # a card whose size is not known: nothing changes, nothing said
            same = K.with_windows_vram_rule(gguf_cfg(), list(ISSUE_ARGS), windows=True, discrete=True, vram_gib=0.0, announce=True)
        self.assertEqual(same, ISSUE_ARGS)
        self.assertEqual(printed.call_count, 0)

    def test_nothing_else_changes_the_start(self):
        for what, cfg, kw in (("linux", gguf_cfg(), dict(windows=False, discrete=True)),
                              ("an integrated GPU", gguf_cfg(), dict(windows=True, discrete=False)),
                              ("a Mac", gguf_cfg(backend="metal"), dict(windows=True, discrete=True)),
                              ("a .strata build on the standalone host (AMD: the only backend that still has it)", {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "backend": "hip", "model_name": F.model_key("Compact"),
                                                   "args": list(ISSUE_ARGS)}, dict(windows=True, discrete=True)),
                              ("switched off in the config", gguf_cfg(memory_guard=False), dict(windows=True, discrete=True)),
                              ("not a Qwen4 model", {"exe": "x", "arch": "other", "backend": "hip", "args": list(ISSUE_ARGS)}, dict(windows=True, discrete=True))):
            self.assertEqual(K.with_windows_vram_rule(cfg, list(ISSUE_ARGS), announce=False, vram_gib=16.0, **kw), ISSUE_ARGS, what)

    def test_the_environment_switch_turns_it_off(self):
        with mock.patch.dict("os.environ", {"STRATA_NO_QWEN4_MEMORY_GUARD": "1"}):
            self.assertEqual(K.with_windows_vram_rule(gguf_cfg(), list(ISSUE_ARGS), windows=True, discrete=True, vram_gib=16.0, announce=False), ISSUE_ARGS)
            self.assertEqual(K.ram_keep_for(gguf_cfg(), ISSUE_ARGS, ram_gib=31.1, windows=True, discrete=True), 0)

    def test_the_persons_own_reserve_stays(self):
        cfg = gguf_cfg(user_args=["--vram-reserve-mib", "512"])
        self.assertEqual(K.with_windows_vram_rule(cfg, list(ISSUE_ARGS), windows=True, discrete=True, vram_gib=16.0, announce=False), ISSUE_ARGS)
        args = ["--expert-cache", "auto", "--vram-reserve-mib", "1024", "--spec", "2"]
        cfg = gguf_cfg(user_args=["--vram-reserve-mib", "1024"], args=list(args))
        self.assertEqual(K.with_windows_vram_rule(cfg, list(args), windows=True, discrete=True, vram_gib=16.0, announce=False), args)

    def test_extra_args_applies_it_at_the_end_of_the_start(self):
        cfg = gguf_cfg()
        with mock.patch.object(K, "_is_windows", lambda: True), mock.patch.object(K, "windows_discrete_card", lambda c: True), mock.patch.object(K, "windows_card_gib", lambda c: 16.0):
            out = K.extra_args(cfg, list(ISSUE_ARGS), announce=False)
        self.assertEqual(value(out, "--vram-reserve-mib"), "1280")
        with mock.patch.object(K, "_is_windows", lambda: False):
            self.assertEqual(value(K.extra_args(cfg, list(ISSUE_ARGS), announce=False), "--vram-reserve-mib"), "512")


class RamKept(unittest.TestCase):
    def keep(self, cfg=None, args=ISSUE_ARGS, ram=31.1, **kw):
        kw.setdefault("windows", True)
        kw.setdefault("discrete", True)
        with mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("STRATA_RAM_KEEP_GIB", None)
            return K.ram_keep_for(cfg or gguf_cfg(), list(args), ram_gib=ram, **kw)

    def test_a_31_gb_pc_keeps_7_gib(self):
        self.assertEqual(self.keep(), 7)
        self.assertEqual(self.keep(ram=16), 5)
        self.assertEqual(self.keep(ram=64), 8)

    def test_not_on_linux_not_on_a_shared_pool_not_on_a_mac_not_on_a_strata_build(self):
        self.assertEqual(self.keep(windows=False), 0)
        self.assertEqual(self.keep(discrete=False), 0)
        self.assertEqual(self.keep(gguf_cfg(backend="metal")), 0)
        self.assertEqual(self.keep({"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "backend": "cuda", "model_name": F.model_key("Balanced"), "args": []}), 0)

    def test_linux_is_off_by_default_and_the_same_numbers_when_asked_for(self):
        """#8271 (2x RX 6800, 64 GB, 36 GB in use) and #7302 (a kernel bug of locked memory) are not RAM running out: no default there.  A person who wants the rules asks."""
        self.assertEqual(self.keep(windows=False), 0)
        self.assertEqual(self.keep(gguf_cfg(memory_guard=True), windows=False), 7)
        self.assertEqual(self.keep(gguf_cfg(memory_guard=True), windows=False, ram=64), 8)
        with mock.patch.dict("os.environ", {"STRATA_QWEN4_MEMORY_GUARD": "1"}):
            self.assertEqual(K.ram_keep_for(gguf_cfg(), list(ISSUE_ARGS), ram_gib=31.1, windows=False, discrete=True), 7)
        self.assertEqual(self.keep(gguf_cfg(memory_guard=False), windows=False), 0)
        self.assertEqual(self.keep(gguf_cfg(memory_guard=True), windows=False, discrete=False), 0)          # not on a shared pool
        floor = K.ram_floor_args(gguf_cfg(memory_guard=True), list(ISSUE_ARGS), ram_gib=31.1, windows=False, discrete=True)
        self.assertEqual(value(floor, F.RAM_KEEP_FLOOR_FLAG), str(7 * 1024))
        # the video-memory rule is Windows's own, whatever was asked on Linux
        same = K.with_windows_vram_rule(gguf_cfg(memory_guard=True), list(ISSUE_ARGS), windows=False, discrete=True, vram_gib=16.0, announce=False)
        self.assertEqual(same, ISSUE_ARGS)

    def test_the_persons_own_ram_choice_wins(self):
        for flag in F.RAM_OWN_FLAGS:
            self.assertEqual(self.keep(args=[*ISSUE_ARGS, flag, "10"]), 0, flag)
        self.assertEqual(self.keep(gguf_cfg(env={"STRATA_RAM_KEEP_GIB": "10"})), 10)
        self.assertEqual(self.keep(gguf_cfg(env={"STRATA_RAM_KEEP_GIB": "0"})), 0)
        with mock.patch.dict("os.environ", {"STRATA_RAM_KEEP_GIB": "9"}):
            self.assertEqual(K.ram_keep_for(gguf_cfg(), list(ISSUE_ARGS), ram_gib=31.1, windows=True, discrete=True), 9)

    def test_an_unreadable_ram_keeps_nothing_and_never_fails(self):
        self.assertEqual(self.keep(ram=0), 0)

    def test_the_environment_gets_the_number_once(self):
        env = {"PATH": "x"}
        with mock.patch("builtins.print") as printed:
            K.with_ram_keep_env(gguf_cfg(), list(ISSUE_ARGS), env, ram_gib=31.1, windows=True, discrete=True)
        self.assertEqual(env["STRATA_RAM_KEEP_GIB"], "7")
        self.assertEqual(printed.call_count, 1)
        again = dict(env, STRATA_RAM_KEEP_GIB="3")
        K.with_ram_keep_env(gguf_cfg(), list(ISSUE_ARGS), again, ram_gib=31.1, windows=True, discrete=True, announce=False)
        self.assertEqual(again["STRATA_RAM_KEEP_GIB"], "3")                   # the app's or the person's value is never replaced
        off = {}
        K.with_ram_keep_env(gguf_cfg(), list(ISSUE_ARGS), off, ram_gib=31.1, windows=False, discrete=True, announce=False)
        self.assertEqual(off, {})

    def test_the_conversation_cache_keeps_the_same_ram(self):
        out = K.ram_floor_args(gguf_cfg(), list(ISSUE_ARGS), ram_gib=31.1, windows=True, discrete=True)
        self.assertEqual(value(out, F.RAM_KEEP_FLOOR_FLAG), str(7 * 1024))
        self.assertEqual(out[:len(ISSUE_ARGS)], ISSUE_ARGS)
        mine = [*ISSUE_ARGS, F.RAM_KEEP_FLOOR_FLAG, "4096"]
        self.assertEqual(K.ram_floor_args(gguf_cfg(), list(mine), ram_gib=31.1, windows=True, discrete=True), mine)
        self.assertEqual(K.ram_floor_args(gguf_cfg(), list(ISSUE_ARGS), takes_flag=lambda f: False, ram_gib=31.1, windows=True, discrete=True), ISSUE_ARGS)
        self.assertEqual(K.ram_floor_args(gguf_cfg(), list(ISSUE_ARGS), ram_gib=31.1, windows=False, discrete=True), ISSUE_ARGS)
        self.assertEqual(K.ram_floor_args(gguf_cfg(), [*ISSUE_ARGS, "--ram-keep-gib", "6"], ram_gib=31.1, windows=True, discrete=True), [*ISSUE_ARGS, "--ram-keep-gib", "6"])


class StrataBuildsOnWindows(unittest.TestCase):
    """The .strata builds: the engine's own RAM reserve is 2 GiB; a Windows start with an engine that takes `--ram-reserve-mib` (0.1.75) asks for a fifth of the RAM, as the app does."""
    CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": F.ARCH, "backend": "cuda", "model_name": F.model_key("Balanced"), "args": []}

    def reserve(self, out=("--model", "m.strata"), ready=True, **kw):
        kw.setdefault("windows", True)
        kw.setdefault("discrete", True)
        kw.setdefault("ram_gib", 31.1)
        with mock.patch.object(F, "ram_reserve_flag_ready", lambda: ready):
            return K._with_windows_ram_reserve(list(out), dict(self.CFG, **kw.pop("cfg", {})), "Balanced", announce=False, **kw)

    def test_a_31_gb_pc_keeps_a_fifth(self):
        out = self.reserve()
        self.assertEqual(value(out, "--ram-reserve-mib"), str(F.qwen4_ram_reserve_mib("work", 31.1)))
        self.assertEqual(out[:2], ["--model", "m.strata"])

    def test_the_released_engine_linux_a_shared_pool_and_the_persons_own_number_are_as_they_were(self):
        self.assertEqual(self.reserve(ready=False), ["--model", "m.strata"])
        self.assertEqual(self.reserve(windows=False), ["--model", "m.strata"])
        self.assertEqual(self.reserve(discrete=False), ["--model", "m.strata"])
        self.assertEqual(self.reserve(cfg={"memory_guard": False}), ["--model", "m.strata"])
        self.assertEqual(self.reserve(out=("--ram-reserve-mib", "2048")), ["--ram-reserve-mib", "2048"])
        self.assertEqual(self.reserve(out=("--ram-budget-mib", "8000")), ["--ram-budget-mib", "8000"])
        self.assertEqual(self.reserve(cfg={"backend": "metal"}), ["--model", "m.strata"])

    def test_the_gguf_build_is_not_touched_here(self):
        with mock.patch.object(F, "ram_reserve_flag_ready", lambda: True):
            self.assertEqual(K._with_windows_ram_reserve(["--native", "t.gguf"], gguf_cfg(), None, windows=True, discrete=True, ram_gib=31.1, announce=False), ["--native", "t.gguf"])


class ServerStart(unittest.TestCase):
    """The real server functions: the environment of the engine and the argument list the start builds."""

    def test_child_env_carries_the_number_on_windows_only(self):
        from serve import server
        cfg = gguf_cfg()
        with mock.patch.object(K, "_is_windows", lambda: True), mock.patch.object(K, "windows_discrete_card", lambda c: True), \
                mock.patch("strata_control.conversation_cache_size.host_ram_mib", lambda: (31.1 * 1024, 20 * 1024.0)), \
                mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("STRATA_RAM_KEEP_GIB", None)
            self.assertEqual(server.child_env(cfg).get("STRATA_RAM_KEEP_GIB"), "7")
            self.assertEqual(server.child_env(gguf_cfg(env={"STRATA_RAM_KEEP_GIB": "6"})).get("STRATA_RAM_KEEP_GIB"), "6")
        with mock.patch.object(K, "_is_windows", lambda: False), mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("STRATA_RAM_KEEP_GIB", None)
            self.assertNotIn("STRATA_RAM_KEEP_GIB", server.child_env(cfg))
        other = {"arch": "something-else", "backend": "hip", "args": []}
        with mock.patch.object(K, "_is_windows", lambda: True), mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("STRATA_RAM_KEEP_GIB", None)
            self.assertNotIn("STRATA_RAM_KEEP_GIB", server.child_env(other))

    def test_the_issue_start_end_to_end(self):
        """The #8413 start: 1280 for the card instead of 512, 7 GiB kept (31.1 GB), the conversation cache floor at 7 GiB."""
        from serve import server
        cfg = gguf_cfg()
        with mock.patch.object(K, "_is_windows", lambda: True), mock.patch.object(K, "windows_discrete_card", lambda c: True), mock.patch.object(K, "windows_card_gib", lambda c: 16.0), \
                mock.patch("strata_control.conversation_cache_size.host_ram_mib", lambda: (31.1 * 1024, 20 * 1024.0)), \
                mock.patch.object(server, "engine_has_text", lambda exe, needle: True), \
                mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("STRATA_RAM_KEEP_GIB", None)
            try:
                args = server.engine_args(cfg, "C:/e/strata.exe", announce=False)
            except Exception as e:                                           # noqa: BLE001 - the generic start needs files of a real install in places; the unit tests above hold the rule
                self.skipTest(f"the generic start needs an install here: {type(e).__name__}")
        self.assertEqual(value(args, "--vram-reserve-mib"), "1280")
        self.assertEqual(value(args, F.RAM_KEEP_FLOOR_FLAG), str(7 * 1024))


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux KFD GPU ordinals")
class LinuxHipHybridGuard(unittest.TestCase):
    def setUp(self):
        import os
        import tempfile

        from serve import server
        from strata_control import engine_component

        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        topology = Path(td.name)
        for node, version, units in ((0, 0, 0), (1, 110000, 96), (2, 100306, 2), (3, 120001, 64)):
            folder = topology / str(node)
            folder.mkdir()
            (folder / "properties").write_text(f"gfx_target_version {version}\nsimd_count {units}\n", encoding="utf-8")
        read_archs = server.hip_gpu_archs
        read_all_archs = engine_component.hip_archs_present
        for patch in (
            mock.patch.object(server, "hip_gpu_archs", lambda: read_archs(str(topology))),
            mock.patch.object(engine_component, "hip_archs_present", lambda: read_all_archs(str(topology))),
            mock.patch.object(server, "engine_has_text", return_value=True),
            mock.patch("strata_control.conversation_cache_size.host_ram_mib", return_value=(128 * 1024, 20 * 1024)),
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "CUDA_VISIBLE_DEVICES",
                    "STRATA_NO_QWEN4_MEMORY_GUARD", "STRATA_QWEN4_MEMORY_GUARD", "STRATA_RAM_KEEP_GIB"):
            os.environ.pop(key, None)
        self.server = server

    def test_selected_discrete_card_keeps_ram_in_env_and_args(self):
        cfg = gguf_cfg(memory_guard=True, gpu=0)
        env = self.server.child_env(cfg)
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "0")
        self.assertEqual(env.get("STRATA_RAM_KEEP_GIB"), "8")
        argv = self.server.engine_args(cfg, announce=False)
        self.assertEqual(value(argv, F.RAM_KEEP_FLOOR_FLAG), "8192")

    def test_shared_unknown_and_remapped_devices_keep_the_guard_off(self):
        for opts in ({"gpu": 1}, {"gpu": [0, 1], "gpu_order": "as_given"}, {"gpu": 7}, {},
                     {"gpu": 0, "env": {"HIP_VISIBLE_DEVICES": "1"}},
                     {"gpu": 0, "env": {"HIP_VISIBLE_DEVICES": ""}},
                     {"gpu": 0, "env": {"HIP_VISIBLE_DEVICES": "broken"}},
                     {"gpu": 0, "env": {"ROCR_VISIBLE_DEVICES": "1,0"}}):
            with self.subTest(opts=opts):
                cfg = gguf_cfg(memory_guard=True, **opts)
                self.assertEqual(K.ram_floor_args(cfg, list(ISSUE_ARGS), ram_gib=128, windows=False), ISSUE_ARGS)

    def test_selecting_two_discrete_cards_needs_no_stage_order_probe(self):
        selected = gguf_cfg(memory_guard=True, gpu=[0, 2])
        with mock.patch.object(self.server, "ordered_gpus", side_effect=AssertionError("order is irrelevant")):
            args = K.ram_floor_args(selected, list(ISSUE_ARGS), ram_gib=128, windows=False)
        self.assertEqual(value(args, F.RAM_KEEP_FLOOR_FLAG), "8192")

    def test_profile_ordinal_wins_over_the_gpu_index_and_shell_mask(self):
        cfg = gguf_cfg(memory_guard=True, gpu=1, hip_ordinal=0)
        with mock.patch.dict("os.environ", {"HIP_VISIBLE_DEVICES": "1"}):
            argv = self.server.engine_args(cfg, announce=False)
            self.assertEqual(value(argv, F.RAM_KEEP_FLOOR_FLAG), "8192")
            self.assertEqual(self.server.child_env(cfg)["HIP_VISIBLE_DEVICES"], "0")

    def test_inherited_mask_applies_without_a_profile_selection(self):
        cfg = gguf_cfg(memory_guard=True)
        with mock.patch.dict("os.environ", {"HIP_VISIBLE_DEVICES": "0"}):
            argv = self.server.engine_args(cfg, announce=False)
        self.assertEqual(value(argv, F.RAM_KEEP_FLOOR_FLAG), "8192")

    def test_launch_selector_precedence_and_opt_in(self):
        selected = gguf_cfg(memory_guard=True, gpu=1, env={"HIP_VISIBLE_DEVICES": "0", "STRATA_RAM_KEEP_GIB": "8"})
        argv = self.server.engine_args(selected, announce=False)
        self.assertEqual(value(argv, F.RAM_KEEP_FLOOR_FLAG), "8192")
        selected["memory_guard"] = False
        self.assertIsNone(value(self.server.engine_args(selected, announce=False), F.RAM_KEEP_FLOOR_FLAG))


if __name__ == "__main__":
    unittest.main()
