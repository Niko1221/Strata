"""`--set` / STRATA_SET routing: the names the engine's own flag list does not have are warned and dropped, never
fabricated into engine flags (the documented "unknown names get a warning, not a refusal"), while valid engine settings,
Strata's server options and STRATA_* environment names keep their handling.

The 12-case matrix of the STRATA_SET routing audit (Gate 0 §D), GPU-free and unit-level: parse (split_setting),
the surface check (split_set_flags), the run config (derive_config) and the engine argv (serve.server.engine_args).
Invariant: an invalid flag is never fabricated into engine argv and never silently accepted — every rejection names
the offending key. Strata's own flags for the family (not supplied by --set) are not checked: they are not the
person's to mistype."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest import mock

from strata_cli.launch import settings as S
from strata_cli.launch.runner import LaunchError, Runner, derive_config, take_server_options
from strata_control import tune_knobs
from tests.terminal.launch_support import HW_12, Home, catalog

#: A flash-next engine's flag list, as `strata tune` reads it (params.flag_list): the names the engine documents.
FLASH_NEXT_SURFACE = ["--max-context", "--mtp", "--mtp-depth", "--prefill", "--prompt-cache-spread", "--spec", "--spec-min-p"]
#: Several families' own options, all engine flags of the engine that runs them.
MULTI_FAMILY_SURFACE = ["--kv", "--max-context", "--mtp", "--mtp-depth", "--mtp-dir", "--parallel", "--prefill",
                        "--skip-tau", "--spec", "--spec-min-p", "--vision-device"]

FLASH_NEXT_BASE = {"exe": "component:strata-engine", "arch": "qwen3.5",
                   "args": ["--native", "qwen.gguf", "--max-context", "32768"]}
QWEN4_BASE = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite",
              "args": ["--native", "model.gguf", "--max-context", "32768"]}


def argv_of(cfg: dict) -> list[str]:
    from serve import server as SRV
    return [str(a) for a in SRV.engine_args(cfg, announce=False)]


class SetFlagSplitting(unittest.TestCase):
    """Cases 5, 6, 8, 9: what split_setting and as_argv_changes do with the shapes of a --set entry."""

    def test_case5_malformed_names_are_refused_at_parse(self):
        for text in ("=1", "bad key=1", "a!=1", "--=1", ""):
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as cm:
                    S.split_setting(text)
                self.assertIn("setting name", str(cm.exception))            # "an empty setting name" or "... is not a setting name"

    def test_case6_empty_value_is_no_change_for_a_valued_flag(self):
        # #3504: an empty value for an option that takes one is no change, never a bare flag.
        self.assertEqual(S.split_setting("prefill="), ("--prefill", ""))
        self.assertEqual(S.as_argv_changes({"--prefill": ""}, frozenset()), ({}, {}))
        # the check still knows the name: it passes the surface check and simply changes nothing
        kept, notes = S.split_set_flags({"--prefill": ""}, ("--prefill",), FLASH_NEXT_SURFACE)
        self.assertEqual(kept, {"--prefill": ""})
        self.assertEqual(notes, [])

    def test_case8_whitespace_and_prefix_normalisation(self):
        self.assertEqual(S.split_setting(" prefill = 65536 "), ("--prefill", "65536"))
        self.assertEqual(S.split_setting("--prefill=65536"), S.split_setting("prefill=65536"))
        self.assertEqual(S.split_setting("  --kv-grow "), ("--kv-grow", ""))
        # a name with a capital letter is an environment name, not a flag (IGC_EnableDPEmulation, ONEAPI_DEVICE_SELECTOR, ...)
        self.assertEqual(S.split_setting("PREFILL=1"), ("PREFILL", "1"))

    def test_case9_missing_value_never_makes_a_bare_flag(self):
        # a valued option without a value changes nothing (#3504); a bool flag without a value is present; a word flag keeps its word rule
        self.assertEqual(S.as_argv_changes({"--prefill": ""}, frozenset()), ({}, {}))
        self.assertEqual(S.as_argv_changes({"--kv-grow": ""}, frozenset({"--kv-grow"})), ({"--kv-grow": True}, {}))
        self.assertEqual(S.as_argv_changes({"--draft": ""}, frozenset()), ({}, {}))          # WORD_VALUE_FLAGS: an empty value is no change
        self.assertEqual(S.as_argv_changes({"--draft": "on"}, frozenset()), ({"--draft": "on"}, {}))


class SetFlagSurfaceCheck(unittest.TestCase):
    """Cases 1, 2, 3, 4, 7, 11, 12: split_set_flags against the engine's flag list, and what the engine never sees."""

    def test_case1_valid_engine_setting_routes_unchanged(self):
        extra = S.settings_from_pairs(["prefill=65536"])
        kept, notes = S.split_set_flags(extra, tuple(extra), FLASH_NEXT_SURFACE)
        self.assertEqual(kept, {"--prefill": "65536"})
        self.assertEqual(notes, [])
        changes, env = S.as_argv_changes(kept, tune_knobs.BOOL_FLAGS)
        self.assertEqual(tune_knobs.apply_to_argv(["--native", "q.gguf"], changes), ["--native", "q.gguf", "--prefill", "65536"])
        self.assertEqual(env, {})

    def test_case2_keys_of_several_families_all_pass(self):
        extra = {"--kv": "q8_0", "--mtp": "1", "--parallel": "4", "--skip-tau": "0.05", "--spec-min-p": "0.5", "--prefill": "8192"}
        kept, notes = S.split_set_flags(extra, tuple(extra), MULTI_FAMILY_SURFACE)
        self.assertEqual(kept, extra)
        self.assertEqual(notes, [])

    def test_case3_family_key_is_dropped_and_named_never_fabricated(self):
        # the M021 defect: `--set qwen4_mtp=/path` became the engine flag --qwen4-mtp and stopped the start.
        extra = S.settings_from_pairs(["qwen4_mtp=/path"])
        self.assertEqual(extra, {"--qwen4-mtp": "/path"})                    # split_setting alone fabricates the flag
        kept, notes = S.split_set_flags(extra, tuple(extra), FLASH_NEXT_SURFACE)
        self.assertEqual(kept, {})
        self.assertEqual(len(notes), 1)
        self.assertIn("--qwen4-mtp", notes[0])                               # every rejection names the offending key
        self.assertNotIn("--qwen4-mtp", str(kept))

    def test_case4_wrong_family_key_is_dropped_beside_a_valid_one(self):
        extra = {"--mtp": "1", "--ling32-mtp": "/x"}
        kept, notes = S.split_set_flags(extra, tuple(extra), FLASH_NEXT_SURFACE)
        self.assertEqual(kept, {"--mtp": "1"})                               # the valid key survives untouched
        self.assertEqual(len(notes), 1)
        self.assertIn("--ling32-mtp", notes[0])

    def test_case7_duplicate_keys_are_deterministic_last_wins(self):
        self.assertEqual(S.settings_from_pairs(["prefill=1", "prefill=2"]), {"--prefill": "2"})
        keys = tuple(dict.fromkeys([*S.settings_from_pairs(["prefill=1"]), *S.settings_from_pairs(["prefill=2"])]))
        self.assertEqual(keys, ("--prefill",))                               # set_keys keeps one name per setting

    def test_case11_mixed_valid_and_invalid_keeps_the_valid_and_names_the_dropped(self):
        extra = S.settings_from_pairs(["prefill=8192", "qwen4_mtp=/x"])
        kept, notes = S.split_set_flags(extra, tuple(extra), FLASH_NEXT_SURFACE)
        self.assertEqual(kept, {"--prefill": "8192"})                        # the valid part is applied, not refused
        self.assertEqual(len(notes), 1)
        self.assertIn("--qwen4-mtp", notes[0])
        self.assertIn("continues without it", notes[0])                      # the warning says what happened, never that it was applied

    def test_case12_aliases_env_names_and_the_closest_name(self):
        self.assertEqual(S.split_setting("--prefill=8192"), S.split_setting("prefill=8192"))     # the -- prefix is an alias
        env = S.settings_from_pairs(["STRATA_X=1"])
        kept, notes = S.split_set_flags(env, tuple(env), FLASH_NEXT_SURFACE)
        self.assertEqual(kept, {"STRATA_X": "1"})                            # STRATA_* names are environment changes, never flags
        self.assertEqual(notes, [])
        self.assertEqual(S.as_argv_changes(kept, tune_knobs.BOOL_FLAGS), ({}, {"STRATA_X": "1"}))
        # a near match is suggested, as params.check_name does for the Advanced screen
        kept, notes = S.split_set_flags({"--mtqp": "1"}, ("--mtqp",), FLASH_NEXT_SURFACE)
        self.assertEqual(kept, {})
        self.assertIn("Did you mean --mtp?", notes[0])

    def test_unknown_surface_is_fail_open(self):
        # the engine's list cannot be read here (no engine, --help unreadable): nothing is checked, the engine's own
        # "unknown argument" error stays the backstop
        extra = {"--qwen4-mtp": "/x", "--prefill": "1"}
        kept, notes = S.split_set_flags(extra, tuple(extra), None)
        self.assertEqual(kept, extra)
        self.assertEqual(notes, [])

    def test_keys_the_person_did_not_supply_are_not_checked(self):
        # Strata's own flags for the family ride in the same table: a name the engine's list does not have is only
        # checked when --set or the Advanced screen supplied it
        extra = {"--pool-cores": "2,4,6", "--prefill": "1"}
        kept, notes = S.split_set_flags(extra, ("--prefill",), FLASH_NEXT_SURFACE)
        self.assertEqual(kept, extra)
        self.assertEqual(notes, [])

    def test_server_options_are_not_engine_flags(self):
        # --idle-unload is a Strata server setting (SERVER_CONFIG_OPTIONS), not an engine flag: it passes the check
        extra = {"--idle-unload": "300", "--prefill": "1"}
        kept, notes = S.split_set_flags(extra, tuple(extra), FLASH_NEXT_SURFACE, frozenset({"--idle-unload"}))
        self.assertEqual(kept, extra)
        self.assertEqual(notes, [])


class SetRoutingEndToEnd(unittest.TestCase):
    """The run config and the engine argv: what the person's choices become at the engine's door."""

    def test_case1_valid_setting_reaches_the_engine_args(self):
        base = dict(FLASH_NEXT_BASE)
        extra = S.settings_from_pairs(["prefill=65536"])
        s = S.LaunchSettings(extra=extra, set_keys=tuple(extra))
        kept, notes = S.split_set_flags(extra, s.set_keys, FLASH_NEXT_SURFACE)
        self.assertEqual(notes, [])
        cfg = derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS, extra=kept)
        self.assertIn("--prefill", argv_of(cfg))
        self.assertEqual(argv_of(cfg)[argv_of(cfg).index("--prefill") + 1], "65536")

    def test_case3_fabricated_flag_never_reaches_the_engine_args(self):
        base = dict(FLASH_NEXT_BASE)
        extra = S.settings_from_pairs(["qwen4_mtp=/path"])
        s = S.LaunchSettings(extra=extra, set_keys=tuple(extra))
        kept, notes = S.split_set_flags(extra, s.set_keys, FLASH_NEXT_SURFACE)
        cfg = derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS, extra=kept)
        self.assertNotIn("--qwen4-mtp", argv_of(cfg))                        # the fixed path: the flag is never fabricated
        # the defect this pins: without the check the same entry lands in the engine args and the engine refuses to start
        raw = derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS)
        self.assertIn("--qwen4-mtp", argv_of(raw))

    def test_case11_mixed_entry_starts_without_the_dropped_flag(self):
        base = dict(QWEN4_BASE)
        extra = S.settings_from_pairs(["prefill=8192", "qwen4_mtp=/x"])
        s = S.LaunchSettings(extra=extra, set_keys=tuple(extra))
        kept, notes = S.split_set_flags(extra, s.set_keys, FLASH_NEXT_SURFACE)
        cfg = derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS, extra=kept)
        argv = argv_of(cfg)
        self.assertIn("--prefill", argv)                                     # the valid part is applied
        self.assertNotIn("--qwen4-mtp", argv)                                # the invalid part never reaches the engine
        self.assertEqual(len(notes), 1)

    def test_case10_server_option_values_are_checked_the_engine_flag_values_are_not(self):
        # the one value check on this path: a server option's number (take_server_options). An engine flag's value
        # format is not checked here — the engine's own error is the backstop (value-format validation is a separate concern)
        self.assertEqual(take_server_options({"--idle-unload": "300"}), {"idle_unload_s": 300})
        self.assertEqual(take_server_options({"--idle-unload": None}), {"idle_unload_s": None})   # "off" becomes None in as_argv_changes
        changes, _ = S.as_argv_changes({"--idle-unload": "off"}, tune_knobs.BOOL_FLAGS)
        self.assertEqual(take_server_options(changes), {"idle_unload_s": None})                   # the whole path: "--set idle-unload=off" removes the key
        with self.assertRaises(LaunchError) as cm:
            take_server_options({"--idle-unload": "abc"})
        self.assertIn("idle-unload=abc is not a number of seconds", cm.exception.text)
        changes, _ = S.as_argv_changes({"--vram-reserve-mib": "abc"}, tune_knobs.BOOL_FLAGS)
        self.assertEqual(changes, {"--vram-reserve-mib": "abc"})             # passes through as typed, engine decides


class RunnerSurfaceResolution(unittest.TestCase):
    """Runner._set_flag_surface: the engine's list for this launch's run config, and the fail-open paths."""

    def test_no_engine_named_means_no_check(self):
        r = Runner(S.LaunchSettings())
        self.assertIsNone(r._set_flag_surface({}))
        self.assertIsNone(r._set_flag_surface({"args": []}))

    def test_the_surface_is_the_run_config_engine_read(self):
        r = Runner(S.LaunchSettings())
        with mock.patch("strata_control.engine_component.expand", return_value="/opt/strata/strata-engine") as expand, \
             mock.patch("strata_cli.launch.params.flag_list", return_value=["--prefill", "--mtp"]) as flag_list:
            surface = r._set_flag_surface({"exe": "component:strata-engine"})
        self.assertEqual(surface, ["--prefill", "--mtp"])
        expand.assert_called_once_with("component:strata-engine", {"exe": "component:strata-engine"}, full=False)
        flag_list.assert_called_once_with("/opt/strata/strata-engine")

    def test_a_missing_or_unreadable_engine_means_no_check(self):
        from strata_control.engine_component import EngineMissing
        r = Runner(S.LaunchSettings())
        with mock.patch("strata_control.engine_component.expand", side_effect=EngineMissing("no engine here")):
            self.assertIsNone(r._set_flag_surface({"exe": "component:strata-engine"}))
        with mock.patch("strata_cli.launch.params.flag_list", return_value=None):
            self.assertIsNone(r._set_flag_surface({"exe": "/opt/strata/strata-engine"}))


class BuildConfigSaysAndDrops(unittest.TestCase):
    """The wiring in Runner.build_config: the dropped name is said (warn, names the key) and never reaches the config."""

    def test_dropped_key_is_warned_and_absent_from_the_written_config(self):
        events: list = []
        with Home() as home:
            base_path = home.base / "installed.json"
            base_path.write_text('{"exe": "component:strata-engine", "arch": "qwen3.5", "args": ["--native", "q.gguf"]}', encoding="utf-8")
            extra = S.settings_from_pairs(["prefill=8192", "qwen4_mtp=/x"])
            s = S.LaunchSettings(name="m023-set-routing", extra=extra, set_keys=tuple(extra))
            r = Runner(s, catalog=catalog(HW_12), emit=lambda e: events.append(e))
            with mock.patch.object(r, "_set_flag_surface", return_value=FLASH_NEXT_SURFACE):
                r.build_config(base_path)
            written = json.loads(Path(r.config_path).read_text(encoding="utf-8")) if r.config_path else {}
        warns = [e.text for e in events if e.level == "warn"]
        self.assertEqual(len(warns), 1)
        self.assertIn("--qwen4-mtp", warns[0])
        self.assertEqual(r.notices, warns)                                   # the notice travels with the result
        args = [str(a) for a in written.get("args") or []] + [str(a) for a in written.get("user_args") or []]
        self.assertNotIn("--qwen4-mtp", args)
        self.assertIn("--prefill", args)                                     # the valid part survives into the written config


if __name__ == "__main__":
    unittest.main()