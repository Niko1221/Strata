"""Regression tests for v0.2.48 -> v0.2.49 TUI `strata launch` regressions (#12789, #12784, #12792, #13338)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERM = Path(__file__).resolve().parents[2]
if str(TERM) not in sys.path:
    sys.path.insert(0, str(TERM))

from strata_cli.launch import params, runner, settings as S  # noqa: E402
from strata_control import glimmer_family as GF, prepared_files, tune_knobs, tuning  # noqa: E402


class TestGlimmerExtraDraft12789(unittest.TestCase):
    """#12789: `strata launch` must keep `--draft <file>` from a preset's Advanced extra on Muse-Glimmer."""

    def test_glimmer_keeps_explicit_draft_file_even_with_drafting_off(self):
        base = {
            "exe": "component:strata-glimmer",
            "arch": "muse-glimmer",
            "model_name": "muse-glimmer-1.5-30b-gsq-rco-iq3_xxs",
            "args": ["--model", "/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf", "--ctx", "131072"],
        }
        draft_file = "/models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
        s = S.LaunchSettings(
            family="glimmer",
            model="GSQ-RCO-IQ3_XXS",
            context=393216,
            kv="q4_0",
            vision="cpu",
            drafting="off",
            extra={"--draft": draft_file, "--draft-k": "4"},
            set_keys=("--draft", "--draft-k"),
        )
        cfg = runner.derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS)
        argv = [str(a) for a in cfg["args"]]
        self.assertIn("--draft", argv, argv)
        self.assertEqual(argv[argv.index("--draft") + 1], draft_file)
        self.assertIn("--draft-k", argv)
        self.assertEqual(argv[argv.index("--draft-k") + 1], "4")
        self.assertEqual(cfg.get(GF.DRAFT_CONFIG_KEY), draft_file)

    def test_non_inkling_non_glimmer_still_drops_inkling_draft_keyword(self):
        base = {
            "exe": "component:strata-engine",
            "model_name": "qwen3.8-flash-next-gyro-s",
            "args": ["--native", "/models/gyro.gguf", "--max-context", "32768"],
        }
        s = S.LaunchSettings(
            family="gyro",
            model="Gyro-S",
            extra={"--draft": "off"},
            set_keys=("--draft",),
        )
        cfg = runner.derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS)
        self.assertNotIn("--draft", [str(a) for a in cfg["args"]])


class TestSetFlags12784(unittest.TestCase):
    """#12784: `strata launch` must not drop `--conversation-spill-dir`, `--conversation-spill-persist`,
    `--vram-segment-mib`, or warn on `--conversation-cache-slots`."""

    FAKE_HELP = (
        "Usage: strata [options]\n"
        "  --vram-elastic          elastic VRAM (see --vram-segment-mib)\n"
        "  --conversation-cache-mib N  host RAM cache\n"
        "  --conversation-cache-slots N  slots\n"
    )

    def test_parse_help_and_known_flags_include_spill_and_segment_flags(self):
        names = {p.name for p in params.parse_help(self.FAKE_HELP)}
        for flag in (
            "--vram-reserve-mib",
            "--vram-reserve-later-mib",
            "--vram-segment-mib",
            "--conversation-cache-slots",
            "--conversation-spill-dir",
            "--conversation-spill-persist",
            "--conversation-spill-mib",
            "--conversation-spill-idle-s",
        ):
            self.assertIn(flag, names)
            self.assertIn(flag, params.known_flags())

    def test_engine_flag_inventory_probes_undocumented_spill_and_segment_flags(self):
        accepted = {"--vram-segment-mib", "--conversation-spill-dir", "--conversation-spill-persist"}

        def fake_run(cmd, **_kw):
            m = mock.Mock()
            if "--help" in cmd:
                m.stdout = ""
                m.stderr = self.FAKE_HELP
            else:
                flag = cmd[-1]
                m.stdout = ""
                m.stderr = f"{flag} needs a value" if flag in accepted else f"unknown argument: {flag}"
            return m

        with mock.patch("subprocess.run", side_effect=fake_run), \
             mock.patch.object(tuning, "engine_command", side_effect=lambda p: [str(p)]), \
             mock.patch.object(tuning, "engine_env", return_value={}):
            inv = tuning.engine_flag_inventory(Path("/fake/strata"))
        self.assertIsNotNone(inv)
        for flag in ("--conversation-cache-slots", "--conversation-spill-dir", "--conversation-spill-persist", "--vram-segment-mib"):
            self.assertIn(flag, inv)
        kept, notes = S.split_set_flags(
            {
                "--conversation-cache-slots": "2",
                "--conversation-spill-dir": "/tmp/spill",
                "--conversation-spill-persist": "on",
                "--vram-segment-mib": "128",
            },
            ("--conversation-cache-slots", "--conversation-spill-dir", "--conversation-spill-persist", "--vram-segment-mib"),
            inv,
        )
        self.assertEqual(notes, [])
        self.assertEqual(len(kept), 4)

    def test_12766_spill_mib_zero_and_idle_zero_pass_through_and_disable_persist(self):
        """#12766: `--set conversation-spill-mib=0` and `--set conversation-spill-idle-s=0` pass through launch
        undropped and prevent Qwen4's spill helper from adding `--conversation-spill-dir` / `--conversation-spill-persist`."""
        from serve import qwen4_kind

        accepted = {"--conversation-spill-mib", "--conversation-spill-idle-s"}

        def fake_run(cmd, **_kw):
            m = mock.Mock()
            if "--help" in cmd:
                m.stdout = ""
                m.stderr = self.FAKE_HELP
            else:
                flag = cmd[-1]
                m.stdout = ""
                m.stderr = f"{flag} needs a value" if flag in accepted else f"unknown argument: {flag}"
            return m

        with mock.patch("subprocess.run", side_effect=fake_run), \
             mock.patch.object(tuning, "engine_command", side_effect=lambda p: [str(p)]), \
             mock.patch.object(tuning, "engine_env", return_value={}):
            inv = tuning.engine_flag_inventory(Path("/fake/strata-q4-lite"))
        self.assertIsNotNone(inv)
        for flag in ("--conversation-spill-mib", "--conversation-spill-idle-s"):
            self.assertIn(flag, inv)
        kept, notes = S.split_set_flags(
            {"--conversation-spill-mib": "0", "--conversation-spill-idle-s": "0"},
            ("--conversation-spill-mib", "--conversation-spill-idle-s"),
            inv,
        )
        self.assertEqual(notes, [])
        self.assertEqual(kept, {"--conversation-spill-mib": "0", "--conversation-spill-idle-s": "0"})

        base = {
            "exe": "component:strata-q4-lite",
            "arch": "qwen4exp_q4_lite",
            "model_name": "qwen4-35b-a3b-compact",
            "args": ["--pack", "/models/qwen4-35b-a3b/main/compact", "--max-context", "65536"],
        }
        s = S.LaunchSettings(
            family="qwen4-35b-a3b",
            model="Compact",
            extra=dict(kept),
            set_keys=("--conversation-spill-mib", "--conversation-spill-idle-s"),
        )
        cfg = runner.derive_config(base, s, bool_flags=tune_knobs.BOOL_FLAGS)
        argv = [str(a) for a in cfg["args"]]
        self.assertIn("--conversation-spill-mib", argv)
        self.assertEqual(argv[argv.index("--conversation-spill-mib") + 1], "0")
        self.assertIn("--conversation-spill-idle-s", argv)
        self.assertEqual(argv[argv.index("--conversation-spill-idle-s") + 1], "0")
        final_args = qwen4_kind.conversation_spill_args(cfg, argv, takes_flag=lambda _f: True)
        self.assertNotIn("--conversation-spill-dir", final_args)
        self.assertNotIn("--conversation-spill-persist", final_args)


class TestDraftModelFlag13338(unittest.TestCase):
    """#13338: carried-forward Flash-Next engines list `--draft-model` only inline under `--draft`."""

    FAKE_HELP = (
        "Usage: strata [options]\n"
        "  --draft mtp|dflash2  the draft source (default mtp); dflash2 needs --draft-model PACK (tools/dflash2_pack.py)\n"
        "  --max-context N      maximum context length\n"
    )

    def test_parse_help_and_known_flags_include_draft_model(self):
        parsed = {p.name: p for p in params.parse_help(self.FAKE_HELP)}
        self.assertIn("--draft-model", parsed)
        self.assertEqual(parsed["--draft-model"].metavar, "PACK")
        self.assertIn("--draft-model", params.known_flags())

    def test_engine_flag_inventory_probes_inline_draft_model(self):
        for accepted, expect_kept in ((True, True), (False, False)):
            with self.subTest(accepted=accepted):
                def fake_run(cmd, **_kw):
                    m = mock.Mock()
                    if "--help" in cmd:
                        m.stdout = ""
                        m.stderr = self.FAKE_HELP
                    else:
                        flag = cmd[-1]
                        m.stdout = ""
                        m.stderr = (
                            f"{flag} needs a value"
                            if (accepted and flag == "--draft-model")
                            else f"unknown argument: {flag}"
                        )
                    return m

                with mock.patch("subprocess.run", side_effect=fake_run), \
                     mock.patch.object(tuning, "engine_command", side_effect=lambda p: [str(p)]), \
                     mock.patch.object(tuning, "engine_env", return_value={}):
                    inv = tuning.engine_flag_inventory(Path("/fake/strata"))
                self.assertIsNotNone(inv)
                self.assertEqual("--draft-model" in inv, expect_kept)
                kept, notes = S.split_set_flags(
                    {"--draft-model": "/packs/custom.pack"},
                    ("--draft-model",),
                    inv,
                )
                if expect_kept:
                    self.assertEqual(notes, [])
                    self.assertEqual(kept, {"--draft-model": "/packs/custom.pack"})
                else:
                    self.assertEqual(len(notes), 1)
                    self.assertIn("--draft-model", notes[0])
                    self.assertEqual(kept, {})

    def test_inkling_unknown_option_does_not_advertise_draft_model(self):
        def run(cmd, **kwargs):
            if cmd[-1] == "--help":
                return mock.Mock(stdout="", stderr="  --draft auto|dflash2|on|off\n")
            return mock.Mock(stdout="", stderr=f"unknown option: {cmd[-1]}\n", returncode=2)

        with mock.patch("subprocess.run", side_effect=run), \
             mock.patch.object(tuning, "engine_command", return_value=["strata-inkling"]), \
             mock.patch.object(tuning, "engine_env", return_value={}):
            self.assertEqual(tuning.engine_flag_inventory(Path("strata-inkling")), ["--draft"])

    def test_build_config_keeps_set_draft_model_when_engine_accepts_it(self):
        from tests.terminal.launch_support import HW_12, Home, catalog

        def fake_run(cmd, **_kw):
            m = mock.Mock()
            if "--help" in cmd:
                m.stdout = ""
                m.stderr = self.FAKE_HELP
            else:
                flag = cmd[-1]
                m.stdout = ""
                m.stderr = f"{flag} needs a value" if flag == "--draft-model" else f"unknown argument: {flag}"
            return m

        events: list = []
        with Home() as home:
            base_path = home.base / "installed.json"
            base_path.write_text(
                '{"exe": "component:strata-engine", "arch": "qwen3.5", "args": ["--native", "q.gguf"]}',
                encoding="utf-8",
            )
            extra = S.settings_from_pairs(["draft-model=/packs/custom.pack"])
            s = S.LaunchSettings(name="draft-model-13338", extra=extra, set_keys=tuple(extra))
            r = runner.Runner(s, catalog=catalog(HW_12), emit=lambda e: events.append(e))
            with mock.patch("strata_control.engine_component.expand", return_value="/fake/strata"), \
                 mock.patch("subprocess.run", side_effect=fake_run), \
                 mock.patch.object(tuning, "engine_command", side_effect=lambda p: [str(p)]), \
                 mock.patch.object(tuning, "engine_env", return_value={}):
                r.build_config(base_path)
            written = json.loads(Path(r.config_path).read_text(encoding="utf-8")) if r.config_path else {}
        warns = [e.text for e in events if e.level == "warn"]
        self.assertEqual(warns, [])
        args = [str(a) for a in written.get("args") or []]
        self.assertIn("--draft-model", args)
        self.assertEqual(args[args.index("--draft-model") + 1], "/packs/custom.pack")


class TestPreparedShaDiskCache12792(unittest.TestCase):
    """#12792: `prepared_files.full_sha256` persists fingerprints on disk across processes and invalidates on rewrite."""

    def test_disk_cache_hits_across_cleared_memory_and_invalidates_on_change(self):
        with tempfile.TemporaryDirectory() as td:
            state = Path(td) / "state"
            f = Path(td) / "shard1.gguf"
            data1 = b"A" * 8192 + b"M" * 8192 + b"Z" * 8192
            f.write_bytes(data1)
            expected1 = hashlib.sha256(data1).hexdigest()
            with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(state), "XDG_STATE_HOME": str(state)}), \
                 mock.patch.object(prepared_files, "_CACHE_MIN_BYTES", 1024):
                prepared_files._IDENTITY_CACHE.clear()
                prepared_files._DISK_CACHE.clear()
                prepared_files._DISK_CACHE_LOADED = None

                # First call hashes the file and writes prepared_sha_cache.json
                d1 = prepared_files.full_sha256(f)
                self.assertEqual(d1, expected1)
                self.assertTrue((state / "Strata" / "prepared_sha_cache.json").is_file()
                                or (state / "strata" / "prepared_sha_cache.json").is_file())

                # Simulate fresh process: clear in-memory caches; ensure only head+tail (<= 8192 B) are read, NOT full 24 KiB stream
                prepared_files._IDENTITY_CACHE.clear()
                prepared_files._DISK_CACHE.clear()
                prepared_files._DISK_CACHE_LOADED = None
                real_open = open
                bytes_read = 0

                class _CountingReader:
                    def __init__(self, fh):
                        self._fh = fh
                    def read(self, n=-1):
                        nonlocal bytes_read
                        chunk = self._fh.read(n)
                        bytes_read += len(chunk)
                        return chunk
                    def seek(self, *a, **kw):
                        return self._fh.seek(*a, **kw)
                    def __enter__(self):
                        return self
                    def __exit__(self, *a):
                        return self._fh.__exit__(*a)

                def counting_open(path, mode="r", *a, **kw):
                    fh = real_open(path, mode, *a, **kw)
                    if Path(path) == f and "b" in mode:
                        return _CountingReader(fh)
                    return fh

                with mock.patch("builtins.open", side_effect=counting_open):
                    d2 = prepared_files.full_sha256(f)
                self.assertEqual(d2, expected1)
                self.assertEqual(bytes_read, 8192, "disk cache hit should only read head+tail 4 KiB")

                # Modify file contents (same size, different middle + mtime bump): must re-hash and return new digest
                data2 = b"A" * 8192 + b"X" * 8192 + b"Z" * 8192
                f.write_bytes(data2)
                st = f.stat()
                os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
                expected2 = hashlib.sha256(data2).hexdigest()
                prepared_files._IDENTITY_CACHE.clear()
                prepared_files._DISK_CACHE.clear()
                prepared_files._DISK_CACHE_LOADED = None
                d3 = prepared_files.full_sha256(f)
                self.assertEqual(d3, expected2)
                self.assertNotEqual(d3, expected1)


if __name__ == "__main__":
    unittest.main()
