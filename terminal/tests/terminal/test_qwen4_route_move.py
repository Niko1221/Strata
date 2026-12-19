"""The one-time move of an installed Qwen4-35B-A3B .strata config from `strata-q4-lite` to the main `strata` route (owner, 2026-12-14: one engine, by itself, no download).

Verifies:
1. qwen4_move.of_config: a q4-lite v2 config on NVIDIA whose engine declares strata_q4s_tier needs the move; an engine without the word, AMD (hip), Intel (sycl) with pictures, a fitting v3, a config that is
   on the main route already, a run of several requests and the switch off do not.
2. setup.qwen4_route_move: the conversion is made from the files on the disk (every network and pip entry of setup.py refuses while it runs: nothing is downloaded), the config is written whole with a .bak, the picture setting (reader, budget), the draft
   layer's choice, the ui_* keys and the person's own args stay; a short disk, a failed conversion, a failed write and a missing reader leave the file untouched and the next call tries again.
3. The update step (updater._move_steps) runs after the engine steps, finds the configs when it runs, and never fails an update; the Control CLI (strata models move-to-main) and the models list row.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

import setup  # noqa: E402
from strata_cli import route_move_cmd  # noqa: E402
from strata_control import acquisition, qwen4_family as F, qwen4_move as M, updater, user_args  # noqa: E402

COMPACT = "Qwen4-35B-A3B-Compact.strata"
V2_BYTES = b"v2" * 500
V3_BYTES = b"v3" * 800
V2_SHA = hashlib.sha256(V2_BYTES).hexdigest()
V3_SHA = hashlib.sha256(V3_BYTES).hexdigest()
PINS_V3 = {COMPACT: (len(V3_BYTES), V3_SHA)}
PINS_V2 = {COMPACT: (len(V2_BYTES), V2_SHA)}
RICH = 10 ** 12
REAL_ENTRIES = (setup._urlopen, setup.qwen4_download, setup.pip_install)


def declares(*words):
    return mock.patch("strata_control.shape_engine.installed", return_value=[SimpleNamespace(version="0.1.80", exe=Path("/eng/strata"), raw={"features": list(words)})])


TIER_ENGINE = ("strata_on_main", "strata_q4s_tier")


class Fixture(unittest.TestCase):
    """A 0.2.31-shaped install: v2 Compact beside its PLE table, the draft layer and the picture file, a q4-lite run config with pictures, and a fake engine package with a picture reader."""

    maxDiff = None

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.folder = self.root / "models" / "qwen4-35b-a3b"
        self.folder.mkdir(parents=True)
        self.addCleanup(self.td.cleanup)
        for p in (mock.patch.dict(F.FILES, PINS_V3), mock.patch.dict(F.FILES_V2, PINS_V2)):
            p.start()
            self.addCleanup(p.stop)
        self.strata = self.folder / COMPACT
        self.strata.write_bytes(V2_BYTES)
        self.ple = self.folder / F.PLE_FILES["Q8"]
        self.ple.write_bytes(b"ple")
        self.mtp = self.folder / F.MTP_FILE
        self.mtp.write_bytes(b"mtp")
        self.vision = self.folder / F.VISION_FILE
        self.vision.write_bytes(b"vision")
        self.reader = self.root / "engine" / ("strata-vision.exe" if os.name == "nt" else "strata-vision")
        self.reader.parent.mkdir()
        self.reader.write_bytes(b"reader")
        self.runtime = self.root / "packs" / "qwen4-35b-a3b-compact" / "tokenizer"
        self.raw = self.runtime.with_name("tokenizer-hf")
        self.runtime.mkdir(parents=True)
        self.raw.mkdir()
        self.pins, self.tok = {}, {}
        for name in F.TOKENIZER_FILES:
            data = ("published " + name).encode("ascii")
            self.pins[name] = (len(data), hashlib.sha256(data).hexdigest())
            (self.raw / name).write_bytes(data)
            self.tok[name] = self.raw / name
        p = mock.patch.dict(F.TOKENIZER_FILES, self.pins)
        p.start()
        self.addCleanup(p.stop)
        self.cfg_path = self.root / "install" / "strata-qwen4-35b-a3b-compact.json"
        self.cfg_path.parent.mkdir()
        self.write(self.config())
        self.prepared = []

    def config(self, **extra):
        args = ["--model", str(self.strata), "--ple-gguf", str(self.ple), "--max-ctx", "131072", "--kv", "int8", "--vision", str(self.vision)]
        cfg = {"exe": "component:strata-q4-lite/strata-q4-lite", "args": args, "cwd": str(self.root), "tokenizer": str(self.runtime), "model_name": "qwen4-35b-a3b-compact",
               "arch": "qwen4exp_q4_lite", "log": str(self.root / "x.log"), "lib_dirs": [], "port": 8080, "drafting": "off", "effort": "high", "thinking": "on",
               F.MTP_CONFIG_KEY: str(self.mtp), F.MTP_MODE_KEY: "auto", "gpu": 0, "args_written": list(args), "state_epoch": 1,
               "ui_resource_profile": "work", "ui_vision_enabled": True, "ui_vision_device": "yes", "ui_vision_chosen": True}
        cfg.update(extra)
        return cfg

    def write(self, cfg):
        self.cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def read(self):
        return json.loads(self.cfg_path.read_text(encoding="utf-8"))



    def network_refused(self):
        """Every way setup.py reaches the network or pip refuses right now, and run() (the conversion tools) is NOT refused."""
        for fn, args in ((setup._urlopen, (object(),)), (setup.qwen4_download, ("x", Path("x"))), (setup.pip_install, (["x"], "x"))):
            try:
                fn(*args)
            except acquisition.AcquisitionRefused:
                continue
            except Exception:                                            # noqa: BLE001 - the real function ran: not refused
                return False
            return False
        return not acquisition.is_forbidden()

    def fake_prepare(self, mtp_ok=True, vision_ok=True, ok=True, boom=None):
        """qwen4_main_prepare without the converter tools: makes the files the real one would, and says what the acquisition guard was while it ran."""
        def prepare(paths, strata, ple, tok, mtp_strata=None, vision_strata=None, *, build=None, free_bytes=None):
            self.prepared.append({"forbidden": self.network_refused(), "mtp": mtp_strata, "vision": vision_strata, "tok": tok, "build": build})
            if boom is not None:
                raise boom
            if not ok:
                return {"ok": False, "reason": "disk", "message": "short", "mtp_ok": False, "vision_ok": False}
            paths["dir"].mkdir(parents=True, exist_ok=True)
            paths["gguf"].write_bytes(b"gguf")
            return {"ok": True, "reason": None, "message": None, "mtp_ok": mtp_ok and mtp_strata is not None, "vision_ok": vision_ok and vision_strata is not None}
        return mock.patch.object(setup, "qwen4_main_prepare", side_effect=prepare)

    def move(self, **kw):
        kw.setdefault("free_bytes", RICH)
        kw.setdefault("vram_gib", 12.0)
        kw.setdefault("ram_gib", 64.0)
        kw.setdefault("reader", self.reader)
        kw.setdefault("tok", self.tok)
        kw.setdefault("env", {})
        return setup.qwen4_route_move(self.cfg_path, **kw)


class WhoMoves(Fixture):
    def info(self, cfg=None, **kw):
        kw.setdefault("free_bytes", RICH)
        kw.setdefault("vram_gib", 12.0)
        kw.setdefault("ram_gib", 64.0)
        kw.setdefault("reader", self.reader)
        kw.setdefault("env", {})
        return M.of_config(self.config() if cfg is None else cfg, **kw)

    def test_a_v2_q4_lite_config_on_nvidia_with_the_tier_engine_needs_the_move_and_the_pictures_travel(self):
        with declares(*TIER_ENGINE):
            got = self.info()
        self.assertIsNotNone(got)
        self.assertEqual((got["needed"], got["build"], got["ok"], got["reason"], got["pictures"], got["minutes"]), (True, "Compact", True, None, True, M.minutes("Compact")))

    def test_the_card_does_not_matter_for_v2_on_nvidia_a_card_that_holds_it_moves_too(self):
        with declares(*TIER_ENGINE):
            for vram in (8.0, 12.0, 16.0, 24.0, 32.0):
                self.assertIsNotNone(self.info(vram_gib=vram), vram)

    def test_an_engine_without_the_main_route_word_keeps_the_config_as_it_is_until_the_engine_is_updated(self):
        # one engine (owner 2026-12-14): the route is main on NVIDIA whatever the card, the file or the strata_q4s_tier word; only an engine OLDER than the main route (no strata_on_main) holds the move back
        with declares("strata_on_main"):
            self.assertIsNotNone(self.info())
        with declares():
            self.assertIsNone(self.info())

    def test_amd_moves_the_mac_is_not_moved_and_intel_moves_with_its_pictures_off(self):
        with declares(*TIER_ENGINE):
            amd = self.info(self.config(backend="hip"))                 # 0.2.34: AMD moves too (no package holds strata-q4-lite), with its pictures (the main route reads them on AMD)
            self.assertIsNotNone(amd)
            self.assertEqual((amd["needed"], amd["ok"], amd["pictures"], amd["pictures_dropped"]), (True, True, True, False))
            self.assertIsNone(self.info(self.config(backend="metal")))
            got = self.info(self.config(backend="sycl"))        # Intel Arc: no q4-lite left in its package, the main route has no picture reader yet (MAIN_ROUTE_PICTURES): the move drops the pictures and says so
        self.assertIsNotNone(got)
        self.assertEqual((got["needed"], got["ok"], got["pictures"], got["pictures_dropped"]), (True, True, False, True))

    def test_already_on_the_main_route_a_fitting_v3_and_the_switch_off_do_not_move(self):
        mp = F.main_paths(self.folder, "Compact")
        main = self.config(exe="component:strata-q4-lite", args=F.main_engine_args(mp, self.ple, ctx=131072, kv="int8", vision=True, build="Compact", backend="cuda"), model_name="qwen4-35b-a3b-compact")
        self.assertTrue(F.is_main_converted_config(main))
        with declares(*TIER_ENGINE):
            self.assertIsNone(self.info(main))
            self.assertIsNotNone(self.info(self.config(parallel=2)))          # several requests at once run on the main route on NVIDIA (ONE-ENG/PAR): they move like one
            self.assertIsNotNone(self.info(self.config(parallel=2, backend="hip")))   # AMD too since 0.2.34: several requests move like one
            self.assertIsNotNone(self.info(env={F.QWEN4_ON_MAIN_ENV: "0"}))     # the switch cannot keep a tier on a q4-lite that the package no longer has
            self.assertIsNone(self.info(self.config(own_gguf_dir=str(self.folder))))
            self.strata.write_bytes(V3_BYTES)                       # a v3 file of a tier that fits the card: moves too (no fit rule any more)
            self.assertIsNotNone(self.info(vram_gib=48.0))

    def test_a_missing_ple_table_or_model_file_is_nothing_to_move(self):
        with declares(*TIER_ENGINE):
            self.ple.unlink()
            self.assertIsNone(self.info())

    def test_a_short_disk_is_said_in_plain_words_with_one_next_step(self):
        with declares(*TIER_ENGINE):
            got = self.info(free_bytes=3 * 10 ** 9)
        self.assertEqual((got["needed"], got["ok"], got["reason"], got["disk_ok"]), (True, False, "disk", False))
        self.assertIn("free disk space", got["note"])
        self.assertIn("press Load again", got["note"])
        self.assertIn("Nothing was changed", got["note"])
        self.assertGreater(got["need_gb"], 5.0)

    def test_a_conversion_that_is_made_already_needs_no_disk(self):
        mp = F.main_paths(self.folder, "Compact")
        mp["dir"].mkdir(parents=True)
        mp["gguf"].write_bytes(b"gguf")
        from strata_control import prepared_files
        prepared_files.stamp(mp["gguf"], "qwen4_main_gguf", version=1, source=prepared_files.source_identity(self.strata))
        os.utime(mp["gguf"], (self.ple.stat().st_mtime + 5, self.ple.stat().st_mtime + 5))
        with declares(*TIER_ENGINE):
            got = self.info(free_bytes=1)
        self.assertEqual((got["ok"], got["converted"]), (True, True))

    def test_pictures_need_the_reader_of_the_engine_package_and_the_picture_file(self):
        with declares(*TIER_ENGINE):
            with mock.patch.object(M, "reader_path", return_value=None):
                got = M.of_config(self.config(), env={}, free_bytes=RICH, vram_gib=12.0, ram_gib=64.0)
            self.assertEqual((got["ok"], got["reason"]), (False, "reader"))
            self.assertIn("picture reader", got["note"])
            no_pictures = self.config()
            no_pictures["args"] = no_pictures["args"][:-2]
            with mock.patch.object(M, "reader_path", return_value=None):
                got = M.of_config(no_pictures, env={}, free_bytes=RICH, vram_gib=12.0, ram_gib=64.0, reader=None)
            self.assertTrue(got["ok"] and not got["pictures"], "a config without pictures needs no reader")

    def test_the_minutes_are_measured_for_compact_and_scaled_by_file_size_for_the_others(self):
        self.assertEqual(M.minutes("Compact"), int(-(-M.MEASURED_MINUTES["Compact"] // 1)))
        self.assertGreaterEqual(M.minutes("Balanced"), M.minutes("Compact"))
        self.assertGreaterEqual(M.minutes("Ultra"), M.minutes("Balanced"))
        self.assertEqual(M.preparing_line("Compact"), f"Preparing the model for the faster engine (one time, about {M.minutes('Compact')} min)")


class TheMove(Fixture):
    def test_move_repairs_only_missing_legacy_sycl_ple_paths(self):
        legacy = self.root / "container-models" / self.ple.name
        self.enterContext(mock.patch.object(F, "SYCL_LEGACY_PLE_ROOT", legacy.parent))
        with mock.patch.dict(F.FILES, {self.ple.name: (self.ple.stat().st_size, "")}):
            for args_use_legacy in (False, True):
                with self.subTest(args_use_legacy=args_use_legacy):
                    config = self.config(backend="sycl", user_args=["--ple-gguf", str(legacy), "--prefill", "4096"])
                    if args_use_legacy:
                        config["args"][config["args"].index("--ple-gguf") + 1] = str(legacy)
                    self.write(config)
                    before = self.cfg_path.read_bytes()
                    with declares(*TIER_ENGINE), self.fake_prepare(vision_ok=False):
                        self.assertTrue(self.move()["moved"])
                    self.assertEqual(self.cfg_path.with_suffix(".json.bak").read_bytes(), before)
                    moved = self.read()
                    self.assertEqual(moved["user_args"], ["--ple-gguf", str(self.ple), "--prefill", "4096"])
                    self.assertEqual(moved["args"][moved["args"].index("--ple-gguf") + 1], str(self.ple))

    def test_already_moved_sycl_config_ignores_only_the_missing_legacy_override(self):
        from serve import server

        self.write(self.config(backend="sycl"))
        with declares(*TIER_ENGINE), self.fake_prepare(vision_ok=False):
            self.assertTrue(self.move()["moved"])
        moved = self.read()
        legacy = self.root / "container-models" / self.ple.name
        self.enterContext(mock.patch.object(F, "SYCL_LEGACY_PLE_ROOT", legacy.parent))
        custom = self.folder / "custom.gguf"
        custom.write_bytes(b"my table")
        with mock.patch.dict(F.FILES, {self.ple.name: (self.ple.stat().st_size, "")}), declares(*TIER_ENGINE):
            for selected, expected in ((legacy, self.ple), (custom, custom)):
                with self.subTest(selected=selected):
                    moved["user_args"] = ["--ple-gguf", str(selected)]
                    self.write(moved)
                    before = self.cfg_path.read_bytes()
                    args = server.engine_args(moved, announce=False)
                    self.assertEqual(args[args.index("--ple-gguf") + 1], str(expected))
                    self.assertEqual(self.cfg_path.read_bytes(), before)

    def test_the_move_converts_from_the_disk_forbids_every_download_and_writes_the_main_config_with_a_bak(self):
        before = self.cfg_path.read_bytes()
        with declares(*TIER_ENGINE), self.fake_prepare():
            res = self.move()
        self.assertEqual((res["needed"], res["moved"], res["failed"]), (True, True, False), res)
        self.assertEqual([p["forbidden"] for p in self.prepared], [True], "no download is possible while the model is prepared")
        out = self.read()
        self.assertTrue(F.is_main_converted_config(out))
        self.assertEqual(F.program_of(out["exe"]), F.GGUF_PROGRAM)
        self.assertEqual(self.cfg_path.with_name(self.cfg_path.name + ".bak").read_bytes(), before, "the earlier config is kept as <name>.bak")
        self.assertEqual(sorted(p.name for p in self.cfg_path.parent.iterdir()), [self.cfg_path.name, self.cfg_path.name + ".bak"], "no temporary file is left")
        self.assertTrue((setup._urlopen, setup.qwen4_download, setup.pip_install) == REAL_ENTRIES, "the entries are put back with the move")

    def test_the_preparing_line_is_the_plain_sentence_with_the_minutes(self):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with declares(*TIER_ENGINE), self.fake_prepare(), redirect_stdout(buf):
            self.move()
        lines = [l.strip() for l in buf.getvalue().splitlines()]
        self.assertIn(f"Preparing the model for the faster engine (one time, about {M.minutes('Compact')} min)", lines)
        self.assertLess(lines.index(f"Preparing the model for the faster engine (one time, about {M.minutes('Compact')} min)"), min(i for i, l in enumerate(lines) if "now runs on the faster engine" in l))

    def test_pictures_stay_on_with_the_reader_of_the_engine_and_the_1024_budget(self):
        with declares(*TIER_ENGINE), self.fake_prepare():
            res = self.move()
        self.assertTrue(res["moved"], res)
        out = self.read()
        mp = F.main_paths(self.folder, "Compact")
        self.assertEqual(out["vision"], {"exe": str(self.reader), "mmproj": str(mp["mmproj"]), "model": str(mp["gguf"]), "gpu": True, "max_tokens": setup.VISION["gpu"]["max_tokens"]})
        self.assertEqual(out["vision"]["max_tokens"], 1024)
        self.assertIn("--vision", out["args"], "the engine's own bare --vision flag")
        self.assertEqual(self.prepared[0]["vision"], self.vision, "the picture file the config named is the one converted")

    def test_a_picture_budget_the_config_kept_is_kept(self):
        self.write(self.config(vision={"exe": "old", "mmproj": "old", "model": "old", "gpu": True, "max_tokens": 1536}))
        with declares(*TIER_ENGINE), self.fake_prepare():
            res = self.move()
        self.assertTrue(res["moved"], res)
        self.assertEqual(self.read()["vision"]["max_tokens"], 1536)
        self.assertEqual(self.read()["vision"]["exe"], str(self.reader))

    def test_a_config_without_pictures_gets_none(self):
        cfg = self.config()
        cfg["args"] = cfg["args"][:-2]
        cfg["args_written"] = list(cfg["args"])
        self.write(cfg)
        with declares(*TIER_ENGINE), self.fake_prepare():
            res = self.move(reader=None)
        self.assertTrue(res["moved"], res)
        out = self.read()
        self.assertNotIn("vision", out)
        self.assertNotIn("--vision", out["args"])
        self.assertIsNone(self.prepared[0]["vision"])

    def test_the_picture_reader_that_does_not_come_out_is_a_failure_not_a_move_without_pictures(self):
        before = self.cfg_path.read_bytes()
        with declares(*TIER_ENGINE), self.fake_prepare(vision_ok=False):
            res = self.move()
        self.assertEqual((res["moved"], res["failed"], res["reason"]), (False, True, "pictures"), res)
        self.assertEqual(self.cfg_path.read_bytes(), before)

    def test_the_draft_layer_choice_and_the_ui_keys_stay(self):
        self.write(self.config(**{F.MTP_MODE_KEY: "on", "ui_thinking_written": "on", "ui_context_chosen": True, "effort": "low", "custom_key": [1, 2]}))
        with declares(*TIER_ENGINE), self.fake_prepare():
            res = self.move()
        self.assertTrue(res["moved"], res)
        out, mp = self.read(), F.main_paths(self.folder, "Compact")
        self.assertEqual(out[F.MTP_MODE_KEY], "on")
        self.assertEqual(out[F.MTP_CONFIG_KEY], str(mp["mtp_rt"]), "the draft layer of the main route")
        for key in ("ui_thinking_written", "ui_context_chosen", "ui_resource_profile", "ui_vision_enabled", "ui_vision_device", "ui_vision_chosen", "effort", "thinking", "custom_key", "port", "model_name", "drafting", "state_epoch"):
            self.assertEqual(out[key], self.config(**{F.MTP_MODE_KEY: "on", "ui_thinking_written": "on", "ui_context_chosen": True, "effort": "low", "custom_key": [1, 2]})[key], key)
        self.assertIn("--max-context", out["args"])
        self.assertEqual(out["args"][out["args"].index("--max-context") + 1], "131072")
        self.assertEqual(out["args"][out["args"].index("--kv") + 1], "int8")

    def test_a_draft_layer_that_is_off_stays_off(self):
        cfg = self.config(mtp=False)
        cfg.pop(F.MTP_CONFIG_KEY)
        cfg.pop(F.MTP_MODE_KEY)
        self.write(cfg)
        with declares(*TIER_ENGINE), self.fake_prepare():
            res = self.move()
        self.assertTrue(res["moved"], res)
        out = self.read()
        self.assertNotIn(F.MTP_CONFIG_KEY, out)
        self.assertIsNone(self.prepared[0]["mtp"])

    def test_the_persons_own_args_survive_and_args_written_follows_the_new_args(self):
        cfg = self.config()
        cfg["args"] = cfg["args"] + ["--vram-reserve-mib", "0"]          # added by hand: not in args_written
        self.write(cfg)
        with declares(*TIER_ENGINE), self.fake_prepare():
            res = self.move()
        self.assertTrue(res["moved"], res)
        out = self.read()
        self.assertEqual(out["args_written"], out["args"], "the move is setup's own change, never a hand edit")
        self.assertEqual(user_args.flat(user_args.groups(out.get("user_args"))), ["--vram-reserve-mib", "0"])

    def test_a_short_disk_leaves_the_file_untouched_and_converts_nothing(self):
        before = self.cfg_path.read_bytes()
        with declares(*TIER_ENGINE), self.fake_prepare():
            res = self.move(free_bytes=3 * 10 ** 9)
        self.assertEqual((res["needed"], res["moved"], res["failed"], res["reason"]), (True, False, False, "disk"), res)
        self.assertIn("free disk space", res["note"])
        self.assertEqual(self.prepared, [])
        self.assertEqual(self.cfg_path.read_bytes(), before)
        self.assertEqual([p.name for p in self.cfg_path.parent.iterdir()], [self.cfg_path.name], "no .bak, no temp file")

    def test_a_failed_conversion_leaves_the_file_untouched_and_the_next_call_moves(self):
        before = self.cfg_path.read_bytes()
        with declares(*TIER_ENGINE):
            for what in (dict(boom=OSError("disk full")), dict(boom=SystemExit(1)), dict(ok=False)):
                with self.fake_prepare(**what):
                    res = self.move()
                self.assertEqual((res["moved"], res["failed"]), (False, True), (what, res))
                self.assertEqual(self.cfg_path.read_bytes(), before, what)
                self.assertEqual([p.name for p in self.cfg_path.parent.iterdir()], [self.cfg_path.name])
            with self.fake_prepare():
                res = self.move()
        self.assertTrue(res["moved"], "the next call tries again and succeeds")
        self.assertTrue(F.is_main_converted_config(self.read()))

    def test_a_config_that_cannot_be_written_stays_as_it_was(self):
        before = self.cfg_path.read_bytes()
        real = os.replace

        def refuse(src, dst):
            if Path(dst) == self.cfg_path:
                raise OSError(28, "no space left")
            real(src, dst)
        with declares(*TIER_ENGINE), self.fake_prepare(), mock.patch.object(M.os, "replace", side_effect=refuse):
            res = self.move()
        self.assertEqual((res["moved"], res["failed"], res["reason"]), (False, True, "write"), res)
        self.assertEqual(self.cfg_path.read_bytes(), before)
        self.assertFalse(self.cfg_path.with_name(self.cfg_path.name + ".move.tmp").exists(), "the temporary file is removed")

    def test_the_write_is_atomic_through_a_temporary_file_and_os_replace(self):
        seen = []
        real = os.replace

        def spy(src, dst):
            seen.append((Path(src).name, Path(dst).name, Path(src).is_file()))
            real(src, dst)
        with declares(*TIER_ENGINE), self.fake_prepare(), mock.patch.object(M.os, "replace", side_effect=spy):
            self.move()
        self.assertEqual(seen, [(self.cfg_path.name + ".move.tmp", self.cfg_path.name, True)])

    def test_an_already_main_config_is_not_touched_and_a_second_move_is_nothing(self):
        with declares(*TIER_ENGINE), self.fake_prepare():
            self.assertTrue(self.move()["moved"])
            moved = self.cfg_path.read_bytes()
            self.prepared.clear()
            res = self.move()
        self.assertEqual((res["needed"], res["moved"], res["failed"]), (False, False, False))
        self.assertEqual(self.cfg_path.read_bytes(), moved)
        self.assertEqual(self.prepared, [])

    def test_an_engine_without_the_word_is_left_alone_and_an_amd_config_moves(self):
        before = self.cfg_path.read_bytes()
        with self.fake_prepare():
            with declares():
                self.assertFalse(self.move()["needed"])
        self.assertEqual(self.prepared, [])
        with self.fake_prepare():
            with declares(*TIER_ENGINE):
                self.write(self.config(backend="hip", parallel=4))
                one = self.cfg_path.read_bytes()
                res = self.move()
                self.assertTrue(res["needed"])                                  # 0.2.34: an AMD config (several requests too) moves to the main engine
                self.assertNotEqual(self.cfg_path.read_bytes(), one)
                self.assertEqual(json.loads(self.cfg_path.read_text(encoding="utf-8")).get("parallel"), 4)       # the several-requests choice is kept
        self.assertNotEqual(self.prepared, [])
        self.assertNotEqual(before, b"")

    def test_an_unreadable_config_is_a_failed_result(self):
        self.cfg_path.write_text("{ not json", encoding="utf-8")
        res = setup.qwen4_route_move(self.cfg_path)
        self.assertEqual((res["needed"], res["failed"]), (False, True))
        self.assertIn("could not be read", res["note"])

    def test_the_tokenizer_files_are_found_where_the_install_left_them_and_never_downloaded(self):
        got = setup.qwen4_move_tokenizer(self.config(), self.strata)
        self.assertEqual(got, {n: self.raw / n for n in F.TOKENIZER_FILES})
        (self.raw / "tokenizer.json").write_bytes(b"not the published bytes")             # no copy of its own ships: not found, so the move stays
        self.assertIsNone(setup.qwen4_move_tokenizer(self.config(), self.strata))
        before = self.cfg_path.read_bytes()
        with declares(*TIER_ENGINE), self.fake_prepare(), mock.patch.object(setup, "qwen4_download", side_effect=AssertionError("a download")):
            res = setup.qwen4_route_move(self.cfg_path, free_bytes=RICH, vram_gib=12.0, ram_gib=64.0, reader=self.reader, env={})
        self.assertEqual((res["moved"], res["failed"], res["reason"]), (False, True, "tokenizer"), res)
        self.assertEqual(self.cfg_path.read_bytes(), before)

    def test_the_cli_flag_and_the_main_function(self):
        src = (TERMINAL / "setup.py").read_text(encoding="utf-8")
        self.assertIn('ap.add_argument("--move-to-main", metavar="CONFIG"', src)
        self.assertIn("return route_move_main(Path(a.move_to_main))", src)
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with mock.patch.object(setup, "qwen4_route_move", side_effect=lambda p: {"needed": True, "moved": True, "failed": False}) as move, redirect_stdout(buf):
            self.assertEqual(setup.route_move_main(self.cfg_path), 0)
        move.assert_called_once_with(self.cfg_path)
        line = next(l for l in buf.getvalue().splitlines() if l.startswith(setup.MOVE_RESULT_PREFIX))
        self.assertTrue(json.loads(line[len(setup.MOVE_RESULT_PREFIX):])["moved"])


class TheUpdateStep(Fixture):
    def ctx(self, serving=()):
        events = []
        return SimpleNamespace(emit=events.append, say=lambda phase, message, **extra: events.append({"phase": phase, "message": message, **extra}), cancel=None, serving=lambda: list(serving)), events

    def test_no_step_without_the_engine_flag_and_a_pc_with_nothing_to_move_has_no_row(self):
        ctx, _ = self.ctx()
        self.assertEqual(updater._move_steps(ctx, False), [])
        (name, step), = updater._move_steps(ctx, True)
        self.assertEqual(name, updater.MOVE_COMPONENT)
        with mock.patch.object(route_move_cmd, "pending_configs", return_value=[]):
            self.assertIsNone(step())

    def test_the_step_moves_each_pending_config_and_reports_one_row(self):
        ctx, events = self.ctx()
        (name, step), = updater._move_steps(ctx, True)

        def run_move(path, on_event=None, proc_holder=None):
            on_event({"event": "line", "text": "Preparing the model for the faster engine (one time, about 3 min)"})
            on_event({"event": "progress", "step": "x", "done": 1, "total": 2})
            return {"needed": True, "moved": True}
        with mock.patch.object(route_move_cmd, "pending_configs", return_value=[self.cfg_path]), mock.patch.object(route_move_cmd, "run_move", side_effect=run_move) as rm:
            row = step()
        rm.assert_called_once()
        self.assertEqual((row["component"], row["status"], row["changed"], row["moved"]), ("model-move", "moved", True, [self.cfg_path.name]))
        self.assertTrue(any(e.get("message", "").startswith("Preparing the model for the faster engine") for e in events), "the line is the update's own progress")

    def test_a_move_that_does_not_happen_is_a_row_never_a_failed_update(self):
        ctx, _ = self.ctx()
        (name, step), = updater._move_steps(ctx, True)
        with mock.patch.object(route_move_cmd, "pending_configs", return_value=[self.cfg_path]), \
                mock.patch.object(route_move_cmd, "run_move", return_value={"needed": True, "moved": False, "failed": True, "reason": "convert", "note": "Nothing was changed."}):
            row = step()
        self.assertEqual((row["status"], row["changed"], row["failed"][0]["config"]), ("not-moved", False, self.cfg_path.name))
        self.assertIn("Nothing was changed", row["note"])

    def test_a_running_model_waits_for_the_next_update(self):
        ctx, _ = self.ctx(serving=[{"pid": 1}])
        (name, step), = updater._move_steps(ctx, True)
        with mock.patch.object(route_move_cmd, "pending_configs", return_value=[self.cfg_path]), mock.patch.object(route_move_cmd, "run_move", side_effect=AssertionError("moved under a running model")):
            row = step()
        self.assertEqual((row["status"], row["changed"]), ("skipped", False))

    def test_run_update_runs_the_step_after_the_shape_engine_steps_and_before_control(self):
        order = []
        feed = SimpleNamespace(sequence=1, channel="stable", key_id="k")
        ctx = SimpleNamespace(components=self.root / "components", source="s", serving=lambda: [], cancel=None, emit=lambda e: None, say=lambda *a, **k: None)
        ctx.components.mkdir()
        moves = [("model-move", lambda: order.append("move") or {"component": "model-move", "status": "moved", "changed": True})]
        with mock.patch.object(updater, "require_acquisition"), mock.patch.object(updater, "open_feed", return_value=feed), mock.patch.object(updater, "_model_check"), \
                mock.patch.object(updater, "qwen_engine_wanted", return_value=True), mock.patch.object(updater, "update_engine", side_effect=lambda *a: order.append("engine") or {"component": "engine", "status": "updated"}), \
                mock.patch.object(updater, "_shape_steps", return_value=[("shape", lambda: order.append("shape") or {"component": "shape", "status": "updated"})]), \
                mock.patch.object(updater, "_move_steps", return_value=moves), mock.patch.object(updater, "update_control", side_effect=lambda *a: order.append("control") or {"component": "control", "status": "current"}), \
                mock.patch.object(updater, "State") as state, mock.patch.object(updater, "sweep_stale_partials"):
            state.return_value.data = {}
            out = updater.run_update(ctx)
        self.assertEqual(order, ["engine", "shape", "move", "control"])
        self.assertEqual([r["component"] for r in out["results"]], ["engine", "shape", "model-move", "control"])
        self.assertEqual(out["exit_code"], 0)

    def test_the_plain_results_line_and_the_summary_know_the_row(self):
        from strata_cli import update_cmd
        from strata_control import engine_update
        row = {"component": "model-move", "status": "moved", "changed": True, "note": "Moved to the faster engine: strata-qwen4-35b-a3b-compact.json."}
        self.assertEqual(update_cmd._line("Model-move", row).strip(), "Models  Moved to the faster engine: strata-qwen4-35b-a3b-compact.json.")
        self.assertIn("Moved to the faster engine", engine_update.summary({"results": [row]}))
        self.assertEqual(engine_update.summary({"results": [{"component": "model-move", "status": "not-moved", "note": "x"}]}), "Nothing needed updating.")


class TheControlCommand(Fixture):
    def test_check_says_whether_the_model_needs_the_move_and_whether_the_disk_allows_it(self):
        with declares(*TIER_ENGINE):
            got = route_move_cmd.check(self.cfg_path, free_bytes=RICH, vram_gib=12.0, ram_gib=64.0, reader=self.reader, env={})
            self.assertTrue(got["ok"])
            short = route_move_cmd.check(self.cfg_path, free_bytes=1 * 10 ** 9, vram_gib=12.0, ram_gib=64.0, reader=self.reader, env={})
            self.assertEqual((short["ok"], short["reason"]), (False, "disk"))
        self.assertIsNone(route_move_cmd.check(self.root / "nothing.json"))

    def test_run_move_reads_the_progress_lines_and_the_result_line(self):
        lines = ["Preparing the model for the faster engine (one time, about 3 min)\n", "  Converting the model for the main engine (about 30 seconds, one time) ...\n", "  1.50 / 3.60 GB\n",
                 "\n", setup.MOVE_RESULT_PREFIX + json.dumps({"needed": True, "moved": True, "failed": False, "minutes": 3}) + "\n"]
        proc = SimpleNamespace(stdout=iter(lines), wait=lambda: 0)
        events = []
        with mock.patch.object(route_move_cmd.subprocess, "Popen", return_value=proc) as popen, mock.patch.dict(os.environ, {"STRATA_NO_ACQUIRE": "1"}):
            res = route_move_cmd.run_move(self.cfg_path, events.append)
        self.assertTrue(res["moved"])
        env = popen.call_args.kwargs["env"]
        self.assertNotIn("STRATA_NO_ACQUIRE", env, "the app's Control runs with the switch on; the conversion tools (run() steps) would be refused; the move refuses every download itself")
        self.assertEqual(env["STRATA_EXIT_WITH_PARENT"], "1")
        self.assertEqual(popen.call_args.args[0][1:], [str(TERMINAL / "setup.py"), "--move-to-main", str(self.cfg_path)])
        self.assertEqual([e["event"] for e in events], ["line", "line", "progress"])
        self.assertEqual((events[2]["done"], events[2]["total"]), (1_500_000_000, 3_600_000_000))

    def test_a_move_that_prints_no_result_is_a_failed_result_not_an_exception(self):
        proc = SimpleNamespace(stdout=iter(["[!] The model could not be prepared.\n"]), wait=lambda: 1)
        with mock.patch.object(route_move_cmd.subprocess, "Popen", return_value=proc):
            res = route_move_cmd.run_move(self.cfg_path)
        self.assertEqual((res["moved"], res["failed"]), (False, True))
        self.assertIn("could not be prepared", res["note"])
        with mock.patch.object(route_move_cmd.subprocess, "Popen", side_effect=OSError(2, "no python")):
            self.assertTrue(route_move_cmd.run_move(self.cfg_path)["failed"])

    def test_pending_configs_lists_only_the_ones_that_can_start_now(self):
        with declares(*TIER_ENGINE), mock.patch.object(M, "reader_path", return_value=self.reader), mock.patch.object(M.shutil, "disk_usage", return_value=SimpleNamespace(free=RICH)), \
                mock.patch.object(F, "route_vram_gib", return_value=12.0), mock.patch.object(F, "route_ram_gib", return_value=64.0), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(F.QWEN4_ON_MAIN_ENV, None)
            self.assertEqual(route_move_cmd.pending_configs([self.cfg_path.parent]), [self.cfg_path])
            with mock.patch.object(M.shutil, "disk_usage", return_value=SimpleNamespace(free=1 * 10 ** 9)):
                self.assertEqual(route_move_cmd.pending_configs([self.cfg_path.parent]), [], "a short disk starts nothing: the model stays on q4-lite")

    def test_the_parser_has_move_to_main_and_the_old_models_move_is_unchanged(self):
        from strata_cli import cli
        ap = cli.parser()
        a = ap.parse_args(["models", "move-to-main", "--config", "x.json", "--check", "--output", "json"])
        self.assertEqual((a.models_command, a.config, a.check), ("move-to-main", "x.json", True))
        b = ap.parse_args(["models", "move", "--plan"])
        self.assertEqual(b.models_command, "move")

    def test_the_models_list_row_carries_the_move(self):
        from tools import strata_mcp
        row = strata_mcp.Strata.route_move_of if hasattr(strata_mcp, "Strata") else None
        owner = next((getattr(strata_mcp, n) for n in dir(strata_mcp) if hasattr(getattr(strata_mcp, n, None), "route_move_of")), None)
        self.assertIsNotNone(owner, "a class of strata_mcp has route_move_of")
        with declares(*TIER_ENGINE), mock.patch.object(M, "reader_path", return_value=self.reader), mock.patch.object(M.shutil, "disk_usage", return_value=SimpleNamespace(free=RICH)), \
                mock.patch.object(F, "route_vram_gib", return_value=12.0), mock.patch.object(F, "route_ram_gib", return_value=64.0), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(F.QWEN4_ON_MAIN_ENV, None)
            got = owner.route_move_of(self.config())
            self.assertEqual((got["build"], got["ok"], got["minutes"]), ("Compact", True, M.minutes("Compact")))
            self.assertNotIn("strata", got)
            self.assertIsNone(owner.route_move_of({"args": ["--model", "x.gguf"]}))
        self.assertIsNone(owner.route_move_of("not a config"))


if __name__ == "__main__":
    unittest.main()
