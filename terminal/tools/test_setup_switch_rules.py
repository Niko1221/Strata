"""The switch from Qwen's earlier draft layer to the new one is smooth for people who already use the old one (owner rules, 2026-12-07).  One test class per rule:

  1 no leftovers          2 room is checked first        3 failures keep the model working        4 it is visible
  5 only what is ours     6 never under a running engine

    python -m pytest tools/test_setup_switch_rules.py
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
import test_setup_drafter_refresh as D  # noqa: E402
import test_setup_sidecar_refresh as S  # noqa: E402
from strata_control import drafter_source as DS  # noqa: E402
from strata_control import prepared_files, qwen4_family as F  # noqa: E402

UD = D.UD


def ud_go(folder, run, said=None, warned=None, room=True, busy=False):
    """qwen4_gguf_mtp_rt(folder, UD) with the network step and the disk check under control."""
    said = [] if said is None else said
    warned = [] if warned is None else warned
    patches = [mock.patch.object(setup, "run", run), mock.patch.object(setup, "qwen4_mtp_repos", lambda probe=True: [D.HF, D.MS]),
               mock.patch.object(setup, "say", lambda *a, **k: said.append(" ".join(map(str, a)))), mock.patch.object(setup, "warn", lambda *a, **k: warned.append(" ".join(map(str, a)))),
               mock.patch.object(setup, "ok", lambda *a, **k: said.append(" ".join(map(str, a)))), mock.patch.object(DS, "in_use", lambda p: busy)]
    if room is not True:
        patches.append(mock.patch.object(setup, "free_gb", lambda p: room))
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        return setup.qwen4_gguf_mtp_rt(folder, UD)


class Rule1_NoLeftovers(unittest.TestCase):
    def test_unsloth_runtime_the_old_folder_is_replaced_and_the_work_folder_and_temp_files_are_gone(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rt = D.old_rt(folder)
            ran = D.UnslothDrafter()

            def run(cmd, **kw):
                tool = Path(cmd[1]).name
                if tool == "mtp_fetch.py":                                             # the fetch leaves its work files and a half-written range temp
                    work = Path(cmd[cmd.index("--out") + 1])
                    (work / "tensors").mkdir(parents=True, exist_ok=True)
                    (work / "tensors" / "mtp.x.weight.bin").write_bytes(b"t")
                    (work / "tensors" / "mtp.y.weight.bin.part").write_bytes(b"p")
                    (work / "mtp-manifest.json").write_text("{}")
                return ran.fake_run([])(cmd, **kw)

            self.assertEqual(ud_go(folder, run), rt)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["mtp-rt"])          # no mtp-rt.new, mtp-rt.old, mtp-bf16, .part, packed gguf
            self.assertEqual(sorted(p.name for p in rt.iterdir()), sorted([".strata-drafter-source.json", ".strata-prepared.json", "dense.bin", "draft_vocab.bin", "experts.bin"]))
            self.assertEqual((rt / "dense.bin").read_bytes(), b"NEW")

    def test_gsq_runtime_is_replaced_the_same_way_and_the_patch_leaves_no_second_copy_of_the_big_file(self):
        t = D.GsqDrafter("test_only_the_changed_stretch_is_downloaded_and_the_runtime_is_made_again")
        t.setUp()
        try:
            shard, rt, trunk, cfg = t.setup_old_install()
            before = sorted(p.name for p in t.folder.iterdir())
            t.tools = []
            a, b, c = D.quiet()
            with a, b, c, mock.patch.object(setup, "run", t.fake_cmd), mock.patch.object(setup, "qwen4_gguf_urls", lambda role, build=None: ["https://huggingface.co/x/m.gguf"]), \
                    mock.patch.object(DS, "in_use", lambda p: False):
                setup.refresh_stale_drafter(cfg)
            self.assertEqual(sorted(p.name for p in t.folder.iterdir()), before)             # the same names: no .new/.old/.part/.mtp-patch and no second copy of the shard
            self.assertEqual(shard.stat().st_size, D.Shard.SIZE)
            self.assertEqual(sorted(p.name for p in rt.iterdir()), sorted([".strata-drafter-source.json", ".strata-prepared.json", "dense.bin", "draft_vocab.bin", "experts.bin"]))
        finally:
            t.doCleanups()

    def test_sidecar_goes_through_a_temporary_name_and_one_atomic_rename_and_nothing_stays(self):
        t = S.Refresh("test_the_old_sidecar_is_replaced_by_the_checked_new_one")
        t.setUp()
        try:
            renames = []
            real = os.replace
            with mock.patch.object(os, "replace", lambda a, b: (renames.append((Path(a), Path(b))), real(a, b))[1]):
                t.go()
            self.assertEqual(len(renames), 1)
            src, dst = renames[0]
            self.assertEqual(dst, t.p)
            self.assertNotEqual(src.name, t.p.name + "x")
            self.assertEqual(src.parent.name, ".mtp-update")                                 # downloaded under a folder of its own, not over the old file
            self.assertEqual(t.p.read_bytes(), S.NEW)
            self.assertEqual(sorted(x.name for x in t.folder.iterdir()), sorted([S.NAME, S.NAME + ".done"]))
        finally:
            t.doCleanups()


class Rule2_RoomFirst(unittest.TestCase):
    def test_unsloth_runtime_without_room_keeps_the_old_one_and_says_how_much(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rt = D.old_rt(folder)
            calls, warned = [], []
            self.assertEqual(ud_go(folder, D.UnslothDrafter().fake_run(calls), warned=warned, room=0.5), rt)
            self.assertEqual(calls, [], "nothing is fetched")
            self.assertEqual((rt / "dense.bin").read_bytes(), b"OLD")
            self.assertTrue(any(re.search(r"needs about \d+\.\d GB free in .*, 0\.5 GB is free: the earlier draft layer is used", w) for w in warned), warned)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["mtp-rt"])

    def test_the_room_rule_counts_what_an_earlier_try_already_fetched(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(setup, "free_gb", lambda p: 1.0), mock.patch.object(setup, "warn", lambda *a, **k: None):
                self.assertIsNotNone(setup.qwen4_drafter_room(Path(d), 3_000_000_000))
                self.assertIsNone(setup.qwen4_drafter_room(Path(d), 3_000_000_000, already_bytes=2_500_000_000))

    def test_sidecar_without_room_keeps_the_old_file_and_says_so(self):
        t = S.Refresh("test_the_old_sidecar_is_replaced_by_the_checked_new_one")
        t.setUp()
        try:
            warned = []
            with mock.patch.object(setup, "free_gb", lambda p: 0.1), mock.patch.object(setup, "warn", lambda *a, **k: warned.append(" ".join(map(str, a)))), \
                    mock.patch.object(setup, "download", side_effect=AssertionError("nothing is fetched")), mock.patch.object(DS, "in_use", lambda p: False), mock.patch.object(setup, "say", lambda *a, **k: None):
                setup.qwen4_refresh_sidecar(None, t.p)
            fetched = []
            self.assertEqual(t.p.read_bytes(), S.OLD)
            self.assertTrue(any("GB free" in w and "earlier draft layer is used" in w for w in warned), warned)
        finally:
            t.doCleanups()

    def test_gsq_runtime_without_room_keeps_the_old_one(self):
        t = D.GsqDrafter("test_a_new_install_builds_from_the_pinned_file_and_is_current")
        t.setUp()
        try:
            shard = t.folder / D.Shard.NAME
            shard.write_bytes(D.Shard.NEW)
            setup.mark(shard, f"sha256 {D.Shard.NEW_SHA}")
            rt = D.old_rt(t.folder, "mtp-rt-blk40", "qwen4_mtp_rt")
            t.tools = []
            a, b, c = D.quiet()
            with a, b, c, mock.patch.object(setup, "run", t.fake_cmd), mock.patch.object(setup, "free_gb", lambda p: 0.2), mock.patch.object(DS, "in_use", lambda p: False):
                self.assertEqual(setup.qwen4_gguf_file_mtp_rt(t.folder, D.GSQ, shard), rt)
            self.assertEqual(t.tools, [])
            self.assertEqual((rt / "dense.bin").read_bytes(), b"OLD")
        finally:
            t.doCleanups()


class Rule3_FailuresKeepTheModelWorking(unittest.TestCase):
    """(offline, a source that is too slow or crashes, a failing pack step and a runtime that was not written are in test_setup_drafter_refresh.UnslothDrafter;
    a failed or wrong sidecar download in test_setup_sidecar_refresh.Refresh; a GSQ file without a connection in GsqDrafter.test_without_a_connection...)"""

    def test_a_stopped_unsloth_fetch_keeps_its_tensors_and_the_next_try_continues_from_them(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rt = D.old_rt(folder)
            work = folder / "mtp-bf16" / "tensors"

            def stopped(cmd, **kw):
                if Path(cmd[1]).name == "mtp_fetch.py":
                    work.mkdir(parents=True, exist_ok=True)
                    (work / "a.bin").write_bytes(b"x" * 100)
                    return D.R(6)
                return D.R(0)

            self.assertEqual(ud_go(folder, stopped), rt)
            self.assertEqual((work / "a.bin").read_bytes(), b"x" * 100, "what came is kept")
            seen = []

            def second(cmd, **kw):
                if Path(cmd[1]).name == "mtp_fetch.py":
                    seen.append((work / "a.bin").is_file())                            # still there when the next fetch starts: it continues
                return D.UnslothDrafter().fake_run([])(cmd, **kw)

            DS.clear_failed(rt)
            self.assertEqual(ud_go(folder, second), rt)
            self.assertEqual(seen, [True])
            self.assertEqual(DS.state(rt, UD), "current")

    def test_a_stopped_sidecar_download_keeps_its_part_file_and_the_next_try_resumes_it(self):
        t = S.Refresh("test_the_old_sidecar_is_replaced_by_the_checked_new_one")
        t.setUp()
        try:
            stage = t.folder / ".mtp-update"
            sizes = []

            def download(url, dst, what=None, **kw):
                part = Path(dst).with_name(Path(dst).name + ".part")
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                if not sizes:
                    part.write_bytes(S.NEW[:20])
                    sizes.append(0)
                    raise SystemExit(1)                                                # connection lost after 20 bytes
                sizes.append(part.stat().st_size)                                      # the second try starts from what is there
                Path(dst).write_bytes(S.NEW)
                part.unlink()

            with mock.patch.object(setup, "download", download), mock.patch.object(DS, "in_use", lambda p: False), mock.patch.object(setup, "say", lambda *a, **k: None), \
                    mock.patch.object(setup, "ok", lambda *a, **k: None), mock.patch.object(setup, "warn", lambda *a, **k: None):
                setup.qwen4_refresh_sidecar(None, t.p)
                self.assertEqual(t.p.read_bytes(), S.OLD)
                self.assertTrue((stage / (S.NAME + ".part")).is_file(), "the partial file is kept")
                DS.clear_failed(t.p)
                setup.qwen4_refresh_sidecar(None, t.p)
            self.assertEqual(sizes, [0, 20])
            self.assertEqual(t.p.read_bytes(), S.NEW)
            self.assertFalse(stage.exists())
        finally:
            t.doCleanups()

    def test_the_launcher_waits_a_short_while_after_a_failure_and_an_update_does_not_wait_at_all(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rt = D.old_rt(folder)
            cfg = {"model_name": F.model_key(UD), "args": [], F.MTP_CONFIG_KEY: str(rt)}
            DS.mark_failed(rt, "no connection")
            self.assertFalse(DS.refresh_needed(cfg))
            self.assertTrue(DS.refresh_needed(cfg, now=0.0), "`setup.py --update` and `--refresh-draft-layer` ignore the pause")
            self.assertLessEqual(DS.RETRY_AFTER_S, 1800)

    def test_a_hash_mismatch_of_the_gsq_file_after_the_patch_keeps_the_old_file_untouched(self):
        # (the tool never writes unless head + fetched stretch hash to the pinned SHA-256: tools/test_gsq_mtp_patch.py test_a_server_that_sends_other_bytes_changes_nothing)
        t = D.GsqDrafter("test_without_a_connection_the_old_file_and_runtime_stay_and_nothing_is_lost")
        t.setUp()
        try:
            shard, rt, trunk, cfg = t.setup_old_install()
            wrong = types.SimpleNamespace(returncode=3)                                 # the tool says: not a file it can fix
            a, b, c = D.quiet()
            with a, b, c, mock.patch.object(setup, "run", lambda cmd, **kw: wrong), mock.patch.object(setup, "qwen4_gguf_urls", lambda role, build=None: ["https://x/m.gguf"]), \
                    mock.patch.object(DS, "in_use", lambda p: False):
                self.assertEqual(setup.qwen4_gguf_upgrade_shard1(None, shard, D.GSQ, rt=rt), "skip")
            self.assertEqual(shard.read_bytes(), D.Shard.OLD)
        finally:
            t.doCleanups()


class Rule4_ItIsVisible(unittest.TestCase):
    def test_every_family_says_one_plain_line_and_a_done_line(self):
        with tempfile.TemporaryDirectory() as d:
            said = []
            D_ = D.UnslothDrafter()
            D.old_rt(Path(d))
            ud_go(Path(d), D_.fake_run([]), said=said)
            self.assertTrue(any("Updating the draft layer to Qwen's new version" in s and "GB to fetch" in s for s in said), said)
            self.assertTrue(any("the draft layer is now Qwen's new version" in s for s in said), said)
        t = S.Refresh("test_the_old_sidecar_is_replaced_by_the_checked_new_one")
        t.setUp()
        try:
            said = []
            with mock.patch.object(setup, "download", lambda url, dst, what=None, **kw: (Path(dst).parent.mkdir(parents=True, exist_ok=True), Path(dst).write_bytes(S.NEW))), \
                    mock.patch.object(setup, "say", lambda *a, **k: said.append(" ".join(map(str, a)))), mock.patch.object(setup, "ok", lambda *a, **k: said.append(" ".join(map(str, a)))), \
                    mock.patch.object(setup, "warn", lambda *a, **k: None), mock.patch.object(DS, "in_use", lambda p: False):
                setup.qwen4_refresh_sidecar(None, t.p)
            self.assertTrue(any("Updating the draft layer to Qwen's new version" in s and "MB" in s for s in said), said)
            self.assertTrue(any("the draft layer is now Qwen's new version" in s for s in said), said)
        finally:
            t.doCleanups()
        g = D.GsqDrafter("test_only_the_changed_stretch_is_downloaded_and_the_runtime_is_made_again")
        g.setUp()
        try:
            shard, rt, trunk, cfg = g.setup_old_install()
            said = []
            g.tools = []
            with mock.patch.object(setup, "run", g.fake_cmd), mock.patch.object(setup, "qwen4_gguf_urls", lambda role, build=None: ["https://x/m.gguf"]), \
                    mock.patch.object(setup, "say", lambda *a, **k: said.append(" ".join(map(str, a)))), mock.patch.object(setup, "ok", lambda *a, **k: said.append(" ".join(map(str, a)))), \
                    mock.patch.object(setup, "warn", lambda *a, **k: None), mock.patch.object(DS, "in_use", lambda p: False):
                setup.refresh_stale_drafter(cfg)
            self.assertTrue(any("Updating the draft layer to Qwen's new version" in s and "464 MiB" in s for s in said), said)
            self.assertTrue(any("the draft layer is now Qwen's new version" in s for s in said), said)
        finally:
            g.doCleanups()

    def test_the_terminal_shows_the_line_with_a_moving_bar_and_a_done_line(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            D.old_rt(folder)
            cfg = folder / "strata-x.json"
            cfg.write_text(json.dumps({"model_name": F.model_key(UD), "args": [], F.MTP_CONFIG_KEY: str(folder / "mtp-rt")}), encoding="utf-8")
            lines = ("  MTP draft layer:   0.44 / 1.72 GB (25%)", "  MTP draft layer:   1.72 / 1.72 GB (100%)")
            RN, me, calls, emitted = D.Launcher.runner(D.Launcher(), cfg, lines=lines)
            real = DS.refresh_needed
            seq = iter([True, False])                                                   # needed before, done after
            with mock.patch.object(DS, "refresh_needed", lambda c, now=None: next(seq)):
                RN.Runner.refresh_old_drafter(me, cfg)
            texts = [(e[1], e[2]) for e in emitted]
            self.assertEqual(texts[0], ("Updating the draft layer to Qwen's new version (one time; only that layer is fetched)…", 0))
            self.assertIn(("MTP draft layer:   0.44 / 1.72 GB (25%)", 25), texts)
            self.assertIn(("MTP draft layer:   1.72 / 1.72 GB (100%)", 99), texts)
            self.assertEqual(texts[-1], ("The draft layer is now Qwen's new version.", 100))
            self.assertIs(DS.refresh_needed, real)

    def test_the_apps_progress_panel_reads_these_lines(self):
        # the app shows an install job's lines through tools/strata_mcp.py install_progress; the draft layer's own progress line is the one it already knows
        import strata_mcp as M
        lines = ["  Updating the draft layer to Qwen's new version (about 1.7 GB to fetch, one time) ...", "  MTP draft layer:   0.44 / 1.72 GB (25%)"]
        prog = M.install_progress(lines)
        self.assertTrue(prog.get("download") or prog.get("label"), prog)


class Rule5_OnlyWhatIsOurs(unittest.TestCase):
    def test_drafting_off_fetches_nothing_for_every_family(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rt = D.old_rt(folder)
            gsq_rt = D.old_rt(folder, "mtp-rt-blk40", "qwen4_mtp_rt")
            side = folder / F.MTP_FILE
            side.write_bytes(b"x")
            for cfg in ({"model_name": F.model_key(UD), "args": [], F.MTP_CONFIG_KEY: str(rt), "mtp": False},
                        {"model_name": F.model_key(UD), "args": [], F.MTP_CONFIG_KEY: str(rt), F.MTP_MODE_KEY: "off"},
                        {"model_name": F.model_key(D.GSQ), "args": [], F.MTP_CONFIG_KEY: str(gsq_rt), "mtp": False},
                        {"model_name": "qwen4-35b-a3b-balanced", "args": ["--model", str(folder / "Qwen4-35B-A3B-Balanced.strata")], F.MTP_CONFIG_KEY: str(side), "mtp": False}):
                self.assertFalse(DS.refresh_needed(cfg, now=0.0), cfg)
                self.assertFalse(DS.refresh_needed({k: v for k, v in cfg.items() if k != F.MTP_CONFIG_KEY}, now=0.0), "no draft layer installed: none is fetched")

    def test_a_gsq_file_is_not_patched_while_drafting_is_off_and_the_earlier_file_is_accepted(self):
        t = D.GsqDrafter("test_without_a_connection_the_old_file_and_runtime_stay_and_nothing_is_lost")
        t.setUp()
        try:
            shard, rt, trunk, cfg = t.setup_old_install()
            shard.with_name(shard.name + ".done").unlink()
            ran = []
            a, b, c = D.quiet()
            with a, b, c, mock.patch.object(setup, "run", lambda cmd, **kw: ran.append(cmd)), mock.patch.object(setup, "own_file_map", lambda a_: {}):
                got = setup.qwen4_gguf_fetch(types.SimpleNamespace(gguf_dir=None), "shard1", t.folder, False, D.GSQ, patch=False)
            self.assertEqual(got, shard)
            self.assertEqual(ran, [], "nothing is fetched for a draft layer that is off")
            self.assertEqual(shard.read_bytes(), D.Shard.OLD)
            self.assertIn(f"sha256 {D.Shard.OLD_SHA}", setup.mark_text(shard))          # the earlier published file is the one the finish mark names: it is not deleted as "wrong"
        finally:
            t.doCleanups()

    def test_files_the_person_supplied_are_left_alone(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            side = folder / F.MTP_FILE
            with mock.patch.dict(F.FILES, {F.MTP_FILE: (64, F.FILES[F.MTP_FILE][1])}):
                side.write_bytes(b"x" * 64)                                              # a sidecar the person put there: no finish mark of Strata beside it
                self.assertEqual(DS.sidecar_state(side), "own")
                side.with_name(side.name + ".done").write_text("sha256 " + F.FILES_EARLIER[F.MTP_FILE][0], encoding="utf-8")
                self.assertEqual(DS.sidecar_state(side), "old")                          # one Strata downloaded
                cfg = {"model_name": "qwen4-35b-a3b-ultra", "args": ["--model", "x.strata"], F.MTP_CONFIG_KEY: str(side), "own_gguf_dir": str(folder)}
                self.assertFalse(DS.refresh_needed(cfg), "\"use my files\" folder")
            rt = D.old_rt(folder)
            (rt / prepared_files.STAMP_NAME).unlink()
            self.assertEqual(DS.state(rt, UD), "own", "a runtime Strata's setup did not make")
            self.assertFalse(DS.refresh_needed({"model_name": F.model_key(UD), "args": [], F.MTP_CONFIG_KEY: str(rt)}))
            gcfg = {"model_name": F.model_key(UD), "args": [], F.MTP_CONFIG_KEY: str(folder / "somewhere" / "mtp-rt"), "own_gguf_dir": str(folder)}
            self.assertFalse(DS.refresh_needed(gcfg))

    def test_the_mac_is_not_touched(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rt = D.old_rt(folder)
            cfg = {"model_name": F.model_key(UD), "args": [], F.MTP_CONFIG_KEY: str(rt)}
            self.assertTrue(DS.refresh_needed(cfg))
            self.assertFalse(DS.refresh_needed({**cfg, "backend": "metal"}))
            with mock.patch.object(DS.sys, "platform", "darwin"):
                self.assertFalse(DS.refresh_needed(cfg))
            side = folder / F.MTP_FILE
            with mock.patch.dict(F.FILES, {F.MTP_FILE: (64, F.FILES[F.MTP_FILE][1])}):
                side.write_bytes(b"x" * 64)
                side.with_name(side.name + ".done").write_text("sha256 " + F.FILES_EARLIER[F.MTP_FILE][0], encoding="utf-8")
                tier = {"model_name": "qwen4-35b-a3b-compact", "args": ["--model", "x.strata"], F.MTP_CONFIG_KEY: str(side)}
                self.assertTrue(DS.refresh_needed(tier))
                self.assertFalse(DS.refresh_needed({**tier, "backend": "metal"}))
                with mock.patch.object(DS.sys, "platform", "darwin"):
                    self.assertFalse(DS.refresh_needed(tier))


class Rule6_NeverUnderARunningEngine(unittest.TestCase):
    def test_unsloth_runtime_waits_for_the_next_start(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rt = D.old_rt(folder)
            calls, said, warned = [], [], []
            self.assertEqual(ud_go(folder, D.UnslothDrafter().fake_run(calls), said=said, warned=warned, busy=True), rt)
            self.assertEqual(calls, [])
            self.assertEqual((rt / "dense.bin").read_bytes(), b"OLD")
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["mtp-rt"])
            self.assertTrue(any("A model is loaded" in s and "next start" in s for s in said), said)
            self.assertFalse(DS.retry_blocked(rt), "waiting for a stop is not a failure")

    def test_sidecar_waits_for_the_next_start(self):
        t = S.Refresh("test_the_old_sidecar_is_replaced_by_the_checked_new_one")
        t.setUp()
        try:
            said = []
            with mock.patch.object(setup, "download", side_effect=AssertionError("nothing is fetched")), mock.patch.object(DS, "in_use", lambda p: True), \
                    mock.patch.object(setup, "say", lambda *a, **k: said.append(" ".join(map(str, a)))):
                setup.qwen4_refresh_sidecar(None, t.p)
            self.assertEqual(t.p.read_bytes(), S.OLD)
            self.assertTrue(any("A model is loaded" in s for s in said))
        finally:
            t.doCleanups()

    def test_gsq_waits_for_the_next_start_and_the_file_is_not_written(self):
        t = D.GsqDrafter("test_only_the_changed_stretch_is_downloaded_and_the_runtime_is_made_again")
        t.setUp()
        try:
            shard, rt, trunk, cfg = t.setup_old_install()
            t.tools = []
            a, b, c = D.quiet()
            with a, b, c, mock.patch.object(setup, "run", t.fake_cmd), mock.patch.object(setup, "qwen4_gguf_urls", lambda role, build=None: ["https://x/m.gguf"]), \
                    mock.patch.object(DS, "in_use", lambda p: True):
                self.assertEqual(setup.refresh_stale_drafter(cfg), 0)
            self.assertEqual(shard.read_bytes(), D.Shard.OLD)
            self.assertNotIn("gsq_mtp_patch.py", t.tools)
            self.assertNotIn("qwen4_mtp_rt.py", t.tools)
            self.assertEqual(DS.state(rt, D.GSQ), "old")
        finally:
            t.doCleanups()

    def test_in_use_reads_the_running_models(self):
        from strata_control import engine_update as EU
        with tempfile.TemporaryDirectory() as d:
            rt = Path(d) / "mtp-rt"
            other = Path(d) / "elsewhere" / "mtp-rt"
            cfgfile = Path(d) / "cfg.json"
            cfgfile.write_text(json.dumps({"args": ["--mtp", str(rt)], F.MTP_CONFIG_KEY: str(rt)}), encoding="utf-8")
            model = EU.RunningModel("launch-x", "x", "ready", 8080, "launch")
            with mock.patch.object(EU, "running_models", lambda: [model]), mock.patch("strata_control.profiles.load", lambda pid: ({"source_config": str(cfgfile)}, 1)):
                self.assertTrue(DS.in_use(rt), "this model reads that runtime")
                self.assertFalse(DS.in_use(other), "another model's runtime is free")
            with mock.patch.object(EU, "running_models", lambda: []):
                self.assertFalse(DS.in_use(rt))
            with mock.patch.object(EU, "running_models", lambda: [EU.RunningModel("a server", "A server", "ready", None, "server", False)]):
                self.assertTrue(DS.in_use(rt), "a server nobody here started: wait")
            with mock.patch.object(EU, "running_models", side_effect=RuntimeError("cannot tell")):
                self.assertTrue(DS.in_use(rt), "not knowing is a reason to wait")


if __name__ == "__main__":
    unittest.main()
