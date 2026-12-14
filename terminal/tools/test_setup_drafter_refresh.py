"""setup.py: a draft layer made from Qwen's earlier weights (before 2026-12-07) is made again once; a failed rebuild keeps the working one; a GSQ-RCO file gets only its changed stretch.

    python -m pytest tools/test_setup_drafter_refresh.py
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import gsq_mtp_patch as G  # noqa: E402
import mtp_fetch  # noqa: E402
import setup  # noqa: E402
from strata_control import drafter_source as DS  # noqa: E402
from strata_control import prepared_files, qwen4_family as F  # noqa: E402

UD, GSQ = "UD-Q4_K_XL", "GSQ-RCO-IQ2_S"
HF = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/%s/" % F.HF_REVISION
MS = "https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master/"


class R:
    def __init__(self, code=0):
        self.returncode = code


def old_rt(folder: Path, name="mtp-rt", tool="mtp_rt") -> Path:
    rt = folder / name
    rt.mkdir(parents=True)
    (rt / "dense.bin").write_bytes(b"OLD")
    (rt / "experts.bin").write_bytes(b"OLD")
    (rt / "draft_vocab.bin").write_bytes(b"my subset")
    prepared_files.stamp(rt, tool)                          # a 0.1.76 install: setup's stamp, no source
    return rt


class _Both:
    def __init__(self, *patches):
        self.patches = patches

    def __enter__(self):
        for p in self.patches:
            p.start()

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()


def quiet():
    """say / warn / ok silenced, and no model is loaded (drafter_source.in_use: the test box may have other lanes' leases)."""
    return (mock.patch.object(setup, "say", lambda *a, **k: None), mock.patch.object(setup, "warn", lambda *a, **k: None),
            _Both(mock.patch.object(setup, "ok", lambda *a, **k: None), mock.patch.object(DS, "in_use", lambda p: False)))


class UnslothDrafter(unittest.TestCase):
    def fake_run(self, calls, fetch_code=0, boom_at=None):
        def run(cmd, **kw):
            tool = Path(cmd[1]).name
            calls.append((tool, list(cmd)))
            if tool == "mtp_fetch.py":
                return R(fetch_code)
            if boom_at == tool:
                raise SystemExit(1)
            if tool == "mtp_rt.py":
                out = Path(cmd[cmd.index("--out") + 1])
                out.mkdir(parents=True, exist_ok=True)
                (out / "dense.bin").write_bytes(b"NEW")
                (out / "experts.bin").write_bytes(b"NEW")
            return R(0)
        return run

    def go(self, folder, run):
        a, b, c = quiet()
        with a, b, c, mock.patch.object(setup, "run", run), mock.patch.object(setup, "qwen4_mtp_repos", lambda probe=True: [HF, MS]):
            return setup.qwen4_gguf_mtp_rt(folder, UD)

    def test_an_install_of_the_earlier_weights_is_made_again_once(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rt = old_rt(folder)
            self.assertEqual(DS.state(rt, UD), "old")
            calls = []
            self.assertEqual(self.go(folder, self.fake_run(calls)), rt)
            self.assertEqual([c[0] for c in calls], ["mtp_fetch.py", "mtp_pack.py", "mtp_rt.py"])
            self.assertEqual(calls[0][1][calls[0][1].index("--repo") + 1], HF)               # the pinned new revision
            self.assertEqual((rt / "dense.bin").read_bytes(), b"NEW")
            self.assertEqual((rt / "draft_vocab.bin").read_bytes(), b"my subset")             # the person's subset is carried over
            self.assertEqual(DS.state(rt, UD), "current")
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["mtp-rt"])            # no .new / .old / work folder left
            more = []
            self.assertEqual(self.go(folder, self.fake_run(more)), rt)
            self.assertEqual(more, [], "the second start does not rebuild")

    def test_a_rebuild_goes_into_a_folder_of_its_own_not_over_the_working_one(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            old_rt(folder)
            calls = []
            self.go(folder, self.fake_run(calls))
            out = [Path(c[1][c[1].index("--out") + 1]) for c in calls if c[0] == "mtp_rt.py"][0]
            self.assertEqual(out.name, "mtp-rt.new")

    def test_a_failed_rebuild_keeps_the_old_runtime_for_every_kind_of_failure(self):
        for label, kw in (("offline", {"fetch_code": 5}), ("too slow", {"fetch_code": 6}), ("fetch crashed", {"fetch_code": 1}), ("pack failed", {"boom_at": "mtp_pack.py"}),
                          ("runtime step failed", {"boom_at": "mtp_rt.py"})):
            with self.subTest(label), tempfile.TemporaryDirectory() as d:
                folder = Path(d)
                rt = old_rt(folder)
                got = self.go(folder, self.fake_run([], **kw))
                self.assertEqual(got, rt, "the model still gets its draft layer")
                self.assertEqual((rt / "dense.bin").read_bytes(), b"OLD")
                self.assertEqual((rt / "draft_vocab.bin").read_bytes(), b"my subset")
                self.assertFalse((folder / "mtp-rt.new").exists())
                self.assertEqual(DS.state(rt, UD), "old", "so the next try is made")
                self.assertTrue(DS.retry_blocked(rt), "but the launcher leaves it alone for a while")

    def test_a_runtime_that_was_not_written_keeps_the_old_one(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rt = old_rt(folder)

            def run(cmd, **kw):
                return R(0)                                          # every step "worked" but wrote nothing

            self.assertEqual(self.go(folder, run), rt)
            self.assertEqual((rt / "dense.bin").read_bytes(), b"OLD")

    def test_a_first_install_is_stamped_current_and_a_failed_first_install_is_off(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rt = self.go(folder, self.fake_run([]))
            self.assertEqual(DS.state(rt, UD), "current")
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(self.go(Path(d), self.fake_run([], fetch_code=5)))               # nothing to keep: MTP off, as before

    def test_a_folder_a_person_made_by_hand_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rt = folder / "mtp-rt"
            rt.mkdir()
            (rt / "dense.bin").write_bytes(b"MINE")
            calls = []
            self.assertEqual(self.go(folder, self.fake_run(calls)), rt)
            self.assertEqual(calls, [])


class Shard:
    """A small stand-in for a GSQ-RCO file: the last 0.7 MB is the draft layer."""
    OFFSET, SIZE = 3_000_000, 3_700_000
    HEAD = random.Random(1).randbytes(OFFSET)
    OLD_TAIL, NEW_TAIL = random.Random(2).randbytes(SIZE - OFFSET), random.Random(3).randbytes(SIZE - OFFSET)
    OLD, NEW = HEAD + OLD_TAIL, HEAD + NEW_TAIL
    OLD_SHA, NEW_SHA = hashlib.sha256(OLD).hexdigest(), hashlib.sha256(NEW).hexdigest()
    NAME = F.GGUF_QUANTS[GSQ]["shard1"][0]


class GsqDrafter(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.folder = Path(self.d.name)
        self.addCleanup(self.d.cleanup)
        row = dict(F.GGUF_QUANTS[GSQ])
        row["shard1"] = (Shard.NAME, Shard.SIZE, Shard.NEW_SHA)
        row["mtp_patch"] = {"offset": Shard.OFFSET, "old_sha256": Shard.OLD_SHA}
        patcher = mock.patch.dict(F.GGUF_QUANTS, {GSQ: row})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.ranges = []
        self.net_ok = True
        self.addCleanup(mock.patch.stopall)

    def serve(self, url, start=None, end=None, retries=6):
        self.ranges.append((start, end))
        if not self.net_ok:
            from strata_control import netpolicy
            raise netpolicy.NetFailure("huggingface.co", "offline")
        return Shard.NEW[start:end + 1]

    def fake_cmd(self, cmd, **kw):
        tool = Path(cmd[1]).name
        self.tools.append(tool)
        if tool == "gsq_mtp_patch.py":
            with mock.patch.object(mtp_fetch, "get", self.serve), mock.patch.object(G, "say", lambda *a: None):
                return R(G.main(cmd[2:]))
        out = Path(cmd[cmd.index("--out") + 1])                                    # qwen4_mtp_rt.py: reads the shard's draft layer
        out.mkdir(parents=True, exist_ok=True)
        tail = Path(cmd[cmd.index("--gguf") + 1]).read_bytes()[Shard.OFFSET:]
        (out / "dense.bin").write_bytes(hashlib.sha256(tail).digest())              # "the runtime" is a function of the draft layer's bytes
        (out / "experts.bin").write_bytes(b"e")
        return R(0)

    def setup_old_install(self):
        shard = self.folder / Shard.NAME
        shard.write_bytes(Shard.OLD)
        setup.mark(shard, f"sha256 {Shard.OLD_SHA}")
        rt = old_rt(self.folder, "mtp-rt-blk40", "qwen4_mtp_rt")
        (rt / "dense.bin").write_bytes(hashlib.sha256(Shard.OLD_TAIL).digest())
        trunk = self.folder / "trunk.gguf"
        trunk.write_bytes(b"trunk view")
        prepared_files.stamp(trunk, "qwen4_split_gguf", source=prepared_files.source_identity(shard, []))
        cfg = self.folder / "strata-qwen4-35b-a3b-gsq-rco-iq2_s.json"
        cfg.write_text(json.dumps({"model_name": F.model_key(GSQ), "args": ["--native", str(trunk), "--ple-gguf", str(self.folder / "ple.gguf")], F.MTP_CONFIG_KEY: str(rt)}), encoding="utf-8")
        return shard, rt, trunk, cfg

    def test_only_the_changed_stretch_is_downloaded_and_the_runtime_is_made_again(self):
        shard, rt, trunk, cfg = self.setup_old_install()
        before = shard.stat().st_mtime_ns
        self.tools = []
        a, b, c = quiet()
        with a, b, c, mock.patch.object(setup, "run", self.fake_cmd), mock.patch.object(setup, "qwen4_gguf_urls", lambda role, build=None: ["https://huggingface.co/x/m.gguf"]):
            self.assertEqual(setup.refresh_stale_drafter(cfg), 0)
        self.assertEqual(hashlib.sha256(shard.read_bytes()).hexdigest(), Shard.NEW_SHA, "the whole file is the new one")
        self.assertTrue(self.ranges and all(s >= Shard.OFFSET for s, _e in self.ranges), self.ranges)
        self.assertEqual(sum(e - s + 1 for s, e in self.ranges), Shard.SIZE - Shard.OFFSET)     # 0.7 of 3.7 MB: here, 464 MiB of 13 to 16 GB
        self.assertEqual(self.tools, ["gsq_mtp_patch.py", "qwen4_mtp_rt.py"])
        self.assertEqual((rt / "dense.bin").read_bytes(), hashlib.sha256(Shard.NEW_TAIL).digest())
        self.assertEqual(DS.state(rt, GSQ), "current")
        self.assertEqual(shard.stat().st_mtime_ns, before, "the file keeps its time: the trunk view and the pack are not taken for out of date")
        self.assertEqual(prepared_files.source_state(trunk, shard, []), "same", "the trunk view is not cut again")
        self.assertIn(f"sha256 {Shard.NEW_SHA}", setup.mark_text(shard))
        self.assertEqual((rt / "draft_vocab.bin").read_bytes(), b"my subset")
        again = []
        self.tools = again
        with a, b, c, mock.patch.object(setup, "run", self.fake_cmd):
            setup.refresh_stale_drafter(cfg)
        self.assertEqual(again, [], "the second start does nothing")

    def test_without_a_connection_the_old_file_and_runtime_stay_and_nothing_is_lost(self):
        shard, rt, trunk, cfg = self.setup_old_install()
        self.net_ok = False
        self.tools = []
        a, b, c = quiet()
        with a, b, c, mock.patch.object(setup, "run", self.fake_cmd), mock.patch.object(setup, "qwen4_gguf_urls", lambda role, build=None: ["https://huggingface.co/x/m.gguf"]):
            self.assertEqual(setup.refresh_stale_drafter(cfg), 0)
        self.assertEqual(shard.read_bytes(), Shard.OLD)
        self.assertNotIn("qwen4_mtp_rt.py", self.tools, "no rebuild from the old file")
        self.assertEqual((rt / "dense.bin").read_bytes(), hashlib.sha256(Shard.OLD_TAIL).digest())
        self.assertEqual(prepared_files.source_state(trunk, shard, []), "same")
        self.assertEqual(DS.state(rt, GSQ), "old")
        self.assertIn(f"sha256 {Shard.OLD_SHA}", setup.mark_text(shard), "the file was verified as the earlier published one")

    def test_upgrade_shard1_in_the_download_step_returns_the_state(self):
        shard, rt, trunk, cfg = self.setup_old_install()
        self.tools = []
        a, b, c = quiet()
        with a, b, c, mock.patch.object(setup, "run", self.fake_cmd), mock.patch.object(setup, "qwen4_gguf_urls", lambda role, build=None: ["https://huggingface.co/x/m.gguf"]):
            self.assertEqual(setup.qwen4_gguf_upgrade_shard1(None, shard, GSQ), "new")
            self.assertEqual(setup.qwen4_gguf_upgrade_shard1(None, shard, GSQ), "new")           # the finish mark says so: the tool does not run again
            self.assertEqual(self.tools, ["gsq_mtp_patch.py"])
            self.assertEqual(setup.qwen4_gguf_upgrade_shard1(None, shard, GSQ, own=True), "skip")        # the person's own file is never changed
            self.assertEqual(setup.qwen4_gguf_upgrade_shard1(None, shard, UD), "skip")                   # an Unsloth build has no such stretch
            self.assertEqual(setup.qwen4_gguf_upgrade_shard1(None, self.folder / "nothing.gguf", GSQ), "skip")

    def test_a_new_install_builds_from_the_pinned_file_and_is_current(self):
        shard = self.folder / Shard.NAME
        shard.write_bytes(Shard.NEW)
        setup.mark(shard, f"sha256 {Shard.NEW_SHA}")
        self.tools = []
        a, b, c = quiet()
        with a, b, c, mock.patch.object(setup, "run", self.fake_cmd):
            rt = setup.qwen4_gguf_file_mtp_rt(self.folder, GSQ, shard)
        self.assertEqual(DS.state(rt, GSQ), "current")
        self.assertEqual(self.tools, ["qwen4_mtp_rt.py"])

    def test_a_runtime_built_from_a_file_that_is_not_yet_the_pinned_one_is_made_again_later(self):
        shard = self.folder / Shard.NAME
        shard.write_bytes(Shard.OLD)                                  # the patch could not run (no connection): the old file, no mark
        self.tools = []
        a, b, c = quiet()
        with a, b, c, mock.patch.object(setup, "run", self.fake_cmd):
            rt = setup.qwen4_gguf_file_mtp_rt(self.folder, GSQ, shard)
            self.assertEqual(DS.state(rt, GSQ), "old")
            shard.write_bytes(Shard.NEW)
            setup.mark(shard, f"sha256 {Shard.NEW_SHA}")
            setup.qwen4_gguf_file_mtp_rt(self.folder, GSQ, shard)
        self.assertEqual(DS.state(rt, GSQ), "current")
        self.assertEqual(self.tools, ["qwen4_mtp_rt.py", "qwen4_mtp_rt.py"])


class Launcher(unittest.TestCase):
    """strata launch: an installed model whose draft layer is old gets `setup.py --refresh-draft-layer` before the start; any trouble there never stops the launch."""

    def runner(self, cfg_path, lines=("making it",), boom=None):
        from strata_cli.launch import runner as RN
        calls, emitted = [], []

        class Proc:
            def wait(self):
                return 0

        def spawn(argv, **kw):
            calls.append(argv)
            if boom:
                raise boom
            return Proc()

        me = types.SimpleNamespace(catalog=types.SimpleNamespace(src=Path("/ctl"), root=Path("/ctl/install")), python="py", cancel=types.SimpleNamespace(is_set=lambda: False),
                                   _env=lambda: {}, _spawn=spawn, _read_lines=lambda p: iter([None, *lines]), _stop_children=lambda: None,
                                   emit=lambda *a, **k: emitted.append(a))
        return RN, me, calls, emitted

    def test_the_old_draft_layer_is_refreshed_before_the_start(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            old_rt(folder)
            cfg = folder / "strata-x.json"
            cfg.write_text(json.dumps({"model_name": F.model_key(UD), "args": [], F.MTP_CONFIG_KEY: str(folder / "mtp-rt")}), encoding="utf-8")
            RN, me, calls, emitted = self.runner(cfg)
            RN.Runner.refresh_old_drafter(me, cfg)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1:], [str(Path("/ctl") / "setup.py"), "--refresh-draft-layer", str(cfg)])
            self.assertTrue(any("draft layer" in str(e[1]) for e in emitted))

    def test_nothing_runs_when_it_is_current_off_or_failed_a_moment_ago(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rt = old_rt(folder)
            base = {"model_name": F.model_key(UD), "args": [], F.MTP_CONFIG_KEY: str(rt)}
            cfg = folder / "strata-x.json"
            for extra in ({"mtp": False}, {}):
                cfg.write_text(json.dumps({**base, **extra}), encoding="utf-8")
                RN, me, calls, _ = self.runner(cfg)
                if extra == {}:
                    DS.stamp(rt, DS.expected(UD))
                RN.Runner.refresh_old_drafter(me, cfg)
                self.assertEqual(calls, [])
            (rt / DS.STAMP_NAME).unlink()
            DS.mark_failed(rt, "no connection")
            RN, me, calls, _ = self.runner(cfg)
            RN.Runner.refresh_old_drafter(me, cfg)
            self.assertEqual(calls, [])

    def test_a_spawn_that_fails_does_not_stop_the_launch(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            old_rt(folder)
            cfg = folder / "strata-x.json"
            cfg.write_text(json.dumps({"model_name": F.model_key(UD), "args": [], F.MTP_CONFIG_KEY: str(folder / "mtp-rt")}), encoding="utf-8")
            RN, me, calls, _ = self.runner(cfg, boom=OSError("no such file"))
            RN.Runner.refresh_old_drafter(me, cfg)                          # no exception
            self.assertEqual(len(calls), 1)


class EngineSeesNothingNew(unittest.TestCase):
    def test_the_engine_arguments_and_the_runtime_layout_did_not_change(self):
        # the engine reads the same folder (dense.bin, experts.bin, draft_vocab.bin) made by the same tools; --mtp / --spec flags are the ones of 0.1.76
        a = F.gguf_engine_args("/t/trunk", "/t/s2", mtp_rt="/t/rt", backend="cuda")
        self.assertEqual(a[a.index("--mtp"):a.index("--mtp") + 6], ["--mtp", "/t/rt", "--spec", "3", "--spec-min-p", "0.5"])
        self.assertEqual(F.GGUF_MTP_CHAIN, ("tools/mtp_fetch.py", "tools/mtp_pack.py", "tools/mtp_rt.py"))
        self.assertEqual(F.GGUF_MTP_FILE_TOOL, "tools/qwen4_mtp_rt.py")
        self.assertEqual((F.GGUF_MTP_RT, F.GGUF_MTP_RT_FILE), ("mtp-rt", "mtp-rt-blk40"))


if __name__ == "__main__":
    unittest.main()
