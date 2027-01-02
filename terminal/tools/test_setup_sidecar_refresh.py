"""The MTP sidecar of the .strata tiers (Qwen4-35B-A3B-MTP.strata) was replaced on 2026-12-07 under the same name and size: an installed copy is fetched again once, the old one stays if that fails.

    python -m pytest tools/test_setup_sidecar_refresh.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
from strata_control import drafter_source as DS  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

NAME = F.MTP_FILE
OLD, NEW = b"o" * 64, b"n" * 64
OLD_SHA, NEW_SHA = hashlib.sha256(OLD).hexdigest(), hashlib.sha256(NEW).hexdigest()


class Pins(unittest.TestCase):
    def test_the_new_file_is_pinned_and_the_old_one_is_remembered(self):
        self.assertEqual(F.FILES[NAME], (375_226_368, "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248"))
        self.assertEqual(F.FILES_EARLIER[NAME], ("a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2",))

    def test_the_new_file_has_its_own_name_in_the_repo_so_the_controls_that_pin_the_old_one_keep_working(self):
        src = {"kind": "http", "base": "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main"}
        self.assertEqual(F.urls_for(NAME, src), ["https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata"])
        self.assertEqual(F.urls_for("Qwen4-35B-A3B-Vision.strata", src), ["https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-Vision.strata"])
        self.assertEqual(F.urls_for(NAME, {"base": "x", "files": {NAME: "https://elsewhere/m.strata"}}), ["https://elsewhere/m.strata"])      # a source's own listing wins


class State(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(F.FILES, {NAME: (64, F.FILES[NAME][1])})                  # a 64-byte stand-in for the 375 MB file
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_by_the_finish_mark_and_by_the_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / NAME
            self.assertEqual(DS.sidecar_state(p), "missing")
            p.write_bytes(b"x" * 64)
            self.assertEqual(DS.sidecar_state(p), "own")                                    # right size, other bytes: a person's file
            p.with_name(NAME + ".done").write_text("sha256 " + F.FILES_EARLIER[NAME][0], encoding="utf-8")
            self.assertEqual(DS.sidecar_state(p), "old")
            p.with_name(NAME + ".done").write_text("sha256 " + F.FILES[NAME][1], encoding="utf-8")
            self.assertEqual(DS.sidecar_state(p), "current")
            p.write_bytes(b"short")
            self.assertEqual(DS.sidecar_state(p), "own")

    def test_a_file_without_strata_s_finish_mark_is_never_ours_whatever_its_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / NAME
            p.write_bytes(b"x" * 64)
            self.assertEqual(DS.sidecar_state(p), "own")
            p.with_name(NAME + ".done").write_text("2026-12-04 10:11", encoding="utf-8")        # a mark that names no SHA-256
            self.assertEqual(DS.sidecar_state(p), "own")

    def test_the_launcher_asks_for_a_tier_with_the_old_sidecar_once(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / NAME
            p.write_bytes(b"x" * 64)
            p.with_name(NAME + ".done").write_text("sha256 " + F.FILES_EARLIER[NAME][0], encoding="utf-8")
            cfg = {"model_name": "qwen4-35b-a3b-balanced", "backend": "cuda", "args": ["--model", str(Path(d) / "Qwen4-35B-A3B-Balanced.strata")], F.MTP_CONFIG_KEY: str(p)}
            self.assertTrue(DS.refresh_needed(cfg))
            self.assertFalse(DS.refresh_needed({**cfg, "mtp": False}))
            self.assertFalse(DS.refresh_needed({**cfg, "backend": "metal"}), "a Mac converts the sidecar into another file: not touched here")
            self.assertFalse(DS.refresh_needed({**cfg, F.MTP_MODE_KEY: "off"}))
            DS.mark_failed(p, "no connection")
            self.assertFalse(DS.refresh_needed(cfg), "left alone after a failed try")
            DS.clear_failed(p)
            p.with_name(NAME + ".done").write_text("sha256 " + F.FILES[NAME][1], encoding="utf-8")
            self.assertFalse(DS.refresh_needed(cfg))


class Refresh(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.folder = Path(self.d.name)
        self.addCleanup(self.d.cleanup)
        self.p = self.folder / NAME
        self.p.write_bytes(OLD)
        self.p.with_name(NAME + ".done").write_text("sha256 " + OLD_SHA, encoding="utf-8")                 # (OLD_SHA is FILES_EARLIER's value below: the 64-byte stand-ins)
        for target, value in ((F, {**F.FILES, NAME: (len(NEW), NEW_SHA)}),):
            patcher = mock.patch.object(F, "FILES", value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.dict(F.FILES_EARLIER, {NAME: (OLD_SHA,)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sources = mock.patch.object(F, "sources", lambda *a, **k: [{"kind": "http", "base": "https://huggingface.co/strata-engine/x/resolve/main"}])
        self.sources.start()
        self.addCleanup(self.sources.stop)

    def go(self, served=NEW, fail=None):
        fetched = []

        def download(url, dst, what=None, **kw):
            fetched.append(url)
            if fail:
                raise SystemExit(1)
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            Path(dst).write_bytes(served)

        with mock.patch.object(setup, "download", download), mock.patch.object(setup, "say", lambda *a, **k: None), mock.patch.object(setup, "ok", lambda *a, **k: None), \
                mock.patch.object(setup, "warn", lambda *a, **k: None), mock.patch.object(DS, "in_use", lambda p: False):
            got = setup.qwen4_refresh_sidecar(None, self.p)
        return got, fetched

    def test_the_old_sidecar_is_replaced_by_the_checked_new_one(self):
        got, fetched = self.go()
        self.assertEqual(got, self.p)
        self.assertEqual(self.p.read_bytes(), NEW)
        self.assertEqual(fetched, ["https://huggingface.co/strata-engine/x/resolve/main/Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata"])        # one file, 375 MB
        self.assertEqual(DS.sidecar_state(self.p), "current")
        self.assertEqual(sorted(x.name for x in self.folder.iterdir()), sorted([NAME, NAME + ".done"]))                                         # no update folder left
        self.assertEqual(self.go()[1], [], "the second start downloads nothing")

    def test_a_failed_download_keeps_the_old_sidecar_working(self):
        got, _ = self.go(fail=True)
        self.assertEqual(self.p.read_bytes(), OLD)
        self.assertEqual(DS.sidecar_state(self.p), "old")
        self.assertTrue(DS.retry_blocked(self.p))
        self.assertEqual(sorted(x.name for x in self.folder.iterdir()), sorted([NAME, NAME + ".done", NAME + ".retry.json"]))

    def test_a_wrong_file_from_the_source_is_never_put_in_place(self):
        self.go(served=b"w" * len(NEW))
        self.assertEqual(self.p.read_bytes(), OLD)
        self.assertEqual(DS.sidecar_state(self.p), "old")

    def test_a_current_or_own_file_is_left_alone(self):
        self.p.write_bytes(NEW)
        self.p.with_name(NAME + ".done").write_text("sha256 " + NEW_SHA, encoding="utf-8")
        self.assertEqual(self.go()[1], [])
        self.p.write_bytes(b"mine, another file entirely, same length..............................")
        self.p.with_name(NAME + ".done").unlink()
        self.assertEqual(self.go()[1], [])
        self.assertTrue(self.p.read_bytes().startswith(b"mine"))

    def test_the_setup_flag_does_the_same_for_a_config(self):
        cfg = self.folder / "strata-x.json"
        cfg.write_text(json.dumps({"model_name": "qwen4-35b-a3b-ultra", "backend": "cuda", "args": ["--model", str(self.folder / "Qwen4-35B-A3B-Ultra.strata")], F.MTP_CONFIG_KEY: str(self.p)}), encoding="utf-8")

        def download(url, dst, what=None, **kw):
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            Path(dst).write_bytes(NEW)

        with mock.patch.object(setup, "download", download), mock.patch.object(setup, "say", lambda *a, **k: None), mock.patch.object(setup, "ok", lambda *a, **k: None), \
                mock.patch.object(setup, "warn", lambda *a, **k: None), mock.patch.object(DS, "in_use", lambda p: False):
            self.assertEqual(setup.refresh_stale_drafter(cfg), 0)
        self.assertEqual(self.p.read_bytes(), NEW)


if __name__ == "__main__":
    unittest.main()
