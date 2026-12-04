"""inclusionAI Ling-3.2-Air in setup.py and the catalog (tools/strata_mcp.py): the family table, when it is offered, the file fetch from a configured source (and never without one),
the engine arguments from the memory-tier plan, the model row and the install plan, the config choices read back, the setup flags.

    python -m pytest tools/test_setup_ling32.py
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import http.server
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
import strata_mcp as M  # noqa: E402
from strata_control import ling32_family, ling32_fit  # noqa: E402

GIB = ling32_fit.GIB


def ns(**kw) -> argparse.Namespace:
    base = dict(tier=None, vram_budget_gib=None, ram_budget_gib=None, turbo_ssd=False, cpu_coexec=None, thinking=None, gguf_dir=None, models_dir=None, model=None, context=None, yes=True)
    base.update(kw)
    return argparse.Namespace(**base)


@contextlib.contextmanager
def ling32_switch(released: bool):
    """The shipped release switch (terminal/data/ling32-sources.json "released") pinned to one value, so a test does not depend on what the repository ships today.  0.2.25 ships it
    `true`; `false` is the fixture for the behaviour of a build that does not publish the model: no source set by hand, no STRATA_LING32_SHOW, one prepared (and, unreleased, ignored) source."""
    with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}):
        os.environ.pop(ling32_family.SOURCE_ENV, None)
        os.environ.pop("STRATA_LING32_SHOW", None)
        f = Path(d) / "ling32-sources.json"
        f.write_text(json.dumps({"released": released, "sources": [{"kind": "http", "base": "https://example.invalid/ling"}]}), encoding="utf-8")
        with mock.patch.object(ling32_family, "SOURCES_FILE", f):
            yield


class Table(unittest.TestCase):
    def test_the_family_matches_the_data(self):
        fam = setup.LING32_FAMILIES["ling-3.2-air"]
        self.assertEqual(list(fam["models"]), ["SQ-96"])
        self.assertEqual((fam["arch"], fam["tag"], fam["name"]), ("ling32", "ling-3.2-air-", "ling-3.2-air"))
        self.assertTrue(fam["ling32"])
        self.assertIs(fam["vision"], True)                    # pictures are on by default (L32-VISION)
        for name, (size, sha) in ling32_family.FILES.items():
            self.assertTrue(re.fullmatch(r"[0-9a-f]{64}", sha), name)
            self.assertGreater(size, 10 ** 8)

    def test_it_is_not_in_the_tables_other_tests_pin(self):
        for table in (setup.FAMILIES, setup.OWN_PATH_FAMILIES, setup.HY4_FAMILIES, setup.INKLING_FAMILIES):
            self.assertNotIn("ling-3.2-air", table)

    def test_the_cli_takes_the_family_and_the_flags(self):
        # (a bare `--help` on a Mac is the Metal installer's own help, metal/setup_mac.py, which lists three families; a Ling request goes on in setup.py on every platform)
        r = subprocess.run([sys.executable, str(HERE.parent / "setup.py"), "--family", "ling-3.2-air", "--help"], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0)
        for flag in ("ling-3.2-air", "--tier", "--vram-budget-gib", "--ram-budget-gib", "--turbo-ssd", "--cpu-coexec", "--thinking"):
            self.assertIn(flag, r.stdout)
        self.assertIn("faster, may change answers", " ".join(r.stdout.split()))
        bad = subprocess.run([sys.executable, str(HERE.parent / "setup.py"), "--family", "ling-3.2-air", "--model", "SQ-64", "--yes", "--no-start"], capture_output=True, text=True, timeout=120)
        self.assertNotEqual(bad.returncode, 0)                  # SQ-64 is a Hy4-Flash size: setup stops before any step, in plain words
        out = bad.stdout + bad.stderr
        if "no NVIDIA GPU" not in out:                          # a box with no card stops at step 1, before the family is looked at (the same skip the Hy4 tests make)
            self.assertIn("has no SQ-64 model file", out)

    def test_the_model_flag_without_a_family_still_means_hy4(self):
        r = subprocess.run([sys.executable, str(HERE.parent / "setup.py"), "--model", "SQ-96", "--yes", "--no-start"], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 2)
        self.assertIn("--family hy4-flash", r.stderr)


class Offered(unittest.TestCase):
    def test_nothing_is_offered_without_a_source_or_a_file(self):
        # the UNRELEASED behaviour (switch false): a build that does not publish the model offers it only for a source set by hand or files on the disk
        with ling32_switch(False), tempfile.TemporaryDirectory() as d, mock.patch.object(M.Strata, "data_dir", return_value=Path(d) / "no-such-strata-dir"):
            self.assertFalse(setup.ling32_offered(ns(models_dir=d)))
            self.assertFalse(M.Strata(HERE.parent).ling32_visible())

    def test_released_it_is_offered_with_no_source_and_no_file(self):
        # the RELEASED behaviour (0.2.25): the shipped source counts, so the model is in every list on a PC that has nothing of it
        with ling32_switch(True), tempfile.TemporaryDirectory() as d, mock.patch.object(M.Strata, "data_dir", return_value=Path(d) / "no-such-strata-dir"):
            self.assertTrue(setup.ling32_offered(ns(models_dir=d)))
            self.assertTrue(M.Strata(HERE.parent).ling32_visible())
            self.assertEqual([s["base"] for s in ling32_family.sources()], ["https://example.invalid/ling"])

    def test_a_source_or_a_whole_file_offers_it(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, {ling32_family.SOURCE_ENV: "https://example.invalid/x"}):
                self.assertTrue(setup.ling32_offered(ns(models_dir=d)))
        blob = b"x" * 4096                                 # the check is by size: pin a small size, never write a file of the real 87 GB (on Windows truncate() fills it with zeros)
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}, clear=False), mock.patch.dict(ling32_family.FILES, {ling32_family.MODEL_FILE: (len(blob), hashlib.sha256(blob).hexdigest())}):
            os.environ.pop(ling32_family.SOURCE_ENV, None)
            folder = Path(d) / "ling-3.2-air"
            folder.mkdir()
            (folder / ling32_family.MODEL_FILE).write_bytes(blob)
            self.assertTrue(setup.ling32_offered(ns(models_dir=d)))


class Fetch(unittest.TestCase):
    def tiny(self, blob: bytes):
        return mock.patch.dict(ling32_family.FILES, {ling32_family.MODEL_FILE: (len(blob), hashlib.sha256(blob).hexdigest())})

    def test_no_source_is_a_plain_failure_naming_the_variable(self):
        # unreleased (switch false) and nothing set by hand: no source at all
        with ling32_switch(False), tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
            with mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
                try:
                    setup.ling32_fetch(ns(), ling32_family.MODEL_FILE, Path(d), False)
                finally:
                    self.assertIn(ling32_family.SOURCE_ENV, fail.call_args[0][1])

    def test_released_the_shipped_source_is_used_with_nothing_set(self):
        blob = b"ling" * 64
        seen = []

        def fake_download(url, dst, name, *a, **k):
            seen.append(url)
            Path(dst).write_bytes(blob)

        with ling32_switch(True), self.tiny(blob), tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "download", side_effect=fake_download):
            got = setup.ling32_fetch(ns(), ling32_family.MODEL_FILE, Path(d), False)
            self.assertEqual(got, Path(d) / ling32_family.MODEL_FILE)
        self.assertEqual(seen, ["https://example.invalid/ling/" + ling32_family.MODEL_FILE])

    def test_one_file_from_a_configured_source_is_downloaded_and_hash_checked(self):
        blob = (b"ling" * 5000)[:12345]
        with tempfile.TemporaryDirectory() as d, self.tiny(blob):
            served = Path(d) / "served"
            served.mkdir()
            (served / ling32_family.MODEL_FILE).write_bytes(blob)

            class Q(http.server.SimpleHTTPRequestHandler):
                def log_message(self, *a):
                    pass
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Q, directory=str(served)))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with mock.patch.dict(os.environ, {ling32_family.SOURCE_ENV: f"http://127.0.0.1:{srv.server_address[1]}"}):
                    dst = setup.ling32_fetch(ns(), ling32_family.MODEL_FILE, Path(d) / "models", False)
                self.assertEqual(dst.read_bytes(), blob)
                with mock.patch.dict(os.environ, {}), mock.patch.object(setup, "download", side_effect=AssertionError("downloaded twice")):
                    self.assertEqual(setup.ling32_fetch(ns(), ling32_family.MODEL_FILE, Path(d) / "models", False), dst)
            finally:
                srv.shutdown()

    def test_the_mtp_sidecar_is_downloaded_with_the_set_and_a_cut_off_copy_is_replaced(self):
        blob = (b"mtp!" * 5000)[:7777]
        pin = (len(blob), hashlib.sha256(blob).hexdigest())
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(ling32_family.FILES, {ling32_family.MTP_FILE: pin}), mock.patch.dict(ling32_family.MTP_PINS, {ling32_family.MTP_FILE: pin}):
            served = Path(d) / "served"
            served.mkdir()
            (served / ling32_family.MTP_FILE).write_bytes(blob)
            folder = Path(d) / "models"
            folder.mkdir()
            (folder / ling32_family.MTP_FILE).write_bytes(blob[:100])                  # a cut-off copy is not the file
            self.assertIsNone(ling32_family.find_mtp(folder / ling32_family.MODEL_FILE))

            class Q(http.server.SimpleHTTPRequestHandler):
                def log_message(self, *a):
                    pass
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Q, directory=str(served)))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with mock.patch.dict(os.environ, {ling32_family.SOURCE_ENV: f"http://127.0.0.1:{srv.server_address[1]}"}):
                    got = setup.ling32_fetch_mtp(ns(), folder, False, folder / ling32_family.MODEL_FILE)
                self.assertEqual(got.read_bytes(), blob)
                with mock.patch.dict(os.environ, {}), mock.patch.object(setup, "download", side_effect=AssertionError("downloaded twice")):
                    self.assertEqual(setup.ling32_fetch_mtp(ns(), folder, False, folder / ling32_family.MODEL_FILE), got)
            finally:
                srv.shutdown()

    def test_a_missing_sidecar_that_cannot_be_fetched_is_a_warning_and_mtp_off(self):
        with ling32_switch(False), tempfile.TemporaryDirectory() as d:                 # unreleased and nothing set: no source to fetch it from
            with mock.patch.object(setup, "fail", side_effect=SystemExit(1)), mock.patch.object(setup, "warn") as warn:
                self.assertIsNone(setup.ling32_fetch_mtp(ns(), Path(d), False, Path(d) / ling32_family.MODEL_FILE))
            self.assertIn("MTP is off", warn.call_args[0][0])
            with mock.patch.object(setup, "warn") as warn:
                self.assertIsNone(setup.ling32_fetch_mtp(ns(), Path(d), True, Path(d) / "Mine.strata"))        # the person's own file: nothing is downloaded for it
            self.assertIn("not beside your file", warn.call_args[0][0])

    def test_a_file_hosted_in_parts_is_downloaded_part_by_part_joined_and_checked(self):
        blob = bytes(range(256)) * 80                                               # 20,480 bytes: three parts of 8,192 with PART_BYTES patched down
        pin = (len(blob), hashlib.sha256(blob).hexdigest())
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(ling32_family.FILES, {ling32_family.MODEL_FILE: pin}), mock.patch.object(ling32_family, "PART_BYTES", 8192):
            served = Path(d) / "served"
            served.mkdir()
            for i in range(3):
                (served / f"{ling32_family.MODEL_FILE}.part-{chr(97)}{chr(97 + i)}").write_bytes(blob[i * 8192:(i + 1) * 8192])
            self.assertEqual(ling32_family.part_count(ling32_family.MODEL_FILE), 3)

            class Q(http.server.SimpleHTTPRequestHandler):
                def log_message(self, *a):
                    pass
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Q, directory=str(served)))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            folder = Path(d) / "models"
            try:
                cfg = {"ling32_source": {"kind": "http-parts", "base": f"http://127.0.0.1:{srv.server_address[1]}"}}
                with mock.patch.dict(os.environ, {}), mock.patch.object(ling32_family, "sources", lambda env=None, cfg_=None, shipped=None: ling32_family._normalise(cfg["ling32_source"])):
                    dst = setup.ling32_fetch(ns(), ling32_family.MODEL_FILE, folder, False)
                self.assertEqual(dst.read_bytes(), blob)
                self.assertEqual(sorted(p.name for p in folder.iterdir() if ".part" in p.name), [])      # the parts are gone: the disk held the file plus one part
            finally:
                srv.shutdown()

    def test_parts_urls_and_the_whole_file_rule(self):
        src = {"kind": "http-parts", "base": "https://h.example/r"}
        model = ling32_family.urls_for(ling32_family.MODEL_FILE, src)
        self.assertEqual(len(model), 2)                                              # 86.8 GB in parts of 42 GiB
        self.assertTrue(model[0].endswith(".part-aa") and model[1].endswith(".part-ab"))
        self.assertEqual(ling32_family.urls_for(ling32_family.VISION_FILE, src), [f"https://h.example/r/{ling32_family.VISION_FILE}"])        # a small file stays whole
        self.assertEqual(ling32_family.urls_for(ling32_family.MODEL_FILE, {"kind": "http", "base": "https://h.example/r"}), [f"https://h.example/r/{ling32_family.MODEL_FILE}"])
        self.assertEqual(ling32_family._normalise({"kind": "http-parts", "base": "https://h.example/r"})[0]["kind"], "http-parts")
        self.assertEqual(ling32_family._normalise({"kind": "nonsense", "base": "https://h.example/r"})[0]["kind"], "http")

    # ---- the model as parts (the Hugging Face repo): resume, join as they come, free space first, the pinned hash at the end
    def parts_server(self, d: Path, blob: bytes, step: int, *, cut_last_by: int = 0):
        served = d / "served"
        served.mkdir()
        n = -(-len(blob) // step)
        for i in range(n):
            chunk = blob[i * step:(i + 1) * step]
            if cut_last_by and i == n - 1:
                chunk = chunk[:-cut_last_by]
            (served / f"{ling32_family.MODEL_FILE}.part-{chr(97 + i // 26)}{chr(97 + i % 26)}").write_bytes(chunk)

        class Q(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *a):
                pass
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Q, directory=str(served)))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    def run_parts(self, folder: Path, srv, *, free=None, record=None):
        src = {"kind": "http-parts", "base": f"http://127.0.0.1:{srv.server_address[1]}"}
        orig = setup.download

        def rec(url, dst, what=None):
            if record is not None:
                record.append((url.rsplit(".", 1)[-1], sorted(p.name for p in folder.iterdir() if re.search(r"\.part-\d\d$", p.name))))
            return orig(url, dst, what)
        patches = [mock.patch.dict(os.environ, {}), mock.patch.object(ling32_family, "sources", lambda env=None, cfg=None, shipped=None: ling32_family._normalise(src)), mock.patch.object(setup, "download", rec)]
        if free is not None:
            patches.append(mock.patch.object(setup, "free_gb", lambda p: free))
        with contextlib.ExitStack() as st:
            for p in patches:
                st.enter_context(p)
            return setup.ling32_fetch(ns(), ling32_family.MODEL_FILE, folder, False)

    def test_the_parts_are_joined_one_at_a_time_and_the_whole_file_is_checked(self):
        blob = bytes(range(256)) * 80
        pin = (len(blob), hashlib.sha256(blob).hexdigest())
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(ling32_family.FILES, {ling32_family.MODEL_FILE: pin}), mock.patch.object(ling32_family, "PART_BYTES", 8192):
            srv = self.parts_server(Path(d), blob, 8192)
            folder = Path(d) / "models"
            seen = []
            try:
                dst = self.run_parts(folder, srv, record=seen)
            finally:
                srv.shutdown()
            self.assertEqual(dst.read_bytes(), blob)
            self.assertEqual([s[0] for s in seen], ["part-aa", "part-ab", "part-ac"])
            self.assertTrue(all(not s[1] for s in seen), seen)                     # no part is on the disk when the next one starts: the file plus one part, never all the parts
            self.assertEqual(sorted(p.name for p in folder.iterdir() if ".part" in p.name or p.name.endswith(".joining")), [])

    def test_a_stopped_join_goes_on_after_the_last_whole_part(self):
        blob = bytes(range(256)) * 80
        pin = (len(blob), hashlib.sha256(blob).hexdigest())
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(ling32_family.FILES, {ling32_family.MODEL_FILE: pin}), mock.patch.object(ling32_family, "PART_BYTES", 8192):
            srv = self.parts_server(Path(d), blob, 8192)
            folder = Path(d) / "models"
            folder.mkdir()
            (folder / (ling32_family.MODEL_FILE + ".joining")).write_bytes(blob[:8192 + 3000])         # part 1 is in, part 2 was being appended when the stop came
            (folder / (ling32_family.MODEL_FILE + ".part-01")).write_bytes(blob[:8192])               # the stale part 1 (the stop came before it was removed)
            seen = []
            try:
                dst = self.run_parts(folder, srv, record=seen)
            finally:
                srv.shutdown()
            self.assertEqual([s[0] for s in seen], ["part-ab", "part-ac"])                       # part 1 is not fetched again, part 2 starts over
            self.assertEqual(dst.read_bytes(), blob)
            self.assertEqual(sorted(p.name for p in folder.iterdir() if ".part" in p.name or p.name.endswith(".joining")), [])

    def test_the_free_space_is_checked_before_anything_is_downloaded(self):
        blob = bytes(range(256)) * 80
        pin = (len(blob), hashlib.sha256(blob).hexdigest())
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(ling32_family.FILES, {ling32_family.MODEL_FILE: pin}), mock.patch.object(ling32_family, "PART_BYTES", 8192):
            srv = self.parts_server(Path(d), blob, 8192)
            folder = Path(d) / "models"
            seen = []
            try:
                with mock.patch.object(setup, "fail", side_effect=SystemExit(1)) as fail:
                    with self.assertRaises(SystemExit):
                        self.run_parts(folder, srv, free=0.00001, record=seen)
            finally:
                srv.shutdown()
            self.assertEqual(seen, [])                                                     # nothing was asked for
            self.assertIn("not enough free disk space", fail.call_args[0][0])
            self.assertIn("one part", fail.call_args[0][0])
            need = setup.ling32_parts_room_gb(ling32_family.MODEL_FILE, folder)
            self.assertAlmostEqual(need, (len(blob) + 8192) / 1e9, places=9)             # the whole file and the largest part
            folder.mkdir(parents=True, exist_ok=True)
            (folder / (ling32_family.MODEL_FILE + ".joining")).write_bytes(blob[:8192])
            self.assertAlmostEqual(setup.ling32_parts_room_gb(ling32_family.MODEL_FILE, folder), (len(blob) - 8192 + 8192) / 1e9, places=9)    # part 1 is in: the rest plus one part
        with mock.patch.dict(ling32_family.FILES, {ling32_family.MODEL_FILE: pin}):
            self.assertEqual(setup.ling32_parts_room_gb(ling32_family.MODEL_FILE, Path("nowhere")), 0.0)     # one part or less (the real 42 GiB part size here): a whole file, no extra room

    def test_a_part_of_the_wrong_size_or_a_wrong_whole_file_is_refused(self):
        blob = bytes(range(256)) * 80
        pin = (len(blob), hashlib.sha256(blob).hexdigest())
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(ling32_family.FILES, {ling32_family.MODEL_FILE: pin}), mock.patch.object(ling32_family, "PART_BYTES", 8192):
            srv = self.parts_server(Path(d), blob, 8192, cut_last_by=1)
            folder = Path(d) / "models"
            try:
                with self.assertRaises(SystemExit):
                    self.run_parts(folder, srv)
            finally:
                srv.shutdown()
            self.assertFalse((folder / ling32_family.MODEL_FILE).exists())               # no short file that looks whole
            self.assertEqual((folder / (ling32_family.MODEL_FILE + ".joining")).stat().st_size, 2 * 8192)    # the two good parts stay joined for the next run
        bad = bytes(reversed(blob))                                                         # right sizes, wrong bytes: the pinned SHA-256 refuses and removes the file
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(ling32_family.FILES, {ling32_family.MODEL_FILE: pin}), mock.patch.object(ling32_family, "PART_BYTES", 8192):
            srv = self.parts_server(Path(d), bad, 8192)
            folder = Path(d) / "models"
            try:
                with self.assertRaises(SystemExit):
                    self.run_parts(folder, srv)
            finally:
                srv.shutdown()
            self.assertFalse((folder / ling32_family.MODEL_FILE).exists())

    def test_the_hugging_face_source_is_one_word_and_the_token_goes_only_to_hugging_face(self):
        s = ling32_family.sources(env={ling32_family.SOURCE_ENV: "parts+https://huggingface.co/strata-engine/Ling-3.2-Air-Strata/resolve/main"}, shipped=Path("nowhere.json"))
        self.assertEqual([(x["kind"], x["base"]) for x in s], [("http-parts", "https://huggingface.co/strata-engine/Ling-3.2-Air-Strata/resolve/main")])
        urls = ling32_family.urls_for(ling32_family.MODEL_FILE, s[0])
        self.assertEqual([u.rsplit("/", 1)[-1] for u in urls], [ling32_family.MODEL_FILE + ".part-aa", ling32_family.MODEL_FILE + ".part-ab"])
        from strata_control import transfer
        env = {"HF_TOKEN": "hf_testtoken"}
        self.assertEqual(transfer.hf_auth_headers(urls[0], env), {"Authorization": "Bearer hf_testtoken"})            # the private repo, token from the environment only
        self.assertEqual(transfer.hf_auth_headers("https://b34733d1.r2.cloudflarestorage.com/strata-models/x?X-Amz-Signature=1", env), {})
        self.assertEqual(ling32_family.sources(env={ling32_family.SOURCE_ENV: "parts+ftp://nope"}, shipped=Path("nowhere.json")), [])

    def test_a_link_that_refuses_head_with_403_downloads_with_a_ranged_get(self):
        blob = (b"presigned" * 4000)[:30011]                           # the private R2 links are signed for GET: a HEAD answers 403
        with tempfile.TemporaryDirectory() as d, self.tiny(blob):
            served = Path(d) / "served"
            served.mkdir()
            (served / ling32_family.MODEL_FILE).write_bytes(blob)

            class Q(http.server.SimpleHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_HEAD(self):
                    self.send_response(403)
                    self.end_headers()
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Q, directory=str(served)))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with mock.patch.dict(os.environ, {ling32_family.SOURCE_ENV: f"http://127.0.0.1:{srv.server_address[1]}"}):
                    dst = setup.ling32_fetch(ns(), ling32_family.MODEL_FILE, Path(d) / "models", False)
                self.assertEqual(dst.read_bytes(), blob)
            finally:
                srv.shutdown()

    def test_a_wrong_hash_is_refused(self):
        blob = b"x" * 999
        with tempfile.TemporaryDirectory() as d, self.tiny(blob):
            (Path(d) / ling32_family.MODEL_FILE).write_bytes(b"y" * 999)
            with self.assertRaises(SystemExit):
                setup.ling32_verify(Path(d) / ling32_family.MODEL_FILE, ling32_family.MODEL_FILE, False)


class EngineArgs(unittest.TestCase):
    def test_the_fast_path_and_nothing_else_by_default(self):
        args, adv = setup.ling32_engine_args(ns(), 96.0, 128.0, False, 32768)
        self.assertEqual(adv["tier"], "A")
        self.assertEqual(args, ["--ctx", "32768", "--chunk", "4096", "--tc", "16", "--tc-moe", "128", "--graph", "--mla-kernel", "simt"])

    def test_a_small_card_gets_a_small_chunk_and_the_plan_is_in_the_result(self):
        args, adv = setup.ling32_engine_args(ns(), 5.9, 16.0, False, 32768)
        self.assertEqual(args[args.index("--chunk") + 1], "256")           # a 6 GB card: the small chunk
        args, adv = setup.ling32_engine_args(ns(), 8.0, 16.0, False, 32768, pin_half=False)
        self.assertEqual(args[args.index("--chunk") + 1], "2048")          # the 8 GB class on Linux: 2048 (the loader-reserve fix)
        args, adv = setup.ling32_engine_args(ns(), 8.0, 64.0, False, 32768, pin_half=True)
        self.assertEqual(args[args.index("--chunk") + 1], str(setup.ling32_fit.WINDOWS_TIER_C_CHUNK))   # Windows in tier C: the one constant
        self.assertEqual(adv["tier"], "C")
        self.assertNotIn("--tier", args)                         # auto: the engine plans by itself with the same rule

    def test_the_persons_choices_are_flags(self):
        args, _ = setup.ling32_engine_args(ns(tier="C", vram_budget_gib=10.0, ram_budget_gib=16.0, turbo_ssd=True, cpu_coexec=4), 24.0, 64.0, False, 32768)
        tail = args[args.index("--tier"):]
        self.assertEqual(tail, ["--tier", "nvme", "--vram-budget-gib", "10", "--ram-budget-gib", "16", "--turbo-ssd", "--cpu-coexec", "4"])

    def test_a_unified_pool_that_holds_it_maps_the_file(self):
        # mapping the file is Linux only (the Windows engine stops with "map_experts is Linux only": test_windows_never_maps_the_file), so this is the Linux PC whatever machine runs the test
        with mock.patch.object(setup.sys, "platform", "linux"):
            args, adv = setup.ling32_engine_args(ns(), None, 121.0, True, 32768, pin_half=False)
            self.assertEqual(adv["tier"], "A")
            self.assertIn("--map-experts", args)
            args2, adv2 = setup.ling32_engine_args(ns(), None, 64.0, True, 32768, pin_half=False)
            self.assertEqual(adv2["tier"], "C")
            self.assertNotIn("--map-experts", args2)

    def test_windows_never_maps_the_file(self):
        with mock.patch.object(setup.sys, "platform", "win32"):             # the Windows engine refuses the flag ("map_experts is Linux only")
            args, adv = setup.ling32_engine_args(ns(), None, 121.0, True, 32768, backend="hip")
        self.assertEqual(adv["tier"], "A")
        self.assertNotIn("--map-experts", args)


class Install(unittest.TestCase):
    """install_ling32_air steps 2-7 end to end with the outside world replaced (engine fetch, pip, the config writer): the config it writes is what serve and the launcher read."""

    def setUp(self):                                                       # the test sidecars are a few bytes: no pin to check them against
        patcher = mock.patch.dict(ling32_family.MTP_PINS, {}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_install(self, **kw):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            mine = root / "Ling-3.2-Air-Mine.strata"
            mine.write_bytes(b"STRATA\x00\x01" + b"\x00" * 100)
            if kw.pop("vision_beside", False):
                (root / ling32_family.VISION_FILE).write_bytes(b"STRATA\x00\x01" + b"\x00" * 50)
            igpu_cap = kw.pop("igpu_cap", None)                      # a Windows integrated GPU whose engine answers --probe-cap with this many GiB
            backend = kw.pop("backend", None)                         # "hip" / "metal": the backend the install sees (a Mac is one memory pool)
            gfx = kw.pop("gfx", None)
            if kw.pop("mtp_beside", False):
                (root / ling32_family.MTP_FILE).write_bytes(b"STRATA\x00\x01" + b"\x00" * 50)
            written = {}
            says = []
            gpu = {"index": 0, "name": kw.pop("gpu_name", "RTX Test"), "vram_gb": kw.pop("vram_gb", 24.0), "count": 1}
            if gfx:
                gpu["arch"] = gfx
            a = ns(gguf_dir=str(mine), context=kw.pop("context", 65536), model="SQ-96", rope_scaling=None, rope_scale=None, kv=None, resident_budget_gib=None, low_ram=None,
                   backend=None, gpu=None, host=None, api_key=None, browser=None, no_start=True, **kw)
            eng = root / "engine"
            eng.mkdir()
            if igpu_cap:
                (eng / ling32_family.EXE).write_bytes(b"exe")
            tok = root / "data" / "packs" / "ling-3.2-air-sq-96" / "tokenizer"
            patches = dict(say=lambda *x, **y: says.append(" ".join(map(str, x))), ok=lambda t="": says.append("ok " + t), warn=lambda t="", *x: says.append("warn " + t), step=lambda *x: None,
                           pip_install=lambda *x, **y: None, runtime_packages=lambda: [], own_strata_check=lambda p: None,
                           engine_step=lambda *x, **y: (None, eng, {"version": "9"}, [], gpu, "none"), data_folder_for=lambda a: (root / "data", False), home=lambda: root,
                           write_setup_config=lambda path, cfg, *x, **y: written.update(path=path, cfg=cfg), write_run_script=lambda *x, **y: Path("run.bat"),
                           engine_exe=lambda e: "component:strata-ling32", run_tag=lambda a, family, fam, model: fam["tag"] + model,
                           ling32_tokenizer_dir=lambda *x, **y: tok, hy4_pc=(lambda g, r: (None, float(r), True)) if igpu_cap else (lambda g, r: (g.get("vram_gb"), float(r), False)), explicit_args=lambda a: [], WIN=bool(igpu_cap))
            if backend:
                patches["ling32_backend"] = lambda *x, **y: backend
                if backend == "metal":
                    patches["hy4_pc"] = lambda g, r: (None, float(r), True)
            with mock.patch.multiple(setup, **patches), mock.patch.object(ling32_fit, "probe_cap", return_value=igpu_cap):
                rc = setup.install_ling32_air(a, "ling-3.2-air", gpu, backend == "hip", [], None, False, 8080, kw.get("ram", 64), None)
            return rc, written, says, mine

    def test_the_config_is_what_serve_and_the_launcher_read(self):
        rc, w, says, mine = self.run_install()
        self.assertEqual(rc, 0)
        cfg = w["cfg"]
        self.assertEqual((cfg["arch"], cfg["exe"], cfg["model_name"], cfg["drafting"], cfg["thinking"]), ("ling32", "component:strata-ling32", "ling-3.2-air-sq-96", "off", "off"))
        self.assertEqual(cfg["args"][:2], ["--model", str(mine)])
        self.assertEqual(cfg["args"][cfg["args"].index("--ctx") + 1], "65536")
        self.assertIn("--graph", cfg["args"])
        for flag in ("--tier", "--turbo-ssd", "--cpu-coexec"):
            self.assertNotIn(flag, cfg["args"])                                   # nothing the person did not ask for
        self.assertEqual(w["path"].name, "strata-ling-3.2-air-sq-96.json")
        self.assertTrue(any("Memory plan for this PC: tier" in s for s in says))

    def test_an_intel_arc_install_uses_the_sycl_engine_words_and_no_cuda_flags(self):
        with mock.patch.object(ling32_family, "SYCL_ENGINE_SHIPPED", True):
            rc, w, says, mine = self.run_install(backend="sycl", gpu_name="Intel Arc Pro B70", vram_gb=32.0, vision_beside=True, mtp_beside=True)
        cfg = w["cfg"]
        self.assertEqual((rc, cfg["backend"]), (0, "sycl"))
        for flag in ("--graph", "--tc", "--tc-moe", "--mla-kernel"):
            self.assertNotIn(flag, cfg["args"])                                   # the SYCL engine ignores them: they stay out of the arguments
        self.assertEqual(cfg["args"][cfg["args"].index("--ctx") + 1], "65536")
<<<<<<< Updated upstream
<<<<<<< Updated upstream
        self.assertNotIn("--vision-device", cfg["args"])                           # the engine chooses where it reads pictures (its vision= word); the plan counts the processor
        with mock.patch.object(ling32_family, "SYCL_ENGINE_SHIPPED", True), mock.patch.object(ling32_family, "SYCL_VISION_DEVICE", "cpu"):      # the one-word fallback
            _, w2, _, _ = self.run_install(backend="sycl", gpu_name="Intel Arc Pro B70", vram_gb=32.0, vision_beside=True)
        a2 = w2["cfg"]["args"]
        self.assertEqual(a2[a2.index("--vision-device") + 1], "cpu")
        self.assertEqual(a2[a2.index("--vision-max-pixels") + 1], "1000000")
        self.assertIn(ling32_family.MTP_CONFIG_KEY, cfg)                          # MTP is verified on Intel (SYCL_MTP_VERIFIED): the sidecar, mode auto (the engine's controller decides)
        self.assertEqual(cfg.get(ling32_family.MTP_MODE_KEY), "auto")
        with mock.patch.object(ling32_family, "SYCL_ENGINE_SHIPPED", True), mock.patch.object(ling32_family, "SYCL_MTP_VERIFIED", False):
            _, w3, _, _ = self.run_install(backend="sycl", gpu_name="Intel Arc Pro B70", vram_gb=32.0, mtp_beside=True)
        self.assertNotIn(ling32_family.MTP_CONFIG_KEY, w3["cfg"])                 # the switch off: off unless asked
        self.assertFalse(any(s.startswith("warn Intel Arc") for s in says))        # the B70 is the tested card
        self.assertTrue(any("Memory plan for this PC: tier" in s for s in says))

    def test_the_cpu_picture_encoder_gets_the_one_megapixel_cap_and_the_gpu_encoder_does_not(self):
        def cap(**kw):
            _, w, says, _ = self.run_install(vision_beside=True, **kw)
            args = w["cfg"]["args"]
            return (args[args.index("--vision-max-pixels") + 1] if "--vision-max-pixels" in args else None), says
        with mock.patch.object(ling32_family, "SYCL_ENGINE_SHIPPED", True):
            self.assertIsNone(cap(backend="sycl", gpu_name="Intel Arc Pro B70", vram_gb=32.0)[0])              # Intel: serve adds the cap at the start unless the engine says vision=gpu (serve test)
            self.assertTrue(any("downscaled to about 1 megapixel" in s for s in cap(backend="sycl", gpu_name="Intel Arc Pro B70", vram_gb=32.0)[1]))      # and setup says so
        self.assertEqual(cap(vram_gb=12.0)[0], "1000000")                                                      # a card under 24 GiB: the engine picks the CPU encoder
        self.assertEqual(cap(vram_gb=32.0, vision="cpu")[0], "1000000")                                         # any --vision-device cpu
        self.assertIsNone(cap(vram_gb=32.0)[0])                                                                # CUDA with the GPU encoder: uncapped
        self.assertIsNone(cap(vram_gb=12.0, vision="gpu")[0])                                                  # the person asked for the GPU encoder
        self.assertIsNone(cap(backend="hip", gfx="gfx1201", vram_gb=32.0)[0])                                  # HIP GPU encoder: uncapped
        value, says = cap(vram_gb=12.0)
        self.assertTrue(any("downscaled to about 1 megapixel" in s for s in says))                             # said once, in plain words
        self.assertEqual(ling32_family.with_pixel_cap(["--vision", "v"], "sycl"), ["--vision", "v", "--vision-max-pixels", "1000000"])             # Metal: setup keeps pictures off until its engine reads them; serve caps them from then on
        self.assertEqual(ling32_family.with_pixel_cap(["--vision", "v", "--vision-max-pixels", "5"], "sycl"), ["--vision", "v", "--vision-max-pixels", "5"])
        self.assertEqual(ling32_family.with_pixel_cap(["--vision", "v"], "metal"), ["--vision", "v"])                # the Mac encodes on the GPU: no cap
        self.assertEqual(ling32_family.with_pixel_cap(["--ctx", "1"], "sycl"), ["--ctx", "1"])                  # no pictures, no cap

=======
=======
>>>>>>> Stashed changes
        self.assertEqual(cfg["args"][cfg["args"].index("--vision-device") + 1], "cpu")      # no GPU picture encoder on Intel yet
        self.assertNotIn(ling32_family.MTP_CONFIG_KEY, cfg)                       # MTP is not verified on Intel: off unless asked
        self.assertFalse(any(s.startswith("warn Intel Arc") for s in says))        # the B70 is the tested card
        self.assertTrue(any("Memory plan for this PC: tier" in s for s in says))

<<<<<<< Updated upstream
>>>>>>> Stashed changes
=======
>>>>>>> Stashed changes
    def test_an_intel_arc_install_with_mtp_on_asks_for_it_and_an_untested_card_gets_one_line(self):
        with mock.patch.object(ling32_family, "SYCL_ENGINE_SHIPPED", True):
            rc, w, says, _ = self.run_install(backend="sycl", gpu_name="Intel Arc A750", vram_gb=8.0, mtp_beside=True, mtp="on")
        cfg = w["cfg"]
        self.assertEqual(cfg[ling32_family.MTP_MODE_KEY], "on")
        self.assertIn(ling32_family.MTP_CONFIG_KEY, cfg)
        self.assertEqual(len([s for s in says if s.startswith("warn Intel Arc A750")]), 1)

    def test_an_intel_arc_install_without_the_engine_says_so_and_still_writes_the_config(self):
<<<<<<< Updated upstream
<<<<<<< Updated upstream
        with mock.patch.object(ling32_family, "SYCL_ENGINE_SHIPPED", False):
            rc, w, says, _ = self.run_install(backend="sycl", gpu_name="Intel Arc Pro B70", vram_gb=32.0)
=======
        rc, w, says, _ = self.run_install(backend="sycl", gpu_name="Intel Arc Pro B70", vram_gb=32.0)
>>>>>>> Stashed changes
=======
        rc, w, says, _ = self.run_install(backend="sycl", gpu_name="Intel Arc Pro B70", vram_gb=32.0)
>>>>>>> Stashed changes
        self.assertEqual(rc, 0)
        self.assertTrue(any("no Intel engine yet" in s for s in says))

    def test_the_intel_cards_of_this_pc(self):
        adapters = [{"vendor": "8086", "device": 0xE223, "name": "Intel(R) Arc(TM) Pro B70 Graphics", "vram_gb": 32.0},
                    {"vendor": "8086", "device": 0x7D55, "name": "Intel(R) Arc(TM) Graphics", "vram_gb": 0.12},          # the integrated one: no memory of its own
                    {"vendor": "8086", "device": 0x9A49, "name": "Intel(R) Iris(R) Xe Graphics", "vram_gb": 8.0},
                    {"vendor": "10de", "device": 0x2684, "name": "NVIDIA GeForce RTX 4090", "vram_gb": 24.0}]
        from strata_control import engine_component as ec
        with mock.patch.object(ec, "windows_display_adapters", return_value=adapters):
            cards = setup.ling32_intel_cards("win32")
        self.assertEqual([(c["name"], c["vram_gb"], c["index"]) for c in cards], [("Intel(R) Arc(TM) Pro B70 Graphics", 32.0, 0)])
        with mock.patch.object(ec, "windows_display_adapters", side_effect=OSError("no registry")):
            self.assertEqual(setup.ling32_intel_cards("win32"), [])                # a probe that fails lists nothing
        self.assertEqual(setup.ling32_intel_cards("darwin"), [])
        self.assertEqual(ling32_family.sycl_support("Intel(R) Arc(TM) Pro B70 Graphics")[0], "tested")
        self.assertEqual(ling32_family.sycl_support("Intel Arc A750")[0], "built")
        self.assertEqual(ling32_family.sycl_support("Intel Arc B580 Graphics")[0], "built")
        self.assertEqual(ling32_family.sycl_support("Something")[0], "unverified")

    def test_the_persons_choices_reach_the_config(self):
        rc, w, says, _ = self.run_install(tier="C", vram_budget_gib=10.0, ram_budget_gib=16.0, turbo_ssd=True, cpu_coexec=4, thinking="on")
        cfg = w["cfg"]
        self.assertEqual(cfg["thinking"], "on")
        tail = cfg["args"][cfg["args"].index("--tier"):]
        self.assertEqual(tail, ["--tier", "nvme", "--vram-budget-gib", "10", "--ram-budget-gib", "16", "--turbo-ssd", "--cpu-coexec", "4"])
        self.assertTrue(any(ling32_fit.TURBO_SSD_NOTE in s for s in says))        # said before it starts: faster, may change answers

    def test_pictures_are_on_by_default_when_the_vision_shard_is_there(self):
        rc, w, says, mine = self.run_install(vision_beside=True)
        args = w["cfg"]["args"]
        self.assertEqual(args[args.index("--vision") + 1], str(mine.parent / ling32_family.VISION_FILE))
        self.assertNotIn("--vision-device", args)                                # on a card of 24 GB the engine's own choice (the GPU encoder)
        self.assertTrue(any("pictures on" in s and "graphics card" in s for s in says))
        self.assertTrue(any(s.startswith("ok pictures: on") for s in says))

    def test_gpu_and_cpu_name_the_encoder_and_no_leaves_the_shard_out(self):
        _, w, says, _ = self.run_install(vision_beside=True, vision="cpu")
        self.assertEqual(w["cfg"]["args"][w["cfg"]["args"].index("--vision-device") + 1], "cpu")
        _, w, says, _ = self.run_install(vision_beside=True, vision="gpu", vram_gb=12.0)
        self.assertEqual(w["cfg"]["args"][w["cfg"]["args"].index("--vision-device") + 1], "gpu")
        _, w, says, _ = self.run_install(vision_beside=True, vision="no")
        self.assertNotIn("--vision", w["cfg"]["args"])
        self.assertTrue(any(s == "    pictures off" for s in says))

    def test_a_missing_vision_shard_is_a_warning_not_a_stop(self):
        rc, w, says, _ = self.run_install()                                       # the person's own file, no Vision shard beside it
        self.assertEqual(rc, 0)
        self.assertNotIn("--vision", w["cfg"]["args"])
        self.assertTrue(any(s.startswith("warn") and "pictures are off" in s for s in says))

    def test_the_mtp_sidecar_is_a_config_key_on_by_default(self):
        _, w, says, _ = self.run_install(mtp="off")
        self.assertNotIn(ling32_family.MTP_CONFIG_KEY, w["cfg"])
        self.assertTrue(any(s == "ok MTP: off" for s in says))
        _, w, says, mine = self.run_install(mtp_beside=True, vram_gb=96.0, ram=128)  # nothing said: auto (the engine decides at start; the file is in the set)
        self.assertEqual(w["cfg"][ling32_family.MTP_CONFIG_KEY], str(mine.parent / ling32_family.MTP_FILE))
        self.assertEqual(w["cfg"][ling32_family.MTP_MODE_KEY], "auto")
        self.assertEqual(w["cfg"][ling32_family.PLAN_TIER_KEY], "A")                      # the plan's tier, for an engine that cannot decide by itself
        self.assertTrue(any(s.startswith("ok MTP: auto (the engine decides at start whether it pays here) (Ling-3.2-Air-MTP.strata); licence MIT") for s in says))
        _, w, says, mine = self.run_install(mtp="on", mtp_beside=True)
        cfg = w["cfg"]
        self.assertEqual(cfg[ling32_family.MTP_CONFIG_KEY], str(mine.parent / ling32_family.MTP_FILE))
        self.assertEqual(cfg[ling32_family.MTP_MODE_KEY], "on")                          # forced: --mtp FILE
        _, w, _, _ = self.run_install(mtp="auto", mtp_beside=True)
        self.assertEqual(w["cfg"][ling32_family.MTP_MODE_KEY], "auto")
        for flag in ("--mtp", "--spec", "--spec-adaptive"):
            self.assertNotIn(flag, cfg["args"])                                  # Control reads --mtp <folder> as Flash-Next's draft layer: serve makes the flags
        self.assertTrue(any(s.startswith("ok MTP: on (Ling-3.2-Air-MTP.strata); licence MIT") for s in says))
        self.assertTrue(any("The MTP sidecar's licence: MIT. Derived from the MTP" in s and "ff099487" in s for s in says))
        _, w, says, _ = self.run_install(mtp="off", mtp_beside=True)
        self.assertNotIn(ling32_family.MTP_CONFIG_KEY, w["cfg"])
        self.assertNotIn(ling32_family.MTP_MODE_KEY, w["cfg"])

    def test_with_the_default_on_nothing_said_means_every_tier(self):
        """The owner's rule (2026-12-01): MTP is ON by default in tier A, B and C when the sidecar is there; --mtp off turns it off."""
        self.assertIs(ling32_family.DEFAULT_MTP, True)
        key = ling32_family.MTP_CONFIG_KEY
        for vram, ram, tier in ((96.0, 128, "A"), (24.0, 128, "B"), (24.0, 16, "C")):
            _, w, says, _ = self.run_install(mtp_beside=True, vram_gb=vram, ram=ram)
            self.assertTrue(any(f"Memory plan for this PC: tier {tier}" in s for s in says), (tier, says))
            self.assertIn(key, w["cfg"], tier)                                              # on by default, also in tier B and C
            _, w, _, _ = self.run_install(mtp="on", mtp_beside=True, vram_gb=vram, ram=ram)
            self.assertIn(key, w["cfg"])
            _, w, _, _ = self.run_install(mtp="off", mtp_beside=True, vram_gb=vram, ram=ram)
            self.assertNotIn(key, w["cfg"])                                                 # --mtp off always turns it off
        with mock.patch.object(ling32_family, "DEFAULT_MTP", False):
            _, w, _, _ = self.run_install(mtp_beside=True, vram_gb=96.0, ram=128)
            self.assertNotIn(key, w["cfg"])                                                 # the constant is the one switch

    def test_a_card_of_12_gb_or_less_starts_without_mtp_unless_asked(self):
        key = ling32_family.MTP_CONFIG_KEY
        for vram, ram, want in ((8.0, 64, False), (12.0, 64, False), (16.0, 64, True), (24.0, 128, True), (32.0, 128, True), (96.0, 128, True)):
            _, w, says, _ = self.run_install(mtp_beside=True, vram_gb=vram, ram=ram)
            self.assertEqual(key in w["cfg"], want, vram)                                  # nothing said
            if not want:
                self.assertTrue(any(s.startswith("ok MTP: off (a card of 12 GB or less") for s in says), says)
            _, w, _, _ = self.run_install(mtp="on", mtp_beside=True, vram_gb=vram, ram=ram)
            self.assertIn(key, w["cfg"], vram)                                             # --mtp on forces it
            _, w, _, _ = self.run_install(mtp="off", mtp_beside=True, vram_gb=vram, ram=ram)
            self.assertNotIn(key, w["cfg"], vram)                                          # --mtp off wins
        _, w, _, _ = self.run_install(mtp_beside=True, igpu_cap=63.0, ram=128)             # one shared memory pool (a Strix): not a small card
        self.assertIn(key, w["cfg"])

    def test_an_amd_install_writes_the_hip_flags_and_says_when_the_card_is_not_a_tested_one(self):
        _, w, says, _ = self.run_install(backend="hip", gfx="gfx1201", vram_gb=32.0, ram=64, mtp_beside=True)
        cfg = w["cfg"]
        self.assertEqual(cfg["backend"], "hip")
        for flag in ("--tc", "--tc-moe", "--mla-kernel"):
            self.assertNotIn(flag, cfg["args"])                                       # the NVIDIA-tuned flags stay out of an AMD run
        self.assertIn("--graph", cfg["args"])
        self.assertIn("--ctx", cfg["args"])
        self.assertIn(ling32_family.MTP_CONFIG_KEY, cfg)                              # MTP on by default there too
        self.assertFalse(any(s.startswith("warn AMD") for s in says))
        _, _, says, _ = self.run_install(backend="hip", gfx="gfx1100", vram_gb=24.0, ram=64)
        self.assertTrue(any(s.startswith("warn AMD") and "not run on it" in s for s in says), says)
        _, _, says, _ = self.run_install(backend="hip", gfx="gfx1031", vram_gb=12.0, ram=32)                  # RDNA2 is a target: built for, not run yet
        self.assertTrue(any(s.startswith("warn AMD") and "not run on it" in s for s in says), says)
        _, _, says, _ = self.run_install(backend="hip", gfx="gfx906", vram_gb=12.0, ram=32)                    # an Instinct MI50: no engine code, said with the way it falls back
        self.assertTrue(any(s.startswith("warn AMD") and "slow fallback" in s for s in says), says)

    def test_a_mac_keeps_the_whole_model_in_memory_and_a_small_one_is_refused(self):
        _, w, says, _ = self.run_install(backend="metal", ram=128, mtp_beside=True, vision_beside=True)
        cfg = w["cfg"]
        self.assertEqual(cfg["backend"], "metal")
        self.assertNotIn("--tc", cfg["args"])
        self.assertNotIn("--graph", cfg["args"])
        self.assertIn("--vision", cfg["args"])                                        # the Metal engine reads pictures (images=1): on by default, as everywhere
        self.assertNotIn("--vision-max-pixels", cfg["args"])                          # the Metal engine encodes on the GPU: no pixel cap
        self.assertTrue(any("Memory plan for this Mac" in x for x in says))
        _, w2, _, _ = self.run_install(backend="metal", ram=128, vision="no")
        self.assertNotIn("--vision", w2["cfg"]["args"])                              # --vision no leaves the shard out here too
        self.assertFalse([x for x in cfg["args"] if x in ("--tier", "--vram-budget-gib", "--ram-budget-gib", "--turbo-ssd", "--map-experts")])      # no tiers
        self.assertIn(ling32_family.MTP_CONFIG_KEY, cfg)
        self.assertFalse([s for s in says if "runs best on a Mac" in s])               # 128 GB: no warning
        self.assertEqual(ling32_family.METAL_MIN_RAM_GIB, 120.0)                       # the recommendation, kept as one constant

    def test_pascal_and_volta_cards_run_ling_without_the_experimental_opt_in(self):
        found = [{"index": 0, "arch": "61", "name": "GTX 1070 Ti", "vram_gb": 8.0}, {"index": 1, "arch": "70", "name": "Tesla V100", "vram_gb": 32.0}]
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_EXPERIMENTAL_SM60", None)
            self.assertEqual(setup.old_gpus_opt_in(found, ling=True), setup.LING_OLD_GPUS)                 # no switch for Ling
            self.assertEqual(setup.old_gpus_opt_in([{"index": 0, "arch": "86", "name": "RTX 3060", "vram_gb": 12.0}], ling=True), None)    # a new card: nothing to admit
            self.assertIsNone(setup.old_gpus_opt_in(found + [{"index": 2, "arch": "86", "name": "RTX 3090", "vram_gb": 24.0}], ling=False))   # every other family keeps the opt-in
            self.assertEqual(setup.old_gpus_opt_in(found[:1], other=False), "it is the only kind of NVIDIA GPU in this PC")    # the other families' rule is unchanged
            old = setup.OLD_GPUS
            try:
                setup.OLD_GPUS = None
                self.assertIsNotNone(setup.gpu_problem(found[0]))                                           # without the admission the card is refused (the other families)
                setup.OLD_GPUS = setup.LING_OLD_GPUS
                self.assertIsNone(setup.gpu_problem(found[0]))
                self.assertIsNone(setup.gpu_problem(found[1]))
            finally:
                setup.OLD_GPUS = old
        tk, why = setup.cuda_choice([61, 70], None, 580, ling=True)
        self.assertEqual(tk, 12)
        self.assertIn("plain kernels", why)
        self.assertNotIn("experimental", why)
        tk, why = setup.cuda_choice([61], None, 580)
        self.assertEqual(tk, 12)
        self.assertIn("experimental", why)                                                               # the other families' wording is unchanged

    def test_the_amd_cards_of_the_hip_release_list_are_admitted_by_setup(self):
        for arch in ling32_family.HIP_RELEASE_ARCHS:                                               # RDNA2 / RDNA3 are targets: setup must not call them unsupported
            self.assertIn(arch, setup.AMD_ARCHS, arch)                                             # (gfx1103 / gfx1150: "first-class by default", STRATA_EXPERIMENTAL_GFX1150=0 switches it off, unset = on)
            self.assertIsNone(setup.amd_problem({"arch": arch}), arch)
        self.assertIn("gfx906", setup.AMD_ARCHS)

    def test_a_small_mac_is_warned_and_installed_anyway(self):
        for ram in (64, 96):                                                           # no hard minimum (owner, 2026-12-02): "anyone can load it, it is just best with at least 128 GB"
            _, w, says, _ = self.run_install(backend="metal", ram=ram, mtp_beside=True)
            cfg = w["cfg"]
            self.assertEqual(cfg["backend"], "metal")                                  # the install went on and wrote its config
            self.assertNotIn("--tc", cfg["args"])
            self.assertFalse([x for x in cfg["args"] if x in ("--tier", "--vram-budget-gib", "--ram-budget-gib", "--turbo-ssd", "--map-experts")])      # a Mac has no tiers
            warned = [s for s in says if s.startswith("warn") and "runs best on a Mac with 128 GB or more; with less memory it may not load or be very slow" in s]
            self.assertEqual(len(warned), 1, says)
            self.assertIn(f"this Mac has {ram} GB", warned[0])
            self.assertFalse([s for s in says if "SSD" in s and s.startswith("warn")], says)       # none of the PC tier warnings

    def test_a_small_card_does_not_download_the_sidecar_by_default(self):
        with mock.patch.object(setup, "ling32_fetch_mtp", side_effect=AssertionError("fetched")):
            _, w, _, _ = self.run_install(vram_gb=8.0, ram=64)
        self.assertNotIn(ling32_family.MTP_CONFIG_KEY, w["cfg"])

    def test_mtp_on_without_the_file_warns_and_goes_on(self):
        rc, w, says, _ = self.run_install(mtp="on")
        self.assertEqual(rc, 0)
        self.assertNotIn(ling32_family.MTP_CONFIG_KEY, w["cfg"])
        self.assertTrue(any(s.startswith("warn") and "MTP is off" in s for s in says))

    def test_the_plan_counts_the_sidecar(self):
        _, w, says, _ = self.run_install(mtp="on", mtp_beside=True, vram_gb=24.0, ram=128)
        args_on = w["cfg"]["args"]
        _, w2, _, _ = self.run_install(vram_gb=24.0, ram=128)
        self.assertEqual(args_on[args_on.index("--chunk") + 1], w2["cfg"]["args"][w2["cfg"]["args"].index("--chunk") + 1])      # a 24 GB card: same chunk, a few hot ranks fewer

    def test_the_plan_names_the_encoder_by_the_card(self):
        _, w, says, _ = self.run_install(vision_beside=True, vram_gb=16.0, ram=64)
        self.assertTrue(any("pictures on" in s and "processor" in s for s in says))      # under 24 GB the picture reader runs on the processor

    def test_a_windows_igpu_plans_with_the_cap_the_engine_probes(self):
        rc, w, says, _ = self.run_install(igpu_cap=63.0, ram=27.3, context=2400)
        self.assertEqual(rc, 0)
        self.assertTrue(any(s.startswith("ok Windows integrated GPU: a process can allocate 63.0 GiB") and "tier C" in s for s in says))
        args = w["cfg"]["args"]
        self.assertEqual(args[args.index("--chunk") + 1], "1024")
        self.assertNotIn("--map-experts", args)                                 # the plan is tier C: the file is not mapped whole

    def test_an_engine_without_the_probe_plans_as_before(self):
        rc, w, says, _ = self.run_install(igpu_cap=None, ram=64)
        self.assertEqual(rc, 0)
        self.assertFalse(any("Windows integrated GPU" in s for s in says))

    def test_a_card_that_cannot_hold_it_is_told_not_refused(self):
        rc, w, says, _ = self.run_install(vram_gb=8.0, ram=16)
        self.assertEqual(rc, 0)
        self.assertTrue(any("warn" in s and "read from the SSD" in s for s in says))
        self.assertEqual(w["cfg"]["args"][w["cfg"]["args"].index("--chunk") + 1], "2048")   # 8 GB: 2048 (run_install pins setup.WIN to False unless it is given an iGPU cap, so this is the Linux PC on every host; the Windows tier C constant is pinned in EngineArgs)


class ConfigAndCatalog(unittest.TestCase):
    def test_choices_are_read_back_from_a_ling_config(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "strata-ling-3.2-air-sq-96.json"
            p.write_text(json.dumps({"exe": "component:strata-ling32", "arch": "ling32", "model_name": "ling-3.2-air-sq-96", "port": 8080, "host": "127.0.0.1",
                                     "args": ["--model", "C:/m/Ling-3.2-Air-SQ-96.strata", "--ctx", "65536", "--chunk", "256"]}), encoding="utf-8")
            got = setup.choices_from_config(p)
            self.assertEqual((got["family"], got["model"], got["context"]), ("ling-3.2-air", "SQ-96", 65536))

    def test_the_catalog_lists_the_family_when_shown(self):
        with mock.patch.dict(os.environ, {"STRATA_LING32_SHOW": "1"}):
            s = M.Strata(HERE.parent)
            fams = s.own_families()
            self.assertTrue(fams["ling-3.2-air"]["ling32"])
            self.assertIn("SQ-96", s.own_size_names())
            size = s.own_size("ling-3.2-air", "SQ-96")
            self.assertEqual(size["download_gb"], 88.7)                # the model, the Vision shard and the MTP sidecar
            self.assertGreater(size["footprint_gb"], 82.0)
        with ling32_switch(False):                                  # unreleased, nothing shown, set or on the disk: not in the list
            with mock.patch.object(M.Strata, "data_dir", return_value=Path(tempfile.gettempdir()) / "no-such-strata-dir"):
                self.assertNotIn("ling-3.2-air", M.Strata(HERE.parent).own_families())

    def test_the_catalog_lists_the_family_once_released(self):
        with ling32_switch(True):                                   # 0.2.25: no STRATA_LING32_SHOW needed
            with mock.patch.object(M.Strata, "data_dir", return_value=Path(tempfile.gettempdir()) / "no-such-strata-dir"):
                self.assertTrue(M.Strata(HERE.parent).own_families()["ling-3.2-air"]["ling32"])

    def test_expected_files_are_the_one_model_file(self):
        with tempfile.TemporaryDirectory() as d:
            files = M.expected_files(setup, "ling-3.2-air", "SQ-96", Path(d), False)
            self.assertEqual([Path(f["path"]).name for f in files], [ling32_family.MODEL_FILE])
            self.assertEqual(files[0]["bytes"], 86_845_456_384)
            self.assertEqual(Path(files[0]["path"]).parent, Path(d) / "ling-3.2-air")
            both = M.expected_files(setup, "ling-3.2-air", "SQ-96", Path(d), True)             # pictures on: the Vision shard is a file of the install
            self.assertEqual([(Path(f["path"]).name, f["role"], f["bytes"]) for f in both],
                             [(ling32_family.MODEL_FILE, "model", 86_845_456_384), (ling32_family.VISION_FILE, "vision", 869_351_424)])


if __name__ == "__main__":
    unittest.main()
