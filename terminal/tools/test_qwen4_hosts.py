"""The Qwen4-35B-A3B .strata repo files come from Hugging Face OR ModelScope (www.modelscope.ai, www.modelscope.cn), in the order of the Download source setting (W1-12, 0.2.31).

Verifies, with fake hosts (local HTTP servers: ranges, a redirect, a HEAD without Content-Length, faults) and no network:
1. the shipped list: three tagged public sources, byte-identical repo paths, no key and no token anywhere;
2. the order for each setting (huggingface: Hugging Face first, ModelScope after it; modelscope: the faster ModelScope site first, Hugging Face last; auto: the three measured, the fastest first,
   Hugging Face keeps first place unless another is 1.25 times faster, a host that did not answer last), a source set by hand first, MODELSCOPE_ENDPOINT, the measuring done once per run;
3. every address is a mirror of the others, and the pace under which a download leaves the first host is half the next host's measured pace;
4. downloads: each host fills the 16-connection path (here 4) however it answers (a redirect, no length on HEAD), a dead host and a host that serves an error fall back to the next,
   a .part one host left is continued by another, a SHA-256 that is not the pin on one host goes on to the next, a crawling host is left for the faster one;
5. the v3 Update, a fresh install's fetch, the tokenizer files and the draft-layer refresh use the same hosts in the same order.

    python -m unittest tools.test_qwen4_hosts
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests" / "terminal"))
import setup  # noqa: E402
import test_setup_download as base  # noqa: E402
import download_source as DS  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

MB = 1_000_000
NAME = F.VISION_FILE
BIG = 1 << 30                                         # a file big enough to be measured
SITES = ("huggingface", "modelscope.ai", "modelscope.cn")          # the order of the FAKE hosts below (the rules of arrange / measure do not care which site is listed second)
SHIPPED = ("huggingface", "modelscope.cn", "modelscope.ai")        # the listed order of data/qwen4-sources.json: .cn answered everywhere (8 to 110 MB/s), .ai returned nothing in 2 of 5 places: the last resort


def tagged(a, b, c, extra=()):
    """The three shipped sources, pointed at three local servers (the same layout as the real ones: <base>/<file>)."""
    mk = lambda site, srv: {"kind": "http", "site": site, "base": f"http://127.0.0.1:{srv.port}/models/o/r/resolve/x", "files": {}}   # noqa: E731
    return list(extra) + [mk(SITES[0], a), mk(SITES[1], b), mk(SITES[2], c)]


def port_of(url: str) -> int:
    return int(url.split("//", 1)[1].split("/", 1)[0].split(":")[1])


class Fake(unittest.TestCase):
    """Three fake hosts, a setting, fake paces for the measurement (by port)."""

    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.out = io.StringIO()
        self.stack.enter_context(contextlib.redirect_stdout(self.out))
        self.stack.enter_context(mock.patch.object(setup, "_REPO_RATES", {}))
        self.stack.enter_context(mock.patch.object(setup, "_REPO_SAID", set()))
        env = {k: v for k, v in os.environ.items() if k not in ("STRATA_SOURCE", "HF_ENDPOINT", "MODELSCOPE_ENDPOINT", "STRATA_QWEN4_SOURCE", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        self.stack.enter_context(mock.patch.dict(os.environ, env, clear=True))
        self.measured = []                             # the URLs the measurement asked for, in order
        self.paces = {}                                # port -> bytes/s (None: did not answer)

    def servers(self, a, b, c, extra=()):
        self.srv = (a, b, c)
        self.port_site = {a.port: SITES[0], b.port: SITES[1], c.port: SITES[2]}
        self.stack.enter_context(mock.patch.object(F, "sources", lambda env=None, cfg=None, shipped=None, rehost=None: tagged(a, b, c, extra)))

    def setting(self, word):
        self.stack.enter_context(mock.patch.object(setup, "source_setting", return_value=(word, "the test")))

    def pace(self, **by_site):
        """Fake paces by site name (huggingface=, modelscope_ai=, modelscope_cn=): what download_source.measure answers for each host."""
        key = {"huggingface": SITES[0], "ai": SITES[1], "cn": SITES[2]}
        self.paces = {next(p for p, s in self.port_site.items() if s == key[k]): v for k, v in by_site.items()}

        def measure(url, size, opener, **kw):
            self.measured.append(url)
            return self.paces.get(port_of(url))
        self.stack.enter_context(mock.patch.object(DS, "measure", measure))

    def plan(self, name=NAME, subdir="", size=BIG):
        urls, mirrors, switch = setup.qwen4_repo_plan(name, subdir, size)
        return [self.port_site[port_of(u)] for u in urls], urls, mirrors, switch


class Shipped(unittest.TestCase):
    def test_three_public_sources_one_repo_three_hosts(self):
        data = json.loads(F.SOURCES_FILE.read_text(encoding="utf-8"))
        self.assertIs(data["released"], True)
        self.assertEqual([(s["site"], s["base"]) for s in data["sources"]], [
            ("huggingface", "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main"),
            ("modelscope.cn", "https://www.modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata/resolve/master"),
            ("modelscope.ai", "https://www.modelscope.ai/models/strata-engine/Qwen4-35B-A3B-Strata/resolve/master")])
        text = json.dumps(data["sources"]).lower()
        for word in ("token", "authorization", "api_key", "apikey", "secret", "password", "r2", "bearer", "?"):
            self.assertNotIn(word, text.replace("strata-engine", ""))           # public repos: no key, no credential, no signed link, never the internal bucket
        self.assertEqual([s["site"] for s in F.sources(env={}, cfg={})], list(SHIPPED))        # the tag survives normalisation

    def test_nothing_measured_the_shipped_order_is_huggingface_then_cn_then_ai(self):
        """Owner 12-13: modelscope.cn answered from everywhere, modelscope.ai did not: with no measurement (an explicit Hugging Face choice, an offline PC, every probe silent) the order is HF, .cn, .ai."""
        srcs = F.sources(env={}, cfg={})
        names = lambda ordered: [s["site"] for s in ordered]          # noqa: E731
        self.assertEqual(names(DS.arrange(srcs, "huggingface")), list(SHIPPED))
        self.assertEqual(names(DS.arrange(srcs, "auto", {})), list(SHIPPED))
        self.assertEqual(names(DS.arrange(srcs, "modelscope", {})), ["modelscope.cn", "modelscope.ai", "huggingface"])
        self.assertEqual(names(DS.arrange(srcs, "auto", {"huggingface": 40e6, "modelscope.cn": None, "modelscope.ai": None})), list(SHIPPED))
        self.assertEqual(names(DS.arrange(srcs, "auto", {"huggingface": 40e6, "modelscope.ai": 3e6, "modelscope.cn": 1e6}))[0], "huggingface")

    def test_the_same_file_name_at_every_host_the_tokenizer_in_its_folder(self):
        urls = [u for s in F.sources(env={}, cfg={}) for u in F.urls_for("Qwen4-35B-A3B-Compact.strata", s)]
        self.assertEqual([u.rsplit("/", 1)[1] for u in urls], ["Qwen4-35B-A3B-Compact-v3.strata"] * 3)
        self.assertEqual(urls[1], "https://www.modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata/resolve/master/Qwen4-35B-A3B-Compact-v3.strata")
        self.assertEqual(urls[2], "https://www.modelscope.ai/models/strata-engine/Qwen4-35B-A3B-Strata/resolve/master/Qwen4-35B-A3B-Compact-v3.strata")
        tok = [u for s in F.sources(env={}, cfg={}) for u in F.urls_for("tokenizer.json", s, F.TOKENIZER_DIR)]
        self.assertEqual([u.split("/resolve/")[1] for u in tok], ["main/tokenizer/tokenizer.json", "master/tokenizer/tokenizer.json", "master/tokenizer/tokenizer.json"])

    def test_every_file_of_the_repo_is_a_name_the_three_hosts_hold(self):
        names = set(F.FILES) | set(F.REMOTE_NAMES.values())
        for n in F.FILES:
            self.assertEqual(len([u for s in F.sources(env={}, cfg={}) for u in F.urls_for(n, s)]), 3, n)
        self.assertTrue(names)


class Order(Fake):
    def setUp(self):
        super().setUp()
        self.servers(*[mock.Mock(port=p) for p in (1001, 1002, 1003)])

    def test_huggingface_first_modelscope_after_it_nothing_measured(self):
        self.setting("huggingface")
        self.pace(huggingface=50 * MB, ai=1, cn=1)
        sites, urls, mirrors, switch = self.plan()
        self.assertEqual(sites, list(SITES))
        self.assertEqual(self.measured, [])                         # an explicit choice measures nothing
        self.assertEqual(set(mirrors), set(urls))                    # every address is a mirror of the others: a .part goes on at any of them
        self.assertIsNone(switch)

    def test_modelscope_the_faster_site_first_hugging_face_last(self):
        self.setting("modelscope")
        self.pace(huggingface=90 * MB, ai=5 * MB, cn=20 * MB)
        sites, _urls, _m, switch = self.plan()
        self.assertEqual(sites, ["modelscope.cn", "modelscope.ai", "huggingface"])
        self.assertEqual([self.port_site[port_of(u)] for u in self.measured], ["modelscope.ai", "modelscope.cn"])      # Hugging Face is not measured: the person chose
        self.assertEqual(switch, 1.5 * MB)                           # 0.3 of the next measured host's pace (Hugging Face was not measured: nothing to leave for)

    def test_modelscope_nothing_answers_the_listed_order(self):
        self.setting("modelscope")
        self.pace(ai=None, cn=None)
        self.assertEqual(self.plan()[0], ["modelscope.ai", "modelscope.cn", "huggingface"])

    def test_auto_measures_all_three_and_the_fastest_goes_first(self):
        self.setting("auto")
        self.pace(huggingface=10 * MB, ai=30 * MB, cn=3 * MB)
        sites, _u, _m, switch = self.plan()
        self.assertEqual(sites, ["modelscope.ai", "huggingface", "modelscope.cn"])
        self.assertEqual([self.port_site[port_of(u)] for u in self.measured], list(SITES))        # all three, one after the other
        self.assertEqual(switch, 3 * MB)                             # leave the first host when it falls under 0.3 of Hugging Face's measured pace
        self.assertIn("ModelScope (modelscope.ai) first", self.out.getvalue())
        self.assertIn("Hugging Face 10.0 MB/s", self.out.getvalue())

    def test_auto_a_far_slower_hugging_face_is_left_the_other_way_round_too(self):
        self.setting("auto")
        self.pace(huggingface=46 * MB, ai=14.5 * MB, cn=3.2 * MB)     # the owner PC's numbers
        sites, _u, _m, switch = self.plan()
        self.assertEqual(sites, list(SITES))
        self.assertAlmostEqual(switch, 4.35 * MB)

    def test_auto_hugging_face_keeps_first_place_inside_the_margin(self):
        self.setting("auto")
        self.pace(huggingface=40 * MB, ai=49 * MB, cn=1 * MB)         # 1.22 times: not clearly faster
        self.assertEqual(self.plan()[0][0], "huggingface")
        self.setting("auto")
        with mock.patch.object(setup, "_REPO_RATES", {}):
            self.pace(huggingface=40 * MB, ai=51 * MB, cn=1 * MB)     # 1.28 times: clearly faster
            self.assertEqual(self.plan()[0][0], "modelscope.ai")

    def test_auto_a_host_that_did_not_answer_is_last_and_never_dropped(self):
        self.setting("auto")
        self.pace(huggingface=None, ai=8 * MB, cn=12 * MB)
        sites, urls, mirrors, _s = self.plan()
        self.assertEqual(sites, ["modelscope.cn", "modelscope.ai", "huggingface"])
        self.assertEqual(len(urls), 3)

    def test_auto_nothing_answers_the_listed_order_and_no_switch(self):
        self.setting("auto")
        self.pace(huggingface=None, ai=None, cn=None)
        sites, _u, _m, switch = self.plan()
        self.assertEqual(sites, list(SITES))
        self.assertIsNone(switch)

    def test_the_measurement_is_made_once_per_run_and_a_small_file_never_starts_it(self):
        self.setting("auto")
        self.pace(huggingface=10 * MB, ai=30 * MB, cn=3 * MB)
        self.plan(NAME, size=1 << 20)                                 # the tokenizer files (a few MB or less): nothing to read ranges from
        self.assertEqual(self.measured, [])
        self.assertEqual(self.plan("tokenizer.json", F.TOKENIZER_DIR, size=13_305_274)[0], list(SITES))
        self.plan()
        n = len(self.measured)
        self.assertEqual(n, 3)
        self.plan("Qwen4-35B-A3B-Compact.strata")
        self.assertEqual(self.plan("tokenizer.json", F.TOKENIZER_DIR, size=13_305_274)[0], ["modelscope.ai", "huggingface", "modelscope.cn"])      # a small file takes what the big one measured
        self.assertEqual(len(self.measured), n)

    def test_a_source_set_by_hand_comes_first_and_is_no_mirror(self):
        self.setting("auto")
        mine = {"kind": "http", "base": "http://127.0.0.1:1/mine", "files": {}}
        self.servers(*[mock.Mock(port=p) for p in (1001, 1002, 1003)], extra=[mine])
        self.pace(huggingface=10 * MB, ai=30 * MB, cn=3 * MB)
        urls, mirrors, _sw = setup.qwen4_repo_plan(NAME, "", BIG)
        self.assertEqual(urls[0], "http://127.0.0.1:1/mine/" + NAME)
        self.assertNotIn(urls[0], mirrors)
        self.assertEqual(len(mirrors), 3)

    def test_mirrors_are_measured_only_after_all_custom_urls_fail(self):
        self.setting("auto")
        custom = ["https://first.example/file", "https://second.example/file"]
        self.servers(*self.srv, extra=[{"files": {NAME: custom}}])
        self.pace(huggingface=10 * MB, ai=30 * MB, cn=3 * MB)
        attempts = []

        def fetch(url, dst, label, **kw):
            attempts.append(url)
            if url in custom:
                self.assertEqual(self.measured, [])
                raise OSError("unreachable")
            self.assertEqual(len(self.measured), 3)
            self.assertCountEqual(kw["mirrors"], self.measured)
            self.assertEqual(kw["switch_below"], 3 * MB)

        with mock.patch.object(setup, "download", fetch):
            setup.qwen4_download(NAME, Path(NAME), size=BIG)
        self.assertEqual(attempts, custom + [self.measured[1]])     # the faster ModelScope site

    def test_the_modelscope_endpoint_replaces_the_two_shipped_modelscope_sites(self):
        self.setting("modelscope")
        os.environ["MODELSCOPE_ENDPOINT"] = "https://ms.example"
        urls = setup.qwen4_repo_plan(NAME, "", BIG)[0]
        self.assertEqual(urls[0], "https://ms.example/models/o/r/resolve/x/" + NAME)      # the same path on the host the person named
        self.assertEqual(len(urls), 2)                                # that host, then Hugging Face
        self.assertIn(":1001/", urls[1])


class Downloads(Fake):
    """qwen4_download with real (local) servers."""

    def setUp(self):
        super().setUp()
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.dst = Path(self.td.name) / "m" / NAME
        self.pin = base.pin_of(base.DATA)
        self.stack.enter_context(mock.patch.dict(F.FILES, {NAME: self.pin}))
        self.stack.enter_context(base.small_pieces())
        self.stack.enter_context(mock.patch.object(setup, "REPO_PROBE_MIN", 0))
        self.stack.enter_context(mock.patch.object(setup, "REPO_MIN_PARALLEL", 0))

    def get(self, **kw):
        return setup.qwen4_download(NAME, self.dst, NAME, size=self.pin[0], sha=self.pin[1], **kw)

    @staticmethod
    def covered(srv):
        whole = (0, len(srv.data) - 1)
        return sorted({i for s, e in srv.gets if (s, e) not in ((0, 0), whole) for i in range(s // base.CHUNK, e // base.CHUNK + 1)})

    def hits(self):
        return [len([g for g in s.gets if g != (0, 0)]) for s in self.srv]

    def test_a_working_custom_source_needs_no_public_probes(self):
        self.setting("auto")
        with base.Server() as mine, base.Server() as a, base.Server() as b, base.Server() as c:
            self.servers(a, b, c, extra=[{"base": mine.url.rsplit("/", 1)[0]}])
            self.pace(huggingface=10 * MB, ai=30 * MB, cn=3 * MB)
            self.get()
            self.assertEqual(self.dst.read_bytes(), base.DATA)
            self.assertTrue(mine.gets)
            self.assertEqual(self.measured, [])
            self.assertFalse(any(s.heads or s.gets for s in self.srv))

    def test_each_setting_fetches_from_its_first_host_only_and_checks_the_pin(self):
        for word, rates, first in (("huggingface", {}, 0), ("modelscope", dict(ai=5 * MB, cn=20 * MB), 2), ("modelscope", dict(ai=20 * MB, cn=5 * MB), 1), ("auto", dict(huggingface=10 * MB, ai=40 * MB, cn=3 * MB), 1),
                                   ("auto", dict(huggingface=50 * MB, ai=40 * MB, cn=3 * MB), 0)):
            with self.subTest(word=word, first=first), base.Server(redirect=True, length=False) as a, base.Server(redirect=True, length=False) as b, base.Server(redirect=True, length=False) as c, \
                    mock.patch.object(setup, "_REPO_RATES", {}), mock.patch.object(setup, "_REPO_SAID", set()), mock.patch.object(setup, "source_setting", return_value=(word, "the test")):
                self.servers(a, b, c)
                self.pace(**rates) if rates else None
                self.dst.unlink(missing_ok=True)
                self.dst.with_name(self.dst.name + ".done").unlink(missing_ok=True)
                self.get()
                self.assertEqual(self.dst.read_bytes(), base.DATA)
                hits = self.hits()
                self.assertGreater(hits[first], 0)
                self.assertEqual(sum(1 for h in hits if h), 1, hits)            # the other two were never asked for a piece
                self.assertGreaterEqual(self.srv[first].max_streams, 2)          # the parallel path (DL_CONNECTIONS, here 4) from this host, with a redirect and no Content-Length on HEAD
                self.assertIn(f"sha256 {self.pin[1]}", self.dst.with_name(self.dst.name + ".done").read_text(encoding="utf-8"))

    def test_a_dead_host_hands_over_to_the_next(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        dead = sock.getsockname()[1]
        sock.close()                                                  # a port nobody listens on
        self.setting("huggingface")
        with base.Server() as b, base.Server() as c:
            a = mock.Mock(port=dead, data=b"")
            self.servers(a, b, c)
            self.get()
            self.assertEqual(self.dst.read_bytes(), base.DATA)
            self.assertGreater(len(b.gets), 0)
            self.assertEqual(c.gets, [])
        self.assertIn("did not work; trying the next host", self.out.getvalue())

    def test_a_host_that_answers_with_errors_hands_over_to_the_next(self):
        self.setting("huggingface")
        down = lambda path, start, end, nth: ("status", 503)           # noqa: E731
        with base.Server(faults=down) as a, base.Server() as b, base.Server() as c:
            self.servers(a, b, c)
            self.get()
            self.assertEqual(self.dst.read_bytes(), base.DATA)
            self.assertEqual(c.gets, [])

    def test_a_part_one_host_left_is_continued_by_another(self):
        self.setting("huggingface")
        cut = lambda path, start, end, nth: ("status", 503) if start >= 10 * base.CHUNK and end - start > 1 else None      # noqa: E731
        with base.Server(faults=cut) as a, base.Server() as b, base.Server() as c:
            self.servers(a, b, c)
            self.get()
            self.assertEqual(self.dst.read_bytes(), base.DATA)
            got = self.covered(b)
            self.assertGreater(len(got), 0)
            self.assertNotIn(0, got)                                  # the pieces Hugging Face had delivered were not read again
            self.assertLess(len(got), 41)
            self.assertEqual(c.gets, [])
            self.assertFalse(self.dst.with_name(self.dst.name + ".part").exists())

    def test_a_wrong_sha256_on_one_host_goes_on_to_the_next(self):
        self.setting("huggingface")
        wrong = bytearray(base.DATA)
        wrong[1000] ^= 1
        with base.Server(data=bytes(wrong)) as a, base.Server(data=bytes(wrong)) as b, base.Server() as c:
            self.servers(a, b, c)
            self.get()
            self.assertEqual(self.dst.read_bytes(), base.DATA)       # the third host's copy: the first two were refused
            self.assertGreater(len(a.gets), 0)
            self.assertGreater(len(b.gets), 0)
            self.assertFalse(self.dst.with_name(self.dst.name + ".bad").exists())     # the refused copies are removed once a good one is in place
        self.assertIn("did not work; trying the next host", self.out.getvalue())

    def test_every_host_wrong_is_the_error_it_always_was(self):
        self.setting("huggingface")
        wrong = bytearray(base.DATA)
        wrong[5] ^= 1
        with base.Server(data=bytes(wrong)) as a, base.Server(data=bytes(wrong)) as b, base.Server(data=bytes(wrong)) as c:
            self.servers(a, b, c)
            with self.assertRaises(SystemExit):
                self.get()
            self.assertFalse(self.dst.exists())

    def test_a_file_of_another_size_stops_before_its_download_and_the_next_host_serves(self):
        self.setting("huggingface")
        with base.Server(data=base.DATA + b"x") as a, base.Server() as b, base.Server() as c:
            self.servers(a, b, c)
            self.get()
            self.assertEqual(self.dst.read_bytes(), base.DATA)
            self.assertEqual(self.covered(a), [])                     # not one piece of the wrong file was fetched

    def test_a_crawling_host_is_left_for_a_faster_one_and_the_part_goes_on(self):
        self.setting("auto")
        crawl = lambda path, start, end, nth: ("slow", 0.4) if end - start > 1 else None        # noqa: E731
        with base.small_pieces(DL_RUN=4, SWITCH_AFTER_S=0.6, SWITCH_WINDOW_S=0.5, SWITCH_MIN_LEFT=1), base.Server(faults=crawl) as a, base.Server() as b, base.Server() as c:
            self.servers(a, b, c)
            self.pace(huggingface=20 * MB, ai=24 * MB, cn=1)            # Hugging Face stays first (24 is not 1.25 times 20), and is left when it falls under 12 MB/s
            self.get()
            self.assertEqual(self.dst.read_bytes(), base.DATA)
            self.assertGreater(len(b.gets), 0)
            self.assertEqual(c.gets, [])
        self.assertIn("gives only", self.out.getvalue())
        self.assertIn("continuing from", self.out.getvalue())

    def test_the_tokenizer_files_come_from_the_repos_tokenizer_folder_on_any_host(self):
        self.setting("huggingface")
        seen = []
        data = b"{}" * 40
        sha = hashlib.sha256(data).hexdigest()
        paths = lambda path, start, end, nth: seen.append(path)        # noqa: E731
        with base.Server(data=data, faults=lambda *x: ("status", 404)) as a, base.Server(data=data, faults=paths) as b, base.Server(data=data) as c:
            self.servers(a, b, c)
            with mock.patch.dict(F.TOKENIZER_FILES, {"tokenizer_config.json": (len(data), sha)}):
                setup.qwen4_download("tokenizer_config.json", self.dst.with_name("tokenizer_config.json"), "tokenizer_config.json", subdir=F.TOKENIZER_DIR, size=len(data), sha=sha)
            self.assertTrue(self.dst.with_name("tokenizer_config.json").is_file())
        self.assertTrue(seen and all(p == "/models/o/r/resolve/x/tokenizer/tokenizer_config.json" for p in seen), seen)


class FreshInstallAndUpdate(Fake):
    """qwen4_fetch (a fresh install's file), the draft-layer refresh and the v3 Update go through the same hosts."""

    V3 = b"v3" * 800
    V2 = b"v2" * 500

    def setUp(self):
        super().setUp()
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.folder = Path(self.td.name) / "qwen4-35b-a3b"
        self.folder.mkdir()

    def test_a_fresh_install_file_is_fetched_from_the_first_host_of_the_setting(self):
        name = F.MTP_FILE
        pin = base.pin_of(self.V3)
        self.setting("modelscope")
        with base.Server(data=self.V3) as a, base.Server(data=self.V3) as b, base.Server(data=self.V3) as c, mock.patch.dict(F.FILES, {name: pin}):
            self.servers(a, b, c)
            self.pace(ai=30 * MB, cn=3 * MB)
            with mock.patch.object(setup, "REPO_PROBE_MIN", 0):
                got = setup.qwen4_fetch(mock.Mock(gguf_dir=None), name, self.folder, False)
            self.assertEqual(got.read_bytes(), self.V3)
            self.assertEqual((len(a.gets), len(b.gets) > 0, len(c.gets)), (0, True, 0))        # ModelScope's faster site; Hugging Face was never asked

    def test_the_draft_layer_refresh_goes_on_to_the_next_host(self):
        name = F.MTP_FILE
        pin = base.pin_of(self.V3)
        self.setting("huggingface")
        wrong = bytearray(self.V3)
        wrong[3] ^= 1
        path = self.folder / name
        path.write_bytes(self.V2)
        with base.Server(data=bytes(wrong)) as a, base.Server(data=self.V3) as b, base.Server(data=self.V3) as c, mock.patch.dict(F.FILES, {name: pin}):
            self.servers(a, b, c)
            with mock.patch.object(setup.drafter_source, "sidecar_state", return_value="old"), mock.patch.object(setup.drafter_source, "in_use", return_value=False), \
                    mock.patch.object(setup, "qwen4_drafter_room", return_value=None):
                setup.qwen4_refresh_sidecar(mock.Mock(), path)
            self.assertEqual(path.read_bytes(), self.V3)
            self.assertGreater(len(a.gets), 0)                         # Hugging Face's copy was refused by its SHA-256 ...
            self.assertGreater(len(b.gets), 0)                         # ... and ModelScope's was taken

    def update(self, setting, a, b, c, rates=None):
        import test_qwen4_v3_update as T
        self.setting(setting)
        self.servers(a, b, c)
        if rates:
            self.pace(**rates)
        with mock.patch.dict(F.FILES, T.SMALL_FILES), mock.patch.dict(F.FILES_V2, T.SMALL_V2), mock.patch.object(setup, "REPO_PROBE_MIN", 0), \
                mock.patch.object(F, "uses_main_converter", return_value=False):
            path = self.folder / T.COMPACT
            path.write_bytes(T.V2_BYTES)
            path.with_name(T.COMPACT + ".done").write_text(f"sha256 {T.V2_SHA}", encoding="utf-8")
            (self.folder / F.PLE_FILES["Q4"]).write_bytes(b"ple")
            cfg = Path(self.td.name) / "strata-qwen4-35b-a3b-compact.json"
            cfg.write_text(json.dumps(T._config(self.folder)), encoding="utf-8")
            res = setup.qwen4_update_tier(cfg, free_bytes=10 ** 12, running=lambda p: False)       # no `fetch`: the real download, from the fake hosts
        return res, path, T

    def test_the_v3_update_uses_the_same_hosts_in_the_same_order(self):
        import test_qwen4_v3_update as T
        with base.Server(data=T.V3_BYTES) as a, base.Server(data=T.V3_BYTES) as b, base.Server(data=T.V3_BYTES) as c:
            res, path, _T = self.update("auto", a, b, c, dict(huggingface=5 * MB, ai=30 * MB, cn=3 * MB))
            self.assertEqual((res["updated"], res["failed"]), (True, False), res)
            self.assertEqual(path.read_bytes(), T.V3_BYTES)
            self.assertEqual((len(a.gets), len(b.gets) > 0, len(c.gets)), (0, True, 0))        # Automatic measured the three: modelscope.ai first

    def test_the_v3_update_hands_a_wrong_copy_on_to_the_next_host_and_v2_survives_when_all_are_wrong(self):
        import test_qwen4_v3_update as T
        wrong = bytearray(T.V3_BYTES)
        wrong[9] ^= 1
        with base.Server(data=bytes(wrong)) as a, base.Server(data=T.V3_BYTES) as b, base.Server(data=T.V3_BYTES) as c:
            res, path, _T = self.update("huggingface", a, b, c)
            self.assertEqual((res["updated"], res["failed"]), (True, False), res)
            self.assertEqual(path.read_bytes(), T.V3_BYTES)
            self.assertGreater(len(a.gets), 0)
        with tempfile.TemporaryDirectory() as other:
            self.folder = Path(other) / "qwen4-35b-a3b"
            self.folder.mkdir()
            with base.Server(data=bytes(wrong)) as a, base.Server(data=bytes(wrong)) as b, base.Server(data=bytes(wrong)) as c:
                res, path, _T = self.update("huggingface", a, b, c)
                self.assertEqual((res["updated"], res["failed"]), (False, True), res)
                self.assertEqual(path.read_bytes(), T.V2_BYTES)         # the old file runs as before


class Rules(unittest.TestCase):
    """download_source.arrange / rank / switch_below / with_endpoint, without a network."""

    S = [{"site": s, "base": f"https://{s}.example/r"} for s in SITES]

    def test_rank_keeps_the_first_host_inside_the_margin_and_puts_silent_hosts_last(self):
        self.assertEqual(DS.rank({"a": 10 * MB, "b": 12 * MB, "c": None}, ["a", "b", "c"], home="a"), ["a", "b", "c"])
        self.assertEqual(DS.rank({"a": 10 * MB, "b": 13 * MB, "c": None}, ["a", "b", "c"], home="a"), ["b", "a", "c"])
        self.assertEqual(DS.rank({"a": None, "b": 100, "c": None}, ["a", "b", "c"], home="a"), ["a", "b", "c"])           # 100 bytes/s is not an answer
        self.assertEqual(DS.rank({}, ["a", "b"], home="a"), ["a", "b"])

    def test_switch_below_is_half_the_next_pace_and_only_toward_a_host_worth_it(self):
        self.assertEqual(DS.switch_below({"a": 40 * MB, "b": 30 * MB, "c": 1 * MB}, ["a", "b", "c"]), 9 * MB)
        self.assertIsNone(DS.switch_below({"a": 40 * MB, "b": 0.5 * MB}, ["a", "b"]))                  # a host that gives 0.5 MB/s is not worth leaving for
        self.assertEqual(DS.switch_below({"a": 40 * MB, "b": 2.2 * MB}, ["a", "b"]), 1 << 20)
        self.assertIsNone(DS.switch_below({"a": 40 * MB}, ["a"]))
        self.assertEqual(DS.switch_below({"a": 40 * MB, "b": 300 * MB}, ["a", "b"]), 10 << 20)          # a warm CDN measured at 300 MB/s does not make 40 MB/s a collapse

    def test_arrange_by_setting(self):
        names = lambda sources: [s.get("site", "mine") for s in sources]        # noqa: E731
        mine = {"base": "https://mine.example"}
        self.assertEqual(names(DS.arrange([mine] + self.S, "huggingface")), ["mine"] + list(SITES))
        self.assertEqual(names(DS.arrange(self.S, "modelscope", {"modelscope.cn": 9 * MB, "modelscope.ai": 1 * MB})), ["modelscope.cn", "modelscope.ai", "huggingface"])
        self.assertEqual(names(DS.arrange(self.S, "auto", {})), list(SITES))
        self.assertEqual(DS.probe_sites(self.S, "huggingface"), [])
        self.assertEqual(DS.probe_sites(self.S, "modelscope"), ["modelscope.ai", "modelscope.cn"])
        self.assertEqual(DS.probe_sites(self.S, "auto"), list(SITES))
        self.assertEqual(DS.probe_sites(self.S[:1], "auto"), [])                 # one host: nothing to choose

    def test_a_probe_times_the_pace_after_a_warm_up(self):
        import threading

        # A virtual clock of the reading thread, advanced by the blocks: no real sleep, so a slow runner (a Mac runner measured 6 MB/s for the 10 ms sleeps) gives the same pace
        vt = {}
        clock = lambda: vt.get(threading.get_ident(), 0.0)      # noqa: E731

        class Slow:
            status = 206

            def __init__(self):
                self.n = 0

            def __enter__(self):
                return self

            def __exit__(self, *e):
                return False

            def read(self, n):
                self.n += 1
                if self.n > 40:
                    return b""
                vt[threading.get_ident()] = clock() + (0.1 if self.n <= 8 else 0.01)       # slow start: eight slow blocks (2 MiB), then 26 MB/s
                return b"x" * (256 << 10)

        warmed = DS.measure("http://h/x", None, lambda req, timeout=None: Slow(), conns=1, per=10 << 20, cap=8.0, warm=2 << 20, clock=clock)
        cold = DS.measure("http://h/x", None, lambda req, timeout=None: Slow(), conns=1, per=10 << 20, cap=8.0, warm=0, clock=clock)
        self.assertGreater(warmed, 20 * MB)                                # the slow start is not counted against the host ...
        self.assertLess(cold, 15 * MB)                                     # ... as it was when the first block was the only thing left out


class GgufModelScope(Fake):
    """The managed GGUF download against two loopback hosts with real body and metadata requests."""

    build = "UD-Q4_K_XL"
    data = b"pinned file"
    alternate = b"older  file"
    drifted = b"newer  file"

    def replay(self, advertised, served, allow_alternate=False, automatic=False):
        role = "shard1"
        name, _, _ = F.gguf_files(self.build)[role]
        pin = base.pin_of(self.data)
        sha = pin[1]
        earlier = (base.pin_of(self.alternate)[1],) if allow_alternate else ()
        remote = F.gguf_remote(self.build)[role]
        metadata = json.dumps({"Data": {"Files": [{"Path": remote, "Size": len(served), "Sha256": advertised}]}}).encode()

        with tempfile.TemporaryDirectory() as tmp, base.Server(data=self.data) as hf, base.Server(data=served) as ms:
            folder = Path(tmp)
            handle_file = ms.handle
            metadata_hits = []

            def handle(handler, head):
                if handler.path.startswith("/api/v1/models/"):
                    metadata_hits.append(handler.path)
                    handler.send_response(200 if advertised is not None else 404)
                    handler.send_header("Content-Length", str(len(metadata)))
                    handler.end_headers()
                    handler.wfile.write(metadata)
                    return
                handle_file(handler, head)

            with mock.patch.object(ms, "handle", side_effect=handle), mock.patch.dict(os.environ, {"MODELSCOPE_ENDPOINT": f"http://127.0.0.1:{ms.port}"}), \
                    mock.patch.object(setup, "_ms_files", {}), mock.patch.object(setup, "_QWEN4_MS_META_UNAVAILABLE", set(), create=True), \
                    mock.patch.object(F, "gguf_earlier_shas", return_value=earlier), \
                    mock.patch.object(F, "gguf_files", return_value={role: (name, *pin)}), mock.patch.object(F, "sources", return_value=[]):
                if automatic:
                    self.setting("auto")
                    with mock.patch.object(setup, "qwen4_pick_source", side_effect=AssertionError("incompatible source was measured")):
                        urls = ["https://huggingface.co/example/shard"]
                        result = setup.qwen4_auto_plan(urls, role, self.build, pin[0], sha=sha)
                        self.assertEqual(result, (urls, (), None))
                else:
                    self.setting("modelscope")
                    with mock.patch.object(setup, "hf_endpoint", return_value=f"http://127.0.0.1:{hf.port}"):
                        got = setup.qwen4_gguf_fetch(mock.Mock(gguf_dir=None), role, folder, False, self.build)
                    self.assertEqual(got.read_bytes(), served if served in (self.data, self.alternate) else self.data)
                    accepted = base.pin_of(got.read_bytes())[1]
                    self.assertIn(f"sha256 {accepted}", got.with_name(got.name + ".done").read_text())
            return metadata_hits, ms.gets, hf.gets

    def test_explicit_mirror_metadata_mismatch_skips_the_model_body(self):
        metadata, ms, hf = self.replay(base.pin_of(self.drifted)[1], self.drifted)
        self.assertTrue(hf)
        self.assertFalse(ms, ms)
        self.assertEqual(len(metadata), 1)
        self.assertIn("published SHA-256", self.out.getvalue())

    def test_explicit_mirror_allows_an_earlier_pinned_revision(self):
        metadata, ms, hf = self.replay(base.pin_of(self.alternate)[1], self.alternate, allow_alternate=True)
        self.assertEqual(len(metadata), 1)
        self.assertTrue(ms)
        self.assertFalse(hf)

    def test_unavailable_metadata_keeps_download_and_pin_verification(self):
        metadata, ms, hf = self.replay(None, self.drifted)
        self.assertEqual(len(metadata), 1)
        self.assertTrue(ms)
        self.assertTrue(hf)

    def test_matching_metadata_is_not_a_substitute_for_verifying_the_file(self):
        metadata, ms, hf = self.replay(base.pin_of(self.data)[1], self.drifted)
        self.assertEqual(len(metadata), 1)
        self.assertTrue(ms)
        self.assertTrue(hf)

    def test_malformed_digest_does_not_prevent_a_valid_download(self):
        metadata, ms, hf = self.replay("unknown", self.data)
        self.assertEqual(len(metadata), 1)
        self.assertTrue(ms)
        self.assertFalse(hf)

    def test_automatic_mismatch_does_not_measure_or_switch_to_the_mirror(self):
        metadata, ms, hf = self.replay(base.pin_of(self.drifted)[1], self.drifted, automatic=True)
        self.assertEqual(len(metadata), 1)
        self.assertFalse(ms)
        self.assertFalse(hf)


if __name__ == "__main__":
    unittest.main()
