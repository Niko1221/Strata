"""Tests for the Download source (owner 2026-12-04): Automatic measures Hugging Face and ModelScope and uses the faster one for the files both hold
pinned identical (the Qwen4 GGUFs and draft layer), falls back (or switches) to the other on an error or a crawl, keeps the SHA-256 pin on both,
says what it chose and why, and honours the person's setting (Automatic / Hugging Face / ModelScope).

    python -m unittest tools.test_download_source
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
import test_setup_download as base  # noqa: E402
import download_source as DS  # noqa: E402
from strata_control import qwen4_family  # noqa: E402

MB = 1_000_000
HF_HOST = "https://huggingface.co"


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("STRATA_SOURCE", "HF_ENDPOINT", "MODELSCOPE_ENDPOINT")}
    env.update(extra)
    return mock.patch.dict(os.environ, env, clear=True)


@contextlib.contextmanager
def fresh_choice(home=None):
    """No cached Automatic choice, no saved setting (a temporary data home), nothing said on the terminal."""
    with tempfile.TemporaryDirectory() as d:
        with mock.patch.object(setup, "_SOURCE_PICK", {}), mock.patch.object(setup, "source_home", lambda: Path(home or d)), \
                contextlib.redirect_stdout(io.StringIO()):
            yield Path(home or d)


class Setting(unittest.TestCase):
    def test_the_choice_is_this_runs_word_then_the_saved_one_then_auto(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(DS.effective(None, d), ("auto", "the default"))
            DS.save(d, "modelscope")
            self.assertEqual(DS.effective(None, d), ("modelscope", "the Download source setting"))
            self.assertEqual(DS.effective("huggingface", d)[0], "huggingface")             # this run's --source wins over the saved one
            self.assertEqual(DS.effective("auto", d)[0], "auto")                           # an explicit auto is a choice too
            self.assertEqual(DS.effective("ms", d)[0], "modelscope")                        # the short names
            self.assertEqual(DS.effective("nonsense", d)[0], "modelscope")                  # a word that is no choice is no choice: the saved one stands

    def test_save_writes_the_file_the_app_can_write_too(self):
        with tempfile.TemporaryDirectory() as d:
            path = DS.save(d, "HF")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"download_source": "huggingface"})
            self.assertEqual(DS.saved(d), "huggingface")
            with self.assertRaises(ValueError):
                DS.save(d, "mirror")
            path.write_text("{broken", encoding="utf-8")
            self.assertIsNone(DS.saved(d))                                                  # an unreadable file is "nothing saved", never an error

    def test_setup_reads_the_setting_and_the_flag_beats_it(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "source_home", lambda: Path(d)):
            DS.save(d, "modelscope")
            with clean_env():
                self.assertEqual(setup.source_setting(), ("modelscope", "the Download source setting"))
                self.assertEqual(setup.model_source(), "modelscope")
            with clean_env(STRATA_SOURCE="huggingface"):
                self.assertEqual(setup.source_setting()[0], "huggingface")
                self.assertEqual(setup.model_source(), "huggingface")
            DS.save(d, "auto")
            with clean_env():
                self.assertEqual(setup.source_setting()[0], "auto")
                self.assertEqual(setup.model_source(), "huggingface")                       # auto is Hugging Face for everything that has no second source

    def run_set_source(self, word, **env_extra):
        env = {k: v for k, v in os.environ.items() if k not in ("STRATA_SOURCE", "STRATA_SETTINGS_FILE", "XDG_CONFIG_HOME", "APPDATA")}
        env.update(env_extra)
        r = subprocess.run([sys.executable, "-B", str(ROOT / "setup.py"), "--set-source", word], env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"Download source saved: {word}", r.stdout)
        return r

    def test_the_app_keeps_the_setting_beside_its_settings_not_in_the_control_folder(self):
        # app mode: the Control folder is STRATA_INSTALL_DIR (an app update replaces it; on a machine-wide install it is not writable); the user's
        # settings live in the app's data folder (STRATA_SETTINGS_FILE)
        with tempfile.TemporaryDirectory() as control, tempfile.TemporaryDirectory() as data:
            settings = Path(data) / "settings.json"
            self.run_set_source("modelscope", STRATA_CONTROL_INSTALL="1", STRATA_INSTALL_DIR=control, STRATA_SETTINGS_FILE=str(settings), HOME=data, USERPROFILE=data)
            self.assertEqual(DS.saved(Path(data)), "modelscope")                              # beside settings.json
            self.assertEqual(sorted(p.name for p in Path(control).iterdir()), [])             # nothing in the Control folder (an update would have dropped it)
            self.assertFalse((ROOT / "download-source.json").exists())                        # nor in the Terminal's own folder
            with clean_env(STRATA_SETTINGS_FILE=str(settings)):
                self.assertEqual(setup.source_home(), Path(data))
                self.assertEqual(setup.source_setting(), ("modelscope", "the Download source setting"))
                # an update replaces the Control folder: the setting is still there
                import shutil
                shutil.rmtree(control)
                self.assertEqual(setup.source_setting()[0], "modelscope")

    @unittest.skipIf(sys.platform == "darwin", "a Mac runs setup_mac, which says '--set-source is not used on a Mac' (the Download source is for the Terminal and Docker on Windows and Linux)")
    def test_the_terminal_and_docker_keep_it_in_the_users_config_folder(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_set_source("huggingface", APPDATA=d, XDG_CONFIG_HOME=d, HOME=d, USERPROFILE=d)
            folder = Path(d) / ("Strata" if os.name == "nt" else "strata")                    # the folder of settings.json (setup.settings_path)
            self.assertEqual(DS.saved(folder), "huggingface")
            self.assertFalse((ROOT / "download-source.json").exists())
            self.run_set_source("auto", APPDATA=d, XDG_CONFIG_HOME=d, HOME=d, USERPROFILE=d)
            self.assertEqual(DS.saved(folder), "auto")


class Choose(unittest.TestCase):
    def test_modelscope_wins_only_when_clearly_faster(self):
        self.assertEqual(DS.choose(6 * MB, 104 * MB)[0], "modelscope")
        self.assertIn("ModelScope 104.0 MB/s vs Hugging Face 6.0 MB/s", DS.choose(6 * MB, 104 * MB)[1])
        self.assertEqual(DS.choose(100 * MB, 120 * MB)[0], "huggingface")                    # 1.2x: no clear gain, Hugging Face stays the default
        self.assertEqual(DS.choose(100 * MB, 150 * MB)[0], "modelscope")                     # 1.5x
        self.assertEqual(DS.choose(100 * MB, 5 * MB)[0], "huggingface")

    def test_a_source_that_did_not_answer_loses(self):
        c, why = DS.choose(None, 40 * MB)
        self.assertEqual(c, "modelscope")
        self.assertIn("Hugging Face did not answer", why)
        c, why = DS.choose(30 * MB, None)
        self.assertEqual(c, "huggingface")
        self.assertIn("ModelScope did not answer", why)
        c, why = DS.choose(None, None)
        self.assertEqual(c, "huggingface")
        self.assertIn("neither", why)
        self.assertEqual(DS.choose(10_000, 40 * MB)[0], "modelscope")                         # 10 KB/s is not an answer


class Measure(unittest.TestCase):
    def test_a_tokenizer_probe_stays_inside_the_file(self):
        with base.Server(data=b"x" * 1024) as server:
            DS.measure(server.url, len(server.data), setup._urlopen)
            self.assertEqual(server.gets, [(0, 1023)])

    def test_a_fast_and_a_slow_server_are_told_apart(self):
        fast_faults = None
        slow_faults = lambda path, start, end, nth: ("slow", 0.05) if end - start > 1 else None        # 16 KiB per 50 ms: ~330 KB/s a connection
        with base.Server(delay=0.0, faults=fast_faults) as fast, base.Server(delay=0.0, faults=slow_faults) as slow:
            kw = dict(conns=4, per=96 << 10, cap=4.0)
            size = len(base.DATA)
            r_fast = DS.measure(fast.url, size, setup._urlopen, **kw)
            r_slow = DS.measure(slow.url, size, setup._urlopen, **kw)
        self.assertIsNotNone(r_fast)
        self.assertIsNotNone(r_slow)
        self.assertGreater(r_fast, 3 * r_slow)
        self.assertEqual(DS.choose(r_slow, r_fast)[0], "modelscope")                        # (the fast one stands in for ModelScope here)

    def test_the_wait_for_the_first_byte_is_latency_not_speed(self):
        import threading

        # Each reading thread has its own virtual clock that the answers advance: no real sleep, so the pace does not depend on how fast the machine wakes a sleeping
        # thread (a Mac runner took ~70 ms for the 20 ms sleeps and measured 7 MB/s instead of 26).
        vt = {}
        clock = lambda: vt.get(threading.get_ident(), 0.0)      # noqa: E731

        class Answer:
            status = 206

            def __init__(self, ttfb, blocks):
                self.ttfb, self.blocks = ttfb, list(blocks)

            def __enter__(self):
                vt[threading.get_ident()] = clock() + self.ttfb      # a TLS handshake / a cold range: the host answers late, then fast
                return self

            def __exit__(self, *e):
                return False

            def read(self, n):
                if not self.blocks:
                    return b""
                vt[threading.get_ident()] = clock() + 0.02            # 128 KiB per 20 ms = 6.5 MB/s a connection
                return self.blocks.pop(0)

        def opener_with(ttfb):
            return lambda req, timeout=None: Answer(ttfb, [b"x" * (128 << 10)] * 12)

        fast_start = DS.measure("http://h/x", None, opener_with(0.05), conns=4, per=1_572_864, cap=5.0, clock=clock)
        late_start = DS.measure("http://h/x", None, opener_with(1.5), conns=4, per=1_572_864, cap=5.0, clock=clock)
        self.assertGreater(fast_start, 15 * MB)                                              # 4 x 6.5 MB/s once going
        self.assertGreater(late_start, 15 * MB)                                              # the same pace although every answer came 1.5 s late
        self.assertLess(abs(late_start - fast_start) / fast_start, 0.5)

    def test_a_dead_server_gives_none_and_the_cap_ends_a_crawl(self):
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        self.assertIsNone(DS.measure(f"http://127.0.0.1:{port}/x", 1 << 20, setup._urlopen, cap=2.0, timeout=2.0))
        crawl = lambda path, start, end, nth: ("slow", 3.0) if end - start > 1 else None
        with base.Server(delay=0.0, faults=crawl) as srv:
            import time
            t = time.monotonic()
            rate = DS.measure(srv.url, len(base.DATA), setup._urlopen, conns=2, per=64 << 10, cap=1.0)
            self.assertLess(time.monotonic() - t, 3.5)                                       # stopped at the cap, not after the slow answer
        self.assertTrue(rate is None or rate < 100_000)


class Pick(unittest.TestCase):
    def test_the_choice_is_measured_once_and_said_with_its_reason(self):
        calls = []

        def fake(url, size, opener, **kw):
            calls.append(url)
            return 6 * MB if "huggingface" in url else 104 * MB

        said = []
        with clean_env(), fresh_choice(), mock.patch.object(DS, "measure", fake), mock.patch.object(setup, "ok", said.append):
            a = setup.qwen4_pick_source(f"{HF_HOST}/x/f", "https://www.modelscope.cn/models/x/f", 1 << 30)
            b = setup.qwen4_pick_source(f"{HF_HOST}/x/other", "https://www.modelscope.cn/models/x/other", 1 << 30)
        self.assertIs(a, b)
        self.assertEqual(len(calls), 2)                                                      # one measurement of each host for the whole run
        self.assertEqual(a["choice"], "modelscope")
        self.assertEqual(len(said), 1)
        self.assertIn("download source: ModelScope (ModelScope 104.0 MB/s vs Hugging Face 6.0 MB/s)", said[0])
        self.assertIn("--source", said[0])                                                   # and how to change it

    def test_hugging_face_is_kept_when_modelscope_is_not_clearly_faster(self):
        said = []
        with clean_env(), fresh_choice(), mock.patch.object(DS, "measure", lambda url, size, opener, **kw: 50 * MB), mock.patch.object(setup, "ok", said.append):
            pick = setup.qwen4_pick_source(f"{HF_HOST}/x/f", "https://www.modelscope.cn/models/x/f", 1 << 30)
        self.assertEqual(pick["choice"], "huggingface")
        self.assertIn("Hugging Face (Hugging Face 50.0 MB/s vs ModelScope 50.0 MB/s", said[0])


class Plan(unittest.TestCase):
    def urls(self, build="UD-Q4_K_XL"):
        with clean_env(), mock.patch.object(qwen4_family, "sources", lambda: []):
            return setup.qwen4_gguf_urls("shard1", build)

    def test_automatic_puts_the_faster_source_first_and_the_other_after_it(self):
        urls = self.urls()
        with clean_env(), fresh_choice(), mock.patch.object(DS, "measure", lambda url, size, opener, **kw: 6 * MB if "huggingface" in url else 104 * MB):
            order, mirrors, switch = setup.qwen4_auto_plan(urls, "shard1", "UD-Q4_K_XL", 24_719_106_144)
            s2_urls = setup.qwen4_gguf_urls("shard2", "UD-Q4_K_XL")
            s2_order, s2_mirrors, s2_switch = setup.qwen4_auto_plan(s2_urls, "shard2", "UD-Q4_K_XL", 11_520_258_240)
        self.assertTrue(order[0].startswith("https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/master/UD-Q4_K_XL/"), order)
        self.assertTrue(order[1].startswith("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/"), order)
        self.assertEqual(mirrors, ())                                                        # shard1 differs in blk.40 between HF 252c8a4e and ModelScope 0cf55b45: no cross-host .part stitching
        self.assertIsNone(switch)                                                            # the fast one is first: no switch toward the slow one
        self.assertEqual(set(s2_mirrors), set(s2_order))                                     # byte-identical PLE shard2 keeps cross-host .part continuation
        self.assertIsNone(s2_switch)

    def test_automatic_on_a_fast_hugging_face_keeps_it_and_may_switch_to_a_faster_modelscope(self):
        urls = self.urls()
        rates = {"huggingface": 50 * MB, "modelscope": 60 * MB}
        with clean_env(), fresh_choice(), mock.patch.object(DS, "measure", lambda url, size, opener, **kw: rates["huggingface" if "huggingface" in url else "modelscope"]):
            order, mirrors, switch = setup.qwen4_auto_plan(urls, "shard1", "UD-Q4_K_XL", 24_719_106_144)
            s2_urls = setup.qwen4_gguf_urls("shard2", "UD-Q4_K_XL")
            s2_order, s2_mirrors, s2_switch = setup.qwen4_auto_plan(s2_urls, "shard2", "UD-Q4_K_XL", 11_520_258_240)
        self.assertTrue(order[0].startswith("https://huggingface.co/"))
        self.assertIsNone(switch)                                                            # shard1: the hosts hold different bytes, a switch would start the file again
        self.assertTrue(s2_order[0].startswith("https://huggingface.co/"))
        self.assertEqual(s2_switch, 30 * MB)                                                 # half of what the other measured (byte-identical file: the .part goes on)

    def test_the_settings_other_than_automatic_measure_nothing(self):
        urls = self.urls()
        boom = mock.Mock(side_effect=AssertionError("no measurement outside Automatic"))
        with fresh_choice() as home, mock.patch.object(DS, "measure", boom):
            with clean_env(STRATA_SOURCE="huggingface"):
                self.assertEqual(setup.qwen4_auto_plan(urls, "shard1", "UD-Q4_K_XL", 1), (urls, (), None))
                self.assertTrue(all(u.startswith("https://huggingface.co/") for u in urls))     # and never a ModelScope address
            DS.save(home, "huggingface")
            with clean_env():
                self.assertEqual(setup.qwen4_auto_plan(urls, "shard1", "UD-Q4_K_XL", 1), (urls, (), None))
            with clean_env(STRATA_SOURCE="modelscope"):
                ms_first = setup.qwen4_gguf_urls("shard1", "UD-Q4_K_XL")
                self.assertTrue(ms_first[0].startswith("https://www.modelscope.cn/"))
                self.assertEqual(setup.qwen4_auto_plan(ms_first, "shard1", "UD-Q4_K_XL", 1), (ms_first, (), None))
            with clean_env(HF_ENDPOINT="https://hf-mirror.example"):
                DS.save(home, "auto")
                mirrored = setup.qwen4_gguf_urls("shard1", "UD-Q4_K_XL")
                self.assertEqual(setup.qwen4_auto_plan(mirrored, "shard1", "UD-Q4_K_XL", 1), (mirrored, (), None))   # a mirror chosen on purpose stays

    def test_the_draft_layer_follows_the_same_choice(self):
        hf = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{qwen4_family.HF_REVISION}/"
        ms = "https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master/"
        with clean_env(), fresh_choice(), mock.patch.object(DS, "measure", lambda url, size, opener, **kw: 5 * MB if "huggingface" in url else 80 * MB):
            self.assertEqual(setup.qwen4_mtp_repos(), [ms, hf])
        with clean_env(), fresh_choice(), mock.patch.object(DS, "measure", lambda url, size, opener, **kw: 90 * MB if "huggingface" in url else 80 * MB):
            self.assertEqual(setup.qwen4_mtp_repos(), [hf, ms])
        with clean_env(STRATA_SOURCE="huggingface"), fresh_choice():
            self.assertEqual(setup.qwen4_mtp_repos(), [hf])
        with clean_env(STRATA_SOURCE="modelscope"), fresh_choice():
            self.assertEqual(setup.qwen4_mtp_repos(), [ms, hf])


class StrataPacks(unittest.TestCase):
    name = "Qwen4-35B-A3B-Compact.strata"
    remote = "Qwen4-35B-A3B-Compact-v3.strata"
    repo = "strata-engine/Qwen4-35B-A3B-Strata"
    ms = f"https://mirror.example/models/{repo}/resolve/master"

    def setUp(self):
        cache = mock.patch.multiple(setup, _REPO_RATES={}, _REPO_SAID=set())
        cache.start()
        self.addCleanup(cache.stop)

    def test_saved_source_reaches_the_compact_download(self):
        # The app writes the choice beside STRATA_SETTINGS_FILE. Serve a tiny pinned pack locally, with HF unreachable.
        for setting in ("modelscope", "auto"):
            with self.subTest(setting=setting), tempfile.TemporaryDirectory() as d, base.Server() as server:
                root = Path(d)
                DS.save(root, setting)
                endpoint = server.url.rsplit("/", 1)[0]
                ms = f"{endpoint}/models/{self.repo}/resolve/master/{self.remote}"
                hf = f"{HF_HOST}/{self.repo}/resolve/main/{self.remote}"
                seen = []
                real_open = setup._open_net

                def open_net(req, **kw):
                    seen.append(req.full_url)
                    if req.full_url != ms:
                        raise setup.netpolicy.NetFailure(req.host, "no_answer", seconds=35)
                    return real_open(req, **kw)

                with clean_env(STRATA_SETTINGS_FILE=str(root / "settings.json"), MODELSCOPE_ENDPOINT=endpoint, STRATA_QWEN4_SOURCE=""), \
                        mock.patch.object(setup, "REPO_PROBE_MIN", 0), mock.patch.object(setup, "_open_net", open_net), \
                        mock.patch.object(DS, "measure", side_effect=[None, 20 * MB]) as measure, \
                        mock.patch.dict(qwen4_family.FILES, {self.name: base.pin_of(base.DATA)}):
                    dst = setup.qwen4_fetch(None, self.name, root, False)
                self.assertEqual(dst.read_bytes(), base.DATA)
                self.assertEqual(set(seen), {ms})
                self.assertEqual([call.args[0] for call in measure.call_args_list], [hf, ms] if setting == "auto" else [])

    def test_explicit_hf_and_private_source_do_not_probe(self):
        for env, base_url in [({"STRATA_SOURCE": "huggingface", "STRATA_QWEN4_SOURCE": ""}, f"{HF_HOST}/{self.repo}/resolve/main"),
                              ({"HF_ENDPOINT": "https://mirror.example", "STRATA_QWEN4_SOURCE": ""}, f"https://mirror.example/{self.repo}/resolve/main"),
                              ({"STRATA_QWEN4_SOURCE": "https://private.example/files"}, "https://private.example/files")]:
            with self.subTest(env=env), clean_env(**env), fresh_choice() as home, mock.patch.object(DS, "measure") as measure, \
                    mock.patch.object(setup, "download") as download, mock.patch.object(setup, "verify_sha256"):
                setup.qwen4_fetch(None, self.name, home, False)
                self.assertEqual(download.call_args.args[0], f"{base_url}/{self.remote}")
                measure.assert_not_called()

    def test_only_measure_after_the_private_source_fails(self):
        private = "https://private.example/files"
        with clean_env(STRATA_QWEN4_SOURCE=private, MODELSCOPE_ENDPOINT="https://mirror.example"), fresh_choice() as home, \
                mock.patch.object(DS, "measure", side_effect=[None, 20 * MB]) as measure, mock.patch.object(setup, "qwen4_verify"):
            def fetch(url, *args, **kw):
                if url.startswith(private):
                    measure.assert_not_called()
                    raise SystemExit(1)
                self.assertEqual(measure.call_count, 2)

            with mock.patch.object(setup, "download", side_effect=fetch) as download:
                setup.qwen4_fetch(None, self.name, home, False)
            self.assertEqual([c.args[0] for c in download.call_args_list], [f"{private}/{self.remote}", f"{self.ms}/{self.remote}"])

    def test_saved_modelscope_choice_keeps_the_pin_and_resume_urls_on_fallback(self):
        with tempfile.TemporaryDirectory() as d, clean_env(STRATA_SETTINGS_FILE=str(Path(d) / "settings.json"),
                MODELSCOPE_ENDPOINT="https://mirror.example", HF_ENDPOINT="https://hf.example/", STRATA_QWEN4_SOURCE=""), \
                mock.patch.object(DS, "measure") as measure, mock.patch.object(setup, "qwen4_verify"), \
                mock.patch.object(setup, "download", side_effect=[SystemExit(1), None]) as download:
            DS.save(Path(d), "modelscope")
            setup.qwen4_fetch(None, self.name, Path(d), False)
        measure.assert_not_called()
        urls = [f"{host}/{self.remote}" for host in (self.ms, f"https://hf.example/{self.repo}/resolve/main")]
        self.assertEqual([call.args[0] for call in download.call_args_list], urls)
        for call in download.call_args_list:
            self.assertCountEqual(call.kwargs["mirrors"], urls)
            self.assertEqual(call.kwargs["expect"], qwen4_family.FILES[self.name])

    def test_queued_pack_and_tokenizer_reuse_automatic_choice(self):
        from strata_control import download_files

        with clean_env(STRATA_QWEN4_SOURCE="", MODELSCOPE_ENDPOINT="https://mirror.example"), fresh_choice() as home, \
                mock.patch.object(DS, "measure", side_effect=[MB, 20 * MB]) as measure, \
                mock.patch.object(setup, "download") as download, mock.patch.object(setup, "qwen4_verify"):
            setup.qwen4_fetch(None, self.name, home, False)
            item = {"key": f"{qwen4_family.FAMILY}|Compact|model|{self.name}", "name": self.name}
            self.assertEqual(download_files.urls_for(setup, {}, item)[0], f"{self.ms}/{self.remote}")
            setup.qwen4_download("tokenizer.json", home / "tokenizer.json", subdir=qwen4_family.TOKENIZER_DIR)
            self.assertEqual(measure.call_count, 2)
            self.assertEqual([call.args[0] for call in download.call_args_list], [f"{self.ms}/{self.remote}", f"{self.ms}/tokenizer/tokenizer.json"])


class Fetch(unittest.TestCase):
    """qwen4_gguf_fetch with download() replaced: the order of the sources, the fallback on an error, the switch on a crawl."""

    def run_fetch(self, outcomes, rates=(6 * MB, 104 * MB), setting=None, role="shard1"):
        calls, warned = [], []
        it = iter(outcomes)

        def fake_download(url, dst, what=None, mirrors=(), expect=None, switch_below=None, also=(), also_note=None):
            calls.append((url.split("/")[2], mirrors, expect, switch_below, also))
            out = next(it)
            if isinstance(out, BaseException):
                raise out
            dst.write_bytes(b"x")

        with tempfile.TemporaryDirectory() as d, clean_env(**({"STRATA_SOURCE": setting} if setting else {})), fresh_choice(), \
                mock.patch.object(DS, "measure", lambda url, size, opener, **kw: rates[0] if "huggingface" in url else rates[1]), \
                mock.patch.object(setup, "download", fake_download), mock.patch.object(setup, "verify_sha256", lambda *a, **k: None), \
                mock.patch.object(setup, "warn", warned.append), mock.patch.object(qwen4_family, "sources", lambda: []):
            setup.qwen4_gguf_fetch(mock.Mock(gguf_dir=None), role, Path(d), False, "UD-Q4_K_XL")
        return calls, warned

    def test_modelscope_first_with_the_pin_and_both_addresses(self):
        calls, _ = self.run_fetch([None])
        self.assertEqual([c[0] for c in calls], ["www.modelscope.cn"])
        host, mirrors, expect, switch, also = calls[0]
        name, size, sha = qwen4_family.gguf_files("UD-Q4_K_XL")["shard1"]
        self.assertEqual(expect, (size, sha))                                                # the pin goes with the download: size before, SHA-256 after, whichever host
        self.assertEqual(mirrors, ())                                                        # shard1 does not stitch chunks across HF 252c8a4e and ModelScope 0cf55b45
        self.assertEqual(also, qwen4_family.gguf_earlier_shas("UD-Q4_K_XL", "shard1"))       # ModelScope's 85a51187 bytes pass verification cleanly
        s2_calls, _ = self.run_fetch([None], role="shard2")
        self.assertEqual(len(s2_calls[0][1]), 2)                                             # unchanged shard2 keeps 2-mirror chunk continuation
        self.assertEqual(s2_calls[0][4], ())

    def test_an_error_falls_back_to_the_other_source(self):
        calls, warned = self.run_fetch([SystemExit(1), None])
        self.assertEqual([c[0] for c in calls], ["www.modelscope.cn", "huggingface.co"])
        self.assertTrue(any("trying the next one (huggingface.co)" in w for w in warned), warned)

    def test_shard1_never_switches_host_midway(self):
        # Hugging Face measured 50, ModelScope 60: HF first; shard 1 differs between the hosts (blk.40), so no switch pace is given at all
        calls, _ = self.run_fetch([None], rates=(50 * MB, 60 * MB))
        self.assertEqual([c[0] for c in calls], ["huggingface.co"])
        self.assertIsNone(calls[0][3])
        self.assertEqual(calls[0][1], ())

    def test_a_crawl_switches_to_the_faster_other_source_and_says_so(self):
        # Hugging Face measured 50, ModelScope 60 at the start: HF first, and a switch below 30 MB/s (shard 2: the same bytes on both hosts)
        calls, warned = self.run_fetch([setup.SourceTooSlow(2 * MB), None], rates=(50 * MB, 60 * MB), role="shard2")
        self.assertEqual([c[0] for c in calls], ["huggingface.co", "www.modelscope.cn"])
        self.assertEqual(calls[0][3], 30 * MB)
        self.assertIsNone(calls[1][3])                                                       # one switch only
        self.assertTrue(any("gives only 2.0 MB/s now; continuing from www.modelscope.cn" in w for w in warned), warned)

    def test_both_failing_is_the_error_it_always_was(self):
        with self.assertRaises(SystemExit):
            self.run_fetch([SystemExit(1), SystemExit(1)])

    def test_hugging_face_by_choice_never_touches_modelscope_and_says_so(self):
        said = []
        with mock.patch.object(setup, "say", said.append):
            calls, _ = self.run_fetch([None], setting="huggingface")
        self.assertEqual([c[0] for c in calls], ["huggingface.co"])
        self.assertTrue(any("Download source: Hugging Face (your --source)" in s for s in said), said)

    def test_the_draft_layer_hands_over_to_the_next_source(self):
        hf = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{qwen4_family.HF_REVISION}/"
        ms = "https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master/"
        seen = []

        class R:
            def __init__(self, code):
                self.returncode = code

        def fake_run(cmd, **kw):
            if len(cmd) > 2 and cmd[2] == "fetch":
                seen.append(cmd[-1])
                return R(6 if cmd[-1] == ms else 0)                                           # ModelScope crawled (exit 6), Hugging Face delivers
            return R(0)

        warned = []
        with tempfile.TemporaryDirectory() as d, clean_env(), mock.patch.object(setup, "qwen4_mtp_repos", lambda probe=True: [ms, hf]), \
                mock.patch.object(setup, "run", fake_run), mock.patch.object(setup, "warn", warned.append), mock.patch.object(setup, "say", lambda *a: None):
            setup.qwen4_gguf_mtp_rt(Path(d))
        self.assertEqual(seen, [ms, hf])
        self.assertTrue(any("did not deliver the draft layer's tensors (exit 6); trying huggingface.co" in w for w in warned), warned)


class PinOnBothSources(unittest.TestCase):
    """download() with `expect`: the same SHA-256 pin whichever server answers; and a switch keeps what came."""

    @staticmethod
    def covered(srv):
        whole = (0, len(srv.data) - 1)
        return sorted({i for s, e in srv.gets if (s, e) not in ((0, 0), whole) for i in range(s // base.CHUNK, e // base.CHUNK + 1)})

    def pinned_run(self, srv, d, expect, **kw):
        out = io.StringIO()
        code = None
        with contextlib.redirect_stdout(out):
            try:
                setup.download(srv.url, Path(d) / base.NAME, "the model", expect=expect, **kw)
            except SystemExit as e:
                code = e.code if e.code is not None else 0
        return code, out.getvalue()

    def test_the_right_bytes_pass_on_either_source_and_wrong_ones_are_refused(self):
        good = base.pin_of(base.DATA)
        wrong = bytearray(base.DATA)
        wrong[1000] ^= 1
        with base.small_pieces(), base.Server() as hf, base.Server(data=bytes(wrong)) as ms:
            for srv, ok_ in ((hf, True), (ms, False)):
                with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "file_pin", lambda u: None):
                    code, out = self.pinned_run(srv, d, good)
                    if ok_:
                        self.assertIsNone(code, out)
                        self.assertEqual((Path(d) / base.NAME).read_bytes(), base.DATA)
                    else:
                        self.assertEqual(code, 1, out)                                       # the same pin refuses the copy that differs by one bit
                        self.assertFalse((Path(d) / base.NAME).exists())
                        self.assertTrue((Path(d) / (base.NAME + ".bad")).exists())            # kept for inspection, never used

    def test_a_size_that_is_not_the_pinned_one_stops_before_the_download(self):
        with base.small_pieces(), base.Server() as srv, tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "file_pin", lambda u: None):
            code, out = self.pinned_run(srv, d, (len(base.DATA) + 5, hashlib.sha256(base.DATA).hexdigest()))
            self.assertEqual(code, 1, out)
            self.assertEqual(srv.gets, [(0, 0)] if srv.gets else [])                          # at most the one-byte probe: no piece was fetched

    def test_a_crawling_source_hands_over_and_the_other_continues_the_same_file(self):
        slow = lambda path, start, end, nth: ("slow", 0.4) if end - start > 1 else None          # 16 KiB per 0.4 s: a crawl
        good = base.pin_of(base.DATA)
        mirrors = ("A", "B")
        with base.small_pieces(DL_RUN=4, SWITCH_AFTER_S=0.6, SWITCH_WINDOW_S=0.5, SWITCH_MIN_LEFT=1), base.Server(delay=0.0, faults=slow) as a, \
                base.Server(delay=0.0) as b, tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "file_pin", lambda u: None):
            mirrors = (a.url, b.url)
            dst = Path(d) / base.NAME
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(setup.SourceTooSlow) as cm:
                setup.download(a.url, dst, "the model", mirrors=mirrors, expect=good, switch_below=10 * MB)
            self.assertLess(cm.exception.pace, MB)
            self.assertTrue(dst.with_name(dst.name + ".part").exists())                          # what came is kept
            had = len(setup._load_pieces(dst.with_name(dst.name + ".part"), len(base.DATA)))
            code, out2 = self.pinned_run(b, d, good, mirrors=mirrors)
            self.assertIsNone(code, out2)
            self.assertEqual(dst.read_bytes(), base.DATA)                                       # byte-identical, SHA-256 checked
            asked = len(self.covered(b))
            self.assertLessEqual(asked, 41 - had)                                              # the second source read only what the first had not delivered
            self.assertGreaterEqual(had, 0)

    def test_without_mirrors_a_part_from_another_address_is_not_continued(self):
        slow = lambda path, start, end, nth: ("slow", 0.4) if end - start > 1 else None
        good = base.pin_of(base.DATA)
        with base.small_pieces(DL_RUN=4, SWITCH_AFTER_S=0.6, SWITCH_WINDOW_S=0.5, SWITCH_MIN_LEFT=1), base.Server(delay=0.0, faults=slow) as a, \
                base.Server(delay=0.0) as b, tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "file_pin", lambda u: None):
            dst = Path(d) / base.NAME
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(setup.SourceTooSlow):
                setup.download(a.url, dst, "the model", expect=good, switch_below=10 * MB)
            code, out = self.pinned_run(b, d, good)
            self.assertIsNone(code, out)
            self.assertEqual(self.covered(b), list(range(41)))                                    # no mirrors named: the old rule, the file starts over

    def test_earlier_revision_in_also_passes_without_repair_while_corrupt_fails(self):
        good = base.pin_of(base.DATA)
        earlier = bytearray(base.DATA)
        earlier[-17] ^= 0x55
        earlier_bytes = bytes(earlier)
        earlier_sha = hashlib.sha256(earlier_bytes).hexdigest()
        corrupt = bytearray(base.DATA)
        corrupt[1000] ^= 1
        with base.small_pieces(), base.Server(data=earlier_bytes) as ms, base.Server(data=bytes(corrupt)) as bad:
            with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "file_pin", lambda u: None):
                code, out = self.pinned_run(ms, d, good, also=(earlier_sha,), also_note="  earlier Unsloth revision accepted")
                self.assertIsNone(code, out)
                self.assertEqual((Path(d) / base.NAME).read_bytes(), earlier_bytes)
                self.assertIn("earlier Unsloth revision accepted", out)
                self.assertNotIn("Some parts of", out)                                            # valid earlier revision never triggers repair
            with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "file_pin", lambda u: None):
                code, out = self.pinned_run(bad, d, good, also=(earlier_sha,), also_note="  earlier Unsloth revision accepted")
                self.assertEqual(code, 1, out)
                self.assertFalse((Path(d) / base.NAME).exists())
                self.assertTrue((Path(d) / (base.NAME + ".bad")).exists())


if __name__ == "__main__":
    unittest.main()
