"""Tests for the draft layer's download (DL-SPEED 2026-12-04, #7918 and #7909): the progress line moves while a slow range is still coming, a fetch
that crawls or stalls says so and ends with the draft layer off (it is optional), the Qwen4 tensors are pinned and checked whichever source they
come from, and --source modelscope / HF_ENDPOINT reach the Qwen4 files and tensors.

    python -m unittest tools.test_mtp_fetch_slow
"""
from __future__ import annotations

import http.server
import io
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import mtp_fetch  # noqa: E402
import setup  # noqa: E402
from strata_control import qwen4_family  # noqa: E402

HF4 = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{mtp_fetch.QWEN4_REVISION}/"
MS4 = "https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master/"


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def progress(total=1_717_249_536, done=0, clock=None):
    return mtp_fetch.Progress(total, done, out=io.StringIO(), clock=clock or Clock())


class Pins(unittest.TestCase):
    def test_the_qwen4_tensors_are_pinned_on_every_source(self):
        for repo in (HF4, MS4, "https://hf-mirror.example/Qwen/Qwen4-35B-A3B/resolve/%s/" % mtp_fetch.QWEN4_REVISION):
            with mock.patch.object(mtp_fetch, "REPO", repo):
                self.assertEqual(mtp_fetch.pins(), mtp_fetch.SHA256_QWEN4, repo)
                self.assertTrue(mtp_fetch.pinned())
        self.assertEqual(len(mtp_fetch.SHA256_QWEN4), 31)
        self.assertTrue(all(len(v) == 64 and set(v) <= set("0123456789abcdef") for v in mtp_fetch.SHA256_QWEN4.values()))

    def test_the_pins_are_the_1207_weights_and_modelscope_serves_those(self):
        # Qwen replaced the draft layer on 2026-12-07 (revision e45bb952).  ModelScope already served the new files, so the 849378c8 pins refused every tensor there.
        self.assertEqual(mtp_fetch.QWEN4_REVISION, "e45bb9529f2e6c3f4c2c91984926a3e1619f296d")
        old = {"mtp.fc_embedding.weight": "70f96a0336b4c0cece6023eeb0a07f769a4d4f58cfb9382ec7e9b540067c3d6d",
               "mtp.layers.0.mlp.experts.down_proj": "772978567a3673a27bbd0194b16c4284cfa5d0bce07a96e8b19858bd435ce587"}
        new = {"mtp.fc_embedding.weight": "568a654732d80f4de43c0b8bc6de7e09172f204edf6be9b818f9e073914db036",
               "mtp.layers.0.mlp.experts.down_proj": "e58f7a94610a185b546bb14b39f7a49b581ee741c79b1431741497f68fecf5b2"}
        with mock.patch.object(mtp_fetch, "REPO", MS4):
            for name in old:
                self.assertEqual(mtp_fetch.pins()[name], new[name])                  # what ModelScope's copy hashes to now
                self.assertNotEqual(mtp_fetch.pins()[name], old[name])
        for v in old.values():
            self.assertNotIn(v, mtp_fetch.SHA256_QWEN4.values())                     # none of the 31 earlier hashes is accepted any more

    def test_another_revision_of_qwen4_is_not_pinned(self):
        with mock.patch.object(mtp_fetch, "REPO", "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"):
            self.assertEqual(mtp_fetch.pins(), {})
            self.assertFalse(mtp_fetch.pinned())

    def test_flash_next_keeps_its_own_table(self):
        with mock.patch.object(mtp_fetch, "REPO", mtp_fetch.PINNED):
            self.assertIs(mtp_fetch.pins(), mtp_fetch.SHA256)

    def test_the_pinned_revision_is_the_one_setup_installs(self):
        self.assertEqual(mtp_fetch.QWEN4_REVISION, qwen4_family.HF_REVISION)
        self.assertEqual(mtp_fetch.QWEN4_REPO, qwen4_family.MTP_REPO)

    def test_verify_checks_the_qwen4_tensors_against_the_pins(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d, mock.patch.object(mtp_fetch, "REPO", HF4):
            (Path(d) / "tensors").mkdir()
            self.assertEqual(len(mtp_fetch.verify(d)), 31)                     # nothing there: every tensor is missing
            name = "mtp.fc_embedding.weight"
            (Path(d) / "tensors" / (name + ".bin")).write_bytes(b"not the tensor")
            self.assertIn(name, mtp_fetch.verify(d))                           # there, but wrong bytes


class Chunks(unittest.TestCase):
    def test_a_connection_gets_about_one_range(self):
        mib = 1 << 20
        self.assertEqual(mtp_fetch.pick_chunk(1024 * mib, 16), 64 * mib)       # the 1 GiB tensor of Qwen4
        self.assertEqual(mtp_fetch.pick_chunk(512 * mib, 16), 32 * mib)
        self.assertEqual(mtp_fetch.pick_chunk(4096 * mib, 16), 256 * mib)      # at most 256 MiB
        self.assertEqual(mtp_fetch.pick_chunk(16 * mib, 16), 16 * mib)         # at least 16 MiB
        self.assertEqual(mtp_fetch.pick_chunk(1024 * mib, 1), 64 * mib)        # one connection: as before


class Verdict(unittest.TestCase):
    def test_a_healthy_fetch_is_left_alone(self):
        c = Clock()
        p = progress(clock=c)
        for _ in range(200):                                                   # 100 MB/s for 200 s
            c.t += 1.0
            p.add(100_000_000)
        self.assertIsNone(mtp_fetch.verdict(p, "huggingface.co", 30.0))

    def test_a_crawl_is_given_up_after_the_window_not_before(self):
        c = Clock()
        p = progress(clock=c)
        for s in range(1, 400):                                                # 40 KB/s
            c.t += 1.0
            p.add(40_000)
            v = mtp_fetch.verdict(p, "huggingface.co", 30.0)
            if s < mtp_fetch.WINDOW_S:
                self.assertIsNone(v, s)                                        # judged only after the window (a slow start is not a verdict)
            else:
                break
        self.assertEqual(v[0], "giveup")
        self.assertIn("0.04 MB/s", v[1])
        self.assertIn("huggingface.co", v[1])
        self.assertIn("hours", v[1])

    def test_a_slow_but_finishing_download_is_waited_for(self):
        c = Clock()
        p = progress(total=1_000_000_000, clock=c)
        for _ in range(200):                                                   # 2 MB/s: 500 s for the whole 1 GB
            c.t += 1.0
            p.add(2_000_000)
        self.assertIsNone(mtp_fetch.verdict(p, "huggingface.co", 30.0))

    def test_no_byte_for_30_s_says_so_and_for_5_minutes_gives_up(self):
        c = Clock()
        p = progress(clock=c)
        p.add(1000)
        c.t += 35
        self.assertEqual(mtp_fetch.verdict(p, "huggingface.co", 30.0)[0], "stall")
        self.assertIn("no data for 35 s", mtp_fetch.verdict(p, "huggingface.co", 30.0)[1])
        c.t += 270
        self.assertEqual(mtp_fetch.verdict(p, "huggingface.co", 30.0)[0], "giveup")

    def test_zero_minutes_never_gives_up(self):
        c = Clock()
        p = progress(clock=c)
        c.t += 2000
        self.assertEqual(mtp_fetch.verdict(p, "huggingface.co", 0.0)[0], "stall")        # says so, keeps trying

    def test_the_limit_can_be_set_by_the_environment(self):
        with mock.patch.dict(os.environ, {"STRATA_MTP_MAX_MIN": "90"}):
            self.assertEqual(mtp_fetch.max_minutes(), 90.0)
        with mock.patch.dict(os.environ, {"STRATA_MTP_MAX_MIN": "x"}):
            self.assertEqual(mtp_fetch.max_minutes(), mtp_fetch.MAX_MINUTES)


class WatchdogEnds(unittest.TestCase):
    def test_giving_up_says_why_and_exits_with_the_slow_code(self):
        c = Clock()
        p = progress(clock=c)
        for _ in range(200):
            c.t += 1.0
            p.add(40_000)
        out, codes = io.StringIO(), []
        w = mtp_fetch.Watchdog(p, "huggingface.co", out=out, exit_fn=codes.append)
        with mock.patch.dict(os.environ, {"STRATA_MTP_MAX_MIN": "30"}):
            w.check()
        self.assertEqual(codes, [mtp_fetch.SLOW])
        text = out.getvalue()
        self.assertIn("draft layer (MTP) is skipped for now", text)
        self.assertIn("works without it", text)
        self.assertIn("--source modelscope", text)

    def test_a_stall_is_said_once_a_minute(self):
        c = Clock()
        p = progress(clock=c)
        p.add(1)
        c.t += 40
        out = io.StringIO()
        w = mtp_fetch.Watchdog(p, "huggingface.co", out=out, exit_fn=lambda code: self.fail("must not exit"))
        with mock.patch.dict(os.environ, {"STRATA_MTP_MAX_MIN": "30"}):
            w.check()
            w.check()
            self.assertEqual(out.getvalue().count("stalled"), 1)
            c.t += 61
            p.last_byte = c.t - 40
            w.check()
        self.assertEqual(out.getvalue().count("stalled"), 2)


class SlowRange(unittest.TestCase):
    def test_the_progress_moves_while_a_range_is_still_coming(self):
        release = threading.Event()
        body = bytes(range(256)) * 4096                                        # 1 MiB

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                n = len(body)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes 0-{n - 1}/{n}")
                self.send_header("Content-Length", str(n))
                self.end_headers()
                self.wfile.write(body[:n // 2])
                self.wfile.flush()
                release.wait(20)                                               # the rest is held back (a throttled connection)
                self.wfile.write(body[n // 2:])

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        p = mtp_fetch.Progress(len(body), 0, out=io.StringIO())
        got = []
        t = threading.Thread(target=lambda: got.append(mtp_fetch.get(f"http://127.0.0.1:{srv.server_address[1]}/x", 0, len(body) - 1)), daemon=True)
        try:
            with mock.patch.object(mtp_fetch, "_PROGRESS", [p]):
                t.start()
                end = time.monotonic() + 10
                while p.done < len(body) // 2 and time.monotonic() < end:
                    time.sleep(0.02)
                self.assertTrue(t.is_alive(), "the range must still be in flight")
                self.assertGreaterEqual(p.done, len(body) // 2)               # half of it is shown although the range is not done
                release.set()
                t.join(10)
            self.assertEqual(got, [body])
            self.assertEqual(p.done, len(body))                               # and nothing is counted twice
        finally:
            release.set()
            srv.shutdown()
            srv.server_close()

    def test_a_failed_try_takes_its_bytes_back(self):
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = b"x" * 1000
                self.send_response(206)
                self.send_header("Content-Range", "bytes 0-1999/2000")
                self.send_header("Content-Length", "2000")
                self.end_headers()
                self.wfile.write(body)                                         # half, then the connection closes
                self.wfile.flush()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        p = mtp_fetch.Progress(2000, 0, out=io.StringIO())
        try:
            with mock.patch.object(mtp_fetch, "_PROGRESS", [p]), mock.patch.object(mtp_fetch.time, "sleep", lambda s: None):
                with self.assertRaises(Exception):
                    mtp_fetch.get(f"http://127.0.0.1:{srv.server_address[1]}/x", 0, 1999, retries=2)
            self.assertEqual(p.done, 0)                                       # what a failed try brought is not left in the figure
        finally:
            srv.shutdown()
            srv.server_close()


class Sources(unittest.TestCase):
    def test_the_draft_layer_follows_the_source(self):
        env = {k: v for k, v in os.environ.items() if k not in ("STRATA_SOURCE", "HF_ENDPOINT", "MODELSCOPE_ENDPOINT")}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(setup.qwen4_mtp_repo(), HF4)
        with mock.patch.dict(os.environ, {**env, "STRATA_SOURCE": "modelscope"}, clear=True):
            self.assertEqual(setup.qwen4_mtp_repo(), MS4)
        with mock.patch.dict(os.environ, {**env, "STRATA_SOURCE": "modelscope", "MODELSCOPE_ENDPOINT": "https://ms.example"}, clear=True):
            self.assertEqual(setup.qwen4_mtp_repo(), "https://ms.example/models/Qwen/Qwen4-35B-A3B/resolve/master/")
        with mock.patch.dict(os.environ, {**env, "HF_ENDPOINT": "https://hf-mirror.example/"}, clear=True):
            self.assertEqual(setup.qwen4_mtp_repo(), f"https://hf-mirror.example/Qwen/Qwen4-35B-A3B/resolve/{qwen4_family.HF_REVISION}/")

    def test_the_gguf_files_follow_the_source_too(self):
        env = {k: v for k, v in os.environ.items() if k not in ("STRATA_SOURCE", "HF_ENDPOINT", "MODELSCOPE_ENDPOINT")}
        with mock.patch.dict(os.environ, {**env, "STRATA_SOURCE": "modelscope"}, clear=True), \
                mock.patch.object(qwen4_family, "sources", lambda: []):
            urls = setup.qwen4_gguf_urls("shard1", "UD-Q4_K_XL")
        self.assertEqual(len(urls), 2)
        ms_rev = setup.MS_REVISIONS[qwen4_family.GGUF_REPO]
        self.assertTrue(urls[0].startswith(f"https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/{ms_rev}/UD-Q4_K_XL/"), urls)
        self.assertTrue(urls[1].startswith("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/"), urls)         # Hugging Face stays as the fallback

    def test_a_slow_fetch_leaves_the_build_without_mtp_and_does_not_stop_the_install(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            calls = []

            class R:
                returncode = mtp_fetch.SLOW

            def fake_run(cmd, **kw):
                calls.append(Path(cmd[1]).name)
                return R()

            warned = []
            with mock.patch.object(setup, "run", fake_run), mock.patch.object(setup, "warn", warned.append), mock.patch.object(setup, "say", lambda *a: None), \
                    mock.patch.object(setup, "qwen4_mtp_repos", lambda probe=True: [HF4]):
                self.assertIsNone(setup.qwen4_gguf_mtp_rt(folder))
            self.assertEqual(calls, ["mtp_fetch.py"])                                 # nothing after it (pack, runtime): MTP is off for this build
            self.assertTrue(any("too slow" in w for w in warned), warned)


if __name__ == "__main__":
    unittest.main()
