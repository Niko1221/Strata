"""Resilience & regression test suite for GitHub #12098 and companion download/update issues
(#12131, #8265, #10170, #8434, #11924, #11548, #8039, #10096, #8931, #9490, #11589).

Covers:
1. Tail endgame crawling & hedging with only 1 and 2 remaining connections (local mock HTTP servers).
2. Per-host AdaptiveConcurrency backoff on 429/503/timeout/reset/crawl and ramp-up on clean fast chunks.
3. Tail mirror/source switching with < 256 MiB remaining (SWITCH_MIN_LEFT = 0).
4. Bounded retry deadline + mirror failover in transfer.py, feed.py, updater.py & update_cmd.py with
   Ed25519 signature + SHA-256 integrity checks preserved and HTML challenge responses rejected.
5. Issue #12131 resume disk-space accounting (3/5 shards + partial .part on disk -> remaining bytes only)
   plus stale .part cleanup & completed-file recognition (#8931/#10096/#9490).
6. HF_ENDPOINT / hf-mirror / modelscope routing & automatic failover across all 9 families + redirect
   guard + proxy CONNECT tunnel isolation.
"""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import download_source as DS  # noqa: E402
import setup  # noqa: E402
import test_setup_download as base  # noqa: E402
from strata_cli import update_cmd  # noqa: E402
from strata_cli.launch import catalog as launch_catalog, modelstate  # noqa: E402
from strata_control import (  # noqa: E402
    dsv41_family,
    feed as feedmod,
    glimmer_family,
    hy4_family,
    hy4_gguf,
    inkling_family,
    ling32_family,
    nemochonk_family,
    netpolicy,
    qwen4_family,
    signing,
    transfer,
    updater,
)
from tests.terminal import update_fixture as fx  # noqa: E402

CHUNK = base.CHUNK
MB = 1_000_000


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _SimpleHTTP(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _start_server(handler_fn):
    class H(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            handler_fn(self, "HEAD")

        def do_GET(self):
            handler_fn(self, "GET")

        def log_message(self, *a):
            pass

    srv = _SimpleHTTP(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


# ---------------------------------------------------------------------------
# 1. Tail Endgame Crawling & Hedging (1 and 2 remaining connections)
# ---------------------------------------------------------------------------
class TestTailEndgameCrawlingAndHedging(unittest.TestCase):
    def test_crawling_triggers_with_1_and_2_remaining_connections_and_subfloor_trickle(self):
        now = [100.0]
        st = setup._Pieces(CHUNK * 16, set(range(14)), conns=8, clock=lambda: now[0])
        # Simulate file history from earlier completed chunks (~5 MB/s)
        for _ in range(5):
            st.record_piece_speed(5_000_000.0)

        # Case A: ONLY 1 active connection left in the 99% tail (0 other active peers)
        rd1 = st.attach([15])
        rd1.worker = 101
        rd1.rate = 20_000.0  # 20 KB/s trickler
        st.rates[101] = (20_000.0, now[0])
        with mock.patch.object(setup, "CRAWL_MIN_MEDIAN_BPS", 256 << 10):
            self.assertTrue(st.crawling(rd1), "1-connection tail crawler MUST be detected via file history/EWMA")
            rd1.rate = 4_000_000.0
            self.assertFalse(st.crawling(rd1), "healthy 1-connection tail must NOT be cut")

        # Case B: ONLY 2 active connections left (1 other active peer)
        rd2 = st.attach([14])
        rd2.worker = 202
        rd2.rate = 30_000.0
        st.rates[101] = (5_000_000.0, now[0])
        st.rates[202] = (30_000.0, now[0])
        with mock.patch.object(setup, "CRAWL_MIN_MEDIAN_BPS", 256 << 10):
            self.assertTrue(st.crawling(rd2), "2-connection tail crawler MUST be detected")

        # Case C: Sub-floor trickle (< 64 KiB/s when median >= 512 KiB/s, even if > median/10)
        st2 = setup._Pieces(CHUNK * 16, set(range(15)), conns=8, clock=lambda: now[0])
        for _ in range(4):
            st2.record_piece_speed(600 << 10)  # 600 KiB/s (>= 512 KiB/s); median/10 = 60 KiB/s < 64 KiB/s floor
        rd3 = st2.attach([15])
        rd3.worker = 303
        rd3.rate = 62 << 10  # 62 KiB/s > 60 KiB/s, but below 64 KiB/s sub-floor trickle threshold
        with mock.patch.object(setup, "CRAWL_MIN_MEDIAN_BPS", 256 << 10):
            self.assertTrue(st2.crawling(rd3), "sub-floor trickler below 64 KiB/s must trip when median >= 512 KiB/s")

    def test_hedge_pick_uses_effective_speed_and_scans_all_slow_readers(self):
        now = [100.0]
        with mock.patch.object(setup, "DL_CHUNK", CHUNK):
            st = setup._Pieces(CHUNK * 10, set(), conns=4, clock=lambda: now[0])
            # Reader A ran fast earlier (10*CHUNK lifetime), then stalled in its recent window
            rd_a = st.attach([6])
            rd_a.got = CHUNK * 10
            rd_a.win_t = 100.0
            rd_a.win_got = CHUNK * 10
            rd_a.rate = 500_000.0
            # Reader B is also slow on piece 7
            rd_b = st.attach([7])
            rd_b.got = 0
            now[0] = 105.0  # 5s elapsed with 0 recent bytes on both -> effective_speed == 0.0
            self.assertEqual(rd_a.effective_speed(now[0]), 0.0)
            p1 = st.hedge_pick(min_wait=3.0)
            p2 = st.hedge_pick(min_wait=3.0)
            self.assertEqual({p1, p2}, {6, 7}, "both slow tail readers must be hedged even if one is cooling down")

    def test_tail_1_remaining_piece_throttled_socket_hedged_fast(self):
        """Resume with ONLY 1 full piece remaining (97.6%): 1st socket is throttled, idle tail worker hedges & wins quickly."""
        n_pieces = -(-len(base.DATA) // CHUNK)
        target_idx = n_pieces - 2  # full 64 KiB piece (4 x 16 KiB writes under Server's slow fault)
        target_start = target_idx * CHUNK
        target_end = min((target_idx + 1) * CHUNK, len(base.DATA))

        def faults(path, start, end, nth):
            if start >= target_start and start < target_end and end > start and nth == 1:
                return ("slow", 0.75)  # 1st attempt throttled (~3.0s alone)
            return None

        with base.small_pieces(HEDGE_MIN_WAIT_S=0.25, HEDGE_POLL_S=0.05, CRAWL_WINDOW_S=0.4, CRAWL_MIN_MEDIAN_BPS=1000), \
                base.Server(delay=0.0, faults=faults) as srv, tempfile.TemporaryDirectory() as d:
            part = Path(d) / (base.NAME + ".part")
            # Pre-populate 40/41 pieces on disk (only target_idx remains)
            buf = bytearray(base.DATA)
            buf[target_start:target_end] = b"\x00" * (target_end - target_start)
            part.write_bytes(bytes(buf))
            done_set = {i for i in range(n_pieces) if i != target_idx}
            setup._save_pieces(part, len(base.DATA), done_set)
            t0 = time.monotonic()
            code, out = base.run(srv, d)
            elapsed = time.monotonic() - t0
            self.assertIsNone(code, out)
            self.assertEqual((Path(d) / base.NAME).read_bytes(), base.DATA)
            self.assertLess(elapsed, 2.2, f"1-piece tail should be hedged/replaced quickly, took {elapsed:.2f}s")
            # Verify piece target_idx was raced by a 2nd request
            raced_reqs = [s for s, e in srv.gets if target_start <= s < target_end and e > s]
            self.assertGreaterEqual(len(raced_reqs), 2, f"expected hedge/replacement on last piece, got {srv.gets}")

    def test_tail_2_remaining_pieces_throttled_socket_replaced_fast(self):
        """Resume with ONLY 2 pieces remaining: one socket crawls, idle workers hedge/replace cleanly with exact SHA-256."""
        n_pieces = -(-len(base.DATA) // CHUNK)
        p_a, p_b = n_pieces - 2, n_pieces - 1

        def faults(path, start, end, nth):
            if start == p_a * CHUNK and end > start and nth == 1:
                return ("slow", 0.8)
            return None

        with base.small_pieces(HEDGE_MIN_WAIT_S=0.25, HEDGE_POLL_S=0.05, CRAWL_WINDOW_S=0.4, CRAWL_MIN_MEDIAN_BPS=1000), \
                base.Server(delay=0.0, faults=faults) as srv, tempfile.TemporaryDirectory() as d:
            part = Path(d) / (base.NAME + ".part")
            part.write_bytes(base.DATA[:p_a * CHUNK])
            setup._save_pieces(part, len(base.DATA), set(range(p_a)))
            t0 = time.monotonic()
            code, out = base.run(srv, d)
            elapsed = time.monotonic() - t0
            self.assertIsNone(code, out)
            self.assertEqual((Path(d) / base.NAME).read_bytes(), base.DATA)
            self.assertLess(elapsed, 2.8, f"2-piece tail should finish fast via hedging/replacement, took {elapsed:.2f}s")


# ---------------------------------------------------------------------------
# 2. Adaptive Per-Host Concurrency Backoff & Ramp-Up
# ---------------------------------------------------------------------------
class TestAdaptiveConcurrency(unittest.TestCase):
    def test_initial_concurrency_per_host_and_explicit_override(self):
        cn = setup.AdaptiveConcurrency("https://www.modelscope.cn/models/a/b/resolve/master/x.gguf", 16)
        self.assertEqual(cn.target, 6)
        hm = setup.AdaptiveConcurrency("https://hf-mirror.com/a/b/resolve/main/x.gguf", 16)
        self.assertEqual(hm.target, 6)
        hf = setup.AdaptiveConcurrency("https://huggingface.co/a/b/resolve/main/x.gguf", 16)
        self.assertEqual(hf.target, 8)
        gh = setup.AdaptiveConcurrency("https://github.com/Niko1221/Strata/releases/latest/download/e.zip", 16)
        self.assertEqual(gh.target, 8)
        # Explicit STRATA_DL_CONNECTIONS override keeps fixed concurrency
        exp = setup.AdaptiveConcurrency("https://www.modelscope.cn/models/a/b/resolve/master/x.gguf", 12, explicit=True)
        self.assertEqual(exp.target, 12)
        exp.on_error("http-429", 10.0)
        self.assertEqual(exp.target, 12)

    def test_backoff_on_429_503_timeout_and_ramp_up_on_clean_chunks(self):
        now = [100.0]
        ctrl = setup.AdaptiveConcurrency(
            "https://huggingface.co/repo/f.gguf", 16, clock=lambda: now[0], cooldown_s=20.0, ramp_chunks=2
        )
        self.assertEqual(ctrl.target, 8)
        # Backoff on HTTP 429 -> 4
        self.assertEqual(ctrl.on_error("http-429"), 4)
        # Backoff on HTTP 503 -> 2 (floor)
        self.assertEqual(ctrl.on_error("http-503"), 2)
        # Additional timeout stays at floor 2
        self.assertEqual(ctrl.on_error("TimeoutError"), 2)
        # Clean chunks during cooldown do NOT ramp up
        now[0] += 5.0
        ctrl.on_chunk_ok(20_000_000.0)
        ctrl.on_chunk_ok(20_000_000.0)
        self.assertEqual(ctrl.target, 2)
        # Past cooldown: clean chunks with throughput gain ramp +2 -> 4 -> 6 -> ... -> 16
        now[0] += 25.0
        ctrl.on_chunk_ok(20_000_000.0)
        ctrl.on_chunk_ok(20_000_000.0)
        self.assertEqual(ctrl.target, 4)
        ctrl.on_chunk_ok(22_000_000.0)
        ctrl.on_chunk_ok(22_000_000.0)
        self.assertEqual(ctrl.target, 6)
        # Plateau / severe per-chunk degradation does NOT ramp further
        ctrl.on_chunk_ok(5_000_000.0)
        ctrl.on_chunk_ok(5_000_000.0)
        self.assertEqual(ctrl.target, 6)

    def test_parallel_download_recovers_from_429_burst(self):
        hits = {"n": 0}

        def faults(path, start, end, nth):
            if end - start > 1 and nth == 1 and start in (2 * CHUNK, 6 * CHUNK):
                hits["n"] += 1
                return ("status", 429)
            return None

        with base.small_pieces(DL_CONNECTIONS=4, DL_RUN=2), base.Server(delay=0.0, faults=faults) as srv, \
                tempfile.TemporaryDirectory() as d:
            code, out = base.run(srv, d)
            self.assertIsNone(code, out)
            self.assertEqual((Path(d) / base.NAME).read_bytes(), base.DATA)
            self.assertGreaterEqual(hits["n"], 2)


# ---------------------------------------------------------------------------
# 3. Tail Source Switching with < 256 MiB Remaining
# ---------------------------------------------------------------------------
class TestTailSourceSwitchUnder256MiB(unittest.TestCase):
    def test_switch_min_left_allows_tail_mirror_switch_below_256mib(self):
        self.assertEqual(setup.SWITCH_MIN_LEFT, 0)
        n_pieces = -(-len(base.DATA) // CHUNK)
        tail_from = n_pieces - 4  # ~204 KiB (< 256 MiB!) remaining
        slow = lambda path, start, end, nth: ("slow", 0.5) if end - start > 1 else None
        good = base.pin_of(base.DATA)
        with base.small_pieces(DL_RUN=1, SWITCH_AFTER_S=0.5, SWITCH_WINDOW_S=0.4), \
                base.Server(delay=0.0, faults=slow) as a, base.Server(delay=0.0) as b, \
                tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "file_pin", lambda u: None):
            dst = Path(d) / base.NAME
            part = dst.with_name(dst.name + ".part")
            part.write_bytes(base.DATA[:tail_from * CHUNK])
            setup._save_pieces(part, len(base.DATA), set(range(tail_from)))
            mirrors = (a.url, b.url)
            setup._claim_part(part, a.url, None, mirrors)
            # Server A stalls in the 99% tail (< 256 MiB remaining) -> SourceTooSlow MUST fire!
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(setup.SourceTooSlow):
                setup.download(a.url, dst, "the model", mirrors=mirrors, expect=good, switch_below=10 * MB)
            # Server B seamlessly finishes ONLY the remaining tail pieces
            with contextlib.redirect_stdout(io.StringIO()):
                setup.download(b.url, dst, "the model", mirrors=mirrors, expect=good)
            self.assertEqual(dst.read_bytes(), base.DATA)
            fetched_from_b = sorted({s // CHUNK for s, e in b.gets if (s, e) != (0, 0)})
            self.assertTrue(all(i >= tail_from for i in fetched_from_b), fetched_from_b)


# ---------------------------------------------------------------------------
# 4. Update Mirror Persistence, Failover, Bounded Retries & Integrity Checks
# ---------------------------------------------------------------------------
class TestUpdateMirrorFailoverAndIntegrity(unittest.TestCase):
    def test_download_source_persists_update_mirror_settings_and_rewrites_urls(self):
        with tempfile.TemporaryDirectory() as d:
            DS.save(d, "hf-mirror")
            DS.save_update(
                d,
                update_source="mirror",
                update_feed_url="https://custom.example/strata-feed.json",
                update_mirror_base="https://mirror.example.com/strata/releases",
            )
            self.assertEqual(DS.saved(d), "hf-mirror")
            cfg = DS.saved_update(d)
            self.assertEqual(cfg["update_source"], "mirror")
            self.assertEqual(cfg["update_feed_url"], "https://custom.example/strata-feed.json")
            self.assertEqual(cfg["update_mirror_base"], "https://mirror.example.com/strata/releases")
            # Re-saving download_source preserves update mirror settings!
            DS.save(d, "modelscope")
            self.assertEqual(DS.saved(d), "modelscope")
            self.assertEqual(DS.saved_update(d)["update_source"], "mirror")

            official = "https://github.com/Niko1221/Strata/releases/latest/download/strata-feed.json"
            self.assertEqual(
                DS.rewrite_update_url(official, "https://mirror.example.com/strata/releases"),
                "https://mirror.example.com/strata/releases/strata-feed.json",
            )
            self.assertEqual(
                DS.rewrite_update_url(official, "https://ghproxy.example.com/"),
                "https://ghproxy.example.com/" + official,
            )
            self.assertEqual(
                DS.rewrite_update_url(official, "https://cdn.example/{file}?v=1"),
                "https://cdn.example/strata-feed.json?v=1",
            )
            primary, mirrors = DS.update_feed_plan(official, home=d, env={})
            self.assertEqual(primary, "https://mirror.example.com/strata/releases/strata-feed.json")
            self.assertIn(official, mirrors)
            # STRATA_UPDATE_MIRROR & STRATA_UPDATE_FEED env overrides work via update_cmd.feed_plan
            p_env, m_env = update_cmd.feed_plan(
                SimpleNamespace(feed=None, mirror=None),
                Path(d),
                home=d,
                env={
                    "STRATA_UPDATE_FEED": "https://env-feed.example/strata-feed.json",
                    "STRATA_UPDATE_MIRROR": "https://env-mirror.example/rel",
                },
            )
            self.assertEqual(p_env, "https://env-feed.example/strata-feed.json")
            self.assertIn("https://env-mirror.example/rel/strata-feed.json", m_env)

    def test_feed_failover_preserves_ed25519_and_rejects_html_and_forged_mirrors(self):
        key = signing.generate_key()
        trusted = fx.trusted_of(key)
        doc = {
            "schema_version": 1,
            "feed": "strata-updates",
            "channel": "stable",
            "sequence": 12,
            "generated_at": "2026-10-15T00:00:00Z",
            "expires_at": None,
            "engine": {"packages": [{
                "version": "0.2.45", "platform": "linux-x86_64", "backend": "cuda", "variant": "cuda13",
                "archs": ["sm_86"], "min_driver": {"nvidia": "580.65"}, "min_runtime": None,
                "build_id": "b-0245", "format": "tar.gz", "url": "engine.tar.gz",
                "size": 128, "sha256": "a" * 64, "manifest_sha256": "b" * 64, "installed_bytes": 256, "notes": "",
            }]},
        }
        good_payload = (json.dumps(doc, sort_keys=True) + "\n").encode()
        good_sig = json.dumps(signing.sign_bytes(key, good_payload)).encode()
        bad_key = signing.generate_key()
        forged_sig = json.dumps(signing.sign_bytes(bad_key, good_payload)).encode()

        # Mirror 1: bogus HTML captive-portal challenge
        def html_handler(h, method):
            body = b"<!DOCTYPE html><html><body>Access Blocked</body></html>"
            h.send_response(200)
            h.send_header("Content-Type", "text/html; charset=utf-8")
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            if method == "GET":
                h.wfile.write(body)

        # Mirror 2: valid JSON but FORGED Ed25519 signature (untrusted key)
        def forged_handler(h, method):
            body = forged_sig if h.path.endswith(".sig") else good_payload
            h.send_response(200)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            if method == "GET":
                h.wfile.write(body)

        # Mirror 3: authentic signed feed
        def good_handler(h, method):
            body = good_sig if h.path.endswith(".sig") else good_payload
            h.send_response(200)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            if method == "GET":
                h.wfile.write(body)

        s_html = _start_server(html_handler)
        s_forged = _start_server(forged_handler)
        s_good = _start_server(good_handler)
        for s in (s_html, s_forged, s_good):
            self.addCleanup(s.server_close)
            self.addCleanup(s.shutdown)

        u_html = f"http://127.0.0.1:{s_html.server_address[1]}/strata-feed.json"
        u_forged = f"http://127.0.0.1:{s_forged.server_address[1]}/strata-feed.json"
        u_good = f"http://127.0.0.1:{s_good.server_address[1]}/strata-feed.json"

        with mock.patch.object(netpolicy, "HOSTS", netpolicy.HostMemory()):
            notes = []
            loaded = feedmod.fetch(u_html, trusted, mirrors=(u_forged, u_good), say=notes.append)
            self.assertEqual(loaded.sequence, 12)
            self.assertEqual(loaded.key_id, key["key_id"])
            self.assertEqual(loaded.source, u_good)
            self.assertTrue(any("refused" in n or "failed" in n for n in notes), notes)
            # Asset URL list includes primary + mirrors
            asset_urls = loaded.urls("engine.tar.gz")
            self.assertEqual(asset_urls[0], f"http://127.0.0.1:{s_good.server_address[1]}/engine.tar.gz")
            self.assertIn(f"http://127.0.0.1:{s_forged.server_address[1]}/engine.tar.gz", asset_urls)

            # Zero trust: if ONLY forged/HTML mirrors exist, fetch MUST fail with FeedError!
            with self.assertRaises(feedmod.FeedError):
                feedmod.fetch(u_html, trusted, mirrors=(u_forged,))

    def test_transfer_download_mirror_failover_with_sha256_and_bounded_retries(self):
        data = os.urandom(64 * 1024)
        good_sha = _sha(data)
        corrupt = bytearray(data)
        corrupt[100] ^= 0xFF
        corrupt_bytes = bytes(corrupt)
        hits = {"s503": 0, "scorrupt": 0, "sgood": 0}

        def h_503(h, method):
            hits["s503"] += 1
            h.send_response(503)
            h.send_header("Content-Length", "0")
            h.end_headers()

        def h_corrupt(h, method):
            hits["scorrupt"] += 1
            h.send_response(200)
            h.send_header("Content-Length", str(len(corrupt_bytes)))
            h.end_headers()
            if method == "GET":
                h.wfile.write(corrupt_bytes)

        def h_good(h, method):
            hits["sgood"] += 1
            h.send_response(200)
            h.send_header("Content-Length", str(len(data)))
            h.end_headers()
            if method == "GET":
                h.wfile.write(data)

        s1, s2, s3 = _start_server(h_503), _start_server(h_corrupt), _start_server(h_good)
        for s in (s1, s2, s3):
            self.addCleanup(s.server_close)
            self.addCleanup(s.shutdown)

        u1 = f"http://127.0.0.1:{s1.server_address[1]}/pkg.tar.gz"
        u2 = f"http://127.0.0.1:{s2.server_address[1]}/pkg.tar.gz"
        u3 = f"http://127.0.0.1:{s3.server_address[1]}/pkg.tar.gz"

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(netpolicy, "CONNECT_LIMITS", (0.5, 0.5)), \
                mock.patch.object(netpolicy, "RETRY_GAP_S", 0.02), \
                mock.patch.object(netpolicy, "HOSTS", netpolicy.HostMemory()):
            partial = Path(d) / "pkg.part"
            notes = []
            got = transfer.download(u1, partial, size=len(data), sha256=good_sha, mirrors=(u2, u3), say=notes.append)
            self.assertEqual(got.read_bytes(), data)
            self.assertGreaterEqual(hits["s503"], 1)
            self.assertLessEqual(hits["s503"], 4, "bounded retries on 503 host before failover")
            self.assertEqual(hits["scorrupt"], 1, "corrupt mirror rejected on SHA-256 mismatch")
            self.assertEqual(hits["sgood"], 1)
            self.assertTrue(any("switching to" in n for n in notes), notes)

            # If all mirrors return corrupt bytes, ChecksumMismatch MUST still be raised and partial deleted
            partial2 = Path(d) / "pkg2.part"
            with self.assertRaises(transfer.ChecksumMismatch):
                transfer.download(u2, partial2, size=len(data), sha256=good_sha, mirrors=(u2,))
            self.assertFalse(partial2.exists())

    def test_updater_open_feed_and_download_pass_mirrors_end_to_end(self):
        key = signing.generate_key()
        trusted = fx.trusted_of(key)
        pkg_bytes = b"verified-update-archive-bytes-" * 200
        pkg_sha = _sha(pkg_bytes)
        doc = {
            "schema_version": 1, "feed": "strata-updates", "channel": "stable", "sequence": 77,
            "generated_at": "2026-10-15T00:00:00Z", "expires_at": None,
            "engine": {"packages": [{
                "version": "0.2.45", "platform": "linux-x86_64", "backend": "cuda", "variant": "cuda13",
                "archs": ["sm_86"], "min_driver": {"nvidia": "580.65"}, "min_runtime": None,
                "build_id": "b-0245", "format": "tar.gz", "url": "engine.tar.gz",
                "size": len(pkg_bytes), "sha256": pkg_sha, "manifest_sha256": "c" * 64,
                "installed_bytes": len(pkg_bytes) * 2, "notes": "",
            }]},
        }
        payload = (json.dumps(doc, sort_keys=True) + "\n").encode()
        sig = json.dumps(signing.sign_bytes(key, payload)).encode()

        def dead_503(h, method):
            h.send_response(503)
            h.send_header("Content-Length", "0")
            h.end_headers()

        def ok_mirror(h, method):
            if h.path.endswith(".sig"):
                body = sig
            elif h.path.endswith(".json"):
                body = payload
            else:
                body = pkg_bytes
            h.send_response(200)
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            if method == "GET":
                h.wfile.write(body)

        s_bad, s_ok = _start_server(dead_503), _start_server(ok_mirror)
        for s in (s_bad, s_ok):
            self.addCleanup(s.server_close)
            self.addCleanup(s.shutdown)

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(netpolicy, "CONNECT_LIMITS", (0.5, 0.5)), \
                mock.patch.object(netpolicy, "RETRY_GAP_S", 0.02), \
                mock.patch.object(netpolicy, "HOSTS", netpolicy.HostMemory()):
            root = Path(d) / "components"
            root.mkdir()
            state = updater.State(root)
            ctx = updater.Context(
                components=root,
                source=f"http://127.0.0.1:{s_bad.server_address[1]}/strata-feed.json",
                trusted=trusted,
                hardware={"platform": "linux-x86_64", "backend": "cuda"},
                environ={"STRATA_UPDATE_MIRROR": f"http://127.0.0.1:{s_ok.server_address[1]}"},
            )
            loaded = updater.open_feed(ctx, state)
            self.assertEqual(loaded.sequence, 77)
            got = updater._download(ctx, "engine", "engine.tar.gz", len(pkg_bytes), pkg_sha, "engine 0.2.45", loaded)
            self.assertEqual(got.read_bytes(), pkg_bytes)


# ---------------------------------------------------------------------------
# 5. Issue #12131 Resume Disk-Space Check & Stale .part Integrity (#8931/#10096)
# ---------------------------------------------------------------------------
class TestIssue12131ResumeDiskSpaceAndPartIntegrity(unittest.TestCase):
    def test_dsv41_resume_3_of_5_shards_plus_part_subtracts_existing_bytes(self):
        """Reproduces Issue #12131: DeepSeek-V4.1 5-shard model with 3/5 shards + partial shard 4 .part on disk
        MUST demand only remaining bytes, never the full ~232 GB again."""
        build = "GSQ-RCO-IQ1_M"
        shards = dsv41_family.shards_of(build)
        with tempfile.TemporaryDirectory() as d:
            base_dir = Path(d)
            dsv_dir = base_dir / "models" / "deepseek41"
            dsv_dir.mkdir(parents=True)

            # Create fake sparse/sized stats via a small helper or real tiny files with patched sizes
            # Use patched FILE_BYTES scaled to small real bytes so real Path.stat().st_size works on every OS!
            scaled_bytes = {
                shards[0]: 10_000,
                shards[1]: 40_000,
                shards[2]: 40_000,
                shards[3]: 40_000,
                shards[4]: 20_000,
                dsv41_family.ENGRAM_IQ4_FILE: 100_000,
                dsv41_family.DSPARK_FILE: 10_000,
                dsv41_family.MMPROJ_FILE: 2_000,
            }
            # Put shards 1, 2, 3 complete on disk (90,000 B) + shard 4 half-done .part (25,000 B) -> 115,000 B on disk!
            (dsv_dir / shards[0]).write_bytes(b"a" * 10_000)
            (dsv_dir / shards[1]).write_bytes(b"b" * 40_000)
            (dsv_dir / shards[2]).write_bytes(b"c" * 40_000)
            (dsv_dir / (shards[3] + ".part")).write_bytes(b"d" * 25_000)

            # 1) setup.remaining_download_bytes subtracts shards 1..3 + shard 4 .part
            need_list = [(s, scaled_bytes[s]) for s in shards]
            rem = setup.remaining_download_bytes(dsv_dir, need_list)
            expected_rem = (40_000 - 25_000) + 20_000  # 35,000 B (NOT 150,000 B!)
            self.assertEqual(rem, expected_rem)

            # Oversized corrupt .part clamps cleanly to 0 (never negative)
            (dsv_dir / (shards[4] + ".part")).write_bytes(b"e" * 30_000)
            self.assertEqual(setup.remaining_download_bytes(dsv_dir, need_list), 15_000)
            (dsv_dir / (shards[4] + ".part")).unlink()

            # 2) catalog.model_folder resolves deepseek41 to models/deepseek41 (not models/deepseek-v4.1-flash-...)
            cat = launch_catalog.Catalog(src=ROOT, root=base_dir)
            cat.data_dir = lambda: base_dir
            resolved = cat.model_folder(base_dir, "deepseek41", build)
            self.assertEqual(resolved, dsv_dir)

            # 3) modelstate.assess counts shards 1..3 + shard 4 .part on disk
            with mock.patch.dict(dsv41_family.FILE_BYTES, scaled_bytes):
                st = modelstate.assess(cat, "deepseek41", build, data_dir=base_dir, rows=[], vision="no", mtp="off")
                # on_disk_gb = 115,000 / 1e9; missing = (15,000 + 20,000 + 100,000) / 1e9 = 135,000 / 1e9
                self.assertAlmostEqual(st.on_disk_gb, 115_000 / 1e9, places=9)
                self.assertEqual(len(st.parts), 1)
                self.assertAlmostEqual(st.parts[0].gb, round(135_000 / 1e9, 1), places=4)

            # 4) catalog.apply_disk does NOT falsely mark "not enough disk space" when free covers remaining bytes only!
            row = launch_catalog.ModelRow(
                family="deepseek41", family_title="DeepSeek-V4.1", model=build,
                id=f"deepseek-v4.1-flash-{build.lower()}",
                about="test", download_gb=232.0,
                need_vram_gb=24.0, need_ram_gb=64.0, spill_gb=0.0,
                verdict=launch_catalog.FITS, words="fits",
                experimental=False, images=True, installed=False,
            )
            # Simulate real GSQ-RCO-IQ1_M sizes: shards 1..3 complete (~78.96 GB) + shard 4 .part (25 GB) = ~103.96 GB on disk
            # -> remaining = 232.0 - 103.96 = 128.04 GB, + 8 GB room = ~136.04 GB needed (NOT 240 GB!)
            fake_sizes = {
                shards[0]: dsv41_family.FILE_BYTES[shards[0]],
                shards[1]: dsv41_family.FILE_BYTES[shards[1]],
                shards[2]: dsv41_family.FILE_BYTES[shards[2]],
                shards[3] + ".part": 25_000_000_000,
            }
            orig_stat = Path.stat

            def fake_stat(p, *a, **kw):
                res = orig_stat(p, *a, **kw)
                if p.parent == dsv_dir and p.name in fake_sizes:
                    return SimpleNamespace(st_size=fake_sizes[p.name], st_mode=res.st_mode)
                return res

            # With 150 GB free (< 232 GB full model, > 136 GB remaining), resume MUST stay FITS!
            with mock.patch.object(Path, "stat", fake_stat):
                cat.apply_disk([row], {"disk_free_gb": 150.0})
            self.assertEqual(row.verdict, launch_catalog.FITS, f"resume should fit in 150 GB free, got {row.verdict}: {row.words}")

            # Whereas with only 120 GB free (< 136 GB remaining), it SHOULD flag DISK
            with mock.patch.object(Path, "stat", fake_stat):
                cat.apply_disk([row], {"disk_free_gb": 120.0})
            self.assertEqual(row.verdict, launch_catalog.DISK)

    def test_stale_part_beside_completed_valid_file_recognized_and_cleaned_up(self):
        """#8931/#10096/#9490: completed file matching pinned SHA-256 with leftover stale .part/.chunks/.src
        must be verified offline, stale sidecars removed, and zero network requests made."""
        data = b"healthy-model-shard-content-" * 1024
        pin = (len(data), _sha(data))
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "model-00001-of-00005.gguf"
            dst.write_bytes(data)
            part = dst.with_name(dst.name + ".part")
            part.write_bytes(b"stale-leftover")
            part.with_name(part.name + ".chunks").write_text("{}", encoding="utf-8")
            part.with_name(part.name + ".src").write_text("{}", encoding="utf-8")
            with mock.patch.object(setup, "_urlopen", side_effect=AssertionError("must not hit network")), \
                    contextlib.redirect_stdout(io.StringIO()):
                setup.download("https://huggingface.co/org/repo/resolve/main/model-00001-of-00005.gguf", dst, expect=pin)
            self.assertTrue(setup.done(dst))
            self.assertFalse(part.exists(), "stale .part must be removed")
            self.assertFalse(part.with_name(part.name + ".chunks").exists())
            self.assertFalse(part.with_name(part.name + ".src").exists())


# ---------------------------------------------------------------------------
# 6. All-9-Family Routing, Automatic Failover, Redirect Guard & Proxy Isolation
# ---------------------------------------------------------------------------
class TestAllFamiliesRoutingAndProxyIsolation(unittest.TestCase):
    def _family_sample_urls(self) -> dict[str, str]:
        return {
            "qwen": setup.FAMILIES["qwen"]["hf"] + "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf",
            "qwen4": f"https://huggingface.co/{qwen4_family.GGUF_REPO}/resolve/{qwen4_family.GGUF_REVISION}/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            "hy4": f"https://huggingface.co/{hy4_gguf.COMPANION_REPO}/resolve/{hy4_gguf.COMPANION_REVISION}/{hy4_gguf.DFLY_FILE}",
            "hy4_flash": hy4_gguf.url_of("Hy4.1-flash-IQ3_XXS-00001-of-00002.gguf"),
            "dsv41": dsv41_family.urls_for(dsv41_family.shards_of("GSQ-RCO-IQ1_M")[0])[0],
            "glimmer": glimmer_family.urls_for(glimmer_family.MMPROJ_FILE)[0],
            "nemochonk": f"https://huggingface.co/{nemochonk_family.GSQRCO_REPO}/resolve/main/sample.gguf",
            "inkling": f"https://huggingface.co/{inkling_family.GSQ_REPO}/resolve/{inkling_family.GSQ_COMMIT}/{inkling_family.GSQ_IQ3S_FILE}",
            "ling32": f"https://huggingface.co/strata-engine/Ling-3.2-Air-Strata/resolve/main/Ling-3.2-Air-Q4.strata",
        }

    def test_all_9_families_honor_hf_endpoint_hf_mirror_and_auto_fallback_chain(self):
        samples = self._family_sample_urls()
        self.assertEqual(len(samples), 9)
        with tempfile.TemporaryDirectory() as home:
            with mock.patch.object(setup, "source_home", lambda: Path(home)):
                # 1) HF_ENDPOINT=https://hf-mirror.com rehosts every family
                with mock.patch.dict(os.environ, {"HF_ENDPOINT": "https://hf-mirror.com"}, clear=False):
                    os.environ.pop("STRATA_SOURCE", None)
                    for fam, u in samples.items():
                        cands = setup._model_download_candidates(u)
                        self.assertTrue(cands[0][0].startswith("https://hf-mirror.com/"), f"{fam}: {cands}")

                # 2) download-source.json = "hf-mirror" routes primary to hf-mirror.com + fallback to modelscope & huggingface
                DS.save(home, "hf-mirror")
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("HF_ENDPOINT", None)
                    os.environ.pop("STRATA_SOURCE", None)
                    for fam, u in samples.items():
                        cands = setup._model_download_candidates(u)
                        urls = [c[0] for c in cands]
                        self.assertTrue(urls[0].startswith("https://hf-mirror.com/"), f"{fam}: {urls}")
                        self.assertTrue(any("huggingface.co/" in x for x in urls), f"{fam}: {urls}")
                        self.assertTrue(any("modelscope.cn/" in x for x in urls), f"{fam}: {urls}")

                # 3) download-source.json = "auto" puts huggingface.co first, then modelscope.cn & hf-mirror.com failover
                DS.save(home, "auto")
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("HF_ENDPOINT", None)
                    os.environ.pop("STRATA_SOURCE", None)
                    for fam, u in samples.items():
                        cands = setup._model_download_candidates(u)
                        urls = [c[0] for c in cands]
                        self.assertTrue(urls[0].startswith("https://huggingface.co/"), f"{fam}: {urls}")
                        self.assertTrue(any("modelscope.cn/" in x for x in urls), f"{fam}: {urls}")
                        self.assertTrue(any("hf-mirror.com/" in x for x in urls), f"{fam}: {urls}")

    def test_auto_failover_switches_when_primary_unreachable_or_html_challenge(self):
        payload = b"real-gguf-payload-" * 512
        sha = _sha(payload)
        hf_url = dsv41_family.urls_for(dsv41_family.shards_of("GSQ-RCO-IQ1_M")[0])[0]
        seen = []

        class FakeResp:
            status = 200

            def __init__(self, headers, body):
                self.headers = headers
                self._buf = io.BytesIO(body)

            def read(self, n=-1):
                return self._buf.read(n)

            def read1(self, n=-1):
                return self._buf.read(n)

            def geturl(self):
                return ""

            def close(self):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *e):
                return False

        def fake_open_net(req, check_memory=True):
            u = req.full_url
            seen.append(("HEAD", u))
            if "huggingface.co" in u:
                raise netpolicy.NetFailure("huggingface.co", "no_answer", TimeoutError("timed out"), 15.0)
            if "modelscope.cn" in u:
                # Bogus HTML challenge on mirror -> must be rejected and fail over to hf-mirror.com!
                return FakeResp({"Content-Type": "text/html", "Content-Length": "64"}, b"<html>blocked</html>")
            return FakeResp({"Content-Type": "application/octet-stream", "Content-Length": str(len(payload))}, b"")

        def fake_urlopen(req, timeout=None, stall=None):
            u = req.full_url
            seen.append(("GET", u))
            return FakeResp({"Content-Type": "application/octet-stream", "Content-Length": str(len(payload))}, payload)

        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as home, \
                mock.patch.object(setup, "source_home", lambda: Path(home)), \
                mock.patch.object(setup, "_open_net", fake_open_net), \
                mock.patch.object(setup, "_urlopen", fake_urlopen), \
                mock.patch.object(setup, "ms_meta", return_value=None), \
                mock.patch.dict(os.environ, {"STRATA_DL_CONNECTIONS": "1"}, clear=False), \
                contextlib.redirect_stdout(io.StringIO()):
            os.environ.pop("HF_ENDPOINT", None)
            os.environ.pop("STRATA_SOURCE", None)
            dst = Path(d) / "shard1.gguf"
            setup.download(hf_url, dst, "shard1", expect=(len(payload), sha))
            self.assertEqual(dst.read_bytes(), payload)
            hosts_tried = [netpolicy.host_of(u) for _, u in seen]
            self.assertIn("huggingface.co", hosts_tried)
            self.assertIn("www.modelscope.cn", hosts_tried)
            self.assertIn("hf-mirror.com", hosts_tried)

    def test_redirect_to_recently_failed_host_is_rejected(self):
        mem = netpolicy.HostMemory()
        mem.remember("huggingface.co")
        self.assertTrue(
            netpolicy.redirect_to_failed_host(
                "https://huggingface.co/a/b/file.gguf",
                "https://hf-mirror.com/a/b/file.gguf",
                memory=mem,
            )
        )
        # Same-host redirect is allowed
        self.assertFalse(
            netpolicy.redirect_to_failed_host(
                "https://huggingface.co/other",
                "https://huggingface.co/a",
                memory=mem,
            )
        )
        # Redirect to healthy CDN host is allowed
        self.assertFalse(
            netpolicy.redirect_to_failed_host(
                "https://cdn-lfs.hf-mirror.com/blob",
                "https://hf-mirror.com/a/b/file.gguf",
                memory=mem,
            )
        )

    def test_proxy_connect_tunnel_isolation_across_hosts(self):
        """#11589/#11510/#11494: two distinct HTTPS hosts behind ONE HTTP CONNECT proxy MUST NOT share a socket."""
        created = []

        class FakeHTTPSConn(http.client.HTTPSConnection):
            def __init__(self, host, timeout=None, **kw):
                super().__init__(host, timeout=timeout)
                self.sock = object()
                self.tunnel_set = None
                self.requests = []
                created.append(self)

            def set_tunnel(self, host, port=None, headers=None):
                self.tunnel_set = (host, port, headers)

            def request(self, method, url, body=None, headers=None, encode_chunked=False):
                self.requests.append((method, url))

            def getresponse(self):
                class R:
                    status = 200
                    reason = "OK"
                    will_close = False
                    chunked = False
                    length = 0
                    url = ""
                    msg = "OK"
                    headers = {}

                    def read(self, *a):
                        return b""

                    def isclosed(self):
                        return True

                    def close(self):
                        pass

                return R()

            def close(self):
                self.sock = None

        handler = type("H", (netpolicy._ReuseMixin, urllib.request.HTTPSHandler), {})()
        pool = netpolicy._reuse_pool()
        pool.clear()
        self.addCleanup(pool.clear)

        req1 = urllib.request.Request("https://huggingface.co/repo/a.gguf")
        req1.set_proxy("127.0.0.1:7890", "https")
        req1.timeout = 10

        req2 = urllib.request.Request("https://github.com/Niko1221/Strata/releases/latest/download/strata-feed.json")
        req2.set_proxy("127.0.0.1:7890", "https")
        req2.timeout = 10

        r1 = handler.do_open(FakeHTTPSConn, req1)
        r1.close()
        r2 = handler.do_open(FakeHTTPSConn, req2)
        r2.close()
        # Re-requesting host 1 reuses conn 1, never conn 2
        r3 = handler.do_open(FakeHTTPSConn, req1)
        r3.close()

        self.assertEqual(len(created), 2, "distinct HTTPS hosts behind one proxy must get separate CONNECT tunnels")
        self.assertEqual(len(created[0].requests), 2)
        self.assertEqual(len(created[1].requests), 1)


if __name__ == "__main__":
    unittest.main()
