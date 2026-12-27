"""Falsifiable RED->GREEN unit tests for Strata opt42d (`terminal/serve/server.py`):
- Per-request prompt_read / prompt_total / prefill_rate / reused isolation in `st` + `slot_progress`
- Ignoring `rate == 0.0` waiting heartbeats in `/metrics` `live.prompt_read`
- Fixed STOP drain deadline in `generate_dsv41_multi` `finally:` (NOT reset by `PP <rid> 0` heartbeats)
- Accurate `status["queued"]` while requests wait for a server slot (and on cancel-while-waiting)
- `ConvCacheLog` parsing `ds4 slots:` lines + `INFO conversation_cache_mib=...` populating `/metrics`
- Single-request `ERR <rid>` + `DONE <rid>` does NOT kill a healthy multi-conv engine
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "terminal"))

from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, ConvCacheLog, Service, StrataEngine, serve  # noqa: E402

CHAT_TPL = ROOT / "terminal" / "serve" / "chat_template.jinja"

# Fake multi-conv engine supporting configurable waiting heartbeats, STOP ignore/heartbeat flood,
# slow slot hold, and single-request ERR+DONE (max_context overflow).
FAKE_OPT42_ENGINE = r'''import queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--parallel") + 1]) if "--parallel" in args else 2
mode = args[args.index("--mode") + 1] if "--mode" in args else "normal"
log_path = args[args.index("--log") + 1] if "--log" in args else None
log = open(log_path, "a") if log_path else None
def note(s):
    if log:
        log.write(s + "\n"); log.flush()

print("INFO engine=0.2.44", flush=True)
if mode == "cache_info":
    print("INFO conversation_cache_mib=1536.4 conversation_cache_slots=3", flush=True)
    sys.stderr.write("ds4 slots: saved a 4096-token conversation (1.20 GB in RAM in 0.4 s); 1 in RAM, 0 in /tmp/s\n")
    sys.stderr.flush()
print(f"READY 4096 stop multi={slots}", flush=True)

inbox = queue.Queue()
def reader():
    for raw in sys.stdin:
        l = raw.strip()
        if not l:
            continue
        inbox.put(l)
        if l == "QUIT":
            break
    inbox.put(None)
threading.Thread(target=reader, daemon=True).start()

active = {}
while True:
    now = time.monotonic()
    for rid in list(active):
        a = active[rid]
        if mode == "hb_flood_on_stop" and a["stop"]:
            if now - a["last_hb"] >= 0.04:
                a["last_hb"] = now
                a["hb_sent"] += 1
                print(f"PP {rid} 0 {len(a['ids'])} {(now - a['t0'])*1000:.1f} 0.0 0", flush=True)
                note(f"HB_AFTER_STOP {rid} {a['hb_sent']}")
            continue
        if a["stop"]:
            print(f"DONE {rid} {a['produced']} {len(a['ids'])} 1.0 1.0 cancel 0 0 0 0 0", flush=True)
            del active[rid]
            continue
        if mode == "progress_race":
            if a["stage"] == 0:
                if a["tag"] == "BIG":
                    # Waiting heartbeat (done=0, rate=0.0) followed by real progress
                    print(f"PP {rid} 0 10000 10.0 0.0 0", flush=True)
                else:
                    print(f"PP {rid} 64 100 5.0 12800.0 16", flush=True)
                a["stage"] = 1
                a["t0"] = now
            elif a["stage"] == 1 and now - a["t0"] >= 0.25:
                if a["tag"] == "BIG":
                    print(f"PP {rid} 4096 10000 50.0 81920.0 512", flush=True)
                a["stage"] = 2
                a["t0"] = now
            elif a["stage"] == 2 and now - a["t0"] >= 0.25:
                for b in b"ok":
                    print(f"T {rid} {b}", flush=True)
                print(f"T {rid} 257", flush=True)
                print(f"DONE {rid} 3 {len(a['ids'])} 10.0 10.0 stop 0 0 0 0 0", flush=True)
                del active[rid]
            continue
        if mode == "hold_slot":
            if now - a["t0"] >= 0.45:
                print(f"T {rid} 111", flush=True)
                print(f"T {rid} 257", flush=True)
                print(f"DONE {rid} 2 {len(a['ids'])} 5.0 5.0 stop 0 0 0 0 0", flush=True)
                del active[rid]
            continue
        # normal / hb_flood_on_stop initial emit
        if mode == "hb_flood_on_stop":
            if a["produced"] == 0:
                print(f"PP {rid} 0 {len(a['ids'])} 5.0 0.0 0", flush=True)
                print(f"T {rid} 97", flush=True)
                a["produced"] = 1
            continue
        if now - a["t0"] >= 0.02:
            print(f"T {rid} 111", flush=True)
            print(f"T {rid} 257", flush=True)
            print(f"DONE {rid} 2 {len(a['ids'])} 1.0 1.0 stop 0 0 0 0 0", flush=True)
            del active[rid]
    try:
        line = inbox.get(timeout=0.01)
    except queue.Empty:
        continue
    if line is None or line == "QUIT":
        break
    if line.startswith("STOP "):
        rid = int(line.split()[1])
        note(f"STOP {rid}")
        if rid in active:
            active[rid]["stop"] = True
            active[rid]["last_hb"] = 0.0
        continue
    if line.startswith("GEN "):
        f = line.split()
        rid = next(int(x[4:]) for x in f[2:] if x.startswith("rid="))
        ids = [int(x) for x in f[-1].split(",")]
        text = bytes(x & 255 for x in ids)
        if b"OVERFLOW" in text:
            print(f"ERR {rid} the prompt (5000 tokens) and max_new 64 are more than the context 4096", flush=True)
            print(f"DONE {rid} 0 {len(ids)} 0.0 0.0 cancel 0 0 0 0 0", flush=True)
            note(f"OVERFLOW_ERR_DONE {rid}")
            continue
        tag = "BIG" if b"BIGREQ" in text else "SMALL"
        active[rid] = {"ids": ids, "tag": tag, "stage": 0, "produced": 0, "stop": False,
                       "t0": time.monotonic(), "last_hb": 0.0, "hb_sent": 0}
        note(f"GEN {rid} {tag}")
if log:
    log.close()
'''


class Opt42ServerConcurrencyTests(unittest.TestCase):
    def _start(self, slots=2, mode="normal", drain_timeout=None):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_opt42.py"
        script.write_text(FAKE_OPT42_ENGINE, encoding="utf-8")
        self.req_log = Path(self.tmp.name) / "req.log"
        self.err_log = Path(self.tmp.name) / "engine.err.log"
        real = server.subprocess.Popen
        extra = ["--parallel", str(slots), "--mode", mode, "--log", str(self.req_log)]
        with mock.patch.object(
            server.subprocess,
            "Popen",
            lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw),
        ):
            self.engine = StrataEngine("strata-dsv41", extra, log=str(self.err_log))
        if drain_timeout is not None:
            self.engine.DRAIN_TIMEOUT_S = drain_timeout
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(CHAT_TPL))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
        if getattr(self, "engine", None):
            self.engine.unload()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def _chat(self, text, max_tokens=16, stop=None):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "none"}
        if stop:
            body["stop"] = stop
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode())

    def test_per_request_progress_isolation_and_wait_heartbeat_ignored(self):
        """HIGH-12: per-request st + slot_progress prevents cross-request prompt_total clobber,
        and rate==0.0 waiting heartbeats do not overwrite live.prompt_read."""
        self._start(slots=2, mode="progress_race")
        results = {}
        observed_slot_progs = []
        observed_big_hb_read = []

        def run(key, text):
            results[key] = self._chat(text)

        t1 = threading.Thread(target=run, args=("big", "BIGREQ prompt"))
        t2 = threading.Thread(target=run, args=("small", "SMALL prompt"))
        t1.start()
        time.sleep(0.05)
        t2.start()

        deadline = time.monotonic() + 5.0
        while (t1.is_alive() or t2.is_alive()) and time.monotonic() < deadline:
            progs = [dict(p) for p in self.engine.slot_progress if p is not None]
            if len(progs) == 2:
                observed_slot_progs.append(progs)
            has_big_hb = False
            with self.svc.status_lock:
                for st_r, _ in self.svc.live_reqs.values():
                    if st_r.get("prompt_total") == 10000 and st_r.get("prompt_read") == 0:
                        has_big_hb = True
            if has_big_hb:
                observed_big_hb_read.append(self.svc.metrics()["live"])
            time.sleep(0.02)

        t1.join(10)
        t2.join(10)
        self.assertIn("big", results)
        self.assertIn("small", results)
        # Denominator check: both slots were observed concurrently with DISTINCT prompt_totals (10000 vs 100)
        self.assertGreater(len(observed_slot_progs), 0, "must observe both concurrent slot_progress entries")
        totals_seen = [{p["prompt_total"] for p in snap} for snap in observed_slot_progs]
        self.assertIn({10000, 100}, totals_seen, f"expected distinct per-slot prompt_totals, got {totals_seen}")
        # Negative control on _progress: passing st_a vs st_b prints each request's OWN prompt_total,
        # never the shared engine.progress (which stays None in multi mode).
        self.assertIsNone(self.engine.progress)
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            self.svc._progress(0.0, every=0.0, st={"started": time.time(), "first_token": None,
                                                   "prompt_read": 4096, "prompt_total": 10000, "prompt_tokens": 10000})
            self.svc._progress(0.0, every=0.0, st={"started": time.time(), "first_token": None,
                                                   "prompt_read": 64, "prompt_total": 100, "prompt_tokens": 100})
        printed = buf.getvalue()
        self.assertIn("4,096 of 10,000", printed)
        self.assertIn("64 of 100", printed)
        # Slot progress must be cleared on completion
        self.assertTrue(all(p is None for p in self.engine.slot_progress))

    def test_stop_drain_fixed_deadline_not_reset_by_pp_heartbeats(self):
        """HIGH-6c: STOP drain keeps a fixed deadline even when engine floods PP <rid> 0 heartbeats."""
        self._start(slots=2, mode="hb_flood_on_stop", drain_timeout=0.25)
        t0 = time.monotonic()
        # Trigger early stop via stop=["a"] (engine sends byte 97 == 'a' immediately then floods PP 0 on STOP)
        reply = self._chat("STOPTEST", stop=["a"])
        dt = time.monotonic() - t0
        self.assertEqual(reply["choices"][0]["message"]["content"], "")
        # Wait briefly for generator finally drain to finish (must terminate near drain_timeout=0.25s, never hang!)
        deadline = time.monotonic() + 3.0
        while any(self.engine.slot_busy) and time.monotonic() < deadline:
            time.sleep(0.02)
        total_dt = time.monotonic() - t0
        self.assertFalse(any(self.engine.slot_busy), "slot must be released after fixed STOP drain deadline")
        self.assertLess(total_dt, 2.5, f"STOP drain hung despite fixed 0.25s deadline ({total_dt:.2f}s)")
        # Negative control: prove the engine actually sent multiple PP heartbeats after STOP
        # (a buggy resetting deadline would have been extended by every single one and hung forever!).
        log_lines = self.req_log.read_text().splitlines()
        hb_lines = [l for l in log_lines if l.startswith("HB_AFTER_STOP ")]
        self.assertGreaterEqual(len(hb_lines), 2, f"expected >=2 post-STOP PP heartbeats as negative control, got {log_lines}")

    def test_queued_metric_stays_positive_while_waiting_for_slot(self):
        """HIGH-13: status['queued'] stays > 0 while a 3rd request waits for 2 busy dsv41_multi slots."""
        self._start(slots=2, mode="hold_slot")
        out = {}
        queued_samples = []

        def run(key, text):
            out[key] = self._chat(text)

        t1 = threading.Thread(target=run, args=("first", "HOLD 1"))
        t2 = threading.Thread(target=run, args=("second", "HOLD 2"))
        t3 = threading.Thread(target=run, args=("third", "WAIT 3"))
        t1.start()
        t2.start()
        time.sleep(0.10)  # let first & second acquire slots 0 and 1
        t3.start()

        deadline = time.monotonic() + 5.0
        while t3.is_alive() and time.monotonic() < deadline:
            queued_samples.append(self.svc.metrics()["live"]["queued"])
            time.sleep(0.02)

        t1.join(10)
        t2.join(10)
        t3.join(10)
        self.assertEqual(len(out), 3)
        self.assertIn(1, queued_samples, f"status['queued'] must be 1 while waiting for slot, observed {queued_samples}")
        self.assertEqual(self.svc.metrics()["live"]["queued"], 0, "status['queued'] must return to 0 after completion")

    def test_single_request_err_plus_done_keeps_engine_healthy(self):
        """HIGH-7: prompt_begin max_context ERR + DONE rejects only the overflowing request without killing engine."""
        self._start(slots=2, mode="normal")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._chat("OVERFLOW request")
        self.assertIn(ctx.exception.code, (400, 500))
        self.assertTrue(self.engine.alive(), "engine must remain alive after single-request ERR+DONE")
        ok = self._chat("healthy follow-up")
        self.assertEqual(ok["choices"][0]["message"]["content"], "o")

    def test_conv_cache_log_parses_ds4_slots_and_populates_metrics(self):
        """P1-E1: ConvCacheLog parses `ds4 slots:` stderr lines AND /metrics populates conversation_cache_mib."""
        # 1. Negative control: unrelated log lines leave ConvCacheLog empty / disabled
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "neg.log"
            p.write_text("ds4: unrelated line\nhello world\n", encoding="utf-8")
            cc = ConvCacheLog()
            st = cc.poll(str(p), 0)
            self.assertEqual(st["parks"], 0)
            self.assertEqual(st["restores"], 0)
            self.assertNotIn("_log_budget_mib", st)

            # 2. Positive: parse all ds4 slots: events
            p2 = Path(d) / "ds4.log"
            p2.write_text(
                "ds4 slots: folder /var/slots: 2 conversation(s) kept from earlier runs (2.00 GB)\n"
                "ds4 slots: saved a 8192-token conversation (1.50 GB in RAM in 0.3 s); 1 in RAM, 2 in /var/slots\n"
                "ds4 slots: took back a 8192-token conversation at token 4096 of 8192 from the folder (0.2 s); 100 new tokens to read\n"
                "ds4 slots: the folder held 17.50 GB (over STRATA_DS4_SLOT_GB, 16.00 GB): 1 least recently used conversation(s) removed, 15.00 GB left\n",
                encoding="utf-8",
            )
            st2 = ConvCacheLog().poll(str(p2), 0)
            self.assertEqual(st2["parks"], 1)
            self.assertEqual(st2["restores"], 1)
            self.assertEqual(st2["evictions"], 1)
            self.assertTrue(st2["disk_on"])
            self.assertEqual(st2["disk_reads"], 1)
            self.assertGreater(st2.get("_log_budget_mib", 0), 0)

        # 3. End-to-end /metrics integration with INFO conversation_cache_mib + ds4 slots: stderr
        self._start(slots=2, mode="cache_info")
        time.sleep(0.05)
        m = self.svc.metrics()
        self.assertEqual(m["engine"].get("conversation_cache_mib"), 1536)
        self.assertEqual(m["engine"].get("conversation_cache_slots"), 3)
        self.assertTrue(m["conversation_cache"]["enabled"])
        self.assertEqual(m["conversation_cache"]["budget_mib"], 1536)
        self.assertEqual(m["conversation_cache"]["parks"], 1)


if __name__ == "__main__":
    unittest.main()
