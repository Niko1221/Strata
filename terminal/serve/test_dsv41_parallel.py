"""DeepSeek-V4.1-Flash-1214 `--parallel N` (READY ... multi=N, 0.2.40):

The engine runs several conversations at once and tags every line with the request's rid:
`GEN <max_new> [keys] rid=<id> <ids>`, `T <rid> <tok>`, `PP <rid> ...`, `DONE <rid> ...`,
`ERR <rid> ...`, and `STOP <rid>`.  A fake engine behind the real StrataEngine and Service checks
that the server adds `--parallel` from the run config, parses `multi=N`, sends a rid with each
request, routes each reply's tokens to that request, runs up to N requests together, frees a slot
after STOP, and keeps the default single-slot path unchanged."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import dsv41_kind, server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service, StrataEngine, serve

FAKE_DSV41 = r'''import queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--parallel") + 1]) if "--parallel" in args else 1
log_path = args[args.index("--log") + 1] if "--log" in args else None
log = open(log_path, "a") if log_path else None
def note(s):
    if log:
        log.write(s + "\n"); log.flush()
STEP = 0.04
CH = 8
if slots > 1:
    print("INFO engine=0.1.91", flush=True)
    print(f"READY 4096 stop multi={slots}", flush=True)
else:
    print("READY 4096 stop", flush=True)

inbox = queue.Queue()
def reader():
    for raw in sys.stdin:
        l = raw.strip()
        if not l:
            continue
        if l == "QUIT":
            inbox.put("QUIT")
            break
        inbox.put(l)
    inbox.put(None)
threading.Thread(target=reader, daemon=True).start()

active = {}          # rid -> state
def reply_for(ids):
    b = bytes(int(x) & 255 for x in ids)
    if b"ONE" in b:
        return list(b"alpha, done.") + [257]
    if b"TWO" in b:
        return list(b"beta, done.") + [257]
    return list(b"ok, done.") + [257]

def advance(now):
    if now < hang_until:
        return
    for rid in sorted(list(active)):
        a = active[rid]
        if a["hold_until"] > now:
            if a["stop"] and not a["drop_stop"]:
                if a["slow_stop_until"] is not None and now < a["slow_stop_until"]:
                    continue
                print(f"DONE {rid} {a['produced']} {len(a['ids'])} 1.0 {now - a['t0']:.1f} cancel 0 0 0 0 0", flush=True)
                note(f"DONE {rid} cancel")
                del active[rid]
                continue
            if a["pp_every"] is not None and now >= a["next_pp"]:
                a["pp_done"] = min(99, a["pp_done"] + 10)
                print(f"PP {rid} {a['pp_done']} 100 10.0 100.0 0", flush=True)
                a["next_pp"] = now + a["pp_every"]
            continue
        if now - a["t0"] < STEP:
            continue
        if a["stop"] and not a["drop_stop"]:
            if a["slow_stop_until"] is not None and now < a["slow_stop_until"]:
                continue
            print(f"DONE {rid} {a['produced']} {len(a['ids'])} 1.0 {now - a['t0']:.1f} cancel 0 0 0 0 0", flush=True)
            note(f"DONE {rid} cancel")
            del active[rid]
            continue
        if not a["toks"]:
            print(f"DONE {rid} {a['produced']} {len(a['ids'])} 1.0 {now - a['t0']:.1f} length 0 0 0 0 0", flush=True)
            note(f"DONE {rid} length")
            del active[rid]
            continue
        t = a["toks"].pop(0)
        a["produced"] += 1
        print(f"T {rid} {t}", flush=True)
        if t == 257:
            fin = "stop"
        elif a["produced"] >= a["max_new"]:
            fin = "length"
        else:
            fin = None
        if fin:
            print(f"DONE {rid} {a['produced']} {len(a['ids'])} 1.0 {now - a['t0']:.1f} {fin} 0 0 0 0 0", flush=True)
            note(f"DONE {rid} {fin}")
            del active[rid]
        else:
            a["t0"] = now

hang_until = 0.0
last = time.monotonic()
while True:
    now = time.monotonic()
    if active:
        advance(now)
    try:
        line = inbox.get(timeout=0.01)
    except queue.Empty:
        continue
    if line is None or line == "QUIT":
        break
    if line.startswith("STOP "):
        rid = int(line.split()[1])
        if rid in active:
            active[rid]["stop"] = True
            delay = active[rid]["slow_stop_delay"]
            if delay is not None:
                active[rid]["slow_stop_until"] = time.monotonic() + delay
            note(f"STOP {rid}")
        else:
            note(f"STOP-UNKNOWN {rid}")
        continue
    if line.startswith(("GEN ", "GENI ")):
        geni = line.startswith("GENI ")
        f = line.split()
        max_new = int(f[1])
        rid = None
        for tok in f[2:]:
            if tok.startswith("rid="):
                rid = int(tok[4:])
        ids_text = f[-1]
        ids = [int(x) for x in ids_text.split(",")]
        note(f"{'GENI' if geni else 'GEN'} rid={rid} len={len(ids)}")
        if rid is None:
            print("ERR this engine runs several conversations: GEN needs rid=<id>", flush=True)
            continue
        if len(active) >= slots:
            print(f"ERR {rid} no free conversation", flush=True)
            print(f"DONE {rid} 0 {len(ids)} 0.0 0.0 cancel 0 0 0 0 0", flush=True)
            continue
        raw_b = bytes(int(x) & 255 for x in ids)
        now0 = time.monotonic()
        if b"HANGALL" in raw_b:
            hang_until = now0 + 3.0
        if b"PREFILLLONG" in raw_b:
            hold_until = now0 + 1.50
            pp_every = 0.04
        elif b"PREFILLSLOW" in raw_b:
            hold_until = now0 + 0.90
            pp_every = 0.06
        elif b"WAITSILENT" in raw_b:
            hold_until = now0 + 0.80
            pp_every = None
        elif b"SLOWSTOP" in raw_b or b"DROPSTOP" in raw_b:
            hold_until = now0 + 2.0
            pp_every = None
        else:
            hold_until = 0.0
            pp_every = None
        slow_stop_delay = 0.35 if b"SLOWSTOP" in raw_b else None
        drop_stop = b"DROPSTOP" in raw_b
        if b"HANGALL" not in raw_b:
            print(f"PP {rid} 0 {len(ids)} 0.0 0.0 0", flush=True)
        active[rid] = {"ids": ids, "max_new": max_new, "toks": reply_for(ids), "produced": 0,
                       "stop": False, "t0": now0, "hold_until": hold_until, "pp_every": pp_every,
                       "next_pp": now0 + pp_every if pp_every is not None else 0.0, "pp_done": 0,
                       "slow_stop_delay": slow_stop_delay, "slow_stop_until": None, "drop_stop": drop_stop}
        note(f"ACTIVE {len(active)}")
        continue
if log:
    log.close()
'''

EXE = "strata-dsv41"


class Dsv41ParallelArgs(unittest.TestCase):
    def test_parallel_flag_comes_from_the_run_config(self):
        cfg = {"arch": "deepseek41", "args": ["--model", "m.gguf", "--max-context", "8192"]}
        self.assertNotIn("--parallel", dsv41_kind.engine_args({**cfg, "parallel": 1}, announce=False))
        self.assertNotIn("--parallel", dsv41_kind.engine_args(cfg, announce=False))
        argv = dsv41_kind.engine_args({**cfg, "parallel": 4}, announce=False)
        self.assertEqual(argv[argv.index("--parallel") + 1], "4")
        argv = dsv41_kind.engine_args({**cfg, "parallel": 16}, announce=False)
        self.assertEqual(argv[argv.index("--parallel") + 1], "8")      # the engine takes at most 8 conversations
        own = dsv41_kind.engine_args({**cfg, "parallel": 4, "args": cfg["args"] + ["--parallel", "2"]}, announce=False)
        self.assertEqual(own[own.index("--parallel") + 1], "2")          # an explicit flag in the args wins


class Dsv41ParallelService(unittest.TestCase):
    def start(self, slots=2):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_dsv41.py"
        script.write_text(FAKE_DSV41, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = server.subprocess.Popen
        extra = ["--parallel", str(slots), "--log", str(self.log)]
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = StrataEngine(EXE, extra)
        self.assertGreaterEqual(self.engine.batch, 1 if slots < 2 else slots)
        if slots > 1:
            self.assertEqual(self.engine.batch, slots)
            self.assertEqual(self.engine.dsv41_multi, slots)
        tok = ByteTokenizer()
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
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

    def chat(self, text, max_tokens=64, stop=None):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "none"}
        if stop:
            body["stop"] = stop
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())

    def test_two_requests_run_together_with_their_own_tokens(self):
        self.start(2)
        out = {}
        def go(key, text):
            out[key] = self.chat(text)
        ta = threading.Thread(target=go, args=("a", "ONE request"))
        tb = threading.Thread(target=go, args=("b", "TWO request"))
        ta.start(); tb.start()
        ta.join(20); tb.join(20)
        self.assertFalse(ta.is_alive() or tb.is_alive())
        self.assertEqual(out["a"]["choices"][0]["message"]["content"], "alpha, done.")
        self.assertEqual(out["b"]["choices"][0]["message"]["content"], "beta, done.")
        log = self.log.read_text().splitlines()
        gens = [x for x in log if x.startswith("GEN ")]
        self.assertEqual(len(gens), 2, log)
        self.assertTrue(all("rid=" in x and "rid=None" not in x for x in gens), gens)
        self.assertIn("ACTIVE 2", log)
        self.assertFalse(any(self.engine.slot_busy), self.engine.slot_busy)

    def test_parallel_requests_wait_for_a_free_slot_and_all_finish(self):
        self.start(2)
        out, errors = {}, []
        def go(k):
            try:
                out[k] = self.chat(("ONE" if k % 2 == 0 else "TWO") + f" request {k}")
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
        threads = [threading.Thread(target=go, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(errors, [])
        self.assertEqual(len(out), 4)
        for k, reply in out.items():
            want = "alpha, done." if k % 2 == 0 else "beta, done."
            self.assertEqual(reply["choices"][0]["message"]["content"], want)
        self.assertFalse(any(self.engine.slot_busy), self.engine.slot_busy)

    def test_an_early_stop_frees_the_rid_slot_and_the_next_request_runs(self):
        self.start(2)
        # a stop string hit before the reply ends makes the client side close the generator: STOP <rid>.
        first = self.chat("ONE request", stop=["l"])
        self.assertEqual(first["choices"][0]["message"]["content"], "a")
        deadline = time.monotonic() + 5
        log = []
        while time.monotonic() < deadline:
            log = self.log.read_text().splitlines()
            if any(x.startswith("STOP ") for x in log):
                break
            time.sleep(0.02)
        self.assertTrue(any(x.startswith("STOP ") for x in log), log)
        self.assertFalse(any(x.startswith("STOP-UNKNOWN") for x in log), log)
        self.assertFalse(any(self.engine.slot_busy), self.engine.slot_busy)
        second = self.chat("TWO request")
        self.assertEqual(second["choices"][0]["message"]["content"], "beta, done.")

    def test_metrics_shows_the_slots_and_reads_ready_multi(self):
        self.start(4)
        self.assertEqual((self.engine.batch, self.engine.dsv41_multi), (4, 4))
        live = self.svc.metrics()["live"]
        self.assertEqual(live["parallel"], 4)
        self.assertEqual(len(live["slots"]), 4)
        self.assertTrue(all(s["state"] == "idle" for s in live["slots"]))

    def test_waiting_slot_survives_sibling_prefill_past_silence_s(self):
        self.start(2)
        born = self.engine.gen
        self.engine.silence_s = 0.30
        out, errors = {}, []

        def go(key, text):
            try:
                out[key] = self.chat(text)
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

        with mock.patch.object(server, "PP_FLOOR_TOK_S", 1e9):
            t1 = threading.Thread(target=go, args=("a", "ONE PREFILLSLOW"))
            t1.start()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if self.log.exists() and "ACTIVE 1" in self.log.read_text():
                    break
                time.sleep(0.02)
            t2 = threading.Thread(target=go, args=("b", "TWO WAITSILENT"))
            t2.start()
            t1.join(20)
            t2.join(20)
        self.assertFalse(t1.is_alive() or t2.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(self.engine.gen, born)
        self.assertTrue(self.engine.alive())
        self.assertEqual(out["a"]["choices"][0]["message"]["content"], "alpha, done.")
        self.assertEqual(out["b"]["choices"][0]["message"]["content"], "beta, done.")

    def test_true_global_hang_still_triggers_engine_silent(self):
        self.start(2)
        self.engine.silence_s = 0.30
        with mock.patch.object(server, "PP_FLOOR_TOK_S", 1e9):
            with self.assertRaises(server.EngineSilent):
                list(self.engine.generate_dsv41_multi(list(b"ONE HANGALL"), 16, {"reasoning_effort": "none"},
                                                      threading.Event()))
        self.assertTrue(self.engine.ended)
        self.assertFalse(self.engine.alive())
        self.assertIn("#481", self.engine.silent_note or "")

    def test_stopped_waiter_drain_survives_sibling_prefill_past_drain_timeout(self):
        self.start(2)
        born = self.engine.gen
        self.engine.silence_s = 5.0
        self.engine.DRAIN_TIMEOUT_S = 0.25
        out, errors = {}, []

        def run_first():
            try:
                out["a"] = self.chat("ONE PREFILLSLOW")
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

        t1 = threading.Thread(target=run_first)
        t1.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if self.log.exists() and "ACTIVE 1" in self.log.read_text():
                break
            time.sleep(0.02)
        gen2 = self.engine.generate_dsv41_multi(list(b"TWO SLOWSTOP"), 16, {"reasoning_effort": "none"},
                                                threading.Event())
        self.assertIsNone(next(gen2))
        gen2.close()
        t1.join(20)
        self.assertFalse(t1.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(self.engine.gen, born)
        self.assertTrue(self.engine.alive())
        self.assertEqual(out["a"]["choices"][0]["message"]["content"], "alpha, done.")
        log = self.log.read_text().splitlines()
        self.assertIn("DONE 2 cancel", log)

    def test_stopped_waiter_with_lost_done_times_out_despite_sibling_output(self):
        self.start(2)
        self.engine.silence_s = 10.0
        self.engine.DRAIN_TIMEOUT_S = 0.25
        errors = []

        def run_first():
            try:
                self.chat("ONE PREFILLLONG")
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
                if hasattr(e, "close"):
                    e.close()

        t1 = threading.Thread(target=run_first)
        t1.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if self.log.exists() and "ACTIVE 1" in self.log.read_text():
                break
            time.sleep(0.02)
        gen2 = self.engine.generate_dsv41_multi(list(b"TWO DROPSTOP"), 16, {"reasoning_effort": "none"},
                                                threading.Event())
        self.assertIsNone(next(gen2))
        t0 = time.monotonic()
        gen2.close()
        elapsed = time.monotonic() - t0
        t1.join(5)
        self.assertFalse(t1.is_alive())
        self.assertLessEqual(elapsed, 3.0 * self.engine.DRAIN_TIMEOUT_S, f"drain hung: {elapsed:.3f}s")
        self.assertGreaterEqual(elapsed, self.engine.DRAIN_TIMEOUT_S)
        self.assertTrue(self.engine.ended)
        self.assertFalse(self.engine.alive())
        self.assertFalse(any(self.engine.slot_busy), self.engine.slot_busy)
        self.assertTrue(errors, "sibling should wake with error when engine ends on drain timeout")


if __name__ == "__main__":
    unittest.main()
