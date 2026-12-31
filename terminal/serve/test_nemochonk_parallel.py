"""NemoChonk SYCL `--parallel N` (READY ... multi=N):

The engine runs several conversations at once and tags every line with the request's rid:
`GEN <max_new> [keys] rid=<id> <ids>`, `T <rid> <tok>`, `PP <rid> ...`, `DONE <rid> ...`,
`ERR <rid> ...`, and `STOP <rid>`.  A fake `strata-nemochonk` behind the real StrataEngine and
Service checks that `nemochonk_kind.engine_args` adds `--parallel` on SYCL, `StrataEngine` parses
`multi=N`, sends `rid=<id>` with each request, routes each reply's tokens to that request, runs
up to N requests together, frees a slot after `STOP <rid>`, and keeps `--parallel 1` unchanged."""
from __future__ import annotations

import collections
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import nemochonk_kind, server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service, StrataEngine, serve

FAKE_NEMOCHONK = r'''import queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--parallel") + 1]) if "--parallel" in args else 1
log_path = args[args.index("--log") + 1] if "--log" in args else None
log = open(log_path, "a") if log_path else None
def note(s):
    if log:
        log.write(s + "\n"); log.flush()
STEP = 0.04
print("INFO engine=ncsy-serve-0 arch=nemochonk backend=sycl gpus=2 blocks=40 vocab=262144 chunk=2048 vram_experts=14336/14336 expert_slots=14336 experts=14336 expert_cache_mib=0 mtp=0 images=0 prefix_cache=1", flush=True)
if slots > 1:
    print(f"READY 4096 stop multi={slots}", flush=True)
else:
    print("READY 4096 stop", flush=True)

inbox = queue.Queue()
def reader():
    for raw in sys.stdin:
        l = raw.strip()
        if not l:
            continue
        if l in ("QUIT", "EXIT"):
            inbox.put("QUIT")
            break
        inbox.put(l)
    inbox.put(None)
threading.Thread(target=reader, daemon=True).start()

active = {}
def reply_for(ids):
    b = bytes(int(x) & 255 for x in ids)
    if b"ONE" in b:
        return list(b"alpha, done.") + [257]
    if b"TWO" in b:
        return list(b"beta, done.") + [257]
    return list(b"ok, done.") + [257]

def advance(now):
    for rid in sorted(list(active)):
        a = active[rid]
        if now - a["t0"] < STEP:
            continue
        if a["stop"]:
            print(f"DONE {rid} {a['produced']} {len(a['ids'])} 1.0 {now - a['t0']:.1f} stopped 0 0 0 0 0 0 0", flush=True)
            note(f"DONE {rid} stopped")
            del active[rid]
            continue
        if not a["toks"]:
            print(f"DONE {rid} {a['produced']} {len(a['ids'])} 1.0 {now - a['t0']:.1f} length 0 0 0 0 0 0 0", flush=True)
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
            print(f"DONE {rid} {a['produced']} {len(a['ids'])} 1.0 {now - a['t0']:.1f} {fin} 0 0 0 0 0 0 0", flush=True)
            note(f"DONE {rid} {fin}")
            del active[rid]
        else:
            a["t0"] = now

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
            note(f"STOP {rid}")
        else:
            note(f"STOP-UNKNOWN {rid}")
        continue
    if line.startswith("GEN "):
        f = line.split()
        max_new = int(f[1])
        rid = None
        for tok in f[2:]:
            if tok.startswith("rid="):
                rid = int(tok[4:])
        ids = [int(x) for x in f[-1].split(",")]
        note(f"GEN rid={rid} len={len(ids)}")
        if slots == 1:
            for t in reply_for(ids)[:max_new]:
                print(f"T {t}", flush=True)
            print(f"DONE {min(max_new, len(reply_for(ids)))} {len(ids)} 1.0 1.0 stop 0 0 0 0 0 0 0", flush=True)
            continue
        if rid is None:
            print("ERR GEN needs rid=<id>", flush=True)
            continue
        if len(active) >= slots:
            print(f"ERR {rid} no free conversation", flush=True)
            print(f"DONE {rid} 0 {len(ids)} 0.0 0.0 cancel 0 0 0 0 0 0 0", flush=True)
            continue
        print(f"PP {rid} 0 {len(ids)} 0.0 0.0 0", flush=True)
        active[rid] = {"ids": ids, "max_new": max_new, "toks": reply_for(ids), "produced": 0,
                       "stop": False, "t0": time.monotonic()}
        note(f"ACTIVE {len(active)}")
if log:
    log.close()
'''

EXE = "strata-nemochonk"


class NemochonkParallelArgs(unittest.TestCase):
    def test_sycl_parallel_keeps_its_own_limit_and_explicit_flag(self):
        cfg = {"arch": "nemochonk", "backend": "sycl", "args": ["--model", "m.gguf", "--ctx", "8192"]}
        self.assertNotIn("--parallel", nemochonk_kind.engine_args({**cfg, "parallel": 1}, announce=False))
        self.assertNotIn("--parallel", nemochonk_kind.engine_args(cfg, announce=False))
        argv = nemochonk_kind.engine_args({**cfg, "parallel": 4}, announce=False)
        self.assertEqual(argv[argv.index("--parallel") + 1], "4")
        argv = nemochonk_kind.engine_args({**cfg, "parallel": 16}, announce=False)
        self.assertEqual(argv[argv.index("--parallel") + 1], "8")
        own = nemochonk_kind.engine_args({**cfg, "parallel": 4, "args": cfg["args"] + ["--parallel", "2"]}, announce=False)
        self.assertEqual(own[own.index("--parallel") + 1], "2")
        cuda_cfg = {**cfg, "backend": "cuda", "parallel": 4}
        # The community CUDA GGUF engine cannot honor this explicit request.
        with self.assertRaisesRegex(ValueError, "ncx pack"):
            nemochonk_kind.engine_args(cuda_cfg, announce=False)


class ParallelStatus(unittest.TestCase):
    def test_first_token_updates_only_the_newest_live_request(self):
        tok = ByteTokenizer()
        engine = server.MockEngine(tok, "ok", max_context=4096)
        engine.batch = 2
        engine.prefill_tok_s_mean = 123.0
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        now = time.time()
        older = {"busy": True, "phase": "reading the prompt", "prompt_tokens": 4,
                 "generated": 0, "started": now, "first_token": None, "max_tokens": 64}
        newest = {**older, "prompt_tokens": 8}
        svc.live_reqs[id(older)] = (older, collections.deque(maxlen=32))
        svc.live_reqs[id(newest)] = (newest, collections.deque(maxlen=32))
        svc.status.update(newest)

        svc._note(1, [], older, svc.live_reqs[id(older)][1])
        self.assertEqual(svc.status["generated"], 0)
        self.assertIsNone(svc.status["first_token"])

        svc._note(1, [], newest, svc.live_reqs[id(newest)][1])
        self.assertEqual(svc.status, {**newest, "queued": 0})
        self.assertEqual(svc._prefill_tok_s_mean(), 0.0)
        self.assertEqual(svc.metrics()["live"]["state"], "generating")


class NemochonkParallelService(unittest.TestCase):
    def start(self, slots=2):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_ncsy.py"
        script.write_text(FAKE_NEMOCHONK, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = server.subprocess.Popen
        extra = ["--parallel", str(slots), "--log", str(self.log)]
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = StrataEngine(EXE, extra)
        self.assertTrue(self.engine.nemochonk_engine)
        if slots > 1:
            self.assertEqual(self.engine.batch, slots)
            self.assertEqual(self.engine.dsv41_multi, slots)
        else:
            self.assertEqual(self.engine.dsv41_multi, 0)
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

    def test_early_stop_frees_rid_slot_and_next_request_runs(self):
        self.start(2)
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

    def test_single_slot_keeps_plain_protocol(self):
        self.start(1)
        reply = self.chat("ONE request")
        self.assertEqual(reply["choices"][0]["message"]["content"], "alpha, done.")


if __name__ == "__main__":
    unittest.main()
