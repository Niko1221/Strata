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
    for rid in sorted(list(active)):
        a = active[rid]
        if now - a["t0"] < STEP:
            continue
        if a["stop"]:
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
        print(f"PP {rid} 0 {len(ids)} 0.0 0.0 0", flush=True)
        active[rid] = {"ids": ids, "max_new": max_new, "toks": reply_for(ids), "produced": 0,
                       "stop": False, "t0": time.monotonic()}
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



class ContinuationArrayIdsTests(unittest.TestCase):
    """Regression proof: Service.run() multi-pass continuations and focused_recovery_prompt
    must handle compact array('i') prompt IDs without TypeError and keep the array('i') fast path."""

    def _make_service(self, passes: list[tuple[str, bool, str]]):
        import array
        import strata_tokenizer as ST
        from serve.server import Service
        from serve.frontend import ChatTemplate

        tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)] + ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        types = [1] * 256 + [3, 3, 4, 4]
        tok = ST.Tokenizer(tokens, [], types, special_ids={"eos": 257})
        encoded_passes = [(tok.encode(txt, parse_special=ps), fin) for txt, ps, fin in passes]
        seen_prompts = []

        class _PassEngine:
            max_context = 4096
            dsv41_multi = 4
            batch = 4
            can_hold = False
            info = {"multi": 4}
            last = {}

            def alive(self):
                return True

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                seen_prompts.append(ids)
                idx = len(seen_prompts) - 1
                toks, finish = encoded_passes[idx]
                self.last = {"finish": finish, "prompt_tokens": len(ids), "reused": 0}
                for t in toks:
                    yield t

        eng = _PassEngine()
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        tp = Path(td.name) / "t.jinja"
        tp.write_text("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n<think>\n", encoding="utf-8")
        svc = Service(eng, tok, ChatTemplate(tp))
        svc.prompts = ST.PromptEncoder(tok, keep=16)
        return svc, tok, seen_prompts, array

    def test_think_eos_ban_continuation_preserves_array_ids(self):
        """Exercises server.py lines 8627 (think_eos_ban) and 8610 (was_banned_step) with array('i')."""
        svc, tok, seen, array = self._make_service([
            ("hmm <|im_end|>", True, "stop"),
            ("x", False, "length"),
            ("ok</think>final answer<|im_end|>", True, "stop"),
        ])
        svc._think_ban_ids = lambda: [257]
        ids = svc.prompts.encode_array("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n")
        self.assertIsInstance(ids, array.array)
        cancel = threading.Event()
        events = [ev for kind, ev in svc.run(ids, True, None, 128, {}, cancel) if kind == "event"]
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(isinstance(p, array.array) and p.typecode == "i" for p in seen))
        content = "".join(getattr(ev, "text", "") for ev in events if getattr(ev, "kind", None) == "content")
        self.assertEqual(content, "final answer")

    def test_reasoning_budget_wrap_continuation_preserves_array_ids(self):
        """Exercises server.py line 8817 (thinking budget wrap-up prompt + seg + extra) with array('i')."""
        svc, tok, seen, array = self._make_service([
            ("long reasoning tokens here", False, "length"),
            ("wrapped answer<|im_end|>", True, "stop"),
        ])
        ids = svc.prompts.encode_array("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n")
        self.assertIsInstance(ids, array.array)
        cancel = threading.Event()
        events = [ev for kind, ev in svc.run(ids, True, None, 128, {"reasoning_budget_tokens": 4}, cancel) if kind == "event"]
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(isinstance(p, array.array) and p.typecode == "i" for p in seen))
        content = "".join(getattr(ev, "text", "") for ev in events if getattr(ev, "kind", None) == "content")
        self.assertEqual(content, "wrapped answer")

    def test_reasoning_close_retry_continuation_preserves_array_ids(self):
        """Exercises server.py line 8657 (reasoning_close_retry prompt + seg + extra) with array('i')."""
        svc, tok, seen, array = self._make_service([
            ("stopped early<|im_end|>", True, "stop"),
            ("retried answer<|im_end|>", True, "stop"),
        ])
        svc._think_ban_ids = lambda: []  # bypass think_eos_ban so reasoning_close_retry fires
        svc.reasoning_close_retry = True
        ids = svc.prompts.encode_array("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n")
        self.assertIsInstance(ids, array.array)
        cancel = threading.Event()
        events = [ev for kind, ev in svc.run(ids, True, None, 128, {}, cancel) if kind == "event"]
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(isinstance(p, array.array) and p.typecode == "i" for p in seen))
        content = "".join(getattr(ev, "text", "") for ev in events if getattr(ev, "kind", None) == "content")
        self.assertEqual(content, "retried answer")

    def test_focused_recovery_prompt_supports_array_ids(self):
        """Exercises server_parts.base.focused_recovery_prompt with array('i') prompt IDs."""
        import array
        import strata_tokenizer as ST
        from serve.server_parts.base import HIGH_EFFORT, LOW_EFFORT, focused_recovery_prompt

        tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)] + ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        types = [1] * 256 + [3, 3, 4, 4]
        tok = ST.Tokenizer(tokens, [], types)
        text = f"<|im_start|>system\n{HIGH_EFFORT}<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
        ids_list = tok.encode(text, parse_special=True)
        ids_arr = array.array("i", ids_list)
        gen = tok.encode("partial", parse_special=False)
        want = focused_recovery_prompt(tok, ids_list, gen)
        got = focused_recovery_prompt(tok, ids_arr, gen)
        self.assertIsNotNone(want)
        self.assertIsInstance(got, array.array)
        self.assertEqual(got.tolist(), want)
        self.assertIn(LOW_EFFORT, tok.decode(got))

if __name__ == "__main__":
    unittest.main()
