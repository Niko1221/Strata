"""serve/preempt.py: STRATA_REQUEST_PRIORITY (the turn by X-Strata-Priority, arrival order within one priority) and
STRATA_PREEMPT (a decoding request pauses for a higher one and resumes from prompt + its tokens).  No GPU: the engine
below answers like StrataEngine.generate's solo path where it matters (stop_when -> STOP, a token or more after it,
DONE "cancel"; a continuing GEN names pen_from), and StrataEngine.generate itself is checked on fake engine lines.

    python -m pytest serve/test_serve_preempt.py -q
"""
from __future__ import annotations

import http.client
import io
import json
import os
import queue
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve import preempt  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import HOLD_KEY, ByteTokenizer, MockEngine, Service, StrataEngine, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LONG_TEXT = "The quick brown fox jumps over the lazy dog, then naps in the sun for a while. " * 3
URGENT_TEXT = "Right away."


def contains(ids, part):
    n = len(part)
    return any(ids[i:i + n] == part for i in range(len(ids) - n + 1))


class PausableEngine:
    """The solo engine for these tests.  The reply is picked by a marker in the prompt.  `stop_when` is asked at each
    token, as StrataEngine.generate does; once it said yes, `overrun` more tokens come (the engine's window) and the
    leg ends with DONE "cancel".  A leg with pen_from continues the reply where the prompt's tail leaves it."""
    can_preempt = True

    def __init__(self, tok, replies, overrun=1):
        self.tok, self.max_context, self.batch = tok, 8192, 0
        self.replies = replies                       # [(marker, reply text)]
        self.end = tok.encode("<|im_end|>", parse_special=True)
        self.overrun = overrun
        self.legs: list[dict] = []
        self.hooks: dict = {}                        # marker -> f(reply position), before each token
        self.last: dict = {}
        self.lock = threading.Lock()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, stop_when=None, pen_from=None):
        ids = list(ids)
        for marker, text in self.replies:
            if contains(ids, self.tok.encode(marker)):
                break
        full = self.tok.encode(text, parse_special=True) + self.end
        at = len(ids) - pen_from if pen_from is not None else 0
        assert full[:at] == ids[len(ids) - at:], "the continued leg's prompt does not end with the reply so far"
        row = {"marker": marker, "prompt": len(ids), "max_new": max_new, "pen_from": pen_from, "at": at,
               "sampling": dict(sampling or {})}
        with self.lock:
            self.legs.append(row)
        sent, finish, stopped_at, k = [], "length", None, at
        try:
            while len(sent) < max_new and k < len(full):
                if cancel.is_set():
                    finish = "cancel"
                    return
                hook = self.hooks.get(marker)
                if hook is not None:
                    hook(k)
                t = full[k]
                k += 1
                sent.append(t)
                if stop_when is not None and stopped_at is None and stop_when():
                    stopped_at = len(sent)
                yield t
                if t in self.end:
                    finish = "stop"
                    return
                if stopped_at is not None and len(sent) >= stopped_at + self.overrun:
                    finish = "cancel"
                    return
        except GeneratorExit:
            finish = "cancel"
            raise
        finally:
            row.update(sent=len(sent), finish=finish, stopped_at=stopped_at)
            self.last = {"finish": finish, "generated": len(sent), "prompt_tokens": len(ids), "prompt_ms": 1.0,
                         "decode_ms": 2.0 * len(sent), "reused": at, "prompt_read": len(ids) - at}


class Base(unittest.TestCase):
    ENV = {"STRATA_REQUEST_PRIORITY": "1", "STRATA_PREEMPT": "1"}

    def setUp(self):
        env = mock.patch.dict(os.environ, self.ENV)
        env.start()
        for k in ("STRATA_REQUEST_PRIORITY", "STRATA_PREEMPT", "STRATA_PREEMPT_MAX_PAUSES"):
            if k not in self.ENV:
                os.environ.pop(k, None)
        self.addCleanup(env.stop)
        beat = mock.patch.object(server, "QUEUE_BEAT_S", 0.05)
        beat.start()
        self.addCleanup(beat.stop)
        self.start(LONG_TEXT)

    def start(self, long_text, overrun=1):
        self.tok = ByteTokenizer()
        self.engine = PausableEngine(self.tok, [("URGENT", URGENT_TEXT), ("OTHER", "Other."), ("LONG", long_text)], overrun=overrun)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.threads: list[threading.Thread] = []

    # -- HTTP
    def post(self, body, priority=None, stream=False):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        headers = {"Content-Type": "application/json"}
        if priority is not None:
            headers["X-Strata-Priority"] = str(priority)
        body = {"messages": [{"role": "user", "content": body.pop("say")}], "reasoning_effort": "none",
                "max_tokens": 1000, "stream": stream, **body}
        c.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        r = c.getresponse()
        data = r.read().decode()
        c.close()
        return r.status, data if stream else json.loads(data)

    def in_thread(self, fn, *a, **kw):
        box = {}

        def go():
            box["r"] = fn(*a, **kw)
        th = threading.Thread(target=go, daemon=True)
        th.start()
        self.threads.append(th)
        return box, th

    def wait_until(self, cond, timeout=10.0):
        end = time.monotonic() + timeout
        while not cond():
            if time.monotonic() > end:
                raise AssertionError("timed out waiting")
            time.sleep(0.005)

    def urgent_at(self, positions, priority=5, hold_s=0.0):
        """At these reply positions of the LONG request, send an URGENT one and wait until it is in line."""
        sent = []

        def hook(k):
            if k in positions and k not in sent:
                sent.append(k)
                self.in_thread(self.post, {"say": "URGENT now", "max_tokens": 50}, priority)
                if isinstance(self.svc.fifo, preempt.PriorityTurn):
                    self.wait_until(lambda: self.svc.fifo.top_waiting is not None and self.svc.fifo.top_waiting >= priority)
                else:
                    self.wait_until(lambda: self.svc.status.get("queued", 0) >= 1)
        self.engine.hooks["LONG"] = hook
        if hold_s:
            self.engine.hooks["URGENT"] = lambda k: k == 0 and time.sleep(hold_s)
        return sent

    def join(self):
        for th in self.threads:
            th.join(30)

    def long_legs(self):
        return [r for r in self.engine.legs if r["marker"] == "LONG"]

    @staticmethod
    def message(reply):
        m = reply["choices"][0]["message"]
        calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []]
        return (m.get("content"), m.get("reasoning_content"), calls, reply["choices"][0]["finish_reason"],
                reply["usage"]["completion_tokens"])


class FlagOff(Base):
    ENV = {}

    def test_the_plain_lock_stays_and_nothing_is_paused(self):
        self.assertIs(type(self.svc.fifo), type(threading.Lock()))
        self.assertFalse(self.svc.preempt)
        self.urgent_at({10})
        code, reply = self.post({"say": "LONG please"}, priority=0)
        self.join()
        self.assertEqual(code, 200)
        self.assertEqual(reply["choices"][0]["message"]["content"], LONG_TEXT)
        self.assertEqual([r["marker"] for r in self.engine.legs], ["LONG", "URGENT"])   # the urgent one waited
        self.assertIsNone(self.engine.legs[0]["stopped_at"])

    def test_preempt_alone_does_nothing_without_priority(self):
        with mock.patch.dict(os.environ, {"STRATA_PREEMPT": "1"}):
            svc = Service(MockEngine(self.tok, "ok"), self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.assertFalse(svc.preempt)
        self.assertIs(type(svc.fifo), type(threading.Lock()))


class PriorityOrder(Base):
    ENV = {"STRATA_REQUEST_PRIORITY": "1"}

    def test_higher_first_and_arrival_order_within_a_level(self):
        self.svc.fifo.acquire()                             # another request holds the turn
        names = [("A", 0), ("B", 5), ("C", 0), ("D", 5), ("E", 1), ("F", -3)]
        self.engine.replies = [(n + "MARK", n) for n, _ in names]
        for i, (name, prio) in enumerate(names):
            cancel = threading.Event()
            cancel._strata_priority = prio
            ids = self.tok.encode(f"<|im_start|>user\n{name}MARK<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
            self.in_thread(lambda ids=ids, c=cancel: list(self.svc.run(ids, False, None, 8, {}, c)))
            self.wait_until(lambda i=i: self.svc.fifo.waiting() == i + 1)
        self.assertEqual(self.svc.status["queued"], len(names))
        self.svc.fifo.release()
        self.join()
        self.assertEqual([r["marker"][0] for r in self.engine.legs], ["B", "D", "E", "A", "C", "F"])
        self.assertFalse(self.svc.fifo.locked())
        self.assertEqual(self.svc.status["queued"], 0)

    def test_priority_alone_never_pauses(self):
        self.urgent_at({10})
        code, reply = self.post({"say": "LONG please"})
        self.join()
        self.assertEqual(reply["choices"][0]["message"]["content"], LONG_TEXT)
        self.assertEqual([r["marker"] for r in self.engine.legs], ["LONG", "URGENT"])

    def test_header_values(self):
        self.assertEqual(preempt.parse_priority(None), 0)
        self.assertEqual(preempt.parse_priority(" 7 "), 7)
        self.assertEqual(preempt.parse_priority("-2"), -2)
        self.assertEqual(preempt.parse_priority("high"), 0)
        self.assertEqual(preempt.parse_priority("99999"), preempt.PRIORITY_MAX)

    def test_a_timed_out_ticket_keeps_its_place_and_a_withdrawn_one_frees_the_line(self):
        turn = preempt.PriorityTurn()
        turn.acquire()
        a, b = turn.enqueue(0), turn.enqueue(0)
        self.assertFalse(turn.wait(b, 0.01))
        self.assertFalse(turn.acquire(blocking=False))     # a newcomer does not jump the line
        turn.release()
        self.assertFalse(turn.wait(b, 0.01))               # a is first
        turn.withdraw(a)
        self.assertTrue(turn.wait(b, 0.5))
        turn.release()
        self.assertFalse(turn.locked())


class Preemption(Base):
    def unpaused(self, body):
        hooks, self.engine.hooks = self.engine.hooks, {}
        code, reply = self.post(dict(body))
        self.engine.hooks, self.engine.legs = hooks, []
        self.assertEqual(code, 200)
        return reply

    def test_the_paused_reply_is_the_unpaused_reply(self):
        base = self.unpaused({"say": "LONG please"})
        for pos in (1, 7, 100, len(LONG_TEXT) - 2):
            with self.subTest(pos=pos):
                self.engine.legs = []
                self.urgent_at({pos})
                code, reply = self.post({"say": "LONG please"})
                self.join()
                self.assertEqual(code, 200)
                self.assertEqual(self.message(reply), self.message(base))
                self.assertEqual(reply["usage"]["completion_tokens"], len(LONG_TEXT) + 1)
                legs = self.long_legs()
                self.assertEqual(len(legs), 2)
                first, second = legs
                self.assertEqual(first["finish"], "cancel")
                self.assertEqual(second["at"], first["sent"])                  # it goes on from every token made
                self.assertEqual(second["max_new"], 1000 - first["sent"])      # with the rest of max_tokens
                self.assertEqual(second["pen_from"], first["prompt"])
                self.assertEqual(second["prompt"], first["prompt"] + first["sent"])
                order = [r["marker"] for r in self.engine.legs]
                self.assertEqual(order, ["LONG", "URGENT", "LONG"])
                hist = self.svc.history[-1] if self.svc.history[-1]["output_tokens"] > 10 else self.svc.history[-2]
                self.assertEqual(hist["engine_generated"], len(LONG_TEXT) + 1)   # both legs' DONEs add up
                self.assertEqual(hist["output_tokens"], len(LONG_TEXT) + 1)
                self.assertFalse(self.svc.fifo.locked())
                self.assertEqual(self.svc.status["queued"], 0)

    def test_the_budget_is_kept_across_the_pause(self):
        base = self.unpaused({"say": "LONG please", "max_tokens": 40})
        self.urgent_at({20})
        code, reply = self.post({"say": "LONG please", "max_tokens": 40})
        self.join()
        self.assertEqual(self.message(reply), self.message(base))
        self.assertEqual(reply["choices"][0]["finish_reason"], "length")
        self.assertEqual(reply["usage"]["completion_tokens"], 40)
        first, second = self.long_legs()
        self.assertEqual(first["sent"] + second["sent"], 40)

    def test_a_stop_string_across_the_pause(self):
        text = "alpha beta gamma STOPWORD delta"
        self.start(text)
        base = self.unpaused({"say": "LONG please", "stop": ["STOPWORD"]})
        self.assertEqual(base["choices"][0]["message"]["content"], "alpha beta gamma ")
        cut = text.index("STOPWORD")
        for pos in (cut + 2, cut + 4, cut - 1):
            with self.subTest(pos=pos):
                self.engine.legs = []
                self.urgent_at({pos})
                code, reply = self.post({"say": "LONG please", "stop": ["STOPWORD"]})
                self.join()
                self.assertEqual(self.message(reply)[:4], self.message(base)[:4])
                self.assertEqual(len(self.long_legs()), 2)

    def test_thinking_and_a_tool_call_across_the_pause(self):
        text = ("I should look the weather up for Paris before I answer.</think>\n\n<tool_call>\n<function=get_weather>\n"
                "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>")
        self.start(text)
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}}}}]
        body = {"say": "LONG weather?", "tools": tools, "reasoning_effort": "low"}
        base = self.unpaused(body)
        content, reasoning, calls, finish, _ = self.message(base)
        self.assertEqual(calls, [("get_weather", {"city": "Paris"})])
        self.assertTrue(reasoning)
        for pos in (5, text.index("</think>") + 3, text.index("Paris\n</param") + 2, len(text) - 3):
            with self.subTest(pos=pos):
                self.engine.legs = []
                self.urgent_at({pos})
                code, reply = self.post(dict(body))
                self.join()
                self.assertEqual(self.message(reply), self.message(base))
                self.assertEqual(len(self.long_legs()), 2)

    def test_the_stream_stays_open_and_valid_while_paused(self):
        _, base = self.post({"say": "LONG please"}, stream=True)
        self.engine.legs = []
        self.urgent_at({30}, hold_s=0.4)                    # the urgent request takes a while: keep-alives meanwhile
        code, raw = self.post({"say": "LONG please"}, stream=True)
        self.join()
        self.assertEqual(code, 200)
        lines = [x for x in raw.split("\n") if x]
        datas = [x for x in lines if x.startswith("data: ")]
        self.assertEqual(datas[-1], "data: [DONE]")
        chunks = [json.loads(x[6:]) for x in datas[:-1]]
        text = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
        self.assertEqual(text, LONG_TEXT)
        finish = [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices") and c["choices"][0].get("finish_reason")]
        self.assertEqual(finish, ["stop"])
        first_data = next(i for i, x in enumerate(lines) if x.startswith("data: {"))
        self.assertTrue(any(x.startswith(":") for x in lines[first_data:]), "no keep-alive while paused")
        self.assertEqual([r["marker"] for r in self.engine.legs], ["LONG", "URGENT", "LONG"])
        base_text = "".join((json.loads(x[6:])["choices"][0]["delta"].get("content") or "")
                            for x in base.split("\n") if x.startswith("data: {") and json.loads(x[6:]).get("choices"))
        self.assertEqual(text, base_text)

    def test_the_paused_request_goes_back_to_the_head_of_its_priority(self):
        """An equal-priority request that was already waiting when the pause came still waits for the paused one."""
        urgent = self.urgent_at({10})

        def hook(k):
            if k == 5:
                self.in_thread(self.post, {"say": "OTHER one", "max_tokens": 20}, 0)
                self.wait_until(lambda: self.svc.fifo.waiting() == 1)
            first(k)
        first = self.engine.hooks["LONG"]
        self.engine.hooks["LONG"] = hook
        code, reply = self.post({"say": "LONG please"})
        self.join()
        self.assertEqual(urgent, [10])
        self.assertEqual(reply["choices"][0]["message"]["content"], LONG_TEXT)
        self.assertEqual([r["marker"] for r in self.engine.legs], ["LONG", "URGENT", "LONG", "OTHER"])

    def test_equal_or_lower_priority_does_not_pause(self):
        for prio in (0, -1):
            with self.subTest(prio=prio):
                self.engine.legs = []
                self.urgent_at({10}, priority=prio)
                code, reply = self.post({"say": "LONG please"}, priority=0)
                self.join()
                self.assertEqual(reply["choices"][0]["message"]["content"], LONG_TEXT)
                self.assertEqual([r["marker"] for r in self.engine.legs], ["LONG", "URGENT"])

    def test_the_pause_cap(self):
        with mock.patch.dict(os.environ, {"STRATA_PREEMPT_MAX_PAUSES": "1"}):
            self.start(LONG_TEXT)
        self.assertEqual(self.svc.preempt_max_pauses, 1)
        self.urgent_at({10, 60})
        code, reply = self.post({"say": "LONG please"})
        self.join()
        self.assertEqual(reply["choices"][0]["message"]["content"], LONG_TEXT)
        self.assertEqual([r["marker"] for r in self.engine.legs], ["LONG", "URGENT", "LONG", "URGENT"])

    def test_a_cap_of_zero_never_pauses(self):
        with mock.patch.dict(os.environ, {"STRATA_PREEMPT_MAX_PAUSES": "0"}):
            self.start(LONG_TEXT)
        self.urgent_at({10})
        self.post({"say": "LONG please"})
        self.join()
        self.assertEqual([r["marker"] for r in self.engine.legs], ["LONG", "URGENT"])

    def test_structured_output_is_paused_and_still_validates(self):
        """structured.py has no grammar state in the engine: the answer is validated whole at the end, so a pause
        cannot cut it.  Paused or not, the same JSON comes back."""
        doc = {"title": "A plan", "steps": ["one", "two", "three"], "note": "x" * 60}
        self.start(json.dumps(doc))
        body = {"say": "LONG json", "response_format": {"type": "json_object"}}
        base = self.unpaused(body)
        self.urgent_at({25})
        code, reply = self.post(dict(body))
        self.join()
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(reply["choices"][0]["message"]["content"]), doc)
        self.assertEqual(self.message(reply), self.message(base))
        self.assertEqual(len(self.long_legs()), 2)

    def test_two_tokens_after_the_stop_are_kept(self):
        self.start(LONG_TEXT, overrun=3)
        self.urgent_at({12})
        code, reply = self.post({"say": "LONG please"})
        self.join()
        self.assertEqual(reply["choices"][0]["message"]["content"], LONG_TEXT)
        first, second = self.long_legs()
        self.assertEqual(first["sent"], first["stopped_at"] + 3)
        self.assertEqual(second["at"], first["sent"])


class PausedClientLeaves(Base):
    def run_long(self, cancel):
        ids = self.tok.encode("<|im_start|>user\nLONG<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
        cancel._strata_priority = 0
        return self.svc.run(ids, False, None, 500, {}, cancel)

    def start_urgent(self, gate):
        def hook(k):
            if k == 10:
                c = threading.Event()
                c._strata_priority = 5
                ids = self.tok.encode("<|im_start|>user\nURGENT<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
                self.in_thread(lambda: list(self.svc.run(ids, False, None, 50, {}, c)))
                self.wait_until(lambda: self.svc.fifo.top_waiting == 5)
        self.engine.hooks["LONG"] = hook
        self.engine.hooks["URGENT"] = lambda k: k == 0 and gate.wait(10)

    def settled(self):
        self.join()
        self.assertFalse(self.svc.fifo.locked())
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertFalse(self.svc.status["busy"])
        self.assertEqual([r["marker"] for r in self.engine.legs], ["LONG", "URGENT"])    # never resumed

    def test_cancel_while_paused(self):
        gate, cancel = threading.Event(), threading.Event()
        self.start_urgent(gate)
        run = self.run_long(cancel)
        events = []
        box, th = self.in_thread(lambda: [events.append(x) for x in run])
        self.wait_until(lambda: any(r["marker"] == "URGENT" for r in self.engine.legs))
        self.wait_until(lambda: any(k == "ping" for k, _ in events[-1:]))
        self.assertEqual(self.svc.status["queued"], 1)          # the paused request counts as queued
        cancel.set()
        time.sleep(0.1)
        self.assertTrue(th.is_alive())                          # it waits for the turn to settle under it
        gate.set()
        th.join(10)
        done = [x for k, x in events if k == "done"]
        self.assertEqual(done[-1]["finish"], "cancel")
        self.settled()
        rec = self.svc.history[-1]
        self.assertEqual(rec["finish"], "cancel")
        self.assertEqual(rec["engine_generated"], self.long_legs()[0]["sent"])

    def test_the_stream_closed_while_paused(self):
        gate, cancel = threading.Event(), threading.Event()
        self.start_urgent(gate)
        run = self.run_long(cancel)
        result = {}

        def consume():
            for kind, _ in run:
                if kind == "ping" and any(r["marker"] == "URGENT" for r in self.engine.legs):
                    threading.Timer(0.2, gate.set).start()
                    run.close()                                  # the HTTP layer's close on a dead socket
                    result["closed"] = True
                    return
        self.in_thread(consume)
        self.join()
        self.assertTrue(result.get("closed"))
        self.settled()
        rec = self.svc.history[-1]
        self.assertEqual(rec["finish"], "disconnect")
        self.assertEqual(rec["engine_generated"], self.long_legs()[0]["sent"])   # its own leg only, not the other's


class Pieces(unittest.TestCase):
    def test_leg_sampling(self):
        s = {"temperature": 0.7, "seed": 41, HOLD_KEY: (100, 9)}
        leg = preempt.leg_sampling(s, [1, 2, 3], 1, HOLD_KEY)
        self.assertEqual(leg[HOLD_KEY], (97, 9))
        self.assertEqual(leg["seed"], 42)
        self.assertEqual(preempt.leg_sampling(s, [1, 2, 3], 2, HOLD_KEY)["seed"], 43)
        self.assertNotIn(HOLD_KEY, preempt.leg_sampling(s, [1, 9, 3], 1, HOLD_KEY))   # </think> came: no hold
        self.assertEqual(s[HOLD_KEY], (100, 9))                                        # the caller's dict is not changed
        self.assertNotIn("seed", preempt.leg_sampling({"temperature": 1.0}, [1], 1, HOLD_KEY))
        self.assertEqual(preempt.leg_sampling({"seed": 0x7FFFFFFF}, [1], 1, HOLD_KEY)["seed"], 1)

    def test_eligible(self):
        svc = mock.Mock()
        svc.preempt, svc.fifo = True, preempt.PriorityTurn()
        svc.engine.can_preempt = True
        self.assertTrue(preempt.eligible(svc, {}, None))
        self.assertFalse(preempt.eligible(svc, {}, "/tmp/emb.sve"))
        self.assertFalse(preempt.eligible(svc, {"logprobs": True}, None))
        self.assertFalse(preempt.eligible(svc, {"strata_img_keys": ["ab"]}, None))
        svc.engine.can_preempt = False
        self.assertFalse(preempt.eligible(svc, {}, None))
        svc.engine = MockEngine(ByteTokenizer(), "ok")
        self.assertFalse(preempt.eligible(svc, {}, None))
        svc.engine, svc.preempt = mock.Mock(can_preempt=True), False
        self.assertFalse(preempt.eligible(svc, {}, None))

    def test_strata_engine_can_preempt(self):
        e = StrataEngine.__new__(StrataEngine)
        e.can_stop, e.batch = True, 0
        self.assertTrue(e.can_preempt)
        for attr in ("split_engine", "hy4_engine", "inkling_engine"):
            e2 = StrataEngine.__new__(StrataEngine)
            e2.can_stop, e2.batch = True, 0
            setattr(e2, attr, True)
            self.assertFalse(e2.can_preempt, attr)
        e.batch = 2
        self.assertFalse(e.can_preempt)
        e.batch, e.can_stop = 0, False
        self.assertFalse(e.can_preempt)


class FakeProc:
    def __init__(self):
        self.stdin = io.StringIO()

    def poll(self):
        return None


class StrataEngineStopWhen(unittest.TestCase):
    """StrataEngine.generate's own stop_when: one STOP, the tokens after it still come, DONE "cancel" is the end."""

    def engine(self):
        e = StrataEngine.__new__(StrataEngine)
        e.alive = lambda: True
        e.batch, e.multi, e.silence_s, e.can_stop = 0, 0, 0, True
        e.lines = queue.Queue()
        e.proc = FakeProc()
        e.sampling_keys = lambda sampling, **kw: ""
        e.exit_code = lambda: 1
        return e

    def patches(self):
        return (mock.patch.object(server.bias_api, "validate_request", lambda *a, **k: None),
                mock.patch.object(server, "refuse_for_split", lambda *a, **k: None),
                mock.patch.object(server, "ENGINE_STALL_S", 0))

    def test_stop_when_sends_one_stop_and_keeps_the_tokens_after_it(self):
        e = self.engine()
        for line in ("T 5", "T 6", "T 7", "DONE 3 3 1.0 1.0 cancel"):
            e.lines.put(line)
        asked = []
        p1, p2, p3 = self.patches()
        with p1, p2, p3:
            got = list(e.generate([1, 2, 3], 8, {}, threading.Event(), stop_when=lambda: asked.append(1) or True,
                                  pen_from=2))
        self.assertEqual(got, [5, 6, 7])
        self.assertEqual(len(asked), 1)                            # asked until it said yes
        self.assertEqual(e.proc.stdin.getvalue().count("STOP\n"), 1)
        self.assertTrue(e.proc.stdin.getvalue().startswith("GEN 8 pen_from=1 1,2,3\n"))
        self.assertEqual(e.last["finish"], "cancel")

    def test_closed_after_its_stop_sends_no_second_stop(self):
        e = self.engine()
        e.lines.put("T 5")
        p1, p2, p3 = self.patches()
        with p1, p2, p3:
            gen = e.generate([1, 2, 3], 8, {}, threading.Event(), stop_when=lambda: True)
            self.assertEqual(next(gen), 5)
            e.lines.put("T 6")
            e.lines.put("DONE 2 3 1.0 1.0 cancel")
            gen.close()
        self.assertEqual(e.proc.stdin.getvalue().count("STOP\n"), 1)

    def test_no_stop_during_the_prompt_read(self):
        """Only decode is paused: stop_when is asked at a token, never at a prompt chunk (PP)."""
        e = self.engine()
        for line in ("PP 512 4096 10.0", "PP 1024 4096 10.0"):
            e.lines.put(line)
        asked = []
        p1, p2, p3 = self.patches()
        with p1, p2, p3:
            gen = e.generate([1, 2, 3], 8, {}, threading.Event(), stop_when=lambda: asked.append(1) or True)
            self.assertIsNone(next(gen))
            self.assertIsNone(next(gen))
            self.assertEqual(asked, [])
            self.assertNotIn("STOP", e.proc.stdin.getvalue())
            e.lines.put("T 5")
            self.assertEqual(next(gen), 5)
            self.assertEqual(asked, [1])
            e.lines.put("DONE 1 3 1.0 1.0 cancel")
            self.assertEqual(list(gen), [])
        self.assertEqual(e.proc.stdin.getvalue().count("STOP\n"), 1)

    def test_without_stop_when_the_line_is_as_before(self):
        e = self.engine()
        e.lines.put("DONE 0 3 1.0 1.0 stop")
        p1, p2, p3 = self.patches()
        with p1, p2, p3:
            list(e.generate([1, 2, 3], 8, {}, threading.Event()))
        self.assertEqual(e.proc.stdin.getvalue(), "GEN 8 1,2,3\n")


if __name__ == "__main__":
    unittest.main()
