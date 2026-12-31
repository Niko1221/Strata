"""An expert helper that is lost in the middle of a reply (ncx --rhelper): the engine prints `ERR the expert helper ...` and ends, the server starts it again
and goes on with the same request, once.  Driven through the real server with tools/nemochonk_mock_engine.py (--lose-helper).  At most two losses per server
here: the third death in ten minutes is the crash-loop rule's."""
import json
import socket
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path

from serve.test_nemochonk_serve_e2e import EOS, TOOLS, Harness, post_json, post_sse

THINK = "[THINK]Plan: think a little.[/THINK]"
TEXT = THINK + "The answer is 4, hello." + EOS
CALLS = THINK + 'Looking.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": 3}' + EOS
ASK = {"messages": [{"role": "user", "content": "go"}], "seed": 9}


class Lossy(Harness):
    def __init__(self, tmp, script, lose, **kw):
        self.lose = tmp / "lose.json"
        self.lose.write_text(json.dumps(lose), encoding="utf-8")
        super().__init__(tmp, [script], extra_args=["--lose-helper", str(self.lose), *kw.pop("args", [])], **kw)


def streamed(events):
    """The deltas of a chat stream put together: (reasoning, content, {index: [name, arguments]}, finish, usage)."""
    r = c = ""
    calls, finish, usage = {}, None, None
    for ev in events:
        usage = ev.get("usage") or usage
        for ch in ev.get("choices", []):
            d = ch.get("delta") or {}
            r += d.get("reasoning_content") or ""
            c += d.get("content") or ""
            for t in d.get("tool_calls") or []:
                call = calls.setdefault(t["index"], ["", ""])
                call[0] += t["function"].get("name") or ""
                call[1] += t["function"].get("arguments") or ""
            finish = ch.get("finish_reason") or finish
    return r, c, calls, finish, usage


def whole(r):
    m = r["choices"][0]["message"]
    calls = {i: [t["function"]["name"], t["function"]["arguments"]] for i, t in enumerate(m.get("tool_calls") or [])}
    return m.get("reasoning_content") or "", m.get("content") or "", calls, r["choices"][0]["finish_reason"], r["usage"]


def tokens(usage):
    return usage["prompt_tokens"], usage["completion_tokens"]


class HelperLost(unittest.TestCase):
    def pair(self, script, body, cut):
        """The same request undisturbed and with the helper lost after `cut` tokens, not streamed and streamed."""
        url = "/v1/chat/completions"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, Lossy(Path(td), script, [None, cut, None, cut, None]) as h:
            want = whole(post_json(h.base + url, body))
            got = whole(post_json(h.base + url, body))
            sse = streamed(post_sse(h.base + url, {**body, "stream_options": {"include_usage": True}}))
            gens = h.gens()
        for one in (got, sse):
            self.assertEqual(one[:4], want[:4], cut)
            self.assertEqual(tokens(one[4]), tokens(want[4]), cut)             # the prompt counted once, every token of the reply once
        self.assertEqual(len(gens), 5)
        return gens

    def test_text_with_thinking_goes_on_with_the_right_prompt_limit_and_draws(self):
        for cut in (1, 12, 23, 36, 41):
            _, first, second, *_ = self.pair(TEXT, {**ASK, "max_tokens": 200}, cut)
            self.assertEqual(len(second[2]), len(first[2]) + cut)                  # the prompt and what was written
            self.assertEqual(second[2][:len(first[2])], first[2])
            self.assertEqual(int(second[0][1]), int(first[0][1]) - cut)            # max_new counts the tokens already written
            self.assertIn("seed=9", second[0])
            self.assertIn(f"rng_skip={cut}", second[0])
            self.assertNotIn("rng_skip", " ".join(first[0]))

    def test_a_tool_call_in_progress(self):
        for cut in (24, 32, 40, 44, 45, 58, 71):
            self.pair(CALLS, {**ASK, "tools": TOOLS}, cut)

    def test_lost_while_the_prompt_is_read_and_greedy(self):
        _, first, second, *_ = self.pair(TEXT, {**ASK, "temperature": 0}, 0)
        self.assertEqual(second, first)
        _, _, second, *_ = self.pair(TEXT, {**ASK, "temperature": 0}, 20)
        self.assertNotIn("rng_skip", " ".join(second[0]))

    def test_a_stop_string_across_the_loss_and_the_token_limit(self):
        head = len("Plan: think a little.") + 2                                    # [THINK] and [/THINK] are one token each
        self.pair(TEXT, {**ASK, "stop": ["is 4"]}, head + len("The answer is"))
        self.pair(TEXT, {**ASK, "max_tokens": 30}, 25)

    def test_lost_right_at_the_token_limit_asks_for_nothing_more(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, Lossy(Path(td), TEXT, [30]) as h:
            r = whole(post_json(h.base + "/v1/chat/completions", {**ASK, "max_tokens": 30}))
            self.assertEqual((r[3], r[4]["completion_tokens"]), ("length", 30))
            self.assertEqual(len(h.gens()), 1)

    def test_messages_api_tool_use(self):
        body = {"max_tokens": 400, "messages": [{"role": "user", "content": "go"}], "tools": [{"name": "get_weather", "input_schema": TOOLS[0]["function"]["parameters"]}]}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, Lossy(Path(td), CALLS, [None, 60, 60, None]) as h:
            want, got = (post_json(h.base + "/v1/messages", body) for _ in range(2))
            strip = lambda r: [{k: v for k, v in b.items() if k not in ("id", "signature")} for b in r["content"]]
            self.assertEqual(strip(got), strip(want))
            self.assertEqual((got["stop_reason"], got["usage"]["output_tokens"]), ("tool_use", want["usage"]["output_tokens"]))
            evs = post_sse(h.base + "/v1/messages", body)
            self.assertEqual(json.loads("".join(e["delta"].get("partial_json", "") for e in evs if e["_event"] == "content_block_delta")), {"city": "Paris", "days": 3})
            self.assertEqual(sum(e["_event"] == "message_start" for e in evs), 1)
            self.assertFalse([e for e in evs if e["_event"] == "error"])

    def test_only_once_per_request(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, Lossy(Path(td), TEXT, [10, 10, None]) as h:
            with self.assertRaises(urllib.error.HTTPError) as cm:
                post_json(h.base + "/v1/chat/completions", ASK)
            self.assertEqual(cm.exception.code, 503)
            self.assertIn("the expert helper", cm.exception.read().decode())
            self.assertEqual(len(h.gens()), 2)
            self.assertEqual(whole(post_json(h.base + "/v1/chat/completions", ASK))[1].strip(), "The answer is 4, hello.")     # the next request is served

    def test_lost_as_a_reply_ends_the_next_request_is_served(self):
        for _ in range(4):                                                         # a race with the engine's end
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, Lossy(Path(td), TEXT, [42, None]) as h:
                for _ in range(2):
                    self.assertEqual(streamed(post_sse(h.base + "/v1/chat/completions", ASK))[:2], ("Plan: think a little.", "The answer is 4, hello."))

    def test_never_for_a_client_that_has_left(self):
        slow = {"before_load": "sleep 3"}                                          # the time the engine's start takes
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, Lossy(Path(td), TEXT, [10, None], cfg_extra=slow) as h:
            n = len(h.gens()) if h.record_path.exists() else 0
            body = json.dumps({**ASK, "stream": True}).encode()
            s = socket.create_connection(("127.0.0.1", h.port))
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            end = time.time() + 20
            while json.loads(h.lose.read_text() or "[0, 0]") != [None] and time.time() < end:
                time.sleep(0.05)
            time.sleep(0.5)
            s.close()                                                              # while the engine is started again
            time.sleep(5)
            self.assertEqual(len(h.gens()) - n, 1)                                 # nothing was sent for it again
            self.assertEqual(whole(post_json(h.base + "/v1/chat/completions", ASK))[3], "stop")
            self.assertEqual(len(h.gens()) - n, 2)

    def test_a_client_cannot_set_the_draws(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td, Lossy(Path(td), TEXT, [None]) as h:
            post_json(h.base + "/v1/chat/completions", {**ASK, "_strata_rng_skip": 5})
            self.assertNotIn("rng_skip", " ".join(h.gens()[0][0]))


if __name__ == "__main__":
    unittest.main()
