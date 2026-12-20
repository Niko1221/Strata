"""Opt-in checks against a running, single-client Glimmer HTTP server."""
import argparse
import json
import os
import re
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def user(text):
    return dict(role="user", content=text)


def tool(name):
    return dict(type="function", function=dict(
        name=name, description="Return the current warehouse " + name + " for a city.",
        parameters=dict(type="object", properties={"city": {"type": "string"}}, required=["city"])))


P2 = r"""Solve the following problem carefully, showing your reasoning step by step, and conclude with the exact integer answer on the final line as `ANSWER: <number>`.

Problem:
A sequence of integers $a_0, a_1, a_2, \dots$ is defined by $a_0 = 1$, $a_1 = 3$, and for all $n \ge 2$:
$$a_n = 4 a_{n-1} - 3 a_{n-2} + 2^n.$$

1. Find a closed-form formula for $a_n$ for all $n \ge 0$ and verify it for $n = 0, 1, 2, 3$.
2. Compute the exact value of $S = \sum_{k=0}^{10} a_k$.
3. Compute $a_{20} \bmod 1000$.

Give the final answer as the integer $S + (a_{20} \bmod 1000)$.
"""

TOOLS = [tool("inventory"), tool("capacity")]
QUESTION = user("Call inventory for Paris now. Return the exact result, including its verification code.")
RAW = re.compile(r"<\||</?(?:atem:|think>)")


def request(url, messages, stream=False, **kwargs):
    payload = dict(model="muse-glimmer", messages=messages, stream=stream,
                   temperature=0, max_tokens=1024)
    payload.update(kwargs)
    if stream:
        payload["stream_options"] = dict(include_usage=True)
    req = Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
    try:
        response = urlopen(req, timeout=180)
    except HTTPError as exc:
        raise AssertionError(exc.read()) from exc
    with response:
        if not stream:
            result = json.load(response)
            message = result["choices"][0]["message"]
            finish = result["choices"][0]["finish_reason"]
        else:
            assert response.headers.get_content_type() == "text/event-stream"
            message, finish, result, done = {}, None, None, False
            for line in response:
                if not line.strip():
                    continue
                assert line.startswith(b"data: ")
                if line.strip() == b"data: [DONE]":
                    done = True
                    break
                part = json.loads(line[6:])
                assert "error" not in part, part
                if not part["choices"]:
                    assert finish and not result
                    result = part
                    continue
                assert not finish
                choice = part["choices"][0]
                finish = choice["finish_reason"]
                delta = choice["delta"]
                if "role" in delta:
                    message["role"] = delta["role"]
                for key in ("reasoning_content", "content"):
                    if delta.get(key):
                        if key == "reasoning_content":
                            assert not message.get("content") and not message.get("tool_calls")
                        message[key] = message.get(key, "") + delta[key]
                for d in delta.get("tool_calls", []):
                    calls = message.setdefault("tool_calls", [])
                    if d["index"] == len(calls):
                        calls.append(dict(id=d["id"], type=d["type"], function=dict(name="", arguments="")))
                    fn = calls[d["index"]]["function"]
                    for k in fn:
                        fn[k] += d["function"].get(k, "")
            assert done and result and finish
    assert message["role"] == "assistant"
    assert not RAW.search(message.get("content") or "")
    assert not RAW.search(message.get("reasoning_content") or "")
    usage, stats = result["usage"], result["timings"]
    assert usage["total_tokens"] == usage["completion_tokens"] + usage["prompt_tokens"]
    assert usage["prompt_tokens_details"]["cached_tokens"] == stats["cached_tokens"]
    print("stream=%s finish=%s prompt=%d cached=%d prefill_ms=%.3f output=%d tok/s=%.2f" %
          (stream, finish, usage["prompt_tokens"], stats["cached_tokens"], stats["prefill_ms"],
           usage["completion_tokens"], stats["tok_s"]), flush=True)
    return message, finish, stats


@unittest.skipUnless(__name__ == "__main__" or os.getenv("GLIMMER_TEST_URL"), "needs a live model")
class Live(unittest.TestCase):
    def call(self, *args, **kwargs):
        return request(url, *args, **kwargs)

    def check_calls(self, message, finish, cities):
        self.assertEqual(finish, "tool_calls")
        calls = message["tool_calls"]
        self.assertEqual(len({c["id"] for c in calls}), len(cities))
        actual = []
        for c in calls:
            self.assertRegex(c["id"], "^call_.+")
            self.assertEqual(c["type"], "function")
            self.assertEqual(c["function"]["name"], "inventory")
            actual.append(json.loads(c["function"]["arguments"])["city"])
        self.assertCountEqual(actual, cities)

    def test_tools(self):
        for stream in (False, True):
            for thinking in (False, True):
                with self.subTest(stream=stream, thinking=thinking):
                    opts = dict(stream=stream, tools=TOOLS, enable_thinking=thinking)
                    msg, finish, pre = self.call([QUESTION], tool_choice="auto", **opts)
                    self.check_calls(msg, finish, ["Paris"])
                    self.assertEqual(bool(msg.get("reasoning_content")), thinking)
                    args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
                    value = {"Paris": "31 units, verification code PX9287"}[args["city"]]
                    result = dict(role="tool", tool_call_id=msg["tool_calls"][0]["id"], content=value)
                    final, reason, warm = self.call([QUESTION, msg, result], **opts)
                    self.assertGreaterEqual(warm["cached_tokens"], pre["n"] - 8)
                    self.assertEqual(reason, "stop")
                    self.assertIn("PX9287", final["content"])
                    ref, cold_reason, _ = self.call([QUESTION, msg, result], prefix_cache=False, **opts)
                    self.assertEqual((final, reason), (ref, cold_reason))

    def test_choice_and_parallel(self):
        query = user("Call inventory twice in parallel in this turn. Once for Paris and once for Tokyo. "
                     "Send two separate calls before waiting for either result.")
        named = dict(type="function", function=dict(name="inventory"))
        for stream in (False, True):
            for choice in ("required", named):
                for thinking in (True, False):
                    with self.subTest(stream=stream, choice=choice, thinking=thinking):
                        msg, finish, _ = self.call([query], stream, tools=TOOLS,
                                                   tool_choice=choice, enable_thinking=thinking)
                        self.check_calls(msg, finish, ["Paris", "Tokyo"])
                        self.assertEqual(bool(msg.get("reasoning_content")), thinking)
            msg, finish, _ = self.call([user("Reply with just OK.")], stream, tools=TOOLS,
                                       tool_choice="none", enable_thinking=False)
            self.assertNotIn("tool_calls", msg)
            self.assertEqual(finish, "stop")
            self.assertIn("OK", msg["content"])

    def test_channels(self):
        for stream in (False, True):
            for on in (True, False):
                args = dict(chat_template_kwargs=dict(enable_thinking=on))
                msg, finish, _ = self.call([user("What is 37 times 19? Reply in digits only.")],
                                           stream, reasoning_effort="low", **args)
                self.assertEqual(finish, "stop")
                self.assertEqual(bool(msg.get("reasoning_content")), on)
                self.assertIn("703", msg["content"])

    def test_prefix(self):
        system = dict(role="system", content=("The archive is open every day. " * 380) +
                      "\nAnswer arithmetic questions with digits only.")
        first = [system, user("What is 20 plus 12?")]
        more = first + [dict(role="assistant", content="32"), user("Add 5 to that.")]
        other = [system, user("Multiply 9 by 7.")]
        opts = dict(enable_thinking=False, max_tokens=128)
        msg, _, cold = self.call(first, prefix_cache=False, **opts)
        self.assertIn("32", msg["content"])
        self.assertTrue(2000 <= cold["n"] <= 4096)
        self.assertEqual(cold["cached_tokens"], 0)
        for prompt, value in [(more, "37"), (other, "63"), (other, "63")]:
            m, f, warm = self.call(prompt, **opts)
            ref, reason, clean = self.call(prompt, prefix_cache=False, **opts)
            self.assertEqual((m, f), (ref, reason))
            self.assertIn(value, m["content"])
            self.assertGreater(warm["cached_tokens"], cold["n"] - 32)
            self.assertLess(warm["prefill_ms"], clean["prefill_ms"] / 2)

    def test_sampling_and_stop(self):
        prompt = [user("Write a short story about a fish.")]
        opts = dict(temperature=0.8, top_k=32, top_p=0.9, min_p=0.01,
                    seed=8261, max_tokens=32, enable_thinking=False)
        first = self.call(prompt, **opts)[0]["content"]
        self.assertTrue(first)
        self.assertEqual(first, self.call(prompt, True, **opts)[0]["content"])
        self.assertNotEqual(first, self.call(prompt, **dict(opts, seed=237))[0]["content"])
        for stream in (True, False):
            msg, finish, _ = self.call(prompt, stream, stop=[first[5:15]], **opts)
            self.assertEqual((msg["content"], finish), (first[:5], "stop"))

    def test_decode(self):
        msg, finish, stats = self.call([user(P2)], max_tokens=3500, prefix_cache=False)
        self.assertEqual(finish, "stop")
        self.assertIn("258454", msg["content"])
        self.assertEqual(stats["mode"], "graph")
        self.assertGreaterEqual(stats["tok_s"], min_decode)


url = os.getenv("GLIMMER_TEST_URL", "http://127.0.0.1:18000")
min_decode = 0
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=url)
    parser.add_argument("--min-decode", type=float, default=0)
    args, remaining = parser.parse_known_args()
    url, min_decode = args.url, args.min_decode
    unittest.main(argv=[__file__, *remaining], verbosity=2)
