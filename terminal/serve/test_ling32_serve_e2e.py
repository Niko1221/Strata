"""End-to-end tests of serve/server.py driving tools/ling32_mock_engine.py (the strata-ling32 --serve protocol), with Ling-3.2-Air's REAL chat template and a small byte-level
tokenizer converted through tools/ling32_tokenizer.py:

- chat completions, non-streaming and SSE; Anthropic /v1/messages and the Responses API
- thinking: off by default (the prompt ends `<think></think>`), a request's reasoning_effort / enable_thinking turns it on (`<think>`), reasoning_content in both shapes,
  the run config's `thinking: on` as the default, and the request winning over it
- tool calls: Ling's XML spelling to OpenAI tool_calls / Anthropic tool_use, streamed and not, finish_reason tool_calls, the history rendered back in Ling's spelling
- the GEN line the engine got (temperature / top_p / top_k only), the 400s (logprobs, logit_bias, min_p, penalties), the model alias
- the stats: /metrics engine.ling32, /v1/status ling32, the request history
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import psutil

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

import ling32_tokenizer
import strata_tokenizer

TEMPLATE = TERMINAL / "tests" / "data" / "ling32" / "chat_template.jinja"
ROLE_END = "<|role_end|>"
SPECIAL = ("<|endoftext|>", ROLE_END, "<role>", "</role>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<tool_response>", "</tool_response>")
CALL = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>"
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
                                          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def small_tokenizer(tok_dir: Path):
    """The real file's shape (one Split, NFC, special and plain added tags) on a 256-byte vocabulary and a few merges."""
    b2u = strata_tokenizer.bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    merges = []
    for a, b in (("h", "e"), ("he", "l"), ("hel", "l"), ("hell", "o")):
        merges.append(f"{a} {b}")
        vocab[a + b] = len(vocab)
    n = len(vocab)
    added = [{"id": n + i, "content": t, "special": t in SPECIAL} for i, t in enumerate(SPECIAL + TAGS)]
    hf = {"version": "1.0", "added_tokens": added, "normalizer": {"type": "NFC"},
          "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": strata_tokenizer.LING32_PATTERN}, "behavior": "Isolated", "invert": False},
                                                                    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
          "model": {"type": "BPE", "vocab": vocab, "merges": merges}}
    ids = {a["content"]: a["id"] for a in added}
    cfg = ling32_tokenizer.convert(hf, TEMPLATE.read_text(encoding="utf-8"), tok_dir, eos=ids[ROLE_END], pad=ids["<|endoftext|>"])
    tokens = [None] * (max(ids.values()) + 1)
    for t, i in json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8")).items():
        tokens[i] = t
    types = json.loads((tok_dir / "token_type.json").read_text())
    merges_txt = (tok_dir / "merges.txt").read_text(encoding="utf-8").split("\n")
    return strata_tokenizer.Tokenizer(tokens, merges_txt, types, cfg["pre"], cfg["special_ids"], normalizer=cfg["normalizer"]), ids


def post_json(url, body, headers=None, timeout=30.0):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_error(url, body):
    try:
        post_json(url, body)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))
    raise AssertionError("expected an HTTP error")


def get_json(url, timeout=10.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_sse(url, body, timeout=30.0):
    """The events (parsed JSON of each `data:` line, with the `event:` name in "_event" when there is one) of a streamed request."""
    req = urllib.request.Request(url, data=json.dumps({**body, "stream": True}).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    events, name = [], None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ev = json.loads(payload)
                if name:
                    ev["_event"] = name
                events.append(ev)
    return events


class Harness:
    def __init__(self, tmp: Path, scripts: list[str], *, tier: str = "hybrid", thinking: str | None = None, env: dict | None = None, extra_args: list | None = None, cfg_extra: dict | None = None):
        self.tmp = tmp
        self.tok_dir = tmp / "tok"
        self.tok, self.ids = small_tokenizer(self.tok_dir)
        self.record_path = tmp / "gens.log"
        script_path = tmp / "scripts.json"
        script_path.write_text(json.dumps([self.tok.encode(s, parse_special=True) for s in scripts]), encoding="utf-8")
        mock = TERMINAL / "tools" / "ling32_mock_engine.py"
        if os.name == "nt":
            self.exe = tmp / "strata-ling32.bat"
            self.exe.write_text(f'@echo off\r\n"{sys.executable}" "{mock}" %*\r\n', encoding="utf-8")
        else:
            self.exe = tmp / "strata-ling32"
            self.exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{mock}" "$@"\n', encoding="utf-8")
            self.exe.chmod(0o755)
        self.port = _free_port()
        model_file = tmp / "Ling-3.2-Air-SQ-96.strata"
        model_file.write_bytes(b"STRATA\x00\x01")
        cfg = {"exe": str(self.exe), "arch": "ling32", "tokenizer": str(self.tok_dir), "model_name": "ling-3.2-air-sq-96",
               "args": ["--model", str(model_file), "--ctx", "32768", "--tier", tier, "--script", str(script_path), "--record", str(self.record_path), *(extra_args or [])],
               "host": "127.0.0.1", "port": self.port, "open_browser": False}
        if thinking:
            cfg["thinking"] = thinking
        cfg.update(cfg_extra or {})
        self.cfg_path = tmp / "run.json"
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        self.env = env or {}
        self.proc = None
        self.base = f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(TERMINAL)
        env["STRATA_DATA_DIR"] = str(self.tmp / "data")
        env["LING32_MOCK_END_IDS"] = f"{self.ids[ROLE_END]},{self.ids['<|endoftext|>']}"
        env["LING32_MOCK_PAD_ID"] = str(self.ids["<|image_pad|>"])
        env.update(self.env)
        log_path = self.tmp / "serve.log"
        with log_path.open("wb") as log:
            self.proc = subprocess.Popen(
                [sys.executable, str(TERMINAL / "serve" / "server.py"), "--engine", "strata",
                 "--config", str(self.cfg_path), "--host", "127.0.0.1", "--port", str(self.port), "--no-api-key"],
                stdout=log, stderr=subprocess.STDOUT, env=env,
            )
        deadline = time.time() + 30.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=1.0) as r:
                    if r.status == 200:
                        return self
            except Exception:
                if self.proc.poll() is not None:
                    self.__exit__()
                    log = log_path.read_text(encoding="utf-8", errors="replace")
                    raise RuntimeError(f"server exited early ({self.proc.returncode}):\n{log}")
                time.sleep(0.1)
        self.__exit__()
        log = log_path.read_text(encoding="utf-8", errors="replace")
        raise RuntimeError(f"server did not become healthy in time:\n{log}")

    def __exit__(self, *_exc):
        if self.proc is None or self.proc.poll() is not None:
            return
        children = []
        if os.name == "nt":
            # Windows terminate() leaves the mock engine holding the fixture files.
            try:
                children = psutil.Process(self.proc.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                pass
        self.proc.terminate()
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        if children:
            psutil.wait_procs(children, timeout=5)

    def gens(self):
        """The GEN lines the engine got: [(head words, prompt text)]."""
        out = []
        for line in self.record_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            ids = [int(x) for x in parts[-1].split(",")]
            out.append((parts[:-1], self.tok.decode(ids)))
        return out


class LingServeE2E(unittest.TestCase):
    def test_thinking_off_by_default_and_the_gen_keys(self):
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), ["Hello there!" + ROLE_END]) as h:
            r = post_json(f"{h.base}/v1/chat/completions", {"model": "ling-3.2-air", "messages": [{"role": "user", "content": "Say hi"}]})
            msg = r["choices"][0]["message"]
            self.assertEqual(msg["content"], "Hello there!")
            self.assertFalse(msg.get("reasoning_content"))
            self.assertEqual(r["choices"][0]["finish_reason"], "stop")
            head, prompt = h.gens()[0]
            self.assertTrue(prompt.endswith("<role>ASSISTANT</role>\n<think></think>"), prompt[-60:])      # the template's own default is ON: serve passes enable_thinking
            self.assertIn("detailed thinking off", prompt)
            self.assertEqual(head[:1], ["GEN"])
            self.assertEqual(head[2:], ["temperature=0.6", "top_p=0.95", "top_k=20"])                     # the model card's sampling, and no key the engine would refuse
            # a request's own sampling replaces the card's; unsupported keys are a 400, never sent
            post_json(f"{h.base}/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "temperature": 0.2, "top_p": 0.5, "top_k": 7, "seed": 9})
            self.assertEqual(h.gens()[1][0][2:], ["temperature=0.2", "top_p=0.5", "top_k=7", "seed=9"])

    def test_thinking_on_per_request_reasoning_content(self):
        script = "Plan: call nothing.</think>\n\nThe answer is 4." + ROLE_END
        for body_extra, label in (({"reasoning_effort": "high"}, "reasoning_effort"), ({"chat_template_kwargs": {"enable_thinking": True}}, "chat_template_kwargs")):
            with tempfile.TemporaryDirectory() as td, Harness(Path(td), [script]) as h:
                r = post_json(f"{h.base}/v1/chat/completions", {"messages": [{"role": "user", "content": "2+2?"}], **body_extra})
                msg = r["choices"][0]["message"]
                self.assertEqual(msg.get("reasoning_content", "").strip(), "Plan: call nothing.", label)
                self.assertEqual(msg["content"].strip(), "The answer is 4.", label)
                prompt = h.gens()[0][1]
                self.assertTrue(prompt.endswith("<role>ASSISTANT</role>\n<think>"), label)
                self.assertIn("detailed thinking on", prompt)

    def test_thinking_stream_reasoning_deltas(self):
        script = "Let me think.</think>Done." + ROLE_END
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), [script]) as h:
            events = post_sse(f"{h.base}/v1/chat/completions", {"messages": [{"role": "user", "content": "go"}], "reasoning_effort": "medium"})
            deltas = [e["choices"][0]["delta"] for e in events if e.get("choices")]
            self.assertEqual("".join(d.get("reasoning_content") or "" for d in deltas).strip(), "Let me think.")
            self.assertEqual("".join(d.get("content") or "" for d in deltas).strip(), "Done.")
            self.assertEqual(events[-1]["choices"][0].get("finish_reason") or [e["choices"][0].get("finish_reason") for e in events if e.get("choices")][-1], "stop")
            # the reasoning comes before the answer
            kinds = ["r" if d.get("reasoning_content") else "c" for d in deltas if d.get("reasoning_content") or d.get("content")]
            self.assertEqual(kinds, sorted(kinds, key=lambda k: k == "c"))

    def test_config_thinking_on_is_the_default_and_a_request_wins(self):
        scripts = ["Think A.</think>Answer A." + ROLE_END, "Answer B." + ROLE_END]
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), scripts, thinking="on") as h:
            r = post_json(f"{h.base}/v1/chat/completions", {"messages": [{"role": "user", "content": "a"}]})
            self.assertEqual(r["choices"][0]["message"].get("reasoning_content", "").strip(), "Think A.")
            self.assertTrue(h.gens()[0][1].endswith("<think>"))
            r = post_json(f"{h.base}/v1/chat/completions", {"messages": [{"role": "user", "content": "b"}], "reasoning_effort": "none"})
            self.assertEqual(r["choices"][0]["message"]["content"], "Answer B.")
            self.assertTrue(h.gens()[1][1].endswith("<think></think>"))

    def test_tool_call_non_stream_and_stream(self):
        scripts = ["I'll look it up.\n" + CALL + ROLE_END] * 2
        body = {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": TOOLS}
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), scripts) as h:
            r = post_json(f"{h.base}/v1/chat/completions", body)
            ch = r["choices"][0]
            self.assertEqual(ch["finish_reason"], "tool_calls")
            calls = ch["message"]["tool_calls"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["type"], "function")
            self.assertEqual(calls[0]["function"]["name"], "get_weather")
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris", "days": 3})
            self.assertEqual((ch["message"].get("content") or "").strip(), "I'll look it up.")
            # the tools are declared to the model in the template's own words
            prompt = h.gens()[0][1]
            self.assertIn("<tools>", prompt)
            self.assertIn('"name": "get_weather"', prompt)
            # the same, streamed: tool_calls deltas, one id, the name once, the arguments assembling to the same JSON, finish_reason tool_calls
            events = post_sse(f"{h.base}/v1/chat/completions", body)
            tool_deltas = [tc for e in events if e.get("choices") for tc in (e["choices"][0]["delta"].get("tool_calls") or [])]
            self.assertTrue(tool_deltas)
            self.assertEqual(len({tc["id"] for tc in tool_deltas if tc.get("id")}), 1)
            self.assertEqual([tc["function"]["name"] for tc in tool_deltas if tc["function"].get("name")], ["get_weather"])
            self.assertEqual(json.loads("".join(tc["function"].get("arguments") or "" for tc in tool_deltas)), {"city": "Paris", "days": 3})
            finishes = [e["choices"][0].get("finish_reason") for e in events if e.get("choices") and e["choices"][0].get("finish_reason")]
            self.assertEqual(finishes, ["tool_calls"])
            self.assertNotIn("<tool_call>", "".join(e["choices"][0]["delta"].get("content") or "" for e in events if e.get("choices")))

    def test_tool_result_goes_back_in_ling_spelling_and_a_second_call(self):
        scripts = [CALL + ROLE_END, "It is sunny in Paris." + ROLE_END]
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), scripts) as h:
            first = post_json(f"{h.base}/v1/chat/completions", {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": TOOLS})
            call = first["choices"][0]["message"]["tool_calls"][0]
            second = post_json(f"{h.base}/v1/chat/completions", {"tools": TOOLS, "messages": [
                {"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "content": "sunny, 21C"}]})
            self.assertEqual(second["choices"][0]["message"]["content"], "It is sunny in Paris.")
            prompt = h.gens()[1][1]
            self.assertIn("<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call><|role_end|>", prompt)
            self.assertIn("<role>OBSERVATION</role>\n<tool_response>\nsunny, 21C\n</tool_response><|role_end|>", prompt)

    def test_forced_tool_call_opens_the_reply_in_ling_spelling(self):
        # thinking off: the forced opening ends the prompt; the engine continues with the arguments
        script = "\n<arg_key>city</arg_key>\n<arg_value>Rome</arg_value>\n</tool_call>" + ROLE_END
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), [script]) as h:
            r = post_json(f"{h.base}/v1/chat/completions", {"messages": [{"role": "user", "content": "Weather?"}], "tools": TOOLS,
                                                           "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
            ch = r["choices"][0]
            self.assertEqual(ch["finish_reason"], "tool_calls")
            self.assertEqual(json.loads(ch["message"]["tool_calls"][0]["function"]["arguments"]), {"city": "Rome"})
            self.assertTrue(h.gens()[0][1].endswith("<think></think><tool_call>get_weather\n"))

    def test_anthropic_messages_thinking_block_and_tool_use(self):
        scripts = ["Need the weather.</think>" + CALL + ROLE_END, "Just text." + ROLE_END]
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), scripts) as h:
            r = post_json(f"{h.base}/v1/messages", {"max_tokens": 512, "tools": [{"name": "get_weather", "description": "w", "input_schema": TOOLS[0]["function"]["parameters"]}],
                                                    "thinking": {"type": "enabled", "budget_tokens": 4000}, "messages": [{"role": "user", "content": "Weather in Paris?"}]})
            blocks = {b["type"]: b for b in r["content"]}
            self.assertEqual(blocks["thinking"]["thinking"].strip(), "Need the weather.")
            self.assertEqual(blocks["tool_use"]["name"], "get_weather")
            self.assertEqual(blocks["tool_use"]["input"], {"city": "Paris", "days": 3})
            self.assertEqual(r["stop_reason"], "tool_use")
            self.assertTrue(h.gens()[0][1].endswith("<role>ASSISTANT</role>\n<think>"))
            r2 = post_json(f"{h.base}/v1/messages", {"max_tokens": 64, "messages": [{"role": "user", "content": "Ping"}]})
            self.assertEqual([b["type"] for b in r2["content"]], ["text"])
            self.assertEqual(r2["content"][0]["text"], "Just text.")
            self.assertTrue(h.gens()[1][1].endswith("<think></think>"))
            events = post_sse(f"{h.base}/v1/messages", {"max_tokens": 64, "messages": [{"role": "user", "content": "Ping"}]})
            self.assertIn("message_stop", [e.get("type") for e in events])

    def test_responses_api_function_call_and_stream(self):
        scripts = [CALL + ROLE_END] * 2
        body = {"input": "Weather in Paris?", "tools": [{"type": "function", "name": "get_weather", "description": "w", "parameters": TOOLS[0]["function"]["parameters"]}]}
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), scripts) as h:
            r = post_json(f"{h.base}/v1/responses", body)
            calls = [o for o in r["output"] if o.get("type") == "function_call"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["name"], "get_weather")
            self.assertEqual(json.loads(calls[0]["arguments"]), {"city": "Paris", "days": 3})
            events = post_sse(f"{h.base}/v1/responses", body)
            self.assertIn("response.completed", [e.get("type") for e in events])

    def test_refusals_are_400s_and_nothing_is_sent_to_the_engine(self):
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), ["x" + ROLE_END]) as h:
            base = {"messages": [{"role": "user", "content": "hi"}]}
            for extra, word in (({"logprobs": True, "top_logprobs": 2}, "logprobs"), ({"min_p": 0.1}, "min_p"), ({"presence_penalty": 0.5}, "presence_penalty"),
                                ({"frequency_penalty": 0.5}, "frequency_penalty"), ({"logit_bias": {"5": -10}}, "logit_bias")):
                code, err = post_error(f"{h.base}/v1/chat/completions", {**base, **extra})
                self.assertEqual(code, 400, word)
                self.assertIn(word, json.dumps(err), word)
            self.assertFalse(h.record_path.exists() and h.record_path.read_text().strip())
            post_json(f"{h.base}/v1/chat/completions", {**base, "presence_penalty": 0, "frequency_penalty": 0, "min_p": 0})     # the "off" values are fine

    def test_model_names(self):
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), ["ok" + ROLE_END]) as h:
            for name in ("ling-3.2-air-sq-96", "ling-3.2-air", "gpt-4"):
                r = post_json(f"{h.base}/v1/chat/completions", {"model": name, "messages": [{"role": "user", "content": "hi"}]})
                self.assertEqual(r["choices"][0]["message"]["content"], "ok", name)
            self.assertIn("ling-3.2-air-sq-96", json.dumps(get_json(f"{h.base}/v1/models")))

    def test_stats_tier_experts_lookahead_and_speed(self):
        env = {"LING32_MOCK_STAT": "prefetch_hit=0.37 h2d_mb_per_tok=212.5 ssd_mb_per_tok=0 decode_tps=61.5 prefill_tps=480.2"}
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), ["a longer reply for the speed" + ROLE_END], tier="hybrid", env=env) as h:
            idle = get_json(f"{h.base}/metrics")["engine"]["ling32"]
            self.assertEqual(idle["tier"], "B")
            self.assertEqual(idle["experts"], {"vram_ranks": 131, "ram_ranks": 381, "ssd_ranks": 0, "dyn_slots": 672})
            self.assertEqual((idle["lookahead_k"], idle["prefetch"], idle["turbo_ssd"], idle["spec"]), (4, True, False, "off"))
            post_json(f"{h.base}/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
            m = get_json(f"{h.base}/metrics")
            lr = m["engine"]["ling32"]["last_request"]
            self.assertEqual((lr["lookahead_hit_rate"], lr["decode_tok_s"], lr["prefill_tok_s"], lr["h2d_mb_per_tok"]), (0.37, 61.5, 480.2, 212.5))
            self.assertTrue(lr["expert_lookups"] and lr["expert_hit_rate"] == 0.4)
            self.assertEqual(m["requests"][0]["ling32"]["lookahead_hit_rate"], 0.37)               # the request history carries it too
            self.assertEqual(m["requests"][0]["hit_rate"], 0.4)
            st = get_json(f"{h.base}/v1/status")["ling32"]
            self.assertEqual(st["tier"], "B")
            self.assertEqual(st["last_request"]["decode_tok_s"], 61.5)
            # tier A: the numbers a resident engine has (no lookahead)
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), ["ok" + ROLE_END], tier="vram") as h:
            a = get_json(f"{h.base}/v1/status")["ling32"]
            self.assertEqual((a["tier"], a["experts"]["ssd_ranks"], a["prefetch"]), ("A", 0, False))
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), ["ok" + ROLE_END], tier="nvme") as h:
            c = get_json(f"{h.base}/v1/status")["ling32"]
            self.assertEqual((c["tier"], c["experts"]["ssd_ranks"] > 0), ("C", True))

    def test_other_engines_have_no_ling32_block(self):
        # the status of a server that is not running a Ling engine is what it was: no "ling32" key (checked on the unit level: stats are added only for ling32_engine)
        import inspect
        from serve import server
        src = inspect.getsource(server.Service.v1_status)
        self.assertIn('ling32_engine", False) is True', src)


if __name__ == "__main__":
    unittest.main()
