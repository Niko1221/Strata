"""End-to-end tests of serve/server.py driving tools/q4s_mock_engine.py (the `strata-q4-lite --serve` protocol of Qwen4-35B-A3B's .strata builds), with Qwen4's REAL chat template and a small
byte-level tokenizer made the way setup makes the real one (strata_tokenizer.extract_hf, pre "qwen35"):

- start: the engine gets only the flags it takes (--model, --ple-gguf, --max-ctx), READY, /health, /v1/models
- chat completions, non-streaming and SSE: the answer, the finish reason, the usage
- the GEN line: temperature / top_p / top_k / min_p / the penalties (presence 1.5 passes) and never hold=, logprobs=, image= or a loop key
- the effort levels through the dialect: the prompt says "Reasoning effort is set to high | low | xhigh | off" and ends `<think>` or, for off, `<think></think>`
- the 400s: logprobs and logit_bias are refused before anything is sent
- ERR answers one request and the engine stays up; a closed stream is STOPped and the next request runs

    python -m pytest serve/test_qwen4_serve_e2e.py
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

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

import strata_tokenizer

TEMPLATE = TERMINAL / "tests" / "data" / "qwen4" / "chat_template.jinja"
SPECIAL = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def small_tokenizer(out: Path):
    """The real file's shape (a Split with the Qwen3.5 pattern, ByteLevel, special and plain added tags) on a 256-byte vocabulary, written by extract_hf like setup does."""
    b2u = strata_tokenizer.bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    merges = []
    for a, b in (("h", "e"), ("he", "l"), ("hel", "l"), ("hell", "o")):
        merges.append(f"{a} {b}")
        vocab[a + b] = len(vocab)
    n = len(vocab)
    added = [{"id": n + i, "content": t, "special": t in SPECIAL} for i, t in enumerate(SPECIAL + TAGS)]
    hf = {"version": "1.0", "added_tokens": added, "normalizer": {"type": "NFC"},
          "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": strata_tokenizer.QWEN35_PATTERN}, "behavior": "Isolated", "invert": False},
                                                                    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
          "model": {"type": "BPE", "vocab": vocab, "merges": merges}}
    raw = out / "raw"
    raw.mkdir(parents=True)
    (raw / "tokenizer.json").write_text(json.dumps(hf), encoding="utf-8")
    (raw / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8")
    (raw / "chat_template.jinja").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    strata_tokenizer.extract_hf(raw, out / "pack", pre="qwen35")
    tok_dir = out / "pack" / "tokenizer"
    tokens = [None] * (max(a["id"] for a in added) + 1)
    for t, i in json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8")).items():
        tokens[i] = t
    types = json.loads((tok_dir / "token_type.json").read_text())
    cfg = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
    merges_txt = (tok_dir / "merges.txt").read_text(encoding="utf-8").split("\n")
    return tok_dir, strata_tokenizer.Tokenizer(tokens, merges_txt, types, cfg["pre"], cfg["special_ids"]), {a["content"]: a["id"] for a in added}


def post_json(url, body, timeout=30.0):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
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


class Harness:
    def __init__(self, tmp: Path, scripts: list[str], *, env: dict | None = None, extra_args: list | None = None, cfg_extra: dict | None = None, parallel_ready: bool = False):
        self.tmp = tmp
        self.parallel_ready = parallel_ready
        self.tok_dir, self.tok, self.ids = small_tokenizer(tmp / "tok")
        self.record_path = tmp / "gens.log"
        script_path = tmp / "scripts.json"
        script_path.write_text(json.dumps([self.tok.encode(s, parse_special=True) for s in scripts]), encoding="utf-8")
        mock = TERMINAL / "tools" / "q4s_mock_engine.py"
        if os.name == "nt":
            self.exe = tmp / "strata-q4-lite.bat"
            self.exe.write_text(f'@echo off\r\n"{sys.executable}" "{mock}" %*\r\n', encoding="utf-8")
        else:
            self.exe = tmp / "strata-q4-lite"
            self.exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{mock}" "$@"\n', encoding="utf-8")
            self.exe.chmod(0o755)
        self.port = _free_port()
        model_file = tmp / "Qwen4-35B-A3B-Compact.strata"
        model_file.write_bytes(b"STRATA\x00\x01")
        ple = tmp / "Qwen4-35B-A3B-PLE-Q4.gguf"
        ple.write_bytes(b"GGUF")
        cfg = {"exe": str(self.exe), "arch": "qwen4exp_q4_lite", "backend": "hip", "tokenizer": str(self.tok_dir), "model_name": "qwen4-35b-a3b-compact",
               "args": ["--model", str(model_file), "--ple-gguf", str(ple), "--max-ctx", "32768", *(extra_args or [])],
               "host": "127.0.0.1", "port": self.port, "open_browser": False}
        cfg.update(cfg_extra or {})
        self.cfg_path = tmp / "run.json"
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        self.env = {"Q4S_MOCK_SCRIPT": str(script_path), "Q4S_MOCK_RECORD": str(self.record_path), **(env or {})}
        self.proc = None
        self.base = f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(TERMINAL)
        env["STRATA_DATA_DIR"] = str(self.tmp / "data")
        env["STRATA_COMPONENTS_DIR"] = str(self.tmp / "components")   # no installed engine: the start flags must not follow the engine this PC has (ENGINE_FEATURE_MIN gates --parallel, --ram-reserve-mib)
        env["Q4S_MOCK_END_IDS"] = f"{self.ids['<|im_end|>']},{self.ids['<|endoftext|>']}"
        env.update(self.env)
        server_cmd = [str(TERMINAL / "serve" / "server.py")]
        wrapper = self.tmp / "run_ready.py"                              # the engine's --parallel flag (STRATA_BUILD_FLAG_READY["parallel"]) as this test wants it, and no card read (this computer's card is not the test's: one request unless asked)
        wrapper.write_text("import runpy, sys\nsys.path.insert(0, %r)\nfrom strata_control import qwen4_family\nqwen4_family.STRATA_BUILD_FLAG_READY['parallel'] = %r\nqwen4_family.card_vram_gib = lambda *a, **k: None\n"
                           "runpy.run_path(%r, run_name='__main__')\n" % (str(TERMINAL), bool(self.parallel_ready), server_cmd[0]), encoding="utf-8")
        server_cmd = [str(wrapper)]
        self.proc = subprocess.Popen([sys.executable, *server_cmd, "--engine", "strata", "--config", str(self.cfg_path), "--host", "127.0.0.1",
                                      "--port", str(self.port), "--no-api-key"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        deadline = time.time() + 40.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=1.0) as r:
                    if r.status == 200:
                        return self
            except Exception:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"server exited early ({self.proc.returncode}):\n{self.proc.stdout.read() if self.proc.stdout else ''}")
                time.sleep(0.1)
        raise RuntimeError("server did not become healthy in time")

    def __exit__(self, *_exc):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def gens(self):
        """The GEN lines the engine got: [(key words, prompt text)]."""
        out = []
        if not self.record_path.exists():
            return out
        for line in self.record_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            ids = [int(x) for x in parts[-1].split(",")]
            out.append((parts[2:-1], self.tok.decode(ids)))
        return out

    def gen_ids(self):
        """The prompt ids of every GEN line the engine got."""
        if not self.record_path.exists():
            return []
        return [[int(x) for x in line.split()[-1].split(",")] for line in self.record_path.read_text(encoding="utf-8").splitlines()]



def ask(h, content="hello", **extra):
    return post_json(h.base + "/v1/chat/completions", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": content}], "max_tokens": 16, **extra})


class Serve(unittest.TestCase):
    def run_harness(self, scripts=("</think>ok<|im_end|>",), **kw):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)          # (on Windows the engine process may still hold its record file for a moment)
        self.addCleanup(d.cleanup)
        h = Harness(Path(d.name), list(scripts), **kw)
        h.__enter__()
        self.addCleanup(h.__exit__, None, None, None)
        return h

    def test_it_starts_and_answers(self):
        h = self.run_harness()
        self.assertEqual(get_json(h.base + "/health")["status"] if "status" in get_json(h.base + "/health") else "ok", "ok")
        models = get_json(h.base + "/v1/models")
        self.assertTrue(any(m["id"] == "qwen4-35b-a3b" for m in models["data"]) or models["data"], models)
        out = ask(h, "hello")
        self.assertEqual(out["choices"][0]["message"]["content"], "ok")
        self.assertEqual(out["choices"][0]["finish_reason"], "stop")

    def test_the_start_line_has_only_the_flags_the_engine_takes(self):
        h = self.run_harness(extra_args=["--mtp", "/nowhere/m.strata", "--vision", "/nowhere/v.strata", "--pool-workers", "4", "--spec", "3", "--kv", "int8"])
        ask(h)                                                         # the mock exits 2 on an unknown flag: it answered, so none went through
        self.assertEqual(len(h.gens()), 1)
        argv = h.record_path.with_name(h.record_path.name + ".argv").read_text(encoding="utf-8").split()
        self.assertEqual(argv[argv.index("--kv") + 1], "int8")           # the engine takes --kv (Q4-KV, crash fixed): passed, never dropped; its own default is fp16
        self.assertEqual(argv[argv.index("--mtp") + 1], "/nowhere/m.strata")        # the draft layer is taken by the engine now (Q4-CORE #53): passed as written
        self.assertEqual(argv[argv.index("--spec") + 1], "3")
        for flag in ("--vision", "--pool-workers"):
            self.assertNotIn(flag, argv)

    def test_a_kv_word_the_engine_does_not_take_is_the_default(self):
        h = self.run_harness(extra_args=["--kv", "k8v8"])                # not a format: serve passes int8 (the host exits 2 on the word itself)
        ask(h)
        argv = h.record_path.with_name(h.record_path.name + ".argv").read_text(encoding="utf-8").split()
        self.assertEqual(argv[argv.index("--kv") + 1], "int8")

    def test_the_gen_line_keys(self):
        h = self.run_harness(scripts=("</think>ok<|im_end|>", "</think>ok<|im_end|>"))
        ask(h, "hello", reasoning_effort="off")                       # non-thinking: the model card's 0.7 / 0.8 / 20 and presence 1.5
        keys, _ = h.gens()[-1]
        words = {k.split("=")[0]: k.split("=")[1] for k in keys}
        self.assertEqual(words.get("temperature"), "0.7")
        self.assertEqual(words.get("top_p"), "0.8")
        self.assertEqual(words.get("top_k"), "20")
        self.assertEqual(words.get("penalty_present"), "1.5")           # the presence penalty passes
        self.assertEqual(words.get("penalty_last_n"), "64")
        ask(h, "hello", min_p=0.05, top_k=500, seed=7, reasoning_effort="high")
        keys, _ = h.gens()[-1]
        words = {k.split("=")[0]: k.split("=")[1] for k in keys}
        self.assertEqual(words.get("min_p"), "0.05")
        self.assertEqual(words.get("top_k"), "64")                      # capped at 64
        self.assertEqual(words.get("seed"), "7")
        for line_keys, _ in h.gens():
            for k in line_keys:
                name = k.split("=")[0]
                self.assertIn(name, {"temperature", "top_p", "top_k", "min_p", "seed", "penalty_repeat", "penalty_freq", "penalty_present", "penalty_last_n", "pen_from", "thinking"}, k)
                self.assertFalse(name.startswith(("hold", "logprobs", "image", "loop", "pin", "ckpt", "img_keys", "allowed", "cvec")), k)

    def test_the_effort_levels_through_the_dialect(self):
        h = self.run_harness(scripts=("</think>ok<|im_end|>",))
        for level in ("high", "low", "xhigh", "off"):
            ask(h, "hello", reasoning_effort=level)
            _, prompt = h.gens()[-1]
            self.assertIn(f"Reasoning effort is set to {level}.", prompt, level)
            if level == "off":
                self.assertTrue(prompt.rstrip().endswith("<think></think>"), prompt[-80:])
            else:
                self.assertTrue(prompt.endswith("<think>"), (level, prompt[-80:]))
        ask(h, "hello")                                                # nothing named: the model's own default
        self.assertIn("Reasoning effort is set to high.", h.gens()[-1][1])
        ask(h, "hello", reasoning_effort="medium")                     # the template would raise: mapped to high, never a 500
        self.assertIn("Reasoning effort is set to high.", h.gens()[-1][1])

    def test_a_config_effort_is_the_default_and_the_request_wins(self):
        h = self.run_harness(cfg_extra={"effort": "off", "thinking": "off", "reasoning_effort": "none"})
        ask(h)
        self.assertIn("Reasoning effort is set to off.", h.gens()[-1][1])
        ask(h, reasoning_effort="low")
        self.assertIn("Reasoning effort is set to low.", h.gens()[-1][1])

    def test_logprobs_and_logit_bias_are_refused_before_anything_is_sent(self):
        h = self.run_harness()
        code, body = post_error(h.base + "/v1/chat/completions", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}], "logprobs": True, "top_logprobs": 2, "max_tokens": 4})
        self.assertEqual(code, 400)
        self.assertIn("Qwen4-35B-A3B engine", json.dumps(body))
        code, body = post_error(h.base + "/v1/chat/completions", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}], "logit_bias": {"5": 1}, "max_tokens": 4})
        self.assertEqual(code, 400)
        self.assertEqual(h.gens(), [])                                  # nothing reached the engine
        self.assertEqual(ask(h)["choices"][0]["message"]["content"], "ok")      # and it is still up

    def test_a_streamed_answer(self):
        h = self.run_harness(scripts=("</think>hello<|im_end|>",))
        req = urllib.request.Request(h.base + "/v1/chat/completions", data=json.dumps({"model": "qwen4-35b-a3b", "stream": True, "max_tokens": 16,
                                                                                    "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        text, finish = "", None
        with urllib.request.urlopen(req, timeout=30) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if line.startswith("data:") and line[5:].strip() != "[DONE]":
                    ev = json.loads(line[5:])
                    for ch in ev.get("choices", []):
                        text += (ch.get("delta") or {}).get("content") or ""
                        finish = ch.get("finish_reason") or finish
        self.assertEqual(text, "hello")
        self.assertEqual(finish, "stop")

    def loop_file(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(d.cleanup)
        p = Path(d.name) / "Qwen4-35B-A3B-Loop.safetensors"
        p.write_bytes(b"x")
        return str(p)

    def test_loop_on_starts_with_the_two_flags_and_a_thinking_off_request_runs_the_stock_pass(self):
        h = self.run_harness(scripts=("</think>ok<|im_end|>",), cfg_extra={"qwen4_loop": self.loop_file()})
        ask(h, "hello", reasoning_effort="off")                        # the Loop file bypasses the loop with Effort Off: the server sends loop_passes=1 (loop_direct_t1 by default for a .strata Loop)
        self.assertIn("loop_passes=1", h.gens()[-1][0])
        ask(h, "hello", reasoning_effort="high")                       # thinking: the engine's own Loop (no key)
        self.assertFalse([k for k in h.gens()[-1][0] if k.startswith("loop")], h.gens()[-1][0])
        ask(h, "hello", reasoning_effort="high", loop_passes=2)        # an explicit request value (the loaded passes) is validated against the engine's INFO and sent
        self.assertIn("loop_passes=2", h.gens()[-1][0])

    def test_an_engine_older_than_the_loop_or_loop_off_gets_no_loop_keys(self):
        h = self.run_harness(scripts=("</think>ok<|im_end|>",), cfg_extra={"qwen4_loop": self.loop_file()}, env={"Q4S_MOCK_OLD": "1"})      # INFO says loop=0: the keys would be answered ERR
        ask(h, "hello", reasoning_effort="off")
        self.assertFalse([k for k in h.gens()[-1][0] if k.startswith("loop")], h.gens()[-1][0])
        h2 = self.run_harness(scripts=("</think>ok<|im_end|>",))       # no Loop key in the config: no flags, no keys
        ask(h2, "hello", reasoning_effort="off")
        self.assertFalse([k for k in h2.gens()[-1][0] if k.startswith("loop")], h2.gens()[-1][0])

    def test_an_err_answers_one_request_and_the_engine_stays_up(self):
        bad_id = ord("~")                                                   # a plain byte of the prompt: the mock answers ERR to a prompt that has it
        h = self.run_harness(scripts=("</think>ok<|im_end|>",), env={"Q4S_MOCK_ERR_ID": str(bad_id)})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            ask(h, "x ~ y")
        self.assertGreaterEqual(cm.exception.code, 400)
        self.assertEqual(ask(h, "hello")["choices"][0]["message"]["content"], "ok")      # the engine is still up: the next request runs

    REUSE = {"STRATA_QWEN4_REUSE": "1"}      # the reuse check is opt-in (serve.qwen4_reuse_on)

    def two_turns(self, reuse=True, **second):
        made = "I think.</think>ok<|im_end|>"
        h = self.run_harness(scripts=(made, "Again.</think>fine<|im_end|>"), env=self.REUSE if reuse else None)
        first = ask(h, "hello", reasoning_effort="high")
        self.assertEqual(first["choices"][0]["message"]["content"], "ok")
        history = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "again"}]   # no reasoning_content, as DevMind sends it
        out = post_json(h.base + "/v1/chat/completions", {"model": "qwen4-35b-a3b", "messages": history, "max_tokens": 16, "reasoning_effort": "high", **second})
        self.assertEqual(out["choices"][0]["message"]["content"], "fine")
        ids = h.gen_ids()
        self.assertEqual(len(ids), 2)
        return h, ids[0] + h.tok.encode(made, parse_special=True), ids[1], out["usage"]

    def test_a_history_sent_back_without_reasoning_continues_what_the_engine_holds(self):
        _, held, second, usage = self.two_turns()
        self.assertEqual(second[:len(held)], held)                      # turn 2's prompt is turn 1's prompt + the ids the engine made, reasoning and all
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], len(held) - 1)      # and the engine resumed (RESUME n): all but its last token, never fed

    def test_without_the_switch_the_prompt_is_the_clients(self):
        _, held, second, usage = self.two_turns(reuse=False)          # STRATA_QWEN4_REUSE unset: as before, the template's rendering goes to the engine
        self.assertNotEqual(second[:len(held)], held)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 0)

    def test_a_scratchpad_the_client_moves_before_its_last_message_still_continues(self):
        made = "I think.</think>ok<|im_end|>"
        h = self.run_harness(scripts=(made, "Again.</think>fine<|im_end|>"), env=self.REUSE)
        pad = {"role": "user", "content": "--- CURRENT SCRATCHPAD ---\nnotes\n---"}           # DevMind: right before the LAST message, on every request
        body = {"model": "qwen4-35b-a3b", "max_tokens": 16, "reasoning_effort": "high"}
        post_json(h.base + "/v1/chat/completions", {**body, "messages": [{"role": "user", "content": "the task"}, pad, {"role": "user", "content": "go"}]})
        out = post_json(h.base + "/v1/chat/completions", {**body, "messages": [{"role": "user", "content": "the task"}, {"role": "user", "content": "go"},
                                                                              {"role": "assistant", "content": "ok"}, pad, {"role": "user", "content": "more"}]})
        first, second = h.gen_ids()
        held = first + h.tok.encode(made, parse_special=True)
        self.assertEqual(second[:len(held)], held)
        self.assertEqual(out["usage"]["prompt_tokens_details"]["cached_tokens"], len(held) - 1)
        self.assertEqual(h.tok.decode(second).count("CURRENT SCRATCHPAD"), 1)                # once: where the engine holds it

    def test_a_call_the_model_closed_twice_sent_back_as_the_client_got_it_still_continues(self):
        # today's log, 5 times: the engine held '<function=run_build></function></function></tool_call>' and the client sent the call it got back
        made = "I build.</think><tool_call>\n<function=run_build>\n</function>\n</function>\n</tool_call><|im_end|>"
        h = self.run_harness(scripts=(made, "Done.</think>built<|im_end|>"), env=self.REUSE)
        tools = [{"type": "function", "function": {"name": "run_build", "description": "build the project", "parameters": {"type": "object", "properties": {}}}}]
        body = {"model": "qwen4-35b-a3b", "max_tokens": 64, "reasoning_effort": "high", "tools": tools}
        messages = [{"role": "user", "content": "build it"}]
        first = post_json(h.base + "/v1/chat/completions", {**body, "messages": messages})["choices"][0]
        self.assertEqual(first["finish_reason"], "tool_calls")
        call = first["message"]["tool_calls"][0]
        self.assertEqual((call["function"]["name"], json.loads(call["function"]["arguments"] or "{}")), ("run_build", {}))
        reply = {k: v for k, v in first["message"].items() if k != "reasoning_content"}        # as DevMind sends it back: no reasoning
        messages += [reply, {"role": "tool", "tool_call_id": call["id"], "content": "Build succeeded."}]
        out = post_json(h.base + "/v1/chat/completions", {**body, "messages": messages})
        self.assertEqual(out["choices"][0]["message"]["content"], "built")
        first_ids, second = h.gen_ids()
        held = first_ids + h.tok.encode(made, parse_special=True)
        self.assertEqual(second[:len(held)], held)                       # the engine's own tokens, the second </function> and all
        self.assertEqual(out["usage"]["prompt_tokens_details"]["cached_tokens"], len(held) - 1)      # RESUMEd, not read again

    def test_preserve_thinking_false_from_chat_template_kwargs_is_the_clients_prompt(self):
        h, held, second, usage = self.two_turns(chat_template_kwargs={"preserve_thinking": False})
        self.assertNotEqual(second[:len(held)], held)
        self.assertIn("<|im_start|>assistant\n<think></think>ok<|im_end|>", h.tok.decode(second))
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 0)

    def test_a_closed_stream_is_stopped_and_the_next_request_runs(self):
        long_script = "a" * 200 + "<|im_end|>"
        h = self.run_harness(scripts=(long_script, "</think>ok<|im_end|>"), env={"Q4S_MOCK_DELAY": "0.02"})
        req = urllib.request.Request(h.base + "/v1/chat/completions", data=json.dumps({"model": "qwen4-35b-a3b", "stream": True, "max_tokens": 400,
                                                                                    "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        resp = urllib.request.urlopen(req, timeout=30)
        got = 0
        for raw in resp:
            if raw.startswith(b"data:"):
                got += 1
            if got >= 3:
                break
        resp.close()                                                    # the client goes away mid-answer: serve STOPs the engine and reads its DONE
        t0 = time.time()
        out = None
        while time.time() - t0 < 20:
            try:
                out = ask(h, "again")
                break
            except urllib.error.HTTPError:
                time.sleep(0.3)
        self.assertIsNotNone(out)
        self.assertEqual(out["choices"][0]["message"]["content"], "ok")
        self.assertLess(time.time() - t0, 10.0)                         # not after the 200 tokens' delay: the first answer was cut short


class ParallelRequests(Serve):
    """Parallel requests on a .strata build (0.2.27): the engine takes the flag; nothing is passed when STRATA_BUILD_FLAG_READY["parallel"] is False; ready, `--parallel N` reaches the engine and the engine's INFO batch_slots is read."""

    def argv(self, h):
        return h.record_path.with_name(h.record_path.name + ".argv").read_text(encoding="utf-8").split()

    def test_not_ready_the_engine_gets_no_parallel_flag_even_when_asked(self):
        h = self.run_harness(extra_args=["--parallel", "4"], cfg_extra={"parallel": 4})            # the mock exits 2 on an unknown flag; it knows --parallel, so the argv shows what serve sent
        ask(h)
        argv = self.argv(h)
        for flag in ("--parallel", "--batch", "--slots"):
            self.assertNotIn(flag, argv)

    def test_ready_the_flag_is_passed_and_the_engine_info_is_read(self):
        h = self.run_harness(cfg_extra={"parallel": 2}, parallel_ready=True)
        argv = self.argv(h)
        self.assertEqual(argv[argv.index("--parallel") + 1], "2")
        h.__exit__(None, None, None)
        self.assertNotIn("asked, the engine runs", h.proc.stdout.read())          # INFO batch_slots=2: the engine runs what was asked, nothing to say

    def test_ready_but_the_card_holds_fewer_the_engine_says_so_and_serve_reports_it(self):
        h = self.run_harness(extra_args=["--parallel", "4"], env={"Q4S_MOCK_SLOTS": "2"}, parallel_ready=True)      # asked 4, INFO batch_slots=2
        argv = self.argv(h)
        self.assertEqual(argv[argv.index("--parallel") + 1], "4")
        h.__exit__(None, None, None)
        self.assertIn("4 asked, the engine runs 2", h.proc.stdout.read())

    def test_loop_on_is_one_request_no_parallel_flag(self):
        loop = Path(tempfile.mkdtemp()) / "Qwen4-35B-A3B-Loop.safetensors"
        loop.write_bytes(b"x")
        self.addCleanup(lambda: loop.unlink(missing_ok=True))
        h = self.run_harness(cfg_extra={"parallel": 4, "qwen4_loop": str(loop)}, parallel_ready=True)
        argv = self.argv(h)
        self.assertNotIn("--parallel", argv)


if __name__ == "__main__":
    unittest.main()
