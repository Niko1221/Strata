"""Tests for conversation_slots() fallback, lock-free PromptEncoder, think-literal scans, and history tools."""
from __future__ import annotations

import array, os, sys, threading, time, unittest
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate, literal_tags, mark_json_literals, mark_think_literals, unmark_think_literals
from serve.server import ByteTokenizer, Service, StrataEngine
from serve.server_parts.engines import conversation_slots
from serve.server_parts.http_api import with_history_tools
from strata_tokenizer import PromptEncoder


class SlowCountingTokenizer(ByteTokenizer):
    def __init__(self, delay_s: float = 0.0, barrier: threading.Barrier | None = None):
        super().__init__()
        self.delay_s, self.barrier, self._stat_lock = delay_s, barrier, threading.Lock()
        self.calls = self.chars_encoded = 0

    def encode_marked(self, text: str, parse_special: bool = False, plain=()):
        if self.barrier is not None: self.barrier.wait(timeout=5.0)
        if self.delay_s > 0: time.sleep(self.delay_s)
        with self._stat_lock:
            self.calls += 1; self.chars_encoded += len(text)
        return super().encode_marked(text, parse_special=parse_special, plain=plain)


def _conv(n: int, turn: int = 0) -> list[dict]:
    msgs = [{"role": "user", "content": f"conv-{n:03d} preamble: " + f"topic-{n} detail-{n} " * 25}]
    for t in range(turn):
        msgs += [{"role": "assistant", "content": f"reply-{n}-{t}: " + "ok " * 10}, {"role": "user", "content": f"followup-{n}-{t}"}]
    return msgs


class ConversationSlotsTests(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.template = ChatTemplate(Path(sys.modules["serve.server"].__file__).resolve().parent / "chat_template.jinja")

    def _clean_env(self, extra: dict[str, str] | None = None):
        clean = {k: v for k, v in os.environ.items() if k not in ("STRATA_DS4_SLOT_CAP", "STRATA_DS4_SLOT_KEEP", "STRATA_PROMPT_CACHE_KEEP")}
        clean.update(extra or {})
        return mock.patch.dict(os.environ, clean, clear=True)

    def test_precedence_and_unset_defaults(self):
        with self._clean_env({"STRATA_DS4_SLOT_CAP": "96", "STRATA_PROMPT_CACHE_KEEP": "128"}):
            eng = StrataEngine("strata-dsv41", ["--conversation-cache-slots", "6", "--parallel", "16"], lazy=True)
            eng.info["conversation_cache_slots"], eng.dsv41_multi = 3, 32
            self.assertEqual(conversation_slots(eng), 6)
            eng2 = StrataEngine("strata-dsv41", ["--conversation-cache-slots", "bad", "--parallel", "16"], lazy=True)
            eng2.info["conversation_cache_slots"], eng2.dsv41_multi = 3, 32
            self.assertEqual(conversation_slots(eng2), 3)
            eng3 = StrataEngine("strata-dsv41", ["--parallel", "16"], lazy=True)
            eng3.info["conversation_cache_slots"] = True
            self.assertEqual(conversation_slots(eng3), 128)
        with self._clean_env({"STRATA_DS4_SLOT_CAP": "nope", "STRATA_PROMPT_CACHE_KEEP": "-4"}):
            eng4 = StrataEngine("strata-dsv41", ["--parallel", "0"], lazy=True)
            self.assertIsNone(conversation_slots(eng4))
            self.assertEqual(Service(eng4, self.tok, self.template).prompts.keep, 4)

    def test_dsv41_parallel_env_and_multi_slot_retention(self):
        with self._clean_env():
            self.assertEqual(conversation_slots(StrataEngine("strata-dsv41", ["--parallel=16"], lazy=True)), 16)
            eng_last = StrataEngine("strata-dsv41", ["--parallel", "4", "--parallel", "16"], lazy=True)
            self.assertEqual(conversation_slots(eng_last), 16)
            eng_last.dsv41_multi = 24
            self.assertEqual(conversation_slots(eng_last), 24)
        with self._clean_env({"STRATA_DS4_SLOT_CAP": "96", "STRATA_DS4_SLOT_KEEP": "1"}):
            svc = Service(StrataEngine("strata-dsv41", ["--parallel", "16"], lazy=True), self.tok, self.template)
            self.assertEqual(svc.prompts.keep, 96)
            for n in range(32): svc.encode_prompt(_conv(n, 0), None, {})
            self.assertEqual(len(svc.prompts.entries), 32)
            for n in range(32):
                svc.encode_prompt(_conv(n, 1), None, {})
                self.assertGreater(svc.prompts.last_reused, 200)
        with self._clean_env({"STRATA_DS4_SLOT_CAP": "12"}):
            self.assertEqual(conversation_slots(StrataEngine("strata-dsv41", ["--parallel", "16"], env={"STRATA_DS4_SLOT_CAP": "96"}, lazy=True)), 96)
        with self._clean_env({"STRATA_DS4_SLOT_CAP": "96", "STRATA_DS4_SLOT_KEEP": "0"}):
            self.assertEqual(conversation_slots(StrataEngine("strata-dsv41", ["--parallel", "16"], lazy=True)), 16)


class PromptEncoderConcurrencyTests(unittest.TestCase):
    def test_32_threads_lock_free_and_multi_turn_reuse(self):
        n_threads = 32
        tok = SlowCountingTokenizer(delay_s=0.04, barrier=threading.Barrier(n_threads))
        enc, ref, results, errors = PromptEncoder(tok, keep=96), ByteTokenizer(), {}, []
        prompts = [f"<|im_start|>user\nconv-{i:02d} " + ("hello world " * 40) + "<|im_end|>\n<|im_start|>assistant\nresp0" for i in range(n_threads)]
        def worker(i: int):
            try: results[i] = enc.encode(prompts[i])
            except Exception as exc: errors.append(exc)
        t0 = time.monotonic()
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads: t.start()
        for t in threads: t.join(10.0)
        self.assertEqual(errors, [])
        self.assertLess(time.monotonic() - t0, 0.5)
        for i in range(n_threads): self.assertEqual(results[i], ref.encode(prompts[i], parse_special=True))
        tok.barrier, tok.delay_s = None, 0.0
        ids_arr = enc.encode_array(prompts[0] + "<|im_end|>\n<|im_start|>user\nturn1")
        self.assertIsInstance(ids_arr, array.array)
        self.assertGreater(enc.last_reused, 300)
        enc.forget(ids_arr)
        self.assertNotIn(ids_arr, [e[2] for e in enc.entries])

    def test_concurrent_identical_cold_dedup_and_sibling_forks(self):
        ref, enc = ByteTokenizer(), PromptEncoder(ByteTokenizer(), keep=8)
        warm = [f"<|im_start|>user\nwarm-{i} " + ("alpha " * 40) + "<|im_end|>\n" for i in range(4)]
        for w in warm: enc.encode(w)
        enc.tok = SlowCountingTokenizer(barrier=threading.Barrier(8))
        cold = "<|im_start|>user\nidentical-burst " + ("beta " * 40) + "<|im_end|>\n"
        threads = [threading.Thread(target=enc.encode, args=(cold,)) for _ in range(8)]
        for t in threads: t.start()
        for t in threads: t.join(10.0)
        stored = [e[0] for e in enc.entries]
        self.assertEqual((stored.count(cold), len(stored)), (1, 5))
        for w in warm: self.assertIn(w, stored)
        enc2 = PromptEncoder(ref, keep=8)
        parent = "<|im_start|>user\nshared-prefix " + ("codebase " * 80) + "<|im_end|>\n<|im_start|>assistant\nready"
        enc2.encode(parent)
        enc2.tok = SlowCountingTokenizer(barrier=threading.Barrier(2))
        fa, fb = parent + "<|im_end|>\n<|im_start|>user\nA", parent + "<|im_end|>\n<|im_start|>user\nB"
        t1, t2 = threading.Thread(target=enc2.encode, args=(fa,)), threading.Thread(target=enc2.encode, args=(fb,))
        t1.start(); t2.start(); t1.join(10.0); t2.join(10.0)
        stored2 = [e[0] for e in enc2.entries]
        self.assertTrue(fa in stored2 and fb in stored2 and parent not in stored2)


class ThinkLiteralAndHistoryToolsTests(unittest.TestCase):
    def test_mark_unmark_and_history_tools_edge_cases(self):
        tags = literal_tags(["<|im_start|>", "<|im_end|>", "<|tool|>", "<|tool_end|>"])
        msgs = [
            {"role": "user", "content": "literal <think> and <|tool_end|> and <|tool|>"},
            {"role": "assistant", "content": "<think>inner <think> ok</think> tail <tool_call>"},
            {"role": "user", "content": "<tool_response>inside <|im_end|></tool_response>"},
        ]
        m_out, t_out, ch = mark_think_literals(msgs, [{"name": "t", "desc": "<|im_start|>"}], tags)
        self.assertTrue(ch and "<|im_start|>" not in t_out[0]["desc"])
        self.assertTrue(m_out[2]["content"].startswith("<tool_response>") and m_out[2]["content"].endswith("</tool_response>"))
        rendered = " ".join(m["content"] for m in m_out)
        restored, spans = unmark_think_literals(rendered, tags)
        self.assertEqual(restored, " ".join(m["content"] for m in msgs))
        self.assertTrue(all(restored[a:b] in tags for a, b in spans))
        self.assertTrue(mark_think_literals([{"role": "assistant", "content": "<tool_call>x</tool_call>"}], None, tags)[2])
        j_out, j_ch = mark_json_literals({"<|im_start|>": "ok"}, tags)
        self.assertTrue(j_ch and "<|im_start|>" not in j_out)
        req = {"messages": [
            {"role": "assistant", "tool_calls": [
                {"id": "1", "function": {"name": "read", "arguments": "{}"}},
                {"id": "2", "function": {"name": "extra", "arguments": "{}"}},
                {"id": "3", "function": {"name": "bad", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "2", "content": "ok"},
            {"role": "tool", "tool_call_id": "3", "content": "AI_NoSuchToolError: unavailable tool 'bad'"},
        ]}
        self.assertEqual([t["name"] for t in with_history_tools([{"name": "read", "parameters": {}}], req)], ["read", "extra"])


if __name__ == "__main__":
    unittest.main()
