"""Request accounting across thinking-budget continuations, through the HTTP APIs (no GPU or model pack).

    python -m unittest serve.test_request_accounting -v
"""
import json
import os
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, EngineNonFinite, Service, add_carry, carry_leg, prefill_leg_stats, request_stats, request_timings, serve
from serve.test_server import ThinkingEngine


class ClockedThinkingEngine(ThinkingEngine):
    """The native DONE contract: closing a generation drains its statistics before the next one starts."""
    REUSED = 5

    def __init__(self, tok):
        super().__init__(tok)
        self.attempts = 0
        self.done = []
        self.fail_continuation = False
        self.cancel_continuation = False

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.attempts += 1
        if self.fail_continuation and self.attempts == 2:
            raise EngineDied("the continuation ended without a DONE line")
        first = self.attempts == 1
        generated = 0
        stopped = False
        try:
            for token in super().generate(ids, max_new, sampling, cancel, embeddings):
                generated += 1
                stopped = token in self.tok.encode("<|im_end|>", parse_special=True)
                yield token
                if self.cancel_continuation and not first and generated == 3:
                    cancel.set()
        finally:
            # The continuation reuses the original prompt plus the generated thinking.
            reused = self.REUSED if first else len(self.prompts[0]) + self.done[0]["generated"]
            self.last = dict(prompt_tokens=len(ids), generated=generated, reused=reused,
                             prompt_read=len(ids) - reused, finish="stop" if stopped else "cancel",
                             prompt_ms=40.0 if first else 7.0, decode_ms=200.0 if first else 80.0,
                             drafts_offered=18 if first else 11, drafts_accepted=8 if first else 7,
                             hits=9 if first else 7, lookups=10 if first else 8,
                             ram_blobs=1 if first else 3, file_blobs=2 if first else 4,
                             file_mb=1.5 if first else 2.5)
            self.done.append(dict(self.last))


class NonFiniteOnceEngine(ThinkingEngine):
    """#879: the first pass ends on non-finite logits before a token, the engine drops its cache, and the same
    request is sent again from token 0 - so the retry's segment replaces the first pass's one."""

    def __init__(self, tok):
        super().__init__(tok)
        self.attempts = 0
        self.done = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.attempts += 1
        if self.attempts == 1:
            self.last = dict(prompt_tokens=len(ids), generated=0, reused=0, prompt_read=len(ids),
                             finish="nonfinite", prompt_ms=40.0, decode_ms=0.0,
                             drafts_offered=0, drafts_accepted=0)
            self.done.append(dict(self.last))
            raise EngineNonFinite("#879: the engine's logits became non-finite")
        generated, stopped = 0, False
        for token in super().generate(ids, max_new, sampling, cancel, embeddings):
            generated += 1
            stopped = token in self.tok.encode("<|im_end|>", parse_special=True)
            yield token
        self.last = dict(prompt_tokens=len(ids), generated=generated, reused=0, prompt_read=len(ids),
                         finish="stop" if stopped else "cancel", prompt_ms=40.0, decode_ms=80.0,
                         drafts_offered=0, drafts_accepted=0)
        self.done.append(dict(self.last))


class RequestAccounting(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = ClockedThinkingEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body else None,
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read().decode()
            return response.status, raw

    def chat(self, path="/v1/chat/completions", stream=False, budget=20, options=None):
        code, raw = self.request(path, {"model": "m", "messages": [{"role": "user", "content": "2+2?"}],
                                       "max_tokens": 400, "reasoning_budget_tokens": budget, "stream": stream,
                                       **({"stream_options": options} if options else {})})
        self.assertEqual(code, 200, raw)
        if stream:
            return [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        return json.loads(raw)

    def test_hy4_flash_raw_text_preserves_prompt_and_counts_decode_steps(self):
        self.svc.model_arch = "hy4-flash"
        self.engine.info = {"hy4_flash_raw_completion": 1}
        self.engine.model_path = "fixture.gguf"
        prompt = "  example\n"

        def generate(ids, count, sampling, cancel):
            self.assertEqual(ids, self.svc.tok.encode(prompt))
            self.assertEqual(sampling["_hy4_flash_raw"], (False, True))
            for _ in range(count):
                yield self.svc.tok.encode("x")[0]
            self.engine.last = dict(prompt_tokens=len(ids), generated=count, reused=0, finish="length",
                                    prompt_ms=50, decode_ms=100, drafts_offered=3, drafts_accepted=2)

        self.engine.generate = generate
        for count in (1, 4, 4):
            code, raw = self.request("/completion", dict(prompt=prompt, n_predict=count, cache_prompt=False,
                                                         ignore_eos=True, temperature=0, seed=42))
            self.assertEqual(code, 200, raw)
            result = json.loads(raw)
            self.assertEqual(result["content"], "x" * count)
            timings = result["timings"]
            self.assertEqual((timings["cache_n"], timings["prompt_n"], timings["predicted_n"]), (0, len(prompt), count))
            self.assertEqual(timings["predicted_per_second"], 10 * (count - 1))
            self.assertEqual(timings["draft_n_accepted"], 2)

    def assert_original_input(self, usage):
        original = len(self.engine.prompts[0])
        self.assertEqual(self.engine.attempts, 2)
        self.assertGreater(self.engine.done[1]["reused"], original, "exercise reuse beyond the API input")
        self.assertEqual(usage["prompt_tokens"], original)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], self.engine.REUSED)
        self.assertEqual(usage["total_tokens"], original + usage["completion_tokens"])

    def assert_request_work(self, timings, completion_tokens, finish="stop"):
        original = len(self.engine.prompts[0])
        self.assertEqual(len(self.engine.done), 2)
        native_generated = sum(done["generated"] for done in self.engine.done)
        self.assertEqual((timings["cache_n"], timings["prompt_n"]), (5, original - 5))
        # #7430: the wrap-up pass's read is native work, not prompt time: prompt_ms stays the prompt's own read
        self.assertEqual((timings["prompt_ms"], timings["wrapup_ms"], timings["predicted_ms"]), (40.0, 7.0, 280.0))
        self.assertEqual(timings["prompt_per_second"], round((original - 5) / 0.040, 1))
        self.assertEqual(timings["predicted_n"], completion_tokens)
        self.assertGreater(completion_tokens, native_generated, "wrap-up tokens count as output, not native decode")
        self.assertEqual(timings["predicted_per_second"], round(native_generated / 0.280, 1))
        self.assertEqual(timings["predicted_per_token_ms"], round(280.0 / native_generated, 3))
        self.assertEqual((timings["draft_n"], timings["draft_n_accepted"]), (29, 15))
        code, raw = self.request("/metrics")
        self.assertEqual(code, 200)
        metrics = json.loads(raw)
        row, totals = metrics["requests"][0], metrics["totals"]
        self.assertEqual(row["finish"], finish)
        self.assertEqual((row["prompt_tokens"], row["reused"], row["prompt_read"]), (original, 5, original - 5))
        self.assertEqual(row["engine_generated"], native_generated)
        self.assertEqual(row["decode_tok_s"], timings["predicted_per_second"])
        self.assertEqual((row["prompt_ms"], row["wrapup_ms"], row["decode_ms"]), (40.0, 7.0, 280.0))
        self.assertEqual((row["ram_blobs"], row["file_blobs"], row["file_mb"]), (4, 6, 4.0))
        self.assertAlmostEqual(row["hit_rate"], 16 / 18, places=3)
        self.assertEqual((totals["requests"], totals["prompt_tokens"], totals["reused"]), (1, original, 5))
        self.assertEqual((totals["prompt_ms"], totals["wrapup_ms"], totals["decode_ms"]), (40.0, 7.0, 280.0))
        self.assertEqual((totals["drafts_offered"], totals["drafts_accepted"]), (29, 15))
        code, raw = self.request("/v1/status")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["last_timings"]["draft_n"], 29)

    def test_openai_nonstream_keeps_original_cache_and_all_segment_work(self):
        response = self.chat()
        self.assertEqual(response["choices"][0]["message"]["content"], self.engine.ANSWER)
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assert_original_input(response["usage"])
        self.assert_request_work(response["timings"], response["usage"]["completion_tokens"])

    def test_openai_stream_keeps_original_cache_and_all_segment_work(self):
        events = self.chat(stream=True)
        final = events[-1]
        self.assertEqual(final["choices"][0]["finish_reason"], "stop")
        self.assert_original_input(final["usage"])
        self.assert_request_work(final["timings"], final["usage"]["completion_tokens"])

    def test_openai_stream_continuous_usage_survives_budget_wrap_up(self):
        # continuous_usage_stats across a reasoning-budget wrap-up (a second engine generate): the count
        # never resets, and the final accounting matches the option-off run exactly (original API prompt,
        events = self.chat(stream=True, options={"include_usage": True, "continuous_usage_stats": True})
        # cached_tokens == REUSED, wrap-up tokens counted as output)
        # split_usage (the include_usage contract): the usage rides in its own "choices": [] chunk
        track = [c["usage"] for c in events if c.get("usage") is not None]
        self.assertGreaterEqual(len(track), 5, "the stream should report cumulative usage several times")
        self.assertEqual(track[0]["completion_tokens"], 0, "the first usage starts at 0")
        seen = [u["completion_tokens"] for u in track]
        self.assertEqual(seen, sorted(seen), "the count never resets across the wrap-up second generate")
        final = next(c for c in reversed(events) if c.get("choices"))
        self.assertEqual(final["choices"][0]["finish_reason"], "stop")
        self.assert_original_input(track[-1])
        self.assert_request_work(final["timings"], track[-1]["completion_tokens"])
        self.assertGreaterEqual(track[-1]["completion_tokens"], seen[-2] if len(seen) > 1 else 0)

    def test_cancelled_continuation_keeps_original_input_and_counts_each_done_once(self):
        self.engine.cancel_continuation = True
        events = self.chat(stream=True)
        final = events[-1]
        content = "".join(event["choices"][0]["delta"].get("content", "") for event in events)
        self.assertEqual(content, "The")
        self.assertEqual(final["choices"][0]["finish_reason"], "stop")
        self.assertEqual([done["generated"] for done in self.engine.done], [20, 3])
        self.assert_original_input(final["usage"])
        self.assert_request_work(final["timings"], final["usage"]["completion_tokens"], finish="cancel")

    def test_anthropic_nonstream_classifies_only_original_input_as_cached(self):
        usage = self.chat("/v1/messages")["usage"]
        self.assertEqual(self.engine.attempts, 2)
        self.assertEqual(usage["cache_read_input_tokens"], 5)
        self.assertEqual(usage["input_tokens"] + usage["cache_creation_input_tokens"], len(self.engine.prompts[0]) - 5)

    def test_anthropic_stream_classifies_only_original_input_as_cached(self):
        events = self.chat("/v1/messages", stream=True)
        usage = next(event["usage"] for event in events if event["type"] == "message_delta")
        self.assertEqual(self.engine.attempts, 2)
        self.assertEqual(usage["cache_read_input_tokens"], 5)
        self.assertEqual(usage["input_tokens"] + usage["cache_creation_input_tokens"], len(self.engine.prompts[0]) - 5)

    def test_single_segment_keeps_its_own_usage_and_timings(self):
        response = self.chat(budget=10000)
        self.assertEqual(self.engine.attempts, 1)
        self.assertEqual(response["usage"]["prompt_tokens_details"]["cached_tokens"], 5)
        timings = response["timings"]
        self.assertEqual((timings["prompt_ms"], timings["predicted_ms"]), (40.0, 200.0))
        self.assertEqual((timings["draft_n"], timings["draft_n_accepted"]), (18, 8))

    def test_failed_continuation_does_not_count_the_first_done_twice(self):
        self.engine.fail_continuation = True
        events = self.chat(stream=True)
        self.assertTrue(any("error" in event for event in events))
        self.assertEqual(self.engine.attempts, 2)
        self.assertEqual(len(self.engine.done), 1)
        _, raw = self.request("/metrics")
        metrics = json.loads(raw)
        row = metrics["requests"][0]
        self.assertEqual(row["finish"], "error")
        self.assertEqual(row["engine_generated"], 20)
        self.assertEqual((row["prompt_ms"], row["decode_ms"]), (40.0, 200.0))
        self.assertEqual((metrics["totals"]["drafts_offered"], metrics["totals"]["drafts_accepted"]), (18, 8))


class SlotLegAccounting(unittest.TestCase):
    """#1869: a request that decoded in a batch slot and finished on the solo path keeps the slot leg's decode time and
    tokens (the solo DONE alone said 1 token in 18 ms); #1870: prompt_n is what the engine read."""

    def test_solo_leg_adds_to_the_slot_leg(self):
        carry = {}
        slot_leg = {"generated": 134, "decode_ms": 2900.0, "prompt_ms": 3794.7, "prompt_read": 2052, "finish": "cancel"}
        carry_leg(carry, slot_leg)
        solo_done = {"generated": 1, "decode_ms": 18.4, "prompt_ms": 2.0, "prompt_read": 1, "finish": "stop", "reused": 0}
        total = add_carry(carry, solo_done)
        self.assertEqual((total["generated"], total["decode_ms"]), (135, 2918.4))
        self.assertEqual((total["prompt_ms"], total["prompt_read"], total["finish"]), (3794.7, 2052, "stop"))
        timings = request_timings(2052, 135, total)
        self.assertEqual(timings["predicted_ms"], 2918.4)
        self.assertAlmostEqual(timings["predicted_per_second"], 46.3, places=1)

    def test_two_hand_backs_sum(self):
        carry = {}
        carry_leg(carry, {"generated": 10, "decode_ms": 100.0, "prompt_ms": 50.0})
        carry_leg(carry, {"generated": 20, "decode_ms": 300.0, "prompt_ms": 1.0})
        total = add_carry(carry, {"generated": 5, "decode_ms": 50.0, "prompt_ms": 1.0})
        self.assertEqual((total["generated"], total["decode_ms"], total["prompt_ms"]), (35, 450.0, 50.0))
        self.assertNotIn("prompt_read", total)

    def test_missing_slot_time_stays_unknown_after_solo_carry(self):
        carry = {}
        carry_leg(carry, {"generated": 10, "decode_ms": None, "prompt_ms": 50.0})
        total = add_carry(carry, {"generated": 5, "decode_ms": 100.0, "prompt_ms": 1.0})
        self.assertEqual(total["generated"], 15)
        self.assertIsNone(total["decode_ms"])

    def test_missing_final_figures_stay_unknown_after_carry_and_segments(self):
        carry = {}
        carry_leg(carry, {"generated": 10, "decode_ms": 20.0, "prompt_ms": 50.0})
        total = add_carry(carry, {"generated": None, "decode_ms": None, "prompt_ms": 1.0})
        combined = request_stats([{"generated": 5, "decode_ms": 100.0, "prompt_ms": 10.0}, total])
        self.assertIsNone(combined["generated"])
        self.assertIsNone(combined["decode_ms"])

    def test_unknown_decode_time_is_not_reported_as_zero(self):
        timings = request_timings(100, 10, {"generated": 10, "decode_ms": None, "prompt_ms": 50.0})
        self.assertIsNone(timings["predicted_ms"])
        self.assertIsNone(timings["predicted_per_token_ms"])
        self.assertIsNone(timings["predicted_per_second"])

    def test_explicit_zero_native_count_is_not_replaced_by_api_output_count(self):
        timings = request_timings(100, 5, {"generated": 0, "decode_ms": 0.0, "prompt_ms": 50.0})
        self.assertEqual((timings["predicted_n"], timings["predicted_ms"]), (5, 0.0))
        self.assertIsNone(timings["predicted_per_token_ms"])
        self.assertIsNone(timings["predicted_per_second"])

    def test_prompt_n_is_what_was_read(self):
        # the slot already held the whole prompt: 1 token read, the conversation cache off (reused 0)
        last = {"prompt_ms": 563.5, "decode_ms": 700.0, "generated": 30, "reused": 0, "prompt_read": 1, "finish": "stop"}
        t = request_timings(43086, 30, last)
        self.assertEqual((t["prompt_n"], t["cache_n"]), (1, 43085))
        self.assertEqual(t["prompt_n"] + t["cache_n"], 43086)
        self.assertLess(t["prompt_per_second"], 10)
        # a cold read, and an older engine without the field: unchanged
        cold = request_timings(2052, 10, {**last, "prompt_read": 2052})
        self.assertEqual((cold["prompt_n"], cold["cache_n"]), (2052, 0))
        old = request_timings(2052, 10, {k: v for k, v in last.items() if k != "prompt_read"})
        self.assertEqual((old["prompt_n"], old["cache_n"]), (2052, 0))
        # the conversation cache's own count still counts when larger
        both = request_timings(1000, 10, {**last, "reused": 900, "prompt_read": 100})
        self.assertEqual((both["prompt_n"], both["cache_n"]), (100, 900))


class WrapUpAccounting(unittest.TestCase):
    """#7430: the thinking budget's wrap-up pass is native work, not prompt time."""

    FIRST = {"pass_n": 1, "reused": 200, "prompt_read": 800, "prompt_ms": 1000.0,
             "generated": 10, "decode_ms": 500.0, "finish": "cancel"}
    WRAP = {"pass_n": 2, "reused": 1010, "prompt_read": 20, "prompt_ms": 250.0,
            "generated": 2, "decode_ms": 100.0, "finish": "stop"}

    def test_wrap_up_read_time_is_not_prompt_time(self):
        alone = request_timings(1000, 10, request_stats([dict(self.FIRST, finish="stop")]))
        wrapped = request_timings(1000, 12, request_stats([self.FIRST, self.WRAP]))
        self.assertEqual((wrapped["prompt_n"], wrapped["prompt_ms"]), (800, 1000.0))
        self.assertEqual(wrapped["wrapup_ms"], 250.0)
        self.assertEqual(wrapped["prompt_per_second"], alone["prompt_per_second"])
        self.assertEqual(wrapped["predicted_ms"], 600.0)          # decode is still summed across the passes

    def test_a_second_wrap_up_keeps_the_same_prompt_rate(self):
        twice = request_timings(1000, 14, request_stats([self.FIRST, self.WRAP, self.WRAP]))
        self.assertEqual((twice["prompt_ms"], twice["wrapup_ms"]), (1000.0, 500.0))
        self.assertEqual(twice["prompt_per_second"], 800.0)

    def test_yielded_prefill_legs_still_sum_their_original_read(self):
        # the legs of one yielded read are not passes of one prompt: prefill_leg_stats() merges them first
        earlier = dict(self.FIRST, prompt_read=300, prompt_ms=300.0, generated=0, decode_ms=0.0)
        last = dict(self.FIRST, prompt_read=500, prompt_ms=700.0, finish="stop")
        t = request_timings(1000, 10, prefill_leg_stats([earlier], last, 1000))
        self.assertEqual((t["prompt_n"], t["prompt_ms"], t["prompt_per_second"]), (800, 1000.0, 800.0))
        self.assertNotIn("wrapup_ms", t)

    def test_segments_without_a_pass_number_keep_the_old_sum(self):
        # the compatibility side: a caller that does not mark its passes (a test, a slot leg) is summed as before
        first = {k: v for k, v in self.FIRST.items() if k != "pass_n"}
        wrap = {k: v for k, v in self.WRAP.items() if k != "pass_n"}
        t = request_timings(1000, 12, request_stats([first, wrap]))
        self.assertEqual((t["prompt_ms"], t["prompt_per_second"]), (1250.0, 640.0))
        self.assertNotIn("wrapup_ms", t)

    def test_a_retry_that_dropped_pass_one_still_splits_its_later_passes(self):
        # #879: the retry deleted the first pass's segment, so the earliest segment left is pass 2; a wrap-up
        # after it is still the continuation, not the prompt
        retry = {**self.FIRST, "pass_n": 2}
        wrap = {**self.WRAP, "pass_n": 3}
        t = request_timings(1000, 12, request_stats([retry, wrap]))
        self.assertEqual((t["prompt_ms"], t["wrapup_ms"], t["prompt_per_second"]), (1000.0, 250.0, 800.0))


class NonFiniteRetryAccounting(unittest.TestCase):
    """#879: the one retry deletes the first pass's segment, so no pass 1 is left; the prompt accounting must
    still report the read the retry did (it replaced the first pass and read from token 0)."""

    def test_the_retry_keeps_the_prompt_read(self):
        tok = ByteTokenizer()
        engine = NonFiniteOnceEngine(tok)
        svc = Service(engine, tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            body = json.dumps({"model": "m", "max_tokens": 100, "messages": [{"role": "user", "content": "2+2?"}]})
            req = urllib.request.Request(base + "/v1/chat/completions", data=body.encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                response = json.loads(r.read())
        finally:
            httpd.shutdown()
            httpd.server_close()
        self.assertEqual(engine.attempts, 2, "the non-finite first pass was not retried")
        timings = response.get("timings")
        self.assertIsNotNone(timings, "#879 retry lost the prompt accounting")
        self.assertEqual((timings["prompt_n"], timings["prompt_ms"]), (len(engine.prompts[0]), 40.0))
        self.assertNotIn("wrapup_ms", timings)
        row = svc.metrics()["requests"][0]
        self.assertEqual((row["prompt_ms"], row["wrapup_ms"]), (40.0, None))


if __name__ == "__main__":
    unittest.main()
