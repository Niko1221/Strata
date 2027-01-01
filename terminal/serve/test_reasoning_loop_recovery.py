"""CPU-only regression for opt-in reasoning recovery: python -m unittest serve.test_reasoning_loop_recovery."""
import contextlib
import io
import threading
import unittest
from pathlib import Path
from serve.frontend import ChatTemplate
from serve.server import (Service, ByteTokenizer, MockEngine, HIGH_EFFORT, LOW_EFFORT, REASONING_WRAP_UP,
                          ReasoningNgramWatch, reasoning_repeat_coverage, focused_recovery_prompt)


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts):
        super().__init__(tokenizer, scripts, max_context=100000)
        self.calls = []
        self.sampling_calls = []
        self.sampling_objects = []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls.append((list(ids), max_new))
        self.sampling_calls.append(dict(sampling or {}))
        self.sampling_objects.append(sampling)
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


class ReasoningLoopRecovery(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.ids = self.tok.encode('<|im_start|>system\n' + HIGH_EFFORT +
            '<|im_end|>\n<|im_start|>user\nSolve this unchanged task<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n', parse_special=True)
        self.loop = 'Need maybe Agent support agent seven b. ' * 700

    def test_repetition_and_novel_work(self):
        self.assertEqual(reasoning_repeat_coverage(' '.join(str(i) for i in range(4000))), 0)
        self.assertGreater(reasoning_repeat_coverage(self.loop), .9)

    def test_a_loop_written_as_one_long_word(self):
        """#1753: a 24k-digit string cycling an 11-digit pattern is one word to the split and never one token twice."""
        self.assertEqual(reasoning_repeat_coverage('Counting the digits of 9^104. ' + '58747693387' * 3000), 1)
        counted = 'Digits: ' + ''.join(str(i) for i in range(1000))     # 2,893 chars that never repeat
        self.assertEqual(reasoning_repeat_coverage(counted), 0)
        self.assertEqual(reasoning_repeat_coverage('58747693387' * 100), 0)   # a tail too short to judge

    def test_user_instruction_is_never_rewritten(self):
        ids = self.tok.encode('<|im_start|>user\n' + HIGH_EFFORT, parse_special=True)
        self.assertIsNone(focused_recovery_prompt(self.tok, ids, []))

    def test_preserves_task_and_exact_generated_tokens(self):
        generated = self.tok.encode('中文 partially checked code', parse_special=False)
        prompt = focused_recovery_prompt(self.tok, self.ids, generated)
        self.assertEqual(prompt[-len(generated):], generated)
        self.assertIn('Solve this unchanged task', self.tok.decode(prompt))
        self.assertNotIn('</think>', self.tok.decode(prompt))

    def run_case(self, enabled):
        engine = RecordingEngine(self.tok, [self.loop,
            'I have verified the solution.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = enabled
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        return engine, events

    def test_old_explicit_sampler_recovers_without_mutating_request(self):
        engine = RecordingEngine(self.tok, [self.loop,
            'Verified.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        request = {'temperature': .2, 'presence_penalty': 0, 'top_p': .95, 'top_k': 64, 'seed': 2}
        list(service.run(self.ids, True, [], 40000, request, threading.Event()))
        self.assertEqual(engine.sampling_calls[0], request)
        self.assertEqual(engine.sampling_calls[1]['temperature'], 1.0)
        self.assertEqual(engine.sampling_calls[1]['presence_penalty'], 1.5)
        self.assertEqual(engine.sampling_calls[1]['top_k'], 64)      # a client's top_k and top_p are never touched
        self.assertEqual(engine.sampling_calls[1]['top_p'], .95)
        self.assertEqual(engine.sampling_calls[1]['seed'], request['seed'])
        self.assertEqual(request['temperature'], .2)
        self.assertEqual(request['presence_penalty'], 0)

    def test_frozen_cohort_sampler_is_unchanged_during_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Done.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        sampler = {'temperature': 1.0, 'top_p': .95, 'top_k': 20, 'presence_penalty': 1.5, 'seed': 2}
        list(service.run(self.ids, True, [], 40000, sampler, threading.Event()))
        self.assertEqual(len(engine.sampling_objects), 2)
        self.assertIs(engine.sampling_objects[0], engine.sampling_objects[1])
        self.assertIs(engine.sampling_objects[1], sampler)

    def test_a_lower_top_p_and_top_k_are_never_raised_or_lowered(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Verified.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "recover"
        list(service.run(self.ids, True, [], 40000, {'temperature': 0, 'top_p': .5, 'top_k': 5}, threading.Event()))
        self.assertEqual((engine.sampling_calls[1]['top_p'], engine.sampling_calls[1]['top_k']), (.5, 5))
        self.assertEqual((engine.sampling_calls[1]['temperature'], engine.sampling_calls[1]['presence_penalty']), (1.0, 1.5))

    def test_the_splice_keeps_a_literal_think_tag_as_text(self):
        """#537: the prompt is spliced as token ids, never decoded and encoded again."""
        from serve.frontend import THINK_TAGS
        head = '<|im_start|>system\n' + HIGH_EFFORT
        marked = self.tok.encode(head + '<|im_end|>\n<|im_start|>user\nquote ' + THINK_TAGS['</think>'] +
                                 ' please<|im_end|>\n<|im_start|>assistant\n<think>\n', parse_special=True)
        spliced = focused_recovery_prompt(self.tok, marked, [])
        tail = marked[len(self.tok.encode(head, parse_special=True)):]
        self.assertEqual(spliced[-len(tail):], tail)             # everything after the sentence is the same ids
        self.assertNotEqual(spliced, marked)

    def test_stop_mode_ends_the_reply_at_the_loop(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "stop"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)                   # no second pass
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 20000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)
        self.assertIn("the thinking repeated the same passages", out.getvalue())
        self.assertNotIn("reached max tokens while still thinking", out.getvalue())

    def test_single_token_stop_does_not_log_budget_advice(self):
        service = Service(RecordingEngine(self.tok, ['x' * 1000]), self.tok, None)
        service.answer_room = False
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 1000)
        self.assertIn("the reply repeated one token", out.getvalue())
        self.assertNotIn("reached max tokens while still thinking", out.getvalue())

    def test_stop_mode_ends_a_loop_written_as_one_long_word(self):
        """#1753: the word count never sees the digits, so only the tail's period ends the reply."""
        engine = RecordingEngine(self.tok, ['9^104 = ' + '58747693387' * 3000])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "stop"
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)                   # no second pass
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 5000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_disabled_is_one_pass(self):
        engine, events = self.run_case(False)
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_default_single_token_guard_does_not_detect_passage_loop(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        events = list(service.run(self.ids, True, [], 16384, {}, threading.Event()))
        self.assertEqual(service.repeat_stop_tokens, 256)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertEqual(events[-1][1]['completion_tokens'], 16384)
        self.assertFalse(any(e.kind == 'content' for kind, e in events if kind == 'event'))

    def test_recovery_is_once_and_never_extends_output_limit(self):
        engine = RecordingEngine(self.tok, [self.loop, self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, True, [], 16384, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertEqual(events[-1][1]['completion_tokens'], 16384)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)

    def test_repeated_final_text_does_not_change_sampler_or_prompt(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, False, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_missing_native_high_hint_wraps_up_the_thinking(self):
        """#8669: no xhigh sentence to swap: the loop is closed the way the thinking budget closes it (wrap-up and
        </think>, the prompt itself untouched) and the model answers, instead of thinking on in the loop to the cap."""
        engine = RecordingEngine(self.tok, [self.loop, 'Short answer.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        ids = self.tok.encode('<|im_start|>user\nTask<|im_end|>\n', parse_special=True)
        events = list(service.run(ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)
        second = engine.calls[1][0]
        self.assertEqual(second[:len(ids)], ids)
        self.assertTrue(self.tok.decode(second).endswith(REASONING_WRAP_UP))
        self.assertLess(events[-1][1]['completion_tokens'], 40000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertIn('Short answer.', ''.join(e.text for kind, e in events
                                               if kind == 'event' and e.kind == 'content'))

    def test_cancel_during_reasoning_does_not_start_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Unused'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        cancel = threading.Event()
        events = []
        for event in service.run(self.ids, True, [], 40000, {}, cancel):
            events.append(event)
            if event[0] == 'event':
                cancel.set()
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['finish'], 'cancel')
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_batch_status_and_history_record_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Done.\n</think>\nAnswer.'])
        engine.batch = 2
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(service.history[-1]['reasoning_recoveries'], 1)
        self.assertGreaterEqual(service.history[-1]['reasoning_repeat_coverage'], .25)
        self.assertFalse(service.status['busy'])
        self.assertEqual(service.live_reqs, {})

    def test_natural_answer_with_shared_budget_and_preserved_prefix(self):
        engine, events = self.run_case(True)
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(events[-1][1]['finish'], 'stop')
        content = ''.join(e.text or '' for kind, e in events if kind == 'event' and e.kind == 'content')
        self.assertEqual(content, 'Complete solution.')
        head_size = len(focused_recovery_prompt(self.tok, self.ids, []))
        retained = engine.calls[1][0][head_size:]
        self.assertEqual(retained, self.tok.encode(self.loop)[:len(retained)])
        self.assertEqual(engine.calls[1][1], 40000 - len(retained))
        self.assertNotIn('</think>', self.tok.decode(engine.calls[1][0]))

    def qwen4_ids(self, effort, tools=False, after='', extra_system=None):
        system = (f'Reasoning effort is set to {effort}.{after}'
                  + ('\n\n# Tools\n\nYou may call one or more functions.' if tools else ''))
        client_sys = f'<|im_start|>system\n{extra_system}<|im_end|>\n' if extra_system else ''
        return self.tok.encode(
            f'<|im_start|>system\n{system}<|im_end|>\n{client_sys}'
            '<|im_start|>user\nSolve this unchanged task<|im_end|>\n'
            '<|im_start|>assistant\n<think>',
            parse_special=True,
        )

    def test_qwen4_turn0_effort_header_is_lowered(self):
        for effort in ('xhigh', 'high'):
            for tools in (False, True):
                with self.subTest(effort=effort, tools=tools):
                    ids = self.qwen4_ids(effort, tools=tools, extra_system='Keep answers concise.')
                    generated = self.tok.encode('partially checked', parse_special=False)
                    prompt = focused_recovery_prompt(self.tok, ids, generated)
                    self.assertIsNotNone(prompt)
                    text = self.tok.decode(prompt)
                    expected = '<|im_start|>system\nReasoning effort is set to low.' + (
                        '\n\n# Tools\n\n' if tools else '<|im_end|>'
                    )
                    self.assertTrue(text.startswith(expected), text[:120])
                    self.assertNotIn(f'Reasoning effort is set to {effort}.', text)
                    self.assertIn('<|im_start|>system\nKeep answers concise.<|im_end|>', text)
                    self.assertIn('Solve this unchanged task', text)
                    self.assertEqual(prompt[-len(generated):], generated)

    def test_qwen4_turn0_splice_preserves_literal_think_tag_and_bpe_period_newlines(self):
        """A BPE tokenizer that merges '.\\n\\n' into one token still splices Turn-0 cleanly without re-encoding."""
        class MergedPeriodNewlinesTokenizer(Tokenizer):
            DOT_NL_NL = 500

            def encode(self, text, parse_special=True):
                if parse_special:
                    parts = text.split('.\n\n')
                    out = []
                    for idx, part in enumerate(parts):
                        out.extend(super().encode(part, parse_special=True))
                        if idx + 1 < len(parts):
                            out.append(self.DOT_NL_NL)
                    return out
                return super().encode(text, parse_special=False)

            def decode(self, ids):
                base_decode = super().decode
                return ''.join('.\n\n' if t == self.DOT_NL_NL else base_decode([t]) for t in ids)

        btok = MergedPeriodNewlinesTokenizer()
        raw = (
            '<|im_start|>system\nReasoning effort is set to xhigh.\n\n# Tools\n\nYou may call a tool.<|im_end|>\n'
            '<|im_start|>user\nquote </think> verbatim<|im_end|>\n<|im_start|>assistant\n<think>'
        )
        ids = btok.encode(raw, parse_special=True)
        self.assertIn(MergedPeriodNewlinesTokenizer.DOT_NL_NL, ids)
        spliced = focused_recovery_prompt(btok, ids, [])
        self.assertIsNotNone(spliced)
        self.assertIn(MergedPeriodNewlinesTokenizer.DOT_NL_NL, spliced)
        self.assertTrue(btok.decode(spliced).startswith(
            '<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n\n'
        ))
        self.assertIn('quote </think> verbatim', btok.decode(spliced))

    def test_qwen4_quoted_text_and_non_headers_are_never_matched(self):
        """Adversarial negative tests: quoted headers in user or client system text, extended sentences,
        non-tool trailing text, and low/off efforts must never match."""
        # Quoted exact Turn-0 header inside a user message after a low Turn-0 header
        quoted_user = self.tok.encode(
            '<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n'
            '<|im_start|>user\nQuote this verbatim: <|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>'
            '<|im_end|>\n<|im_start|>assistant\n<think>',
            parse_special=True,
        )
        self.assertIsNone(focused_recovery_prompt(self.tok, quoted_user, []))

        # User-only prompt containing the Qwen4 effort sentence
        user_only = self.tok.encode(
            '<|im_start|>user\nReasoning effort is set to xhigh.<|im_end|>\n', parse_special=True
        )
        self.assertIsNone(focused_recovery_prompt(self.tok, user_only, []))

        # Quoted Qwen4 effort sentence inside client system text after low effort (Flash-Next or Qwen4)
        for lead in ('Reasoning effort is set to low.', LOW_EFFORT):
            for quoted in ('Reasoning effort is set to xhigh.', 'Reasoning effort is set to high.'):
                with self.subTest(lead=lead[:32], quoted=quoted):
                    ids = self.tok.encode(
                        f'<|im_start|>system\n{lead}\n\nQuote verbatim: {quoted}<|im_end|>\n'
                        '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>',
                        parse_special=True,
                    )
                    self.assertIsNone(focused_recovery_prompt(self.tok, ids, []))

        # Client system prompt starting with the sentence followed by non-tool instructions
        # (e.g., Flash-Next medium effort where the template adds no effort header)
        client_starts = self.tok.encode(
            '<|im_start|>system\nReasoning effort is set to xhigh.\n\nFollow these custom rules.<|im_end|>\n'
            '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n',
            parse_special=True,
        )
        self.assertIsNone(focused_recovery_prompt(self.tok, client_starts, []))

        # Separate Turn-1 system message quoting the header after a Turn-0 low header
        self.assertIsNone(focused_recovery_prompt(
            self.tok, self.qwen4_ids('low', extra_system='Reasoning effort is set to xhigh.'), []
        ))

        # Sentences that continue past the period, and low/off headers
        self.assertIsNone(focused_recovery_prompt(self.tok, self.qwen4_ids('high', after=' Please think carefully.'), []))
        self.assertIsNone(focused_recovery_prompt(self.tok, self.qwen4_ids('xhigh', after=' Be thorough.', tools=True), []))
        self.assertIsNone(focused_recovery_prompt(self.tok, self.qwen4_ids('low'), []))
        self.assertIsNone(focused_recovery_prompt(self.tok, self.qwen4_ids('off'), []))

    def test_qwen4_rendered_template_recovers_in_service_run(self):
        qwen4_tpl = Path(__file__).resolve().parents[1] / 'tests' / 'data' / 'qwen4' / 'chat_template.jinja'
        ct = ChatTemplate(qwen4_tpl)
        tools = [{'type': 'function', 'function': {'name': 'lookup', 'description': 'Look up.',
                                                   'parameters': {'type': 'object', 'properties': {}}}}]
        for effort in ('xhigh', 'high'):
            for use_tools in (False, True):
                with self.subTest(effort=effort, tools=use_tools):
                    rendered = ct.render(
                        [{'role': 'system', 'content': 'Quote: Reasoning effort is set to xhigh.'},
                         {'role': 'user', 'content': 'Solve this task.'}],
                        tools=tools if use_tools else None,
                        reasoning_effort=effort,
                    )
                    ids = self.tok.encode(rendered, parse_special=True)
                    engine = RecordingEngine(self.tok, [self.loop, 'Done.</think>Complete answer.'])
                    service = Service(engine, self.tok, ct)
                    service.answer_room = False
                    service.reasoning_loop_recovery = 'recover'
                    events = list(service.run(ids, True, [], 40000, {}, threading.Event()))
                    self.assertEqual(len(engine.calls), 2)
                    self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
                    second = self.tok.decode(engine.calls[1][0])
                    self.assertTrue(second.startswith('<|im_start|>system\nReasoning effort is set to low.'))
                    # Client's Turn-1 system message quoting xhigh stays untouched.
                    self.assertIn('<|im_start|>system\nQuote: Reasoning effort is set to xhigh.<|im_end|>', second)


class NemochonkTokenizer(Tokenizer):
    SPECIALS = ['</s>', '[THINK]', '[/THINK]', '[TOOL_CALLS]', '[ARGS]']


class NemochonkReasoningGuards(unittest.TestCase):
    def setUp(self):
        self.tok = NemochonkTokenizer()
        self.ids = self.tok.encode('Solve this task', parse_special=False)
        self.loop = '[THINK]' + ('Need maybe Agent support agent seven b. ' * 700)

    def _service(self, scripts):
        from serve.frontend import NemochonkOutputParser
        engine = RecordingEngine(self.tok, scripts)
        service = Service(engine, self.tok, None)
        service.parser_cls = NemochonkOutputParser
        service.nemochonk = True
        service.stop_ids = {256}
        service.answer_room = False
        return engine, service

    def test_nemochonk_stop_mode_ends_reasoning_loop(self):
        engine, service = self._service([self.loop])
        service.reasoning_loop_recovery = 'stop'
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 20000)

    def test_budget_wrap_up_takes_precedence_over_loop_stop(self):
        # At n=1024, reasoning_loop_recovery="stop" triggers on self.loop (5-gram ratio=1.0).
        # With reasoning_budget_tokens=1024, the thinking budget must wrap up cleanly instead of aborting.
        engine, service = self._service([self.loop, 'Final answer.</s>'])
        service.reasoning_loop_recovery = 'stop'
        service.reasoning_budget_tokens = 1024
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['finish'], 'stop')
        content = ''.join(e.text or '' for kind, e in events if kind == 'event' and e.kind == 'content')
        self.assertEqual(content, 'Final answer.')
        self.assertIn('[/THINK]', self.tok.decode(engine.calls[1][0]))

    def test_nemochonk_reasoning_close_retry_uses_nemochonk_tag_without_blank_lines(self):
        engine, service = self._service(['[THINK]Partial thought before eos</s>', 'Direct answer.</s>'])
        service.reasoning_close_retry = True
        events = list(service.run(self.ids, True, [], 4096, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['finish'], 'stop')
        content = ''.join(e.text or '' for kind, e in events if kind == 'event' and e.kind == 'content')
        self.assertEqual(content, 'Direct answer.')
        resumed = self.tok.decode(engine.calls[1][0])
        self.assertTrue(resumed.endswith('\n[/THINK]'))
        self.assertNotIn('</think>', resumed)

    def test_nemochonk_length_in_thinking_logs_530_hint(self):
        import contextlib
        import io
        engine, service = self._service(['[THINK]' + 'still thinking ' * 30])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            events = list(service.run(self.ids, True, [], 64, {}, threading.Event()))
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertIn('reached max tokens while still thinking', buf.getvalue())


class ReasoningNgramWatchTests(unittest.TestCase):
    def _feed_text(self, text: str, tok=None) -> ReasoningNgramWatch:
        tok = tok or Tokenizer()
        w = ReasoningNgramWatch()
        for t in tok.encode(text, parse_special=False):
            w.feed_text(tok.token_bytes(t).decode("utf-8", errors="replace"))
            w.token(t, True)
        return w

    def test_cjk_long_clause_loop_caught_when_word_regex_misses(self):
        # Unspaced CJK clauses >64 chars bypass LOOP_TAIL_PERIOD and collapse into few \w+ words in reasoning_repeat_coverage.
        clause = "我们必须先检查代理端口是否正在监听本地环回地址然后再尝试测试本地网络连接状态并且逐项核对配置文件里每一项参数设置是否正确最后再决定要不要重新扫描整个端口段"
        text = (clause + "。") * 40
        self.assertGreater(len(clause) + 1, 64)
        self.assertEqual(reasoning_repeat_coverage(text), 0.0)
        w = self._feed_text(text)
        self.assertTrue(w.loop_reason().startswith("5-gram("))
        self.assertGreaterEqual(w.repeat_ratio(), 0.92)

    def test_cjk_loop_recovers_end_to_end_in_service_run(self):
        tok = Tokenizer()
        ids = tok.encode(
            '<|im_start|>system\n' + HIGH_EFFORT +
            '<|im_end|>\n<|im_start|>user\nCheck proxy port<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n', parse_special=True
        )
        clause = "我们必须先检查代理端口是否正在监听本地环回地址然后再尝试测试本地网络连接状态并且逐项核对配置文件里每一项参数设置是否正确最后再决定要不要重新扫描整个端口段"
        cjk_loop = (clause + "。") * 40
        engine = RecordingEngine(tok, [cjk_loop, "Done.\n</think>\nPort 7890 is closed."])
        service = Service(engine, tok, None)
        service.answer_room = False
        service.reasoning_loop_recovery = "recover"
        events = list(service.run(ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertGreaterEqual(service.history[-1]['reasoning_repeat_coverage'], 0.92)
        content = ''.join(e.text or '' for kind, e in events if kind == 'event' and e.kind == 'content')
        self.assertIn("Port 7890 is closed.", content)

    def test_shuffled_phrase_loop_caught(self):
        phrases = [
            "检查本地代理端口状态，",
            "确认路由表没有异常，",
            "再测一次上游连通性，",
            "看看防火墙有没有拦截，",
        ]
        order = [0, 1, 2, 3, 2, 0, 3, 1, 1, 3, 0, 2, 3, 2, 1, 0] * 8
        text = "".join(phrases[i] for i in order)
        self.assertEqual(reasoning_repeat_coverage(text), 0.0)
        w = self._feed_text(text)
        self.assertTrue(w.loop_reason().startswith("5-gram("))

    def test_structured_json_table_and_code_have_no_false_positives(self):
        json_text = "\n".join(
            '{\n  "item_id": %d,\n  "status": "ok",\n  "payload": "record_%04d"\n}' % (i, i)
            for i in range(80)
        )
        table_text = "\n".join(f"| row_{i:03d} | val_{i * 7:05d} | pass |" for i in range(120))
        code_text = "\n".join(f"    result_{i} = compute_step(input_data[{i}], factor={i + 3})" for i in range(100))
        for label, sample in (("json", json_text), ("table", table_text), ("code", code_text)):
            with self.subTest(label=label):
                w = self._feed_text(sample)
                self.assertEqual(w.loop_reason(), "")

    def test_reset_clears_watch_state(self):
        w = self._feed_text(("Alpha beta gamma delta epsilon. " * 60))
        self.assertTrue(w.loop_reason().startswith("5-gram("))
        w.reset()
        self.assertEqual(w.loop_reason(), "")
        self.assertEqual(w.repeat_ratio(), 0.0)


if __name__ == '__main__':
    unittest.main()
