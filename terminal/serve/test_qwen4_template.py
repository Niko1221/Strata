"""serve/test_qwen4_template.py - Qwen4 chat template, compact `<think>` parsing, `reasoning_effort` normalization,
and `arch_from_tokenizer("qwen4")` coverage (no GPU, no GGUF required).

    python -m unittest serve.test_qwen4_template -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import (  # noqa: E402
    ChatTemplate,
    OutputParser,
    TemplateRequestError,
    anthropic_to_messages,
    openai_to_messages,
    parser_for_template,
    _qwen4_prepare_messages,
    _qwen4_template_kwargs,
    _qwen4_thinking_enabled,
    thinking_enabled,
)
from serve import responses as responses_mod  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, arch_from_tokenizer, serve  # noqa: E402
from serve.toolformat import tool_format  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

QWEN4_TEMPLATE = "{#- Qwen4 Jinja chat template for compatibility only. Deliberate omissions:\n    - tool-result ordering is limited to text-only runs with explicit tool_call_id.\n      Media runs keep input order: HF collects media before rendering this template.\n      Missing/null tool_call_id never falls back to id: newer HF versions strip null\n      fields before rendering, so these cases cannot be distinguished here.\n      For full Python ordering semantics, reorder messages before media collection.\n    - tool_calls[].function.arguments is only read as a dict; other types cause exceptions.\n    - no anti-injection: the encoder tokenizes data with allow_special=false, so message\n      text can never become a control token. A flat string cannot express that, and\n      re-tokenizing it does not reproduce the encoder's token ids -- use the Qwen4\n      tokenizer's apply_chat_template(tokenize=True) for exact ids.\n    - the generation blocks (return_assistant_tokens_mask) cover a whole assistant\n      body; the encoder additionally masks out media placeholders inside it.\n-#}\n{%- macro render_content(content) -%}\n    {%- if content is string -%}\n        {{- content -}}\n    {%- elif content is iterable and content is not mapping -%}\n        {%- for item in content -%}\n            {%- if item is string -%}\n                {{- item -}}\n            {%- elif item.get('type') == 'text' -%}\n                {{- item.get('text', '') | default('', true) -}}\n            {%- elif item.get('type') in ('image', 'image_url') -%}\n                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}\n            {%- elif item.get('type') in ('video', 'video_url') -%}\n                {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}\n            {%- elif item.get('type') in ('audio', 'audio_url') -%}\n                {{- '<|audio_start|><|audio_pad|><|audio_end|>' -}}\n            {%- else -%}\n                {{- raise_exception('Unexpected content part type ' ~ item.get('type') ~ '. Supported types are text, image, image_url, video, video_url, audio and audio_url.') -}}\n            {%- endif -%}\n        {%- endfor -%}\n    {%- elif content is not none -%}\n        {{- content | tojson -}}\n    {%- endif -%}\n{%- endmacro -%}\n{%- macro render_reasoning(reasoning) -%}\n    {%- if reasoning is string -%}\n        {{- reasoning -}}\n    {%- elif reasoning is iterable and reasoning is not mapping -%}\n        {%- for item in reasoning -%}\n            {%- if item is string -%}\n                {{- item -}}\n            {%- elif item.get('type') in (none, 'text') -%}\n                {{- item.get('text', '') | default('', true) -}}\n            {%- else -%}\n                {{- item | tojson -}}\n            {%- endif -%}\n        {%- endfor -%}\n    {%- elif reasoning is not none -%}\n        {{- reasoning | tojson -}}\n    {%- endif -%}\n{%- endmacro -%}\n{%- macro render_tools(tools) -%}\n    {{- '# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\\n' -}}\n    {%- for tool in tools -%}\n        {%- if tool is not mapping -%}\n            {{- raise_exception('Unexpected tool spec ' ~ tool ~ '. Expected a function schema dict.') -}}\n        {%- elif tool.get('type') == 'function' and 'function' in tool -%}\n            {{- tool | tojson -}}\n        {%- elif 'function' in tool -%}\n            {{- ({'type': 'function', 'function': tool['function']}) | tojson -}}\n        {%- else -%}\n            {{- ({'type': 'function', 'function': tool}) | tojson -}}\n        {%- endif -%}\n        {{- '\\n' -}}\n    {%- endfor -%}\n    {{- '</tools>\\n\\nIf you choose to call a function, use exactly this format:\\n' -}}\n    {{- '<tool_call>\\n<function={function-name}>\\n<parameter={parameter-name}>\\n{parameter-value}\\n</parameter>\\n</function>\\n</tool_call>' -}}\n{%- endmacro -%}\n{%- macro render_tool_calls(tool_calls) -%}\n    {%- for tool_call in tool_calls -%}\n        {%- if tool_call.function is mapping -%}\n            {%- set name = tool_call.function.get('name', '') -%}\n            {%- set arguments = tool_call.function.get('arguments') -%}\n        {%- else -%}\n            {%- set name = tool_call.get('name', '') -%}\n            {%- set arguments = tool_call.get('arguments') -%}\n        {%- endif -%}\n        {{- '<tool_call>\\n<function=' ~ name ~ '>\\n' -}}\n        {%- if arguments is mapping -%}\n            {%- for arg_name, arg_value in arguments | items -%}\n                {{- '<parameter=' ~ (arg_name if arg_name is string else arg_name | tojson) ~ '>\\n' -}}\n                {{- arg_value if arg_value is string else arg_value | tojson -}}\n                {{- '\\n</parameter>\\n' -}}\n            {%- endfor -%}\n        {%- elif arguments is not none and (arguments is not string or (arguments | trim) != '')  -%}\n            {{- raise_exception('Unexpected argument types. Expected dict.') -}}\n        {%- endif -%}\n        {{- '</function>\\n</tool_call>' -}}\n    {%- endfor -%}\n{%- endmacro -%}\n{%- set enable_thinking = enable_thinking | default(none) -%}\n{%- if enable_thinking is not none and enable_thinking is not boolean -%}\n    {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}\n{%- endif -%}\n{%- set reasoning_effort = reasoning_effort | default(none) -%}\n{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\n    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}\n{%- endif -%}\n{%- if enable_thinking is none -%}\n    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\n{%- elif enable_thinking -%}\n    {%- if reasoning_effort == 'off' -%}\n        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}\n    {%- endif -%}\n    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\n{%- else -%}\n    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}\n        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}\n    {%- endif -%}\n    {%- set effort = 'off' -%}\n{%- endif -%}\n{%- set preserve_thinking = preserve_thinking | default(true) -%}\n{%- if preserve_thinking is not none and preserve_thinking is not boolean -%}\n    {{- raise_exception('Unexpected preserve_thinking ' ~ preserve_thinking ~ '. Expected true, false or none.') -}}\n{%- endif -%}\n{%- set preserve_thinking = true if preserve_thinking is none else preserve_thinking -%}\n{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}\n{%- if tools -%}\n    {{- '\\n\\n' -}}\n    {{- render_tools(tools) -}}\n{%- endif -%}\n{{- '<|im_end|>\\n' -}}\n{#- Sort text-only tool-result runs only when every explicit tool_call_id resolves. -#}\n{%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}\n{%- for message in messages + [none] -%}\n    {%- if message is none or message.get('role') != 'tool' -%}\n        {%- if not order.unresolved -%}\n            {%- set order.pending = order.pending | sort(attribute='position') -%}\n        {%- endif -%}\n        {%- for item in order.pending -%}\n            {%- set order.messages = order.messages + [item.message] -%}\n        {%- endfor -%}\n        {%- set order.pending = [] -%}\n        {%- set order.unresolved = false -%}\n        {%- if message is not none -%}\n            {%- if message.get('role') == 'assistant' -%}\n                {%- set order.call_ids = [] -%}\n                {%- for call in message.get('tool_calls') or [] -%}\n                    {%- if call is mapping and call.get('id') is not none -%}\n                        {%- set order.call_ids = order.call_ids + [call.id | string] -%}\n                    {%- endif -%}\n                {%- endfor -%}\n            {%- endif -%}\n            {%- set order.messages = order.messages + [message] -%}\n        {%- endif -%}\n    {%- else -%}\n        {#- Do not reorder media independently of the processor's already-collected inputs. -#}\n        {%- set content = message.get('content') -%}\n        {%- if content is iterable and content is not string and content is not mapping -%}\n            {%- for part in content -%}\n                {%- if part is not string and (part is not mapping or part.get('type') != 'text') -%}\n                    {%- set order.unresolved = true -%}\n                {%- endif -%}\n            {%- endfor -%}\n        {%- elif content is not none and content is not string -%}\n            {%- set order.unresolved = true -%}\n        {%- endif -%}\n        {%- set cid = message.get('tool_call_id') -%}\n        {%- set match = namespace(position=none) -%}\n        {%- for call_id in order.call_ids -%}\n            {%- if cid is not none and call_id == (cid | string) and match.position is none -%}\n                {%- set match.position = loop.index0 -%}\n            {%- endif -%}\n        {%- endfor -%}\n        {%- if match.position is none -%}\n            {%- set order.unresolved = true -%}\n        {%- endif -%}\n        {%- set order.pending = order.pending + [{'position': match.position, 'message': message}] -%}\n    {%- endif -%}\n{%- endfor -%}\n{%- set messages = order.messages -%}\n{#- with preserve_thinking=false, reasoning survives only on and after the last user turn -#}\n{%- set ns = namespace(last_user=-1) -%}\n{%- if not preserve_thinking -%}\n    {%- for message in messages -%}\n        {%- if message.get('role') == 'user' -%}\n            {%- set ns.last_user = loop.index0 -%}\n        {%- endif -%}\n    {%- endfor -%}\n{%- endif -%}\n{%- for message in messages -%}\n    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}\n    {%- if role in ('system', 'user') -%}\n        {{- '<|im_start|>' + role + '\\n' + render_content(message.get('content')) + '<|im_end|>\\n' -}}\n    {%- elif role == 'assistant' -%}\n        {%- if not preserve_thinking and loop.index0 < ns.last_user -%}\n            {%- set reasoning = '' -%}\n        {%- elif 'reasoning_content' in message -%}\n            {%- set reasoning = render_reasoning(message['reasoning_content']) | trim -%}\n        {%- elif 'reasoning' in message -%}\n            {%- set reasoning = render_reasoning(message['reasoning']) | trim -%}\n        {%- else -%}\n            {%- set reasoning = '' -%}\n        {%- endif -%}\n        {%- set content = render_content(message.get('content')) | trim -%}\n        {{- '<|im_start|>assistant\\n' -}}\n        {%- generation -%}\n        {{- '<think>' + reasoning + '</think>' + content -}}\n        {%- if message.get('tool_calls') -%}\n            {{- render_tool_calls(message['tool_calls']) -}}\n        {%- endif -%}\n        {{- '<|im_end|>' -}}\n        {%- endgeneration -%}\n        {{- '\\n' -}}\n    {%- elif role == 'tool' -%}\n        {{- '<|im_start|>tool\\n' + render_content(message.get('content')) + '\\n<|im_end|>\\n' -}}\n    {%- else -%}\n        {{- raise_exception('Unexpected message role ' ~ message.get('role') ~ '. Supported roles are system, developer, user, assistant and tool.') -}}\n    {%- endif -%}\n{%- endfor -%}\n{%- if add_generation_prompt -%}\n    {{- '<|im_start|>assistant\\n' -}}\n    {{- '<think>' -}}\n    {%- if effort == 'off' -%}\n        {{- '</think>' -}}\n    {%- endif -%}\n{%- endif -%}\n"


def _make_template(tmp_dir: str) -> ChatTemplate:
    p = Path(tmp_dir) / "chat_template.jinja"
    p.write_text(QWEN4_TEMPLATE, encoding="utf-8", newline="\n")
    return ChatTemplate(p)


class Qwen4TemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.ct = _make_template(cls._td.name)
        cls.flash_next = ChatTemplate(ROOT / "serve/chat_template.jinja")

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_detection_and_caps(self):
        self.assertTrue(self.ct._is_qwen4)
        self.assertTrue(self.ct._qwen4_strict_effort)
        self.assertFalse(self.flash_next._is_qwen4)
        self.assertEqual(tool_format(self.ct.source), "xml")
        self.assertIs(parser_for_template(self.ct.source), OutputParser)
        self.assertEqual(
            self.ct.caps,
            {
                "supports_tools": True,
                "supports_tool_calls": True,
                "supports_system_role": True,
                "supports_parallel_tool_calls": True,
                "supports_preserve_reasoning": True,
            },
        )

    def test_effort_levels_and_conflict_normalization(self):
        msgs = [{"role": "user", "content": "hi"}]

        # Default is high with compact <think> opener (no newline after <think>)
        default_prompt = self.ct.render(msgs)
        self.assertIn("Reasoning effort is set to high.", default_prompt)
        self.assertTrue(default_prompt.endswith("<|im_start|>assistant\n<think>"))

        # Supported levels xhigh, high, low
        for level in ("xhigh", "high", "low"):
            with self.subTest(level=level):
                p = self.ct.render(msgs, reasoning_effort=level)
                self.assertIn(f"Reasoning effort is set to {level}.", p)
                self.assertTrue(p.endswith("<|im_start|>assistant\n<think>"))

        # Medium is rejected by the raw Jinja template, so ChatTemplate normalizes it to high
        with self.assertRaises(TemplateRequestError):
            self.ct.template.render(messages=msgs, add_generation_prompt=True, reasoning_effort="medium")
        med_prompt = self.ct.render(msgs, reasoning_effort="medium")
        self.assertIn("Reasoning effort is set to high.", med_prompt)
        self.assertTrue(med_prompt.endswith("<|im_start|>assistant\n<think>"))

        # Off / none / enable_thinking=False -> compact <think></think>
        for kw in (
            {"enable_thinking": False},
            {"reasoning_effort": "off"},
            {"reasoning_effort": "none"},
            {"enable_thinking": False, "reasoning_effort": "high"},
            {"enable_thinking": False, "reasoning_effort": "xhigh"},
            {"enable_thinking": False, "reasoning_effort": "low"},
        ):
            with self.subTest(kw=kw):
                p = self.ct.render(msgs, **kw)
                self.assertIn("Reasoning effort is set to off.", p)
                self.assertTrue(p.endswith("<|im_start|>assistant\n<think></think>"))

        # Explicit conflict (enable_thinking=True + reasoning_effort="off") is preserved, not silently flipped
        with self.assertRaises(TemplateRequestError):
            self.ct.render(msgs, enable_thinking=True, reasoning_effort="off")
        self.assertIs(_qwen4_template_kwargs({"enable_thinking": True, "reasoning_effort": "off"}).get("enable_thinking"), True)

        # _qwen4_thinking_enabled stays aligned with rendered <think> vs <think></think>
        self.assertFalse(_qwen4_thinking_enabled({"enable_thinking": False}))
        self.assertFalse(_qwen4_thinking_enabled({"reasoning_effort": "off"}))
        self.assertFalse(_qwen4_thinking_enabled({"reasoning_effort": "none"}))
        self.assertFalse(_qwen4_thinking_enabled({"reasoning_effort": "minimal"}))
        self.assertFalse(_qwen4_thinking_enabled({"thinking_mode": "off"}))
        self.assertTrue(_qwen4_thinking_enabled({"reasoning_effort": "high", "thinking_mode": "off"}))
        self.assertTrue(_qwen4_thinking_enabled({"reasoning_effort": "high"}))
        self.assertTrue(_qwen4_thinking_enabled({}))

        # Global thinking_enabled stays unchanged for Inkling / Hy4 / Ling32 / Flash-Next
        self.assertTrue(thinking_enabled({"reasoning_effort": "minimal"}))
        self.assertTrue(thinking_enabled({"thinking_mode": "off"}))
        self.assertTrue(thinking_enabled({"enable_thinking": True, "reasoning_effort": "off"}))

        # _qwen4_prepare_messages coerces non-dict arguments safely without mutating caller objects
        coerced = _qwen4_prepare_messages([
            {"role": "assistant", "tool_calls": [
                {"function": {"name": "a", "arguments": "[1, 2]"}},
                {"function": {"name": "b", "arguments": [1, 2]}},
                {"name": "c", "arguments": 123},
            ]},
            {"role": "assistant", "tool_calls": "not-a-list"},
        ])
        self.assertEqual(coerced[0]["tool_calls"][0]["function"]["arguments"], {"arguments": "[1, 2]"})
        self.assertEqual(coerced[0]["tool_calls"][1]["function"]["arguments"], {"arguments": "[1, 2]"})
        self.assertEqual(coerced[0]["tool_calls"][2]["arguments"], {"arguments": "123"})
        self.assertEqual(coerced[1]["tool_calls"], "not-a-list")

    def test_frontend_conversions_map_efforts_cleanly(self):
        for given, want_effort, want_tail in (
            ("none", "off", "<think></think>"),
            ("low", "low", "<think>"),
            ("medium", "high", "<think>"),
            ("high", "xhigh", "<think>"),
        ):
            with self.subTest(api="openai", given=given):
                msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": given})
                p = self.ct.render(msgs, tools=tools, **kw)
                self.assertIn(f"Reasoning effort is set to {want_effort}.", p)
                self.assertTrue(p.endswith(f"<|im_start|>assistant\n{want_tail}"))

            with self.subTest(api="responses", given=given):
                rreq = {"input": "hi", "reasoning": {"effort": given}}
                msgs = responses_mod.input_messages(rreq)
                tools = responses_mod.request_tools(rreq)[0]
                kw = responses_mod.template_kwargs(rreq, {})
                p = self.ct.render(msgs, tools=tools, **kw)
                self.assertIn(f"Reasoning effort is set to {want_effort}.", p)
                self.assertTrue(p.endswith(f"<|im_start|>assistant\n{want_tail}"))

            with self.subTest(api="anthropic", given=given):
                msgs, tools, kw = anthropic_to_messages({"messages": [{"role": "user", "content": "hi"}], "output_config": {"effort": given}})
                p = self.ct.render(msgs, tools=tools, **kw)
                self.assertIn(f"Reasoning effort is set to {want_effort}.", p)
                self.assertTrue(p.endswith(f"<|im_start|>assistant\n{want_tail}"))

    def test_compact_streaming_parse_one_char_at_a_time(self):
        tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
        cases = [
            ("reasoning</think>answer", True, None, "reasoning", "answer", []),
            ("</think>answer", True, None, "", "answer", []),
            ('He said "done."</think>42', True, None, 'He said "done."', "42", []),
            (
                "need weather</think><tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>",
                True,
                tools,
                "need weather",
                "",
                [("get_weather", {"city": "Tokyo"})],
            ),
            ("Direct answer", False, None, "", "Direct answer", []),
            (
                "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
                False,
                tools,
                "",
                "",
                [("get_weather", {"city": "Paris"})],
            ),
        ]
        for raw, think, tlist, want_r, want_c, want_calls in cases:
            with self.subTest(raw=raw[:25], think=think):
                p = OutputParser(thinking=think, tools=tlist)
                evs = []
                for ch in raw:
                    evs.extend(p.feed(ch))
                evs.extend(p.finish("stop"))
                got_r = "".join(e.text for e in evs if e.kind == "reasoning")
                got_c = "".join(e.text for e in evs if e.kind == "content")
                got_calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
                self.assertEqual(got_r, want_r)
                self.assertEqual(got_c, want_c)
                self.assertEqual(got_calls, want_calls)

    def test_multiturn_tool_calls_string_and_dict_arguments(self):
        tools = [{"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}]
        msgs_str = [
            {"role": "user", "content": "Weather in Tokyo?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "call weather",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Tokyo", "days": 3}'}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 22}'},
            {"role": "user", "content": "Thanks"},
        ]
        msgs_dict = [
            msgs_str[0],
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "call weather",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Tokyo", "days": 3}}}],
            },
            msgs_str[2],
            msgs_str[3],
        ]
        # Raw Jinja raises on string arguments, ChatTemplate.render coerces cleanly without mutating input
        with self.assertRaises(TemplateRequestError):
            self.ct.template.render(messages=msgs_str, tools=tools, add_generation_prompt=True)

        p_str = self.ct.render(msgs_str, tools=tools)
        p_dict = self.ct.render(msgs_dict, tools=tools)
        self.assertEqual(p_str, p_dict)
        self.assertIsInstance(msgs_str[1]["tool_calls"][0]["function"]["arguments"], str)
        self.assertIn("<|im_start|>tool\n{\"temp\": 22}\n<|im_end|>\n", p_str)
        self.assertIn("<think>call weather</think><tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n", p_str)


class _ScriptedEngine(MockEngine):
    def __init__(self, tok, replies):
        super().__init__(tok, list(replies))
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class Qwen4ServiceTests(unittest.TestCase):
    def test_arch_from_tokenizer(self):
        self.assertEqual(arch_from_tokenizer(None, "qwen4"), "qwen4exp")
        self.assertEqual(arch_from_tokenizer("qwen35moe", "qwen4"), "qwen35moe")

    def test_service_http_and_compact_retries(self):
        with tempfile.TemporaryDirectory() as td:
            ct = _make_template(td)
            tok = ByteTokenizer()
            # 1) Normal compact think reply
            # 2) reasoning_close_retry (reply stops inside thinking -> closes with compact </think>, no trailing \n\n)
            # 3) tool_markup_retry (unreadable markup -> retry uses compact <think></think>)
            # 4) reasoning_budget_tokens wrap-up (closes with </think>, no trailing \n\n)
            eng = _ScriptedEngine(tok, [
                "thought</think>hello",
                "unfinished thought", "final answer",
                "<tool_call>\n<=>\n</function>\n</tool_call>", "all good",
                "a" * 30, "wrapped answer",
            ])
            svc = Service(eng, tok, ct)
            svc.reasoning_close_retry = True
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                def post(body):
                    req = urllib.request.Request(
                        base + "/v1/chat/completions",
                        data=json.dumps(body).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=15) as r:
                        return json.loads(r.read())

                # 1) medium effort normalized + compact think parsed
                r1 = post({"model": "m", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "medium"})
                self.assertEqual(r1["choices"][0]["message"]["reasoning_content"], "thought")
                self.assertEqual(r1["choices"][0]["message"]["content"], "hello")
                self.assertIn("Reasoning effort is set to high.", tok.decode(eng.prompts[0]))

                # 2) reasoning_close_retry closes with compact </think> (no \n\n)
                r2 = post({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100})
                self.assertEqual(r2["choices"][0]["message"]["content"], "final answer")
                self.assertTrue(tok.decode(eng.prompts[2]).endswith("</think>"))

                # 3) tool_markup_retry uses compact <think></think>
                tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
                r3 = post({"model": "m", "messages": [{"role": "user", "content": "weather"}], "tools": tools, "reasoning_effort": "none", "max_tokens": 4000})
                self.assertEqual(r3["choices"][0]["message"]["content"], "all good")
                self.assertTrue(tok.decode(eng.prompts[4]).endswith("<|im_start|>assistant\n<think></think>"))

                # 4) reasoning_budget_tokens wrap-up ends with </think> (no trailing \n\n)
                r4 = post({"model": "m", "messages": [{"role": "user", "content": "hi"}], "reasoning_budget_tokens": 10, "max_tokens": 4000})
                self.assertEqual(r4["choices"][0]["message"]["content"], "wrapped answer")
                self.assertTrue(tok.decode(eng.prompts[6]).endswith("</think>"))
            finally:
                httpd.shutdown()
                httpd.server_close()


    def test_qwen4_effort_end_prefix_and_tail_normalization(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tok = ByteTokenizer()
            eng = _ScriptedEngine(tok, ["ok"])
            svc = Service(eng, tok, _make_template(td))
            svc.effort_end = True
            msgs = [{"role": "user", "content": "hello world"}]
            p_def = svc.render_prompt(msgs, None, {})
            p_med = svc.render_prompt(msgs, None, {"reasoning_effort": "med"})
            p_high = svc.render_prompt(msgs, None, {"reasoning_effort": "high"})
            p_low = svc.render_prompt(msgs, None, {"reasoning_effort": "low"})
            p_xhigh = svc.render_prompt(msgs, None, {"reasoning_effort": "xhigh"})
            p_off = svc.render_prompt(msgs, None, {"reasoning_effort": "off"})
            self.assertEqual(p_def, p_med)
            self.assertEqual(p_def, p_high)
            self.assertIn("Reasoning effort is set to high.", p_low)
            self.assertIn("Reasoning effort is set to low.<|im_end|>", p_low)
            self.assertNotIn("Keep your thinking brief", p_low)
            self.assertIn("Reasoning effort is set to high.", p_xhigh)
            self.assertIn("Reasoning effort is set to xhigh.<|im_end|>", p_xhigh)
            self.assertTrue(p_off.endswith("<|im_start|>assistant\n<think></think>"))
            long_msgs = [{"role": "user", "content": "a " * 60}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
            base_ids = svc.encode_prompt(long_msgs, None, {}, store=False)
            base_n = svc.resolve_prefix({"messages": 1}, long_msgs, None, {}, base_ids)["tokens"]
            for eff in ("medium", "med", "auto", "default", "high", "low", "xhigh", "off"):
                kw = {"reasoning_effort": eff}
                ids = svc.encode_prompt(long_msgs, None, kw, store=False)
                got_n = svc.resolve_prefix({"messages": 1}, long_msgs, None, kw, ids)["tokens"]
                self.assertEqual(got_n, base_n, f"prefix drifted for reasoning_effort={eff}")


if __name__ == "__main__":
    unittest.main()
