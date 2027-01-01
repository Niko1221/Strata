"""Serve layer unit tests for DeepSeek-V4.1-Flash-1214:
- Verbatim official 1214 chat_template.jinja (all 3 updates vs 1017: tool_result blocks pass-through,
  content_blocks fallback, image placeholder guard in text & tool_result blocks)
- Parallel DSML tool calling (DsmlOutputParser) & thinking ON default
- Official sampling defaults (temperature=1.0, top_p=1.0)
- dsv41_kind direct-GGUF engine_args & DsPictures direct --mmproj support
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import ds_pictures, dsml, dsv41_kind, frontend, toolformat  # noqa: E402
from serve.server_parts.http_api import MODEL_CARD_SAMPLING, model_card_sampling  # noqa: E402


class Official1214TemplateAndDsml(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tpl = frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE)

    def test_template_detected_as_dsml_with_parallel_tool_caps(self):
        self.assertEqual(toolformat.tool_format(self.tpl.source), "dsml")
        self.assertIs(frontend.parser_for_template(self.tpl.source), dsml.DsmlOutputParser)
        self.assertTrue(self.tpl.caps["supports_tools"])
        self.assertTrue(self.tpl.caps["supports_tool_calls"])
        self.assertTrue(self.tpl.caps["supports_parallel_tool_calls"])
        self.assertTrue(self.tpl.caps["supports_system_role"])
        self.assertTrue(self.tpl.caps["supports_preserve_reasoning"])
        self.assertTrue(dsml.v41_template_ok(self.tpl.source))

    def test_1214_update1_tool_result_blocks_pass_through(self):
        msgs = [
            {"role": "user", "content": "Inspect screenshot"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "snap", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [
                {"type": "text", "text": "Captured view"},
                {"type": "image"},
            ]},
        ]
        rendered = self.tpl.render(msgs, add_generation_prompt=True)
        self.assertIn("<tool_result>Captured view\n\n<｜deepseek_image｜></tool_result>", rendered)
        self.assertTrue(rendered.endswith("<｜Assistant｜><think>"))

    def test_1214_update2_content_blocks_fallback(self):
        msgs = [
            {"role": "system", "content_blocks": [{"type": "text", "text": "Sys block text"}]},
            {"role": "user", "content_blocks": [{"type": "text", "text": "User block text"}]},
            {"role": "assistant", "content_blocks": [{"type": "text", "text": "Assistant block text"}]},
            {"role": "tool", "tool_call_id": "c2", "content_blocks": [{"type": "text", "text": "Tool block text"}]},
        ]
        rendered = self.tpl.render(msgs, add_generation_prompt=True)
        self.assertIn("Sys block text", rendered)
        self.assertIn("User block text", rendered)
        self.assertIn("Assistant block text", rendered)
        self.assertIn("<tool_result>Tool block text</tool_result>", rendered)

    def test_1214_update3_image_placeholder_guard(self):
        with self.assertRaises(frontend.TemplateRequestError):
            self.tpl.render([{"role": "user", "content": [{"type": "text", "text": "bad <｜deepseek_image｜>"}]}])
        with self.assertRaises(frontend.TemplateRequestError):
            self.tpl.render([
                {"role": "user", "content": "hi"},
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "sneaky <｜deepseek_image｜>"}]},
            ])

    def test_thinking_on_default_and_effort_levels(self):
        out_default = self.tpl.render([{"role": "user", "content": "hi"}], add_generation_prompt=True)
        self.assertIn("Reasoning Effort: 75", out_default)
        self.assertTrue(out_default.endswith("<｜Assistant｜><think>"))
        out_none = self.tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="none", add_generation_prompt=True)
        self.assertTrue(out_none.endswith("<｜Assistant｜></think>"))
        out_max = self.tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="max", add_generation_prompt=True)
        self.assertIn("Reasoning Effort: 100", out_max)

        frontend.use_family("deepseek41")
        try:
            self.assertEqual(frontend.effort_kwargs("low"), {"reasoning_effort": "low"})
            self.assertEqual(frontend.effort_kwargs("medium"), {"reasoning_effort": "medium"})
            self.assertEqual(frontend.effort_kwargs("high"), {"reasoning_effort": "high"})
            self.assertEqual(frontend.effort_kwargs("max"), {"reasoning_effort": "max"})
            self.assertEqual(frontend.effort_kwargs("none"), {"enable_thinking": False})
            self.assertEqual(frontend.effort_kwargs(88), {"reasoning_effort": 88})
        finally:
            frontend.use_family(None)

    def test_parallel_dsml_tool_call_parsing(self):
        tools = [
            {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}},
            {"name": "get_time", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}},
        ]
        parser = dsml.DsmlOutputParser(thinking=True, tools=tools)
        stream = (
            "Checking both.\n</think>\n"
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Zagreb</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            '<｜DSML｜ invoke name="get_time">\n'
            '<｜DSML｜ parameter name="tz" string="true">CET</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>"
        )
        events = []
        for i in range(0, len(stream), 7):
            events.extend(parser.feed(stream[i:i + 7]))
        events.extend(parser.finish("stop"))
        calls = [ev.call for ev in events if ev.kind == "tool_call"]
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "Zagreb", "days": 3})
        self.assertEqual(calls[1].name, "get_time")
        self.assertEqual(calls[1].arguments, {"tz": "CET"})

    def test_dsml_string_flag_is_local_to_each_call(self):
        props = {"id": {"type": ["string", "integer"]}}
        tools = [{"name": "lookup", "parameters": {"type": "object", "properties": props}}]
        # The same tool accepts both a string key and a row number. A chunk can span both calls.
        for values in (["123", 123], [123, "123"]):
            calls = [{"function": {"name": "lookup", "arguments": {"id": value}}} for value in values]
            rendered = self.tpl.render([{"role": "user", "content": "Look up both"},
                                        {"role": "assistant", "content": "", "tool_calls": calls}])
            end = "</｜DSML｜ calls>"
            text = rendered[rendered.index("<｜DSML｜ calls>"):rendered.index(end) + len(end)]
            expected = [{"id": value} for value in values]
            for chunk in (1, 7, len(text)):
                for stream in (False, True):
                    with self.subTest(values=values, chunk=chunk, stream=stream):
                        parser = dsml.DsmlOutputParser(thinking=False, tools=tools, stream_tools=stream, recover=True)
                        events = []
                        for i in range(0, len(text), chunk):
                            events.extend(parser.feed(text[i:i + chunk]))
                        events.extend(parser.finish("stop"))
                        parsed = [e.call for e in events if e.kind == "tool_call"]
                        self.assertEqual([call.arguments for call in parsed], expected)
                        if stream:
                            for call in parsed:
                                args = "".join(e.text for e in events if e.kind == "tool_args" and e.call.id == call.id)
                                self.assertEqual(json.loads(args), call.arguments)

    def test_bare_invoke_and_unclosed_calls_preserve_streamed_prose_whitespace(self):
        tools = [{"name": "ping", "parameters": {"type": "object", "properties": {}}}]
        # 1. Bare <｜DSML｜ invoke> (no outer <｜DSML｜ calls>) returns to "text" state on close
        bare = '<｜DSML｜ invoke name="ping"></｜DSML｜ invoke>Hello world\nNext line.'
        want_bare = '<tool_call>\n<function=ping>\n</function>\n</tool_call>\nHello world\nNext line.'
        for chunks in (
            [bare],
            [bare[i:i + 1] for i in range(len(bare))],
            [bare[i:i + 3] for i in range(0, len(bare), 3)],
            ['<｜DSML｜ invoke name="ping"></｜DSML｜ invoke>', "Hello", " ", "world", "\n", "Next", " ", "line."],
        ):
            t = dsml.DsmlTranslator()
            got = "".join(t.feed(c) for c in chunks) + t.flush()
            self.assertEqual(got, want_bare, chunks)
            self.assertEqual(t.state, "text")

        # 2. Stray prose inside an unclosed <｜DSML｜ calls> block keeps its spaces and newlines identically across splits
        unclosed = '<｜DSML｜ calls>\n<｜DSML｜ invoke name="ping"></｜DSML｜ invoke>\nHello world\nLine 2.'
        want_unclosed = '<tool_call>\n<function=ping>\n</function>\n</tool_call>\nHello world\nLine 2.'
        for chunks in (
            [unclosed],
            [unclosed[i:i + 1] for i in range(len(unclosed))],
            ['<｜DSML｜ calls>\n', '<｜DSML｜ invoke name="ping"></｜DSML｜ invoke>', "\n", "Hello", " ", "world", "\n", "Line", " ", "2."],
        ):
            t = dsml.DsmlTranslator()
            got = "".join(t.feed(c) for c in chunks) + t.flush()
            self.assertEqual(got, want_unclosed, chunks)

        # 3. End-to-end DsmlOutputParser: tool call + following streamed prose preserve spacing
        parser = dsml.DsmlOutputParser(thinking=False, tools=tools)
        events = []
        for c in ['<｜DSML｜ invoke name="ping"></｜DSML｜ invoke>', "Hello", " ", "world", "\n", "Next", " ", "line."]:
            events.extend(parser.feed(c))
        events.extend(parser.finish("stop"))
        self.assertEqual([e.call.name for e in events if e.kind == "tool_call"], ["ping"])
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Hello world\nNext line.")

        # 4. Bare <｜DSML｜ invoke> followed by a closing </｜DSML｜ calls> (missing opener) consumes the closer cleanly
        for sep in ("\n", "  ", ""):
            stray_close = f'<｜DSML｜ invoke name="ping"></｜DSML｜ invoke>{sep}</｜DSML｜ calls>'
            for size in (len(stray_close), 5, 1):
                with self.subTest(sep=sep, size=size):
                    parser = dsml.DsmlOutputParser(thinking=False, tools=tools)
                    events = []
                    for i in range(0, len(stray_close), size):
                        events.extend(parser.feed(stray_close[i:i + size]))
                    events.extend(parser.finish("stop"))
                    self.assertEqual([e.call.name for e in events if e.kind == "tool_call"], ["ping"])
                    self.assertEqual("".join(e.text for e in events if e.kind == "content"), "")

        # 5. Once prose starts after a bare invoke, a later literal </｜DSML｜ calls> in prose stays literal text
        prose_then_tag = '<｜DSML｜ invoke name="ping"></｜DSML｜ invoke> See </｜DSML｜ calls> docs.'
        for size in (len(prose_then_tag), 5, 1):
            t = dsml.DsmlTranslator()
            got = "".join(t.feed(prose_then_tag[i:i + size]) for i in range(0, len(prose_then_tag), size)) + t.flush()
            self.assertEqual(got, '<tool_call>\n<function=ping>\n</function>\n</tool_call>\n See </｜DSML｜ calls> docs.', size)


class Dsv41SamplingKindAndVision(unittest.TestCase):
    def test_official_sampling_defaults(self):
        self.assertEqual(MODEL_CARD_SAMPLING["deepseek41"]["thinking"], {"temperature": 1.0, "top_p": 1.0})
        self.assertEqual(model_card_sampling("deepseek41", True), {"temperature": 1.0, "top_p": 1.0})
        self.assertEqual(model_card_sampling("deepseek41", False), {"temperature": 1.0, "top_p": 1.0})

    def test_kind_auto_wires_engram_dspark_and_vision_mode(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m = root / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf"
            eg = root / "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
            ds = root / "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"
            mm = root / "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
            for f in (m, eg, ds, mm):
                f.write_bytes(b"GGUF")
            cfg = {
                "arch": "deepseek41",
                "exe": "component:strata-dsv41",
                "args": ["--model", str(m), "--max-context", "131072"],
                "dsv41_vision_device": "cpu",
            }
            self.assertTrue(dsv41_kind.is_dsv41(cfg))
            self.assertTrue(dsv41_kind.is_dsv41_model_path(m))
            argv = dsv41_kind.engine_args(cfg, announce=False)
            self.assertEqual(argv[argv.index("--engram") + 1], str(eg))
            self.assertEqual(argv[argv.index("--dspark-gguf") + 1], str(ds))
            self.assertEqual(argv[argv.index("--mmproj") + 1], str(mm))
            self.assertEqual(argv[argv.index("--vision-mode") + 1], "cpu")
            self.assertNotIn("--vision-resident", argv)

            # DsPictures works directly with --mmproj (no --pack needed)
            pics = ds_pictures.DsPictures.from_config({**cfg, "args": argv})
            self.assertIsNotNone(pics)
            self.assertEqual(pics.image_token, 129264)
            # Dynamic image_token override takes precedence when resolved from tokenizer/engine
            pics_dyn = ds_pictures.DsPictures.from_config({**cfg, "args": argv}, image_token=129264)
            self.assertEqual(pics_dyn.image_token, 129264)
            # Direct-GGUF pre-tokenizer "joyai-llm" maps to deepseek3 sequence rule
            import strata_tokenizer as st_tok
            self.assertEqual(st_tok.pre_tokenizer_kind("joyai-llm"), "deepseek3")
            # Turning vision off strips --mmproj and disables DsPictures
            off_argv = dsv41_kind.engine_args({**cfg, "ui_vision_enabled": False}, announce=False)
            self.assertNotIn("--mmproj", off_argv)
            self.assertIn("--vision", off_argv)
            self.assertIsNone(ds_pictures.DsPictures.from_config({**cfg, "ui_vision_enabled": False, "args": off_argv}))

    def test_dsv41_shared_settings_accepts_max_xhigh_and_integer_effort(self):
        """#93 P1-3: DeepSeek-V4.1 official reasoning_effort='max' (plus xhigh->max and int 1..100) never fails startup or POST /settings."""
        from serve.server_parts.http_api import clean_shared_defaults, load_shared_settings
        from serve import server as S

        self.assertEqual(clean_shared_defaults({"reasoning_effort": "max"}, dsv41=True), {"reasoning_effort": "max"})
        self.assertEqual(clean_shared_defaults({"reasoning_effort": "xhigh"}, dsv41=True), {"reasoning_effort": "max"})
        self.assertEqual(clean_shared_defaults({"reasoning_effort": 50}, dsv41=True), {"reasoning_effort": 50})
        self.assertEqual(clean_shared_defaults({"reasoning_effort": "off"}, dsv41=True), {"reasoning_effort": "none"})
        with self.assertRaises(ValueError):
            clean_shared_defaults({"reasoning_effort": 0}, dsv41=True)
        with self.assertRaises(ValueError):
            clean_shared_defaults({"reasoning_effort": 101}, dsv41=True)
        with tempfile.TemporaryDirectory() as d:
            sp = Path(d) / "dsv41.shared-settings.json"
            sp.write_text(json.dumps({"reasoning_effort": "max", "temperature": 1.0}), encoding="utf-8")
            self.assertEqual(load_shared_settings(sp, dsv41=True), {"reasoning_effort": "max", "temperature": 1.0})

        svc = S.Service.__new__(S.Service)
        svc.hy4 = False
        svc.dsv41 = True
        svc.family = "deepseek41"
        svc.shared_path = None
        self.assertEqual(svc.set_shared({"reasoning_effort": "max"}), {"reasoning_effort": "max"})
        self.assertEqual(svc.set_shared({"reasoning_effort": 75}), {"reasoning_effort": 75})


if __name__ == "__main__":
    unittest.main()
