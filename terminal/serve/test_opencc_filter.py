"""Unit and integration tests for opt-in OpenCC Simplified<->Traditional streaming filter and tool-arg display filter."""
from __future__ import annotations

import json
import os
import sys
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.frontend import (
    CALL_END,
    CALL_START,
    FUNC_END,
    FUNC_START,
    PARAM_END,
    PARAM_START,
    ChatTemplate,
    Event,
    NemochonkOutputParser,
    OutputParser,
    ToolCall,
)
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve.server_parts.opencc_filter import (
    DEFAULT_TOOL_DISPLAY_FIELDS,
    OPENCC_PRESETS,
    OpenCCError,
    OpenCCStreamFilter,
    ToolArgDisplayFilter,
    _looks_like_path,
    _resolve_config_spec,
    open_converter,
)


class FakeS2TWConverter:
    """Deterministic phrase-aware s2tw subset converter for dependency-free testing."""

    _PHRASES = (
        ("皇后", "皇后"),       # stays 后 in 皇后
        ("后山", "後山"),       # becomes 後 in 后山
        ("简体字", "簡體字"),
        ("转换测试", "轉換測試"),
        ("实验", "實驗"),
        ("解决", "解決"),
        ("选择", "選擇"),
        ("区别", "區別"),
        ("问题", "問題"),
        ("什么", "什麼"),
        ("简体", "簡體"),
        ("标题", "標題"),
        ("选项", "選項"),
        ("简单", "簡單"),
        ("说明", "說明"),
        ("继续", "繼續"),
        ("这是", "這是"),
        ("与", "與"),
    )

    def convert(self, text: str) -> str:
        out = text
        for src, dst in self._PHRASES:
            out = out.replace(src, dst)
        return out

    def close(self) -> None:
        pass


SCHEMA = {
    "name": "ask_user_question",
    "parameters": {
        "properties": {
            "question": {"type": "string"},
            "path": {"type": "string"},
            "options": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "description": {"type": "string"},
                    },
                },
            },
        },
        "required": ["question"],
    },
}

Q_SIMP = "你的问题是什么"
Q_TRAD = "你的問題是什麼"
TITLE_SIMP = "简体标题"
TITLE_TRAD = "簡體標題"
LABEL_SIMP = "选项一"
LABEL_TRAD = "選項一"
DESC_SIMP = "简单的说明"
DESC_TRAD = "簡單的說明"
PATH_SIMP = "简体的路径"
PATH_VAL = "C:\\Users\\简体\\x.txt"
OPTIONS_JSON = '[{"label": "选项一", "description": "简单的说明"}]'


def _ask_call_text(question: str = Q_SIMP) -> str:
    return (
        f"{CALL_START}\n{FUNC_START}ask_user_question>\n"
        f"{PARAM_START}question>\n{question}\n{PARAM_END}\n"
        f"{PARAM_START}path>\n{PATH_SIMP}\n{PARAM_END}\n"
        f"{PARAM_START}options>\n{OPTIONS_JSON}\n{PARAM_END}\n"
        f"{FUNC_END}\n{CALL_END}"
    )


def _feed_chunks(parser, text: str, size: int):
    events = []
    for i in range(0, len(text), size):
        events.extend(parser.feed(text[i:i + size]))
    events.extend(parser.finish("stop"))
    return events


class OpenCCStreamFilterTests(unittest.TestCase):
    def setUp(self):
        self.conv = FakeS2TWConverter()

    def test_single_shot_and_chunked_streaming_match_and_preserve_phrases_and_units(self):
        sample = "实验能解决的选择，皇后与后山的区别。Prefill 214,052 tokens, 0.2.41, 35 tok/s"
        expected = self.conv.convert(sample)
        self.assertIn("實驗", expected)
        self.assertIn("皇后", expected)
        self.assertIn("後山", expected)
        for token in ("214,052", "0.2.41", "35 tok/s", "Prefill"):
            self.assertIn(token, expected)
        for size in (1, 2, 3, 5, len(sample)):
            with self.subTest(size=size):
                filt = OpenCCStreamFilter(self.conv)
                got = "".join(filt.feed(sample[i:i + size]) for i in range(0, len(sample), size)) + filt.flush()
                self.assertEqual(got, expected)

    def test_notify_tag_flushes_buffered_tail(self):
        filt = OpenCCStreamFilter(self.conv)
        self.assertEqual(filt.feed("实验"), "")
        self.assertEqual(filt.notify_tag("<tool_call>"), "實驗")
        self.assertEqual(filt.flush(), "")

    def test_config_spec_validation_and_missing_backend_raises_opencc_error(self):
        self.assertIn("s2tw", OPENCC_PRESETS)
        with mock.patch("serve.server_parts.opencc_filter._DATA_DIRS", ()):      # this machine may have OpenCC installed
            self.assertEqual(_resolve_config_spec("s2tw"), "s2tw.json")
        with self.assertRaises(ValueError):
            _resolve_config_spec("")
        with self.assertRaises(ValueError):
            _resolve_config_spec("not-a-preset-or-json")
        with self.assertRaises(OpenCCError):
            open_converter("not-a-preset-or-json")
        with mock.patch("serve.server_parts.opencc_filter._load_library", return_value=None), \
                mock.patch("serve.server_parts.opencc_filter.importlib.import_module", side_effect=ImportError("no opencc")):
            with self.assertRaises(OpenCCError):
                open_converter("s2tw")


class ToolArgDisplayFilterTests(unittest.TestCase):
    def setUp(self):
        self.conv = FakeS2TWConverter()
        self.filt = ToolArgDisplayFilter(self.conv)

    def test_display_field_whitelist_and_env_override(self):
        for key in ("question", "header", "label", "description", "title", "hint", "summary", "message", "prompt"):
            self.assertTrue(self.filt.is_display_field(key))
            self.assertIn(key, DEFAULT_TOOL_DISPLAY_FIELDS)
        for key in ("path", "command", "code", "id", "url", "file_path"):
            self.assertFalse(self.filt.is_display_field(key))
        with mock.patch.dict(os.environ, {"OPENCC_TOOL_FIELDS": "custom_label, notes"}):
            custom = ToolArgDisplayFilter(self.conv)
            self.assertTrue(custom.is_display_field("custom_label"))
            self.assertTrue(custom.is_display_field("notes"))
            self.assertFalse(custom.is_display_field("question"))

    def test_display_fields_convert_while_execution_and_paths_never_do(self):
        self.assertEqual(self.filt.convert_value("question", Q_SIMP), Q_TRAD)
        self.assertEqual(self.filt.convert_value("title", TITLE_SIMP), TITLE_TRAD)
        self.assertEqual(self.filt.convert_value("label", LABEL_SIMP), LABEL_TRAD)
        self.assertEqual(self.filt.convert_value("description", DESC_SIMP), DESC_TRAD)
        self.assertEqual(self.filt.convert_value("path", Q_SIMP), Q_SIMP)
        self.assertEqual(self.filt.convert_value("command", "简体命令"), "简体命令")
        self.assertEqual(self.filt.convert_value("code", "简体代码"), "简体代码")
        # Path/URL/UNC values inside display fields stay untouched.
        for path_like in (PATH_VAL, "/home/简体", "\\\\srv\\简体", "~简体/file", "https://简体.com/x"):
            with self.subTest(path_like=path_like):
                self.assertTrue(_looks_like_path(path_like))
                self.assertEqual(self.filt.convert_value("question", path_like), path_like)
        self.assertFalse(_looks_like_path(Q_SIMP))

    def test_convert_obj_nested_containers_and_non_strings(self):
        obj = self.filt.convert_obj({
            "question": Q_SIMP,
            "path": PATH_SIMP,
            "meta": {"title": TITLE_SIMP, "count": 42},
            "options": [{"label": LABEL_SIMP, "description": DESC_SIMP}],
        })
        self.assertEqual(obj["question"], Q_TRAD)
        self.assertEqual(obj["path"], PATH_SIMP)
        self.assertEqual(obj["meta"]["title"], TITLE_TRAD)
        self.assertEqual(obj["meta"]["count"], 42)
        self.assertEqual(obj["options"][0]["label"], LABEL_TRAD)
        self.assertEqual(obj["options"][0]["description"], DESC_TRAD)
        self.assertEqual(self.filt.convert_obj([{"label": LABEL_SIMP}])[0]["label"], LABEL_TRAD)


class ParserDisplayFilterIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.filt = ToolArgDisplayFilter(FakeS2TWConverter())

    def test_stock_parser_leaves_tool_args_untouched(self):
        raw = _ask_call_text()
        for stream in (False, True):
            with self.subTest(stream=stream):
                p = OutputParser(thinking=False, tools=[SCHEMA], stream_tools=stream)
                evs = _feed_chunks(p, raw, 3)
                final_args = [e.call.arguments for e in evs if e.kind == "tool_call"][-1]
                self.assertEqual(final_args["question"], Q_SIMP)
                self.assertEqual(final_args["path"], PATH_SIMP)
                self.assertEqual(final_args["options"][0]["label"], LABEL_SIMP)
                if stream:
                    streamed = json.loads("".join(e.text for e in evs if e.kind == "tool_args"))
                    self.assertEqual(streamed["question"], Q_SIMP)

    def test_filtered_parser_converts_display_fields_consistently_across_chunk_sizes(self):
        raw = _ask_call_text()
        for size in (1, 3, len(raw)):
            with self.subTest(size=size):
                p = OutputParser(thinking=False, tools=[SCHEMA], stream_tools=True)
                p.display_filter = self.filt
                evs = _feed_chunks(p, raw, size)
                final_args = [e.call.arguments for e in evs if e.kind == "tool_call"][-1]
                streamed = json.loads("".join(e.text for e in evs if e.kind == "tool_args"))
                self.assertEqual(streamed, final_args)
                self.assertEqual(final_args["question"], Q_TRAD)
                self.assertEqual(final_args["path"], PATH_SIMP)
                self.assertEqual(final_args["options"][0]["label"], LABEL_TRAD)
                self.assertEqual(final_args["options"][0]["description"], DESC_TRAD)

    def test_filtered_streamed_path_in_display_field_stays_untouched(self):
        for path_val in (PATH_VAL, "https://简体.com/doc", "/home/简体/test"):
            with self.subTest(path_val=path_val):
                raw = _ask_call_text(question=path_val)
                p = OutputParser(thinking=False, tools=[SCHEMA], stream_tools=True)
                p.display_filter = self.filt
                evs = _feed_chunks(p, raw, 2)
                final_args = [e.call.arguments for e in evs if e.kind == "tool_call"][-1]
                streamed = json.loads("".join(e.text for e in evs if e.kind == "tool_args"))
                self.assertEqual(final_args["question"], path_val)
                self.assertEqual(streamed["question"], path_val)

    def test_nemochonk_parser_applies_display_filter_on_emit(self):
        p = NemochonkOutputParser(tools=[SCHEMA], stream_tools=True, declared_only=True)
        p.display_filter = self.filt
        raw = f'[TOOL_CALLS]ask_user_question[ARGS]{{"question": "{Q_SIMP}", "path": "{PATH_SIMP}"}}'
        evs = _feed_chunks(p, raw, 4)
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].arguments["question"], Q_TRAD)
        self.assertEqual(calls[0].arguments["path"], PATH_SIMP)


class ServerOpenCCIntegrationTests(unittest.TestCase):
    def test_run_opencc_flushes_between_reasoning_content_and_tool_call(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(TERMINAL / "serve/chat_template.jinja"))
        svc.opencc = FakeS2TWConverter()
        fake_stream = [
            ("event", Event("reasoning", "实验")),
            ("event", Event("content", "能解决")),
            ("event", Event("content", "的选择。")),
            ("event", Event("tool_call", "", call=ToolCall(name="search", arguments={"q": "实验"}))),
            ("event", Event("content", "继续")),
            ("done", {"finish": "stop", "completion_tokens": 5}),
        ]
        with mock.patch.object(svc, "_run", return_value=iter(fake_stream)):
            out = list(svc._run_opencc([1], True, None, 64, {}, mock.MagicMock()))
        reasoning = "".join(p.text for k, p in out if k == "event" and p.kind == "reasoning")
        content = "".join(p.text for k, p in out if k == "event" and p.kind == "content")
        tools = [p.call for k, p in out if k == "event" and p.kind == "tool_call"]
        self.assertEqual(reasoning, "實驗")
        self.assertEqual(content, "能解決的選擇。繼續")
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0].arguments, {"q": "实验"})

    def test_http_chat_and_raw_completions_with_opencc(self):
        tok = ByteTokenizer()
        script = "这是实验\n</think>\n\n皇后与后山的选择。"
        svc = Service(MockEngine(tok, script), tok, ChatTemplate(TERMINAL / "serve/chat_template.jinja"))
        svc.opencc = FakeS2TWConverter()
        httpd = serve(svc, "127.0.0.1", 0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            # Chat completions: prose and reasoning are converted
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                body = json.loads(r.read())
            msg = body["choices"][0]["message"]
            self.assertEqual(msg["reasoning_content"].strip(), "這是實驗")
            self.assertEqual(msg["content"], "皇后與後山的選擇。")

            # Raw /v1/completions: verbatim continuation is NEVER altered by OpenCC
            req_raw = urllib.request.Request(
                base + "/v1/completions",
                data=json.dumps({"model": "m", "prompt": "raw", "max_tokens": 128}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_raw, timeout=15) as r:
                raw_body = json.loads(r.read())
            self.assertIn("这是实验", raw_body["choices"][0]["text"])
            self.assertIn("皇后与后山的选择。", raw_body["choices"][0]["text"])
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
