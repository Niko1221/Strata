"""Server regression tests for hy4-flash chat, tool calls and picture inputs."""
from __future__ import annotations

import io
import json
import struct
import threading
from pathlib import Path
import unittest
from unittest import mock

try:
    import pytest
except ImportError:  # the minimal serving runtime check runs unittest with the runtime requirements only
    raise unittest.SkipTest("needs pytest (fixtures and parametrize)")

from serve import frontend, hytk
from serve.hy4_flash_pictures import Hy4FlashPictures
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, arch_from_tokenizer, engine_args
from tools.strata_tokenizer import Tokenizer

FIXTURE = Path(__file__).parent / "fixtures" / "hy4_flash" / "chat_template.jinja"
TK = ":6124c78e"


def translate(text: str, suffix: str = TK, chunk: int | None = None) -> str:
    """`text` through the translator, optionally in `chunk`-byte pieces."""
    t = hytk.HyTranslator(hytk.Markers(suffix))
    if chunk is None:
        return t.feed(text) + t.flush()
    out = [t.feed(text[i:i + chunk]) for i in range(0, len(text), chunk)]
    out.append(t.flush())
    return "".join(out)


def every_split(text: str, suffix: str = TK) -> str:
    """The same text fed one byte at a time; the result every other split must equal."""
    return translate(text, suffix, chunk=1)


def test_suffix_comes_from_the_real_template():
    assert hytk.suffix_from_template(FIXTURE.read_text(encoding="utf-8")) == TK


def test_suffix_other_spellings():
    assert hytk.suffix_from_template('{%- set HYTK = ":abc123" %}') == ":abc123"
    assert hytk.suffix_from_template("{%-set HYTK=':x' -%}") == ":x"
    # A template that builds the markers with no suffix at all: "" is an answer, not a failure.
    assert hytk.suffix_from_template("{%- set HYTK = '' %}") == ""
    # Not an hy4-flash template.
    assert hytk.suffix_from_template("{% for m in messages %}{{ m.content }}{% endfor %}") is None
    assert hytk.suffix_from_template("") is None


def test_suffix_from_a_hand_edited_template_without_hytk():
    """No HYTK, but the arg_key/arg_value pair is there literally - the one shape no other family writes."""
    assert hytk.suffix_from_template("...<arg_key:zz>{k}</arg_key:zz>...") == ":zz"


def test_thinking_tags_are_translated():
    got = translate("thinking out loud</think:6124c78e>the answer")
    assert got == "thinking out loud</think>the answer"
    assert every_split("thinking out loud</think:6124c78e>the answer") == got


def test_open_think_tag_too():
    assert translate("<think:6124c78e>why</think:6124c78e>so") == "<think>why</think>so"


def test_text_that_only_looks_like_a_marker_is_text():
    for text in ("a < b", "1<2 and 3>2", "</think>", "<think>", "<tool_call>", "x</thinking:6124c78e>y"):
        assert translate(text) == text, text
        assert every_split(text) == text, text


def test_a_marker_with_the_wrong_suffix_is_text():
    """Another release's suffix read with this one's: plain text, which is the honest outcome - and the reason
    the suffix is read from the template rather than guessed."""
    assert translate("a</think:deadbeef>b") == "a</think:deadbeef>b"


CALL = (f"<tool_calls{TK}>\n"
        f"<tool_call{TK}>get_weather"
        f"<arg_key{TK}>city</arg_key{TK}><arg_value{TK}>Zagreb</arg_value{TK}>"
        f"<arg_key{TK}>days</arg_key{TK}><arg_value{TK}>3</arg_value{TK}>"
        f"</tool_call{TK}>\n"
        f"</tool_calls{TK}>")


def test_one_call_two_arguments():
    assert translate(CALL) == ("<tool_call>\n<function=get_weather>\n"
                               "<parameter=city>\nZagreb\n</parameter>\n"
                               "<parameter=days>\n3\n</parameter>\n"
                               "</function>\n</tool_call>\n")


def test_a_call_is_the_same_however_it_is_split():
    whole = translate(CALL)
    for chunk in range(1, len(CALL) + 1):
        assert translate(CALL, chunk=chunk) == whole, f"split every {chunk} bytes"


def test_nothing_is_emitted_before_a_marker_is_complete():
    """The invariant a client depends on: a partial marker is held, never shown."""
    t = hytk.HyTranslator(hytk.Markers(TK))
    assert t.feed("answer<tool_cal") == "answer"
    assert t.held == "<tool_cal"
    assert t.feed(f"ls{TK}>") == ""      # completes <tool_calls...>: consumed, nothing shown
    assert t.held == ""


def test_the_tool_name_is_never_shown_as_text():
    t = hytk.HyTranslator(hytk.Markers(TK))
    out = t.feed(f"<tool_calls{TK}><tool_call{TK}>get_wea")
    assert out == ""                     # the name is being collected, not streamed
    out += t.feed(f"ther<arg_key{TK}>")
    assert "<function=get_weather>" in out


def test_two_calls_in_one_block():
    text = (f"<tool_calls{TK}>"
            f"<tool_call{TK}>a<arg_key{TK}>x</arg_key{TK}><arg_value{TK}>1</arg_value{TK}></tool_call{TK}>"
            f"<tool_call{TK}>b<arg_key{TK}>y</arg_key{TK}><arg_value{TK}>2</arg_value{TK}></tool_call{TK}>"
            f"</tool_calls{TK}>")
    got = translate(text)
    assert got.count("<tool_call>") == 2
    assert "<function=a>" in got and "<function=b>" in got
    assert every_split(text) == got


def test_a_call_with_no_arguments():
    text = f"<tool_calls{TK}><tool_call{TK}>now</tool_call{TK}></tool_calls{TK}>"
    assert translate(text) == "<tool_call>\n<function=now>\n</function>\n</tool_call>\n"
    assert every_split(text) == translate(text)


def test_a_json_value_passes_through_as_written():
    """A non-string argument is JSON in the template's own convention; the translator does not touch it."""
    value = json.dumps({"a": [1, 2], "b": "x"})
    text = (f"<tool_calls{TK}><tool_call{TK}>f<arg_key{TK}>o</arg_key{TK}>"
            f"<arg_value{TK}>{value}</arg_value{TK}></tool_call{TK}></tool_calls{TK}>")
    assert value in translate(text)


def test_a_value_containing_angle_brackets():
    value = "if (a<b) { return a>b; }"
    text = (f"<tool_calls{TK}><tool_call{TK}>f<arg_key{TK}>code</arg_key{TK}>"
            f"<arg_value{TK}>{value}</arg_value{TK}></tool_call{TK}></tool_calls{TK}>")
    assert value in translate(text)
    assert every_split(text) == translate(text)


def test_a_call_without_its_block_is_still_a_call():
    """The commonest malformation of this grammar: <tool_call> with no <tool_calls> around it."""
    text = (f"<tool_call{TK}>f<arg_key{TK}>k</arg_key{TK}><arg_value{TK}>v</arg_value{TK}>"
            f"</tool_call{TK}>")
    assert translate(text) == ("<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n"
                               "</function>\n</tool_call>\n")


def test_a_missing_call_close_is_closed_by_the_next_call():
    text = (f"<tool_calls{TK}><tool_call{TK}>a<arg_key{TK}>x</arg_key{TK}><arg_value{TK}>1</arg_value{TK}>"
            f"<tool_call{TK}>b<arg_key{TK}>y</arg_key{TK}><arg_value{TK}>2</arg_value{TK}></tool_call{TK}>"
            f"</tool_calls{TK}>")
    got = translate(text)
    assert got.count("</tool_call>") == 2 and got.count("<tool_call>") == 2


def test_a_turn_that_ends_mid_call_still_yields_the_call():
    """A stop or a length cap inside a call: flush() closes it rather than dropping what was written."""
    text = f"<tool_calls{TK}><tool_call{TK}>f<arg_key{TK}>k</arg_key{TK}><arg_value{TK}>half"
    got = translate(text)
    assert "<function=f>" in got and "<parameter=k>" in got and "half" in got
    assert got.rstrip().endswith("</tool_call>")


def test_a_missing_value_close_is_closed_by_the_next_key():
    text = (f"<tool_calls{TK}><tool_call{TK}>f<arg_key{TK}>a</arg_key{TK}><arg_value{TK}>1"
            f"<arg_key{TK}>b</arg_key{TK}><arg_value{TK}>2</arg_value{TK}></tool_call{TK}></tool_calls{TK}>")
    got = translate(text)
    assert "<parameter=a>" in got and "<parameter=b>" in got and got.count("</parameter>") == 2


def test_turn_markers_are_dropped_not_shown():
    assert translate(f"hello<｜hy_end{TK}｜>") == "hello"
    assert translate(f"<｜hy_start{TK}｜>assistant<｜hy_middle{TK}｜>hi") == "assisthi".replace("assist", "assistant")


def test_the_bare_spelling_parses_too():
    text = ("<tool_calls><tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value>"
            "</tool_call></tool_calls>")
    assert translate(text, suffix="") == ("<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n"
                                          "</function>\n</tool_call>\n")


def test_forced_call_opening_is_written_in_hy4_flash_spelling():
    hytk.configure(TK)
    assert hytk.to_hy_force("<tool_call>\n<function=get_weather>\n") == \
        f"<tool_calls{TK}>\n<tool_call{TK}>get_weather"
    assert hytk.to_hy_force(None) is None
    assert hytk.to_hy_force("") == ""


def test_the_parser_reports_a_tool_call():
    hytk.configure(TK)
    p = hytk.HyOutputParser(thinking=True, tools=[{"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}])
    events = list(p.feed(f"I should look it up.</think{TK}>")) + list(p.feed(CALL)) + list(p.finish("stop"))
    kinds = [e.kind for e in events]
    assert "reasoning" in kinds, kinds
    calls = [e for e in events if e.kind == "tool_call"]
    assert len(calls) == 1, kinds
    call = calls[0]
    name = getattr(call, "name", None) or getattr(getattr(call, "call", None), "name", None)
    assert name == "get_weather", call
    args = getattr(call, "arguments", None) or getattr(getattr(call, "call", None), "arguments", None)
    if isinstance(args, str):
        args = json.loads(args)
    assert args == {"city": "Zagreb", "days": 3}, args


def test_the_parser_splits_thinking_from_the_answer():
    hytk.configure(TK)
    p = hytk.HyOutputParser(thinking=True)
    events = list(p.feed(f"let me think.</think{TK}>The capital of France is Paris.")) + list(p.finish("stop"))
    reasoning = "".join(e.text for e in events if e.kind == "reasoning")
    content = "".join(e.text for e in events if e.kind == "content")
    assert reasoning.strip() == "let me think."
    assert content.strip() == "The capital of France is Paris."


def _parsed(text: str, chunk: int, thinking: bool = True):
    """(calls, reasoning, content) of `text` fed in `chunk`-character pieces."""
    hytk.configure(TK)
    p = hytk.HyOutputParser(thinking=thinking, tools=[{"name": "bash"}, {"name": "list_dir"}])
    events = [e for i in range(0, len(text), chunk) for e in p.feed(text[i:i + chunk])] + list(p.finish("stop"))
    return ([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
            "".join(e.text for e in events if e.kind == "reasoning"),
            "".join(e.text for e in events if e.kind == "content"))


@pytest.mark.parametrize("chunk", (1, 7, 10_000))
@pytest.mark.parametrize("begun", (
    f"<tool_calls{TK}>",
    f"<tool_calls{TK}><tool_call{TK}>bash (there is no such tool)",
    f"<tool_call{TK}>bash (there is no such tool)",
    f"<tool_calls{TK}><tool_call{TK}>bash<arg_key{TK}>command",
    f"<tool_calls{TK}><tool_call{TK}>bash<arg_key{TK}>command</arg_key{TK}>",
    f"<tool_calls{TK}><tool_call{TK}>bash<arg_key{TK}>command</arg_key{TK}><arg_value{TK}>ls</arg_value{TK}>",
    f"<tool_calls{TK}><tool_call{TK}>bash<arg_key{TK}>command</arg_key{TK}><arg_value{TK}>ls</arg_value{TK}></tool_call{TK}>",
))
def test_the_end_of_the_thinking_ends_a_call_begun_in_it(begun, chunk):
    calls, reasoning, content = _parsed(f"Let me look.{begun}</think{TK}>The answer is 42.", chunk)
    assert (calls, content.strip()) == ([], "The answer is 42."), (begun, content)
    assert reasoning.startswith("Let me look.") and TK not in reasoning, reasoning
    real = (f"<tool_calls{TK}>\n<tool_call{TK}>list_dir\n<arg_key{TK}>path</arg_key{TK}>\n"
            f"<arg_value{TK}>/work</arg_value{TK}>\n</tool_call{TK}>\n</tool_calls{TK}>")
    calls, reasoning, content = _parsed(f"Let me look.{begun}</think{TK}>{real}", chunk)
    assert calls == [("list_dir", {"path": "/work"})] and not content.strip(), (begun, calls, content)
    assert TK not in reasoning, reasoning


@pytest.mark.parametrize("thinking", (True, False))
def test_a_close_tag_inside_a_value_is_still_text(thinking):
    text = (f"<tool_calls{TK}><tool_call{TK}>bash<arg_key{TK}>command</arg_key{TK}>"
            f"<arg_value{TK}>echo '</think{TK}>'</arg_value{TK}></tool_call{TK}></tool_calls{TK}>")
    calls, _, _ = _parsed((f"Now.</think{TK}>" if thinking else "") + text, 3, thinking)
    assert calls == [("bash", {"command": f"echo '</think{TK}>'"})]


def test_clean_is_false_while_a_marker_is_held():
    hytk.configure(TK)
    p = hytk.HyOutputParser(thinking=False)
    list(p.feed("text<tool_cal"))
    assert not p.clean
    list(p.feed(f"ls{TK}>"))
    assert p.clean


def test_every_effort_word_renders_against_the_real_template():
    """hy4-flash's template RAISES on a level it does not know, so a mapping that sends "high" to "xhigh" (the Qwen
    table) is a 500 on a request that spelled it. This renders the real template for every spelling a client
    may use and requires each to come out as one of the four levels the template accepts."""
    import jinja2

    from serve import frontend

    source = FIXTURE.read_text(encoding="utf-8")

    def render(kwargs):
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                                 undefined=jinja2.ChainableUndefined,
                                 extensions=["jinja2.ext.loopcontrols"])
        env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(AssertionError(m))
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, **kw)
        return env.from_string(source).render(messages=[{"role": "user", "content": "hi"}],
                                              add_generation_prompt=True, **kwargs)

    frontend.use_family("hy4-flash")
    try:
        for word in ("low", "medium", "high", "xhigh", "max", "maximum", "none", "off", "false", "disabled"):
            kwargs = frontend.effort_kwargs(word)
            out = render(kwargs)                      # raises AssertionError if the template refuses the level
            assert "reasoning_effort:" in out, (word, kwargs)
        # "off" must actually turn the thinking off, which for hy4-flash is no_think and NOT enable_thinking.
        off = frontend.effort_kwargs("none")
        assert off == {"reasoning_effort": "no_think"}, off
        out = render(off)
        assert out.endswith("<think:6124c78e></think:6124c78e>"), out[-60:]
        # and a thinking turn leaves the tag open for the model to continue
        assert render(frontend.effort_kwargs("high")).endswith("<think:6124c78e>")
    finally:
        frontend.use_family(None)


def test_the_qwen_words_still_work_for_qwen():
    """use_family(None) must put the old table back: this file must not change another family's behaviour."""
    from serve import frontend

    frontend.use_family("hy4-flash")
    frontend.use_family(None)
    assert frontend.effort_kwargs("high") == {"reasoning_effort": "xhigh"}
    assert frontend.effort_kwargs("none") == {"enable_thinking": False}


# A tool call can immediately follow reasoning and end at the turn marker.
TOOL_REPLY = f"Check the forecast.</think{TK}>" + CALL.replace("\n", "") + f"<｜hy_end{TK}｜>"


def test_tool_reply_hides_control_markers():
    hytk.configure(TK)
    parser = hytk.HyOutputParser(thinking=True, tools=[{"name": "get_weather"}])
    events = list(parser.feed(TOOL_REPLY)) + list(parser.finish("stop"))
    assert "".join(e.text for e in events if e.kind == "reasoning") == "Check the forecast."
    assert TK not in "".join(e.text for e in events if e.kind == "content")
    assert sum(e.kind == "tool_call" for e in events) == 1


def test_tool_reply_streamed_one_character_at_a_time():
    hytk.configure(TK)
    text = TOOL_REPLY
    schemas = [{"name": "get_weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}}}}]
    whole = hytk.HyOutputParser(thinking=True, tools=schemas)
    a = list(whole.feed(text)) + list(whole.finish("stop"))
    piece = hytk.HyOutputParser(thinking=True, tools=schemas)
    b = []
    for ch in text:
        b += list(piece.feed(ch))
    b += list(piece.finish("stop"))

    def calls(evs):
        out = []
        for e in evs:
            if e.kind != "tool_call":
                continue
            name = getattr(e, "name", None) or getattr(getattr(e, "call", None), "name", None)
            args = getattr(e, "arguments", None) or getattr(getattr(e, "call", None), "arguments", None)
            out.append((name, json.loads(args) if isinstance(args, str) else args))
        return out

    assert calls(a) == calls(b) != []
    assert "".join(e.text for e in a if e.kind == "reasoning") == \
           "".join(e.text for e in b if e.kind == "reasoning")


@pytest.fixture
def service():
    tok = ByteTokenizer()
    tok.special_ids = {"eos": 120025}
    template = frontend.ChatTemplate(FIXTURE)
    svc = Service(MockEngine(tok, "hello"), tok, template)
    svc.set_family("hy4-flash")
    yield svc
    frontend.use_family(None)


@pytest.mark.parametrize("extra", [
    {"reasoning_effort": "none"}, {"reasoning_effort": "no_think"},
    {"reasoning": {"effort": "none"}},
    {"chat_template_kwargs": {"enable_thinking": False}},
    {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "high"}},
])
def test_no_think_outputs_content_not_reasoning(service, extra):
    messages, tools, kwargs = frontend.openai_to_messages({"messages": [{"role": "user", "content": "hi"}], **extra})
    ids, thinking, _ = service.prepare(messages, tools, kwargs, 32)
    assert not thinking
    assert service.tok.decode(ids).endswith("<think:6124c78e></think:6124c78e>")
    parser = service.parser_cls(thinking=thinking)
    events = parser.feed("hello") + parser.finish("stop")
    assert any(e.kind == "content" and e.text == "hello" for e in events)


def test_anthropic_disabled_and_budget_use_hy4_flash_levels(service):
    req = {"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "disabled"}}
    messages, tools, kwargs = frontend.anthropic_to_messages(req)
    assert service.prepare(messages, tools, kwargs, 32)[1] is False
    assert frontend.budget_effort(4096) == {"reasoning_effort": "high"}
    service.template.render(messages, **frontend.budget_effort(4096))


def test_exported_special_id_keys_and_arch_are_normalized():
    tok = Tokenizer(["a", "END"], [], [1, 3], "hy_v4", {"tokenizer.ggml.eos_token_id": 1})
    assert tok.special_ids["eos"] == 1
    assert arch_from_tokenizer(None, "hy_v4") == "hy4-flash"
    assert arch_from_tokenizer("qwen4exp", "hy_v4") == "qwen4exp"


def test_reasoning_budget_closes_the_hy4_flash_marker(service):
    service.engine = MockEngine(service.tok, ["thinking " * 100, "the answer"])
    service.stop_ids = set(service.tok.encode("<|im_end|>", parse_special=True))
    messages, tools, kwargs = frontend.openai_to_messages({"messages": [{"role": "user", "content": "hi"}]})
    ids, thinking, limit = service.prepare(messages, tools, kwargs, 256)
    result = list(service.run(ids, thinking, tools, limit, {"reasoning_budget_tokens": 8}, threading.Event()))
    prompt = service.tok.decode(service.engine.last_prompt)
    assert "</think:6124c78e>" in prompt
    content = "".join(event.text for kind, event in result if kind == "event" and event.kind == "content")
    assert "the answer" in content


def test_hy4_flash_does_not_run_qwen_argument_rewriters():
    cfg = {"arch": "hy4-flash", "args": ["--context", "8192"], "gpu": 0, "parallel": 1}
    with mock.patch("serve.server.drafting.apply", side_effect=AssertionError("Qwen drafter")), \
         mock.patch("serve.server.vram_fit.fit_start", side_effect=AssertionError("Qwen fit")):
        assert engine_args(cfg) == cfg["args"]
        # Plan-2 G1: multi-slot hy4-flash configs are accepted (no stale single-slot ValueError)
        # and still bypass Qwen argument rewriters.
        assert engine_args({**cfg, "parallel": 2})[:2] == cfg["args"]


@pytest.mark.parametrize("draft", [
    ["--draft", "dfly", "--draft-model", "dfly.gguf", "--draft-window", "confidence"],
    ["--draft", "dfly+suffix", "--draft-model", "dfly.gguf", "--draft-max", "3"],
    ["--mtp", "--draft-tokens", "3"],
])
def test_hy4_flash_cautious_restart_disables_drafting(service, draft):
    model = ["--native", "hy4.gguf", "--context", "131072", "--vision-mode", "cpu"]
    cache = ["--session-cache-dir", "cache", "--conversation-cache-mib", "2816"]
    service.engine = StrataEngine("strata-hy4", model + draft + cache, lazy=True)
    service._apply_cautious_fallback(1)
    assert service.engine.spawn[1] == model + draft + cache
    for deaths in (2, 3):
        service._apply_cautious_fallback(deaths)
        assert service.engine.spawn[1] == model + cache + ["--draft", "off"]


def png(size, color):
    from PIL import Image

    image = io.BytesIO()
    Image.new("RGB", size, color).save(image, "PNG")
    return image.getvalue()


def test_hy4_flash_bundle_matches_token_spans_and_rgb(tmp_path):
    encoder = Hy4FlashPictures(tmp_path)
    pad = encoder.image_token
    ids, bundle = encoder.build([1, pad, 2, pad, 3], [png((64, 64), "red"), png((96, 64), "blue")])
    assert ids == [1] + [pad] * 6 + [2] + [pad] * 8 + [3]
    with open(bundle, "rb") as f:
        assert f.read(8) == b"DSI1" + struct.pack("<i", 2)
        for start, width, rgb in ((1, 64, b"\xff\x00\x00"), (8, 96, b"\x00\x00\xff")):
            assert struct.unpack("<qii", f.read(16)) == (start, width, 64)
            assert f.read(3 * width * 64) == rgb * (width * 64)
        assert not f.read()


def test_hy4_flash_downscale_at_patch_boundary(tmp_path):
    width, height, _ = Hy4FlashPictures(tmp_path).prepare(png((2078, 2078), "red"))
    assert (width, height) == (2048, 2048)


def test_hy4_flash_invalid_image(tmp_path):
    with pytest.raises(ValueError, match="could not read"):
        Hy4FlashPictures(tmp_path).prepare(b"not a picture")


def test_hy4_flash_on_strata_hy4_preserves_low_effort_and_6124c78e_force_and_prediction():
    """#52 P0/P2: when arch='hy4-flash' runs on strata-hy4 (svc.hy4=True), set_family('hy4-flash') must win over
    legacy 'hy4' so reasoning_effort='low' is preserved (not crushed to 'high') and forced tool calls use ':6124c78e';
    also E4 prediction= works for unified strata (hy4=False) too."""
    from serve.server import StrataEngine
    tok = ByteTokenizer()
    engine = MockEngine(tok, "</think:6124c78e>ok")
    engine.hy4_engine = True
    svc = Service(engine, tok, frontend.ChatTemplate(FIXTURE))
    svc.model_arch = "hy4-flash"
    try:
        svc.set_family("hy4-flash")
        assert svc.parser_cls is hytk.HyOutputParser
        assert svc.force_text("<tool_call>\n<function=search>\n") == "<tool_calls:6124c78e>\n<tool_call:6124c78e>search"
        msgs, tools, kw = frontend.openai_to_messages({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "low"})
        assert kw == {"reasoning_effort": "low"}
        rendered = svc.render_prompt(msgs, tools, kw)
        assert "reasoning_effort:low" in rendered
        assert "reasoning_effort:high" not in rendered
    finally:
        frontend.use_family(None)
    # Unified strata (hy4=False) forwards strata_predict as prediction=...
    assert " prediction=10,20" in StrataEngine.sampling_keys({"strata_predict": [10, 20]}, hy4=False)
    assert " prediction=10,20" in StrataEngine.sampling_keys({"strata_predict": [10, 20]}, hy4=True)


def test_hy4_flash_hip_sycl_routes_images_via_gen_image_not_geni(tmp_path):
    """#95 P0-4: HIP & SYCL Hy4.1 engines speak `GEN ... image=<path>` (NOT `GENI`).
    CUDA & Metal speak `GENI` (Hy4FlashPictures), even when running on `strata-hy4` (svc.hy4=True)."""
    import base64
    from unittest import mock
    from serve import hy4_kind

    img_data_url = "data:image/png;base64," + base64.b64encode(png((32, 32), "red")).decode()

    class _ImgTok(ByteTokenizer):
        def encode(self, text, parse_special=False):
            return [120120] if "hy_image" in text else super().encode(text, parse_special=parse_special)

    # 1. HIP & SYCL: svc.vision is None -> routes through hy4_kind.write_images() (`GEN ... image=`)
    for backend in ("hip", "sycl"):
        tok = _ImgTok()
        engine = MockEngine(tok, "</think:6124c78e>ok")
        engine.hy4_engine = True
        engine.info = {"images": 1}
        svc = Service(engine, tok, frontend.ChatTemplate(FIXTURE))
        svc.model_arch = "hy4-flash"
        svc.backend = backend
        try:
            svc.set_family("hy4-flash")
            assert svc.has_vision() is True
            msgs, _, _ = frontend.openai_to_messages({"messages": [{"role": "user", "content": [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": img_data_url}}]}]})
            svc.prepare(msgs, None, {}, 16)
            assert svc.embeddings.path is None, f"{backend} must NOT write a GENI .dsi bundle"
            assert isinstance(svc.embeddings.hy4, list) and len(svc.embeddings.hy4) == 1
            keys = StrataEngine.sampling_keys({"strata_hy4_images": svc.embeddings.hy4}, hy4=True)
            assert " image=" in keys
            svc.drop_embeddings()
        finally:
            frontend.use_family(None)

    # 2. CUDA/Metal on strata-hy4 (svc.hy4=True) with Hy4FlashPictures attached -> MUST use GENI (.dsi), NOT hy4_kind.write_images!
    tok = _ImgTok()
    engine = MockEngine(tok, "</think:6124c78e>ok")
    engine.hy4_engine = True
    engine.info = {"images": 1}
    svc_cuda = Service(engine, tok, frontend.ChatTemplate(FIXTURE), vision=Hy4FlashPictures(tmp_path))
    svc_cuda.model_arch = "hy4-flash"
    svc_cuda.backend = "cuda"
    try:
        svc_cuda.set_family("hy4-flash")
        msgs, _, _ = frontend.openai_to_messages({"messages": [{"role": "user", "content": [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": img_data_url}}]}]})
        with mock.patch.object(svc_cuda, "_encode_prompt", return_value=([1, 120120, 2], False)):
            svc_cuda.prepare(msgs, None, {}, 16)
        assert svc_cuda.embeddings.path and svc_cuda.embeddings.path.endswith(".dsi")
        assert not svc_cuda.embeddings.hy4
        svc_cuda.drop_embeddings()
    finally:
        frontend.use_family(None)

    # 3. hy4_kind.engine_args recognizes --vision-shard and --parallel for HIP/SYCL, strips when probe says images=0, keeps when images=1.
    hip_cfg = {"arch": "hy4-flash", "backend": "hip", "exe": "strata-hy4", "vision_mode": "gpu", "parallel": 2,
               "args": ["--native", "2.25.gguf", "--vision-shard", "mmproj.gguf"]}
    with mock.patch.object(hy4_kind, "probe", return_value={"images": "1"}):
        kept = hy4_kind.engine_args(hip_cfg, "strata-hy4", announce=False)
        assert "--vision-shard" in kept and kept[kept.index("--vision-mode") + 1] == "gpu"
        assert kept[kept.index("--parallel") + 1] == "2"
    with mock.patch.object(hy4_kind, "probe", return_value={"images": "0"}):
        stripped = hy4_kind.engine_args(hip_cfg, "strata-hy4", announce=False)
        assert "--vision-shard" not in stripped and "--vision-mode" not in stripped
    assert hy4_kind.is_hy4_exe("strata_hy4_flash_metal") is True


def test_hy4_flash_unified_binary_accepts_max_and_no_think_shared_settings(tmp_path):
    """#95 P1-5 / #105 P1-3: unified `strata` binary (svc.hy4=False) with model_arch='hy4-flash' must accept 'max'/'no_think',
    match 'hy4-flash' alias, and keep hy4 literals & end tokens."""
    tok = ByteTokenizer()
    engine = MockEngine(tok, "</think:6124c78e>ok")
    engine.hy4_engine = False
    svc = Service(engine, tok, frontend.ChatTemplate(FIXTURE))
    svc.model_arch = "hy4-flash"
    svc.shared_path = str(tmp_path / "shared.json")
    try:
        svc.set_family("hy4-flash")
        assert svc.set_shared({"reasoning_effort": "max"}) == {"reasoning_effort": "max"}
        assert svc.set_shared({"reasoning_effort": "low"}) == {"reasoning_effort": "low"}
        assert svc.set_shared({"reasoning_effort": "no_think"}) == {"reasoning_effort": "none"}
        assert svc.check_model("hy4-flash") is None
    finally:
        frontend.use_family(None)


TENCENT_FIXTURE = Path(__file__).parent / "fixtures" / "hy4_flash" / "tencent_chat_template.jinja"


def test_official_tencent_two_level_template_verbatim_efforts_vision_id_and_preserved_thinking():
    """Verbatim official `tencent/Hy4.1-flash` (`ISTA-DASLab` GSQ-RCO & `Xylolabs`) template uses `:opensource`
    and accepts ONLY `['no_think', 'high']`; AngelSlim uses `:6124c78e` with `['no_think', 'low', 'high', 'max']`."""
    from serve import hy4_dialect
    from serve.server_parts.http_api import MODEL_CARD_SAMPLING

    t_tpl = frontend.ChatTemplate(TENCENT_FIXTURE)
    a_tpl = frontend.ChatTemplate(FIXTURE)
    assert t_tpl.hy4_efforts == ("no_think", "high")
    assert a_tpl.hy4_efforts == ("no_think", "low", "high", "max")
    assert hytk.suffix_from_template(t_tpl.source) == ":opensource"
    assert hy4_dialect.detect_suffix(t_tpl.source) == ":opensource"

    # Official sampling defaults match model card verbatim (temperature=0.9, top_p=1.0, top_k disabled, add_bos=False)
    for mode_key in ("thinking", "instruct"):
        assert MODEL_CARD_SAMPLING["hy4-flash"][mode_key] == {"temperature": 0.9, "top_p": 1.0, "top_k": -1}
        assert MODEL_CARD_SAMPLING["hy_v4_flash"][mode_key] == {"temperature": 0.9, "top_p": 1.0, "top_k": -1}
    assert "top_k=" not in StrataEngine.sampling_keys(MODEL_CARD_SAMPLING["hy4-flash"]["thinking"])
    assert hy4_dialect.ADD_BOS_TOKEN is False

    frontend.use_family("hy4-flash")
    try:
        # Every client effort spelling renders cleanly on official 2-level Tencent template without Jinja error
        for word in ("none", "off", "no_think", "false", "disabled"):
            kw = frontend.effort_kwargs(word)
            out = t_tpl.render([{"role": "user", "content": "hi"}], **kw)
            assert "reasoning_effort:no_think" in out
            assert out.endswith("<think:opensource></think:opensource>")
        for word in ("minimal", "low", "medium", "high", "xhigh", "max", "maximum"):
            kw = frontend.effort_kwargs(word)
            out = t_tpl.render([{"role": "user", "content": "hi"}], **kw)
            assert "reasoning_effort:high" in out, (word, kw)
            assert out.endswith("<think:opensource>")

        # On 4-level AngelSlim template, `minimal` maps to lowest thinking level (`low`), NOT `no_think`
        out_min = a_tpl.render([{"role": "user", "content": "hi"}], **frontend.effort_kwargs("minimal"))
        assert "reasoning_effort:low" in out_min and out_min.endswith("<think:6124c78e>")

        # `add_vision_id` boolean in chat_template_kwargs passes through and adds `Picture 1:` label
        msgs, _, kw_vis = frontend.openai_to_messages({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "text", "text": "describe"},
            ]}],
            "chat_template_kwargs": {"add_vision_id": True, "enable_thinking": False},
        })
        assert kw_vis["add_vision_id"] is True
        rendered_vis = t_tpl.render(msgs, **kw_vis)
        assert "Picture 1: <｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>" in rendered_vis
        assert rendered_vis.endswith("<think:opensource></think:opensource>")

        # `preserved_thinking`: explicit false drops prior-turn thinking even with tools, and `with_shared` respects it
        history = [
            {"role": "user", "content": "step 1"},
            {"role": "assistant", "reasoning_content": "PRIOR_SECRET_THOUGHT", "content": "ok"},
            {"role": "user", "content": "step 2"},
        ]
        tools = [{"type": "function", "function": {"name": "ping", "description": "p", "parameters": {"type": "object", "properties": {}}}}]
        msgs_keep, tools_keep, kw_keep = frontend.openai_to_messages({"messages": history, "tools": tools})
        assert "PRIOR_SECRET_THOUGHT" in t_tpl.render(msgs_keep, tools=tools_keep, **kw_keep)
        msgs_drop, tools_drop, kw_drop = frontend.openai_to_messages({
            "messages": history, "tools": tools, "chat_template_kwargs": {"preserved_thinking": False},
        })
        assert "PRIOR_SECRET_THOUGHT" not in t_tpl.render(msgs_drop, tools=tools_drop, **kw_drop)
    finally:
        frontend.use_family(None)


def test_zero_leaked_control_tokens_all_29_ids_for_both_suffixes():
    """All 29 Hy4.1 control tokens (120000..120124) must never leak as user-visible text in either `:opensource` or `:6124c78e`."""
    from serve import hy4_dialect

    non_structural = [
        (gguf_s, hf_s) for tid, (gguf_s, hf_s, role) in hy4_dialect.CONTROL_TOKENS.items()
        if role not in ("think_open", "think_close", "tool_call_open", "tool_call_close",
                        "tool_calls_open", "tool_calls_close", "arg_key_open", "arg_key_close",
                        "arg_value_open", "arg_value_close")
    ]
    assert len(non_structural) == 19
    for suffix, idx in ((":6124c78e", 0), (":opensource", 1)):
        hytk.configure(suffix)
        for pair in non_structural:
            tok_text = pair[idx]
            sample = f"before{tok_text}after"
            # Both whole and 1-char streamed through HyOutputParser
            p_whole = hytk.HyOutputParser(thinking=False)
            out_whole = "".join(e.text for e in (p_whole.feed(sample) + p_whole.finish("stop")) if e.kind == "content")
            assert out_whole == "beforeafter", (suffix, tok_text, out_whole)
            p_char = hytk.HyOutputParser(thinking=False)
            evs = []
            for ch in sample:
                evs.extend(p_char.feed(ch))
            evs.extend(p_char.finish("stop"))
            out_char = "".join(e.text for e in evs if e.kind == "content")
            assert out_char == "beforeafter", (suffix, tok_text, out_char)
            # And through Hy4Dialect
            assert hy4_dialect.translate(sample) == "beforeafter", (suffix, tok_text)


def test_hy4_closed_detection_raw_completions_tokenize_images_and_advertised_efforts(tmp_path):
    """Verify Service.think_open/think_end, closed detection, RawCompletionParser, /tokenize image counting,
    with_shared preserved_thinking respect, tool_retry_note suffix, and advertised reasoning_efforts."""
    import base64
    from serve.server import RawCompletionParser
    from serve.server_parts.core import tool_retry_note

    tok = ByteTokenizer()
    tok.special_ids = {"eos": 120025}
    tpl = frontend.ChatTemplate(TENCENT_FIXTURE)
    svc = Service(MockEngine(tok, "ok"), tok, tpl, vision=Hy4FlashPictures(tmp_path))
    svc.set_family("hy4-flash")
    try:
        assert svc.think_open == "<think:opensource>"
        assert svc.think_end == "</think:opensource>"
        assert svc.metrics()["engine"]["reasoning_efforts"] == ["no_think", "high"]

        # Closed detection works with `</think:opensource>` (previously checked hardcoded `</think>`!)
        _, closed_off = svc._encode_prompt_locked(
            [{"role": "user", "content": "hi"}], None, {"reasoning_effort": "no_think"}, store=False
        )
        _, closed_on = svc._encode_prompt_locked(
            [{"role": "user", "content": "hi"}], None, {"reasoning_effort": "high"}, store=False
        )
        assert closed_off is True
        assert closed_on is False

        # RawCompletionParser tracks custom `</think:opensource>` across split chunks
        rp = RawCompletionParser(True, think_end=svc.think_end)
        assert rp.state == "reasoning"
        rp.feed("thought</think:open")
        assert rp.state == "reasoning"
        rp.feed("source>answer")
        assert rp.state == "content"

        # with_shared preserves explicit client `preserved_thinking: False`
        svc.shared = {"preserve_thinking": True}
        out_req = svc.with_shared({"messages": [], "chat_template_kwargs": {"preserved_thinking": False}}, "openai")
        assert out_req["chat_template_kwargs"]["preserved_thinking"] is False
        assert "preserve_thinking" not in out_req["chat_template_kwargs"]

        # thinking_enabled checks `reasoning_effort == "no_think"` for both hy4-flash and hy4
        assert frontend.thinking_enabled({"reasoning_effort": "no_think"}) is False
        frontend.use_family("hy4")
        assert frontend.thinking_enabled({"reasoning_effort": "no_think"}) is False
        frontend.use_family("hy4-flash")

        # tool_retry_note respects configured suffix
        note_6124 = tool_retry_note("unreadable", [], ["ping"], None, form="hy4", hytk_suffix=":6124c78e")
        assert "<tool_calls:6124c78e>" in note_6124 and ":opensource" not in note_6124

        # expand_image_tokens(..., count_only=True) works for Hy4FlashPictures without creating a .dsi file!
        img_url = "data:image/png;base64," + base64.b64encode(png((64, 64), "green")).decode()
        ids, encoded = svc.expand_image_tokens([img_url], [1, 120120, 2], count_only=True)
        assert ids == [1] + [120120] * 6 + [2]
        assert encoded == []
        assert list(tmp_path.glob("*.dsi")) == []
    finally:
        frontend.use_family(None)


def test_hy4_flash_literal_tags_stay_plain_in_real_hy_v4_tokenizer():
    """User text containing literal `<think:opensource>` or `<｜hy_end:opensource｜>` stays plain text while
    template control tokens encode to their special token IDs."""
    from serve import hy4_dialect
    from tools.strata_tokenizer import bytes_to_unicode

    b2u = bytes_to_unicode()
    vocab = [b2u[i] for i in range(256)]
    types = [1] * 256
    special_ids_map: dict[str, int] = {}
    for _tid, (_g, hf_s, role) in sorted(hy4_dialect.CONTROL_TOKENS.items()):
        if hf_s not in special_ids_map:
            special_ids_map[hf_s] = len(vocab)
            vocab.append(hf_s)
            types.append(3)
    think_open_id = special_ids_map["<think:opensource>"]
    hy_end_id = special_ids_map["<｜hy_end:opensource｜>"]
    tok = Tokenizer(vocab, [], types, "hy_v4", {"tokenizer.ggml.eos_token_id": hy_end_id})
    tpl = frontend.ChatTemplate(TENCENT_FIXTURE)
    eng = MockEngine(tok, "ok")
    eng.hy4_engine = True
    svc = Service(eng, tok, tpl)
    svc.set_family("hy4-flash")
    try:
        ids, closed = svc._encode_prompt_locked(
            [{"role": "user", "content": "quote <think:opensource> and <｜hy_end:opensource｜>"}],
            None,
            {"reasoning_effort": "high"},
            store=False,
        )
        assert closed is False
        # The template's real <think:opensource> appears ONCE (at the assistant prefix), never for the user's literal!
        assert ids.count(think_open_id) == 1
        assert ids[-1] == think_open_id
        # User's literal `<｜hy_end:opensource｜>` did NOT inject an extra hy_end inside the user message!
        assert ids.count(hy_end_id) == 2  # system turn end + user turn end only
        assert "quote <think:opensource> and <｜hy_end:opensource｜>" in tok.decode(ids)
    finally:
        frontend.use_family(None)


def test_hy4_flash_cli_and_runner_effort_wiring():
    """`strata launch --family hy4-flash --effort/--thinking` wires `reasoning_effort` cleanly for 2-level GSQ-RCO and 4-level AngelSlim."""
    from strata_cli.launch import cmd, runner, settings as S
    from strata_control import hy4_flash

    assert cmd._effort("no_think") == "off"
    assert cmd._effort("max") == "xhigh"

    # 2-level official GSQ-RCO clamps low/max -> high, off/no_think -> none
    assert hy4_flash.reasoning_level("off", build="GSQ-RCO-Q3_K_S") == "none"
    assert hy4_flash.reasoning_level("no_think", build="GSQ-RCO-Q3_K_S") == "none"
    assert hy4_flash.reasoning_level("low", build="GSQ-RCO-Q3_K_S") == "high"
    assert hy4_flash.reasoning_level("xhigh", build="GSQ-RCO-Q3_K_S") == "high"
    assert hy4_flash.reasoning_level("high", build="GSQ-RCO-Q3_K_S") == "high"

    # 4-level AngelSlim preserves low and max
    assert hy4_flash.reasoning_level("off", build="IQ2_CH") == "none"
    assert hy4_flash.reasoning_level("low", build="IQ2_CH") == "low"
    assert hy4_flash.reasoning_level("xhigh", build="IQ2_CH") == "max"
    assert hy4_flash.reasoning_level("max", build="IQ2_CH") == "max"

    # runner.apply_choices writes `reasoning_effort` into hy4-flash run configs
    base_gsq = {"arch": "hy4-flash", "hy4_gguf_build": "GSQ-RCO-Q3_K_S", "args": ["--native", "m.gguf", "--context", "131072"]}
    got_off = runner.apply_choices(base_gsq, S.LaunchSettings(family="hy4-flash", model="GSQ-RCO-Q3_K_S", effort="off"))
    assert got_off["reasoning_effort"] == "none"
    got_max_gsq = runner.apply_choices(base_gsq, S.LaunchSettings(family="hy4-flash", model="GSQ-RCO-Q3_K_S", effort="xhigh"))
    assert got_max_gsq["reasoning_effort"] == "high"
    base_angel = {"arch": "hy4-flash", "hy4_gguf_build": "IQ2_CH", "args": ["--native", "m.gguf", "--context", "131072"]}
    got_low_angel = runner.apply_choices(base_angel, S.LaunchSettings(family="hy4-flash", model="IQ2_CH", effort="low"))
    assert got_low_angel["reasoning_effort"] == "low"
    got_max_angel = runner.apply_choices(base_angel, S.LaunchSettings(family="hy4-flash", model="IQ2_CH", effort="xhigh"))
    assert got_max_angel["reasoning_effort"] == "max"
