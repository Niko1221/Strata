"""serve/frontend.py - plan v0.3 P8: the request/response layer between API clients and the engine.

Everything here is text: no model, no GPU. The engine consumes token ids and produces text deltas; this module

  * normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat template's message form,
  * renders the model's own Jinja chat template (pack `tokenizer/chat_template.jinja`) exactly as Hugging Face
    does (checked against the pack's `chat_golden.json`, 10 cases incl. thinking and tools),
  * parses the streamed output incrementally into reasoning (`<think>...</think>`), content and tool calls in
    the template's XML form (`<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`),
    never emitting a partial tag to the client.

Design note: plan v0.3 describes a single C++ process. The frontend is Python first because the template is Jinja
and the formats change often; the engine boundary is token ids in, text deltas out, which keeps a later C++ port
(or a pybind wrapper) a local change.
"""
from __future__ import annotations

import bisect
import json
import math
import logging
import os
import re
import threading
import unicodedata
import uuid
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

LOGGER = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------ template
class _GenerationExtension(jinja2.ext.Extension):
    """No-op Jinja2 `{% generation %}...{% endgeneration %}` tag used by HuggingFace chat templates (e.g. Inkling-2-Mini)."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """The template refused the request's messages (e.g. "No user query found in messages."): a ValueError, so the
    client gets a 400 with the template's message instead of a dropped connection (#365)."""


def _mapping_items(value):
    if isinstance(value, jinja2.Undefined):
        return iter(())
    if not isinstance(value, Mapping):
        raise TypeError("Can only get item pairs from a mapping.")
    return iter(value.items())


_BROKEN_PRESERVE_THINKING = "preserve_thinking is defined and preserve_thinking is true"
_FIXED_PRESERVE_THINKING = "preserve_thinking is undefined or preserve_thinking is true"


def normalize_baked_chat_template(source: str) -> str:
    if _BROKEN_PRESERVE_THINKING not in source:
        return source
    return source.replace(_BROKEN_PRESERVE_THINKING, _FIXED_PRESERVE_THINKING)


class ChatTemplate:
    """The model's chat template, rendered with the same Jinja settings as transformers' apply_chat_template."""

    def __init__(self, path: str | Path):
        def raise_exception(message):
            raise TemplateRequestError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols", _GenerationExtension])
        env.filters["tojson"] = tojson
        env.filters.setdefault("items", _mapping_items)             # Jinja < 3.1 can remain in older source installs.
        env.globals["raise_exception"] = raise_exception
        self.source = normalize_baked_chat_template(Path(path).read_text(encoding="utf-8"))
        self._is_hy4 = (
            "<tool_calls{}>" in self.source
            or "<\uff5creasoning_mode" in self.source
            or "<\uff5chy_start:6124c78e\uff5c>" in self.source
            or "<\uff5chy_start:opensource\uff5c>" in self.source
            or "<tool_call:6124c78e>" in self.source
            or "<tool_call:opensource>" in self.source
        )
        # Official Hy4 templates vary across releases ({no_think, high}, {no_think, high, max}, {no_think, low, high, max}).
        # Parse the template's exact `reasoning_effort not in [...]` allowlist rather than scanning bare substrings.
        if self._is_hy4:
            from serve import hy4_dialect as _hy4_dialect
            self.hy4_efforts = _hy4_dialect.detect_allowed_efforts(self.source)
        else:
            self.hy4_efforts = ()
        self._hy4_supports_max = "max" in self.hy4_efforts
        self._hy4_supports_low = "low" in self.hy4_efforts
        self._is_inkling2 = "<|content_invoke_tool_json|>" in self.source or "tool_declare<|content_xml|>" in self.source
        from serve import toolformat as _toolformat
        tool_format = _toolformat.tool_format(self.source)
        self._muse_flat = None
        if tool_format == "muse":
            from serve import muse_dialect
            # Muse emits {{ bos_token }} itself; its tokenizer does not auto-prepend it.
            env.globals["bos_token"] = "<|begin_of_text|>"
            env.filters["muse_exact_text"] = muse_dialect.exact_text
            self.source = muse_dialect.exact_text_template(self.source)
            flat = muse_dialect.flat_tool_template(self.source)
            if flat is not None:
                self._muse_flat = env.from_string(flat)
        self._is_ling32 = tool_format == "ling32"        # Ling-3.2-Air (serve/ling32_dialect.py)
        self._is_nemochonk = tool_format == "nemochonk"  # NemoChonk-Nano-95B-A7B (serve/nemochonk_dialect.py): Tekken v15, `[TOOL_CALLS]NAME[ARGS]{json}`
        self._is_muse = tool_format == "muse"            # Muse Glimmer: ATEM calls and `to=NAME` channel headers
        self._is_dsml = tool_format == "dsml"            # DeepSeek-V4.1-Flash-1214: `<｜DSML｜ calls>` parallel tool calls
        self._muse_flat_warned = False
        from serve import qwen4_dialect as _qwen4_dialect
        self._is_qwen4 = _qwen4_dialect.is_qwen4_template(self.source)           # Qwen4-35B-A3B (serve/qwen4_dialect.py): `Reasoning effort is set to X.`, levels off / low / high / xhigh
        template_source = self.source
        self.native_json_schema = False          # NemoChonk: the pack's pinned template, extended to write a response schema into `[MODEL_SETTINGS]` (serve/nemochonk_dialect.py)
        if self._is_nemochonk:
            from serve import nemochonk_dialect as _nd
            patched = _nd.pinned_template(self.source)
            if patched is not None:
                template_source, self.native_json_schema = patched, True
        self.template = env.from_string(template_source)
        self.caps = self._detect_caps()
        self.writes_strings_as_is = self._probe_strings_as_is()

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        messages = self._as_written(messages)
        # Do not use completed empty assistant turns as examples for the next reply. Keep the final message.
        # (#843.  STRATA_KEEP_EMPTY_TURNS=1 renders them as before.)
        messages = [m for i, m in enumerate(messages)
                    if i == len(messages) - 1 or os.environ.get("STRATA_KEEP_EMPTY_TURNS") == "1" or not (isinstance(m, dict) and m.get("role") == "assistant"
                                                      and not _text_of(m.get("content")).strip()
                                                      and not m.get("content_blocks")
                                                      and not _has_image(m.get("content")) and not m.get("tool_calls")
                                                      and not (self._is_nemochonk and (m.get("reasoning_content") or m.get("thinking"))))]     # (NemoChonk: a turn of reasoning only is a turn, `[THINK]..[/THINK]</s>`)
        if self._is_hy4 and (kwargs or tools is not None):
            from serve import hy4_dialect
            kwargs = hy4_dialect.template_kwargs(kwargs, tools=tools, allow_max=self._hy4_supports_max,
                                                 allow_low=self._hy4_supports_low)
        elif self._is_inkling2:
            from serve import inkling_dialect
            messages = inkling_dialect.prepare_messages(messages)
            kwargs = inkling_dialect.template_kwargs(kwargs)
        elif self._is_ling32:                                    # the template thinks when `enable_thinking` is missing: it is always passed
            from serve import ling32_dialect
            kwargs = ling32_dialect.template_kwargs(kwargs)
        if self._is_nemochonk:                                   # `reasoning_effort` is always passed (low / high / max, or None), with the two control texts the template writes
            from serve import nemochonk_dialect
            schema = (kwargs or {}).get("json_schema")
            kwargs = nemochonk_dialect.template_kwargs({k: v for k, v in (kwargs or {}).items() if k != "json_schema"})
            if self.native_json_schema:                          # the pinned template: consecutive turns merged, tools in mistral_common's wrapped form, the response schema in the settings block
                messages = nemochonk_dialect.prepare_messages(messages)
                tools = nemochonk_dialect.canonical_tools(tools)
                settings = nemochonk_dialect.settings_json(kwargs["reasoning_effort"], schema)
                if settings is not None:
                    kwargs["model_settings"] = settings
            text = self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
            return nemochonk_dialect.finish_prompt(text, messages, kwargs, add_generation_prompt)
        template = self.template
        if self._is_muse and tools:
            from serve import muse_dialect
            if muse_dialect.flat_tools(tools):
                if self._muse_flat is not None:
                    template = self._muse_flat
                elif not self._muse_flat_warned:
                    self._muse_flat_warned = True
                    LOGGER.warning("Muse flat-tool template adaptation did not match the pack template; "
                                   "keeping its qualified examples (the model may repeat the namespace)")
        return template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                               **kwargs)

    _PROBE = "\u0001strata-probe\u0001"

    def _probe_strings_as_is(self) -> bool:
        """Does this template write a string argument exactly as it is, inside `<parameter=K>\\n...\\n</parameter>`?
        Only then can a call's written text (WrittenCalls) be given to it as a string.  JSON-form templates quote it."""
        call = {"function": {"name": "strata_probe", "arguments": {"a": self._PROBE}}}
        tool = {"name": "strata_probe", "description": "", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}
        try:
            out = self.template.render(messages=[{"role": "user", "content": "x"},
                                                 {"role": "assistant", "content": "", "tool_calls": [call]},
                                                 {"role": "tool", "content": "y"}, {"role": "user", "content": "z"}],
                                       tools=[tool], add_generation_prompt=True)
        except Exception:                       # noqa: BLE001 - a probe: a template that refuses it is "no"
            return False
        return f"<parameter=a>\n{self._PROBE}\n</parameter>" in out

    def _as_written(self, messages):
        """Messages with each history call's `_written` text in place of its parsed values (WrittenCalls), or without
        the field when the template cannot take it.  The input is not changed."""
        if not any(isinstance(m, dict) and any(isinstance(c, dict) and "_written" in c for c in m.get("tool_calls") or [])
                   for m in messages or []):
            return messages
        out = []
        for m in messages:
            if not (isinstance(m, dict) and m.get("tool_calls")):
                out.append(m)
                continue
            calls = []
            for c in m["tool_calls"]:
                if not (isinstance(c, dict) and "_written" in c):
                    calls.append(c)
                    continue
                c = {k: v for k, v in c.items() if k not in ("_written", "_order")}
                fn = c.get("function")
                written = m["tool_calls"][len(calls)]["_written"]
                order = m["tool_calls"][len(calls)].get("_order") or []
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), dict):
                    args = fn["arguments"]
                    # the order the model wrote them in (a streamed call reaches the client with its strings first)
                    keys = [k for k in order if k in args] + [k for k in args if k not in order]
                    if not self.writes_strings_as_is:
                        written = {}
                    c["function"] = {**fn, "arguments": {k: written.get(k, args[k]) for k in keys}}
                calls.append(c)
            out.append({**m, "tool_calls": calls})
        return out

    def _detect_caps(self) -> dict[str, bool]:
        """llama.cpp's capability names, checked at load time against this template and Strata's tool-call format.
        These are rendering hints, not a guarantee that the model will follow a request."""
        def render(messages, tools=None):
            try:
                return self.render(messages, tools=tools)
            except Exception as exc:                # noqa: BLE001 - a hint only: never stop the server for a probe
                # A template may reject a role or feature (a custom one may fail in any way): the feature is off,
                # discovery still answers for the others, and the start-up goes on.
                LOGGER.debug("chat template capability probe failed: %s", exc, exc_info=True)
                return ""

        user = {"role": "user", "content": "strata_caps_user"}
        tools = [{"name": f"strata_caps_call_{i}", "description": "strata_caps_description",
                  "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}}
                 for i in range(2)]
        tool_prompt = render([user], tools)

        def calls_supported(count):
            calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}}
                     for i in range(count)]
            messages = [user, {"role": "assistant", "content": "",
                               "tool_calls": [{"function": call} for call in calls]}]
            replies = [f"strata_caps_result_{i}" for i in range(count)]
            messages += [{"role": "tool", "content": reply} for reply in replies] + [user]
            prompt = render(messages, tools)
            # Instructions include example XML and literal tag names, which are not model output. Parse only
            # complete calls to our probe functions, using the same body parser as OutputParser.
            bodies = re.findall(r"<tool_call>\s*(<function=strata_caps_call_\d+>.*?</function>)\s*</tool_call>",
                                prompt, re.S)
            try:
                parsed = [parse_tool_call(body) for body in bodies]
            except ValueError:
                return False
            return [{"name": call.name, "arguments": call.arguments} for call in parsed] == calls \
                and all(reply in prompt for reply in replies)

        history = [user, {"role": "assistant", "content": "strata_caps_answer",
                          "reasoning_content": "strata_caps_reasoning"}, user]
        if "<|content_invoke_tool_json|>" in self.source or "tool_declare<|content_xml|>" in self.source:
            def inkling_calls(count):
                calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}} for i in range(count)]
                messages = [user, {"role": "assistant", "content": "", "tool_calls": [{"function": call} for call in calls]}]
                messages += [{"role": "tool", "name": f"strata_caps_call_{i}", "content": f"strata_caps_result_{i}"} for i in range(count)] + [user]
                prompt = render(messages, tools)
                return all(f"<|message_model|>strata_caps_call_{i}<|content_invoke_tool_json|>" in prompt
                           and f"strata_caps_result_{i}" in prompt for i in range(count))
            return {"supports_tools": all(s in tool_prompt for s in ("strata_caps_call_0", "strata_caps_description", "tool_declare<|content_xml|>")),
                    "supports_tool_calls": inkling_calls(1),
                    "supports_system_role": "strata_caps_system" in render([{"role": "system", "content": "strata_caps_system"}, user]),
                    "supports_parallel_tool_calls": inkling_calls(2),
                    "supports_preserve_reasoning": False}
        if self._is_ling32:                      # Ling-3.2-Air (serve/ling32_dialect.py): `<tool_call>NAME\n<arg_key>K</arg_key>\n<arg_value>V</arg_value>\n</tool_call>`
            def ling_calls(count):
                calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}} for i in range(count)]
                messages = [user, {"role": "assistant", "content": "", "tool_calls": [{"function": call} for call in calls]}]
                messages += [{"role": "tool", "content": f"strata_caps_result_{i}"} for i in range(count)] + [user]
                prompt = render(messages, tools)
                return all(f"<tool_call>strata_caps_call_{i}\n<arg_key>arg</arg_key>\n<arg_value>strata_caps_arg_{i}</arg_value>\n</tool_call>" in prompt
                           and f"strata_caps_result_{i}" in prompt for i in range(count))
            return {"supports_tools": all(s in tool_prompt for s in ("strata_caps_call_0", "strata_caps_description", "<tool_call>", "<arg_key>")),
                    "supports_tool_calls": ling_calls(1),
                    "supports_system_role": "strata_caps_system" in render([{"role": "system", "content": "strata_caps_system"}, user]),
                    "supports_parallel_tool_calls": ling_calls(2),
                    "supports_preserve_reasoning": "strata_caps_reasoning" in render(history, tools)}
        if self._is_nemochonk:                   # NemoChonk-Nano-95B-A7B: `[TOOL_CALLS]NAME[ARGS]{json}` per call, `[TOOL_RESULTS]..[/TOOL_RESULTS]` per result
            def nemochonk_calls(count):
                calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}} for i in range(count)]
                messages = [user, {"role": "assistant", "content": "", "tool_calls": [{"function": call} for call in calls]}]
                messages += [{"role": "tool", "content": f"strata_caps_result_{i}"} for i in range(count)] + [user]
                prompt = render(messages, tools)
                return all(f'[TOOL_CALLS]strata_caps_call_{i}[ARGS]{{"arg": "strata_caps_arg_{i}"}}' in prompt
                           and f"[TOOL_RESULTS]strata_caps_result_{i}[/TOOL_RESULTS]" in prompt for i in range(count))
            # #11656: only advertise preserve_reasoning if the template actually drops historical thinking when preserve_thinking=False.
            def render_with(msgs, extra):
                try:
                    return self.template.render(messages=msgs, tools=tools, add_generation_prompt=True, **extra)
                except Exception:
                    return render(msgs, tools)
            kept = "strata_caps_reasoning" in render_with(history, {"preserve_thinking": True, "preserve_reasoning": True})
            dropped = "strata_caps_reasoning" not in render_with(history, {"preserve_thinking": False, "preserve_reasoning": False})
            return {"supports_tools": all(s in tool_prompt for s in ("strata_caps_call_0", "strata_caps_description", "[AVAILABLE_TOOLS]")),
                    "supports_tool_calls": nemochonk_calls(1),
                    "supports_system_role": "strata_caps_system" in render([{"role": "system", "content": "strata_caps_system"}, user]),
                    "supports_parallel_tool_calls": nemochonk_calls(2),
                    "supports_preserve_reasoning": bool(kept and dropped)}
        if self._is_muse:                        # Muse Glimmer: ATEM calls in a `to=NAME` channel; tool results carry `name`
            def muse_calls(count):
                calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}}
                         for i in range(count)]
                messages = [user, {"role": "assistant", "content": "",
                                   "tool_calls": [{"function": call} for call in calls]}]
                messages += [{"role": "tool", "name": f"strata_caps_call_{i}",
                              "content": f"strata_caps_result_{i}"} for i in range(count)] + [user]
                prompt = render(messages, tools)
                return all(f'<atem:invoke name="strata_caps_call_{i}">' in prompt
                           and f"strata_caps_result_{i}" in prompt for i in range(count))
            return {"supports_tools": all(s in tool_prompt for s in
                                          ("strata_caps_call_0", "strata_caps_description", "<atem:function_calls>")),
                    "supports_tool_calls": muse_calls(1),
                    "supports_system_role": "strata_caps_system" in render(
                        [{"role": "system", "content": "strata_caps_system"}, user]),
                    "supports_parallel_tool_calls": False,   # the template allows one call per assistant message
                    "supports_preserve_reasoning": "strata_caps_reasoning" in render(history, tools)}
        if self._is_dsml:                        # DeepSeek-V4.1-Flash-1214: `<｜DSML｜ calls>` with parallel `<｜DSML｜ invoke>` blocks
            def dsml_calls(count):
                calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}} for i in range(count)]
                messages = [user, {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}", "function": call} for i, call in enumerate(calls)]}]
                messages += [{"role": "tool", "tool_call_id": f"call_{i}", "content": f"strata_caps_result_{i}"} for i in range(count)] + [user]
                prompt = render(messages, tools)
                return all(f'<｜DSML｜ invoke name="strata_caps_call_{i}">' in prompt
                           and f"strata_caps_result_{i}" in prompt for i in range(count))
            return {"supports_tools": all(s in tool_prompt for s in ("strata_caps_call_0", "strata_caps_description", "｜DSML｜ calls>")),
                    "supports_tool_calls": dsml_calls(1),
                    "supports_system_role": "strata_caps_system" in render([{"role": "system", "content": "strata_caps_system"}, user]),
                    "supports_parallel_tool_calls": dsml_calls(2),
                    "supports_preserve_reasoning": "strata_caps_reasoning" in render(history, tools)}
        if self._is_hy4:      # Hy4-Flash / Hy4.1-Flash (serve/hy4_dialect.py): supports both :6124c78e (GGUF) and :opensource (HF base)
            from serve import hy4_dialect as _hy4d
            hytk_sfx = _hy4d.detect_suffix(self.source)
            def hy4_calls(count):
                calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}} for i in range(count)]
                messages = [user, {"role": "assistant", "content": "", "tool_calls": [{"function": call} for call in calls]}]
                messages += [{"role": "tool", "content": f"strata_caps_result_{i}"} for i in range(count)] + [user]
                prompt = render(messages, tools)
                return all(f"<tool_call{hytk_sfx}>strata_caps_call_{i}<arg_key{hytk_sfx}>arg</arg_key{hytk_sfx}><arg_value{hytk_sfx}>strata_caps_arg_{i}" in prompt
                           and f"strata_caps_result_{i}" in prompt for i in range(count))
            return {"supports_tools": all(s in tool_prompt for s in ("strata_caps_call_0", "strata_caps_description", f"<tool_calls{hytk_sfx}>")),
                    "supports_tool_calls": hy4_calls(1),
                    "supports_system_role": "strata_caps_system" in render([{"role": "system", "content": "strata_caps_system"}, user]),
                    "supports_parallel_tool_calls": hy4_calls(2),
                    "supports_preserve_reasoning": "strata_caps_reasoning" in render(history, tools)}
        return {"supports_tools": all(s in tool_prompt for s in
                                      ("strata_caps_call_0", "strata_caps_description", "<tool_call>", "<function=")),
                "supports_tool_calls": calls_supported(1),
                "supports_system_role": "strata_caps_system" in render(
                    [{"role": "system", "content": "strata_caps_system"}, user]),
                "supports_parallel_tool_calls": calls_supported(2),
                "supports_preserve_reasoning": "strata_caps_reasoning" in render(history)}


# ------------------------------------------------------------------------------------------------ requests
# The content-part types the readers take as text (a part with no type that has a "text" field reads as text too)
TEXT_PARTS = ("text", "input_text", None)


def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in
                   TEXT_PARTS)


IMAGE_PARTS = ("image_url", "input_image", "image")

# Thinking levels.  The model's template knows low, medium and xhigh (its default; "high" means xhigh), and
# enable_thinking=false for none.  Clients spell these many ways; everything maps onto those four.
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


EFFORT_HY4_FLASH = {"none": None, "off": None, "disabled": None, "false": None,
              "no_think": None,
              "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max",
              "maximum": "max"}
_DEFAULT_EFFORT_HY4_FLASH = "high"
EFFORT_DEEPSEEK = {"none": None, "off": None, "minimal": "low", "disabled": None, "false": None,
                   "low": "low", "medium": "medium", "high": "high", "xhigh": "max", "max": "max",
                   "maximum": "max"}
_OFF_KWARGS = {"enable_thinking": False}
_EFFORT_QWEN = dict(EFFORT)
_DEFAULT_EFFORT_QWEN = "high"
_FAMILY: str | None = None
_NUMERIC_EFFORT = False

# Canonical OpenAI / llama-swap reasoning level words, in picker order.
_CANONICAL_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_REASONING_TEMPLATE_MARKERS = ("enable_thinking", "reasoning_effort", "reasoning_mode", "thinking_mode",
                               "Thinking effort level", "Reasoning strength")
# A template that writes a level word (not just an on/off switch) names one of these; "enable_thinking" alone is a switch.
_WORD_LEVEL_MARKERS = ("reasoning_effort", "reasoning_mode", "thinking_mode", "Thinking effort level", "Reasoning strength")


def _reasoning_level(value) -> str:
    """A family/dialect effort target or alias as its canonical level word."""
    if value is None:
        return "none"
    word = str(value).strip().lower()
    if word in ("off", "no_think", "none", "disabled", "false"):
        return "none"
    if word == "maximum":
        return "max"
    return word


def _ordered_levels(values) -> tuple[str, ...]:
    """Distinct canonical level words in canonical picker order."""
    seen: list[str] = []
    for value in values:
        level = _reasoning_level(value)
        if level not in seen:
            seen.append(level)
    order = {level: i for i, level in enumerate(_CANONICAL_LEVELS)}
    return tuple(sorted(seen, key=lambda level: order.get(level, len(order))))


def reasoning_levels(family: str | None) -> tuple[str, ...] | None:
    """The canonical reasoning levels a family's server path can tell apart."""
    if family is None:                                       # Qwen3.8-Flash-Next: "high" is sent to the template as xhigh
        return _ordered_levels("high" if _reasoning_level(v) == "xhigh" else v for v in _EFFORT_QWEN.values())
    if family == "qwen4":
        from strata_control import qwen4_family
        return _ordered_levels(qwen4_family.EFFORTS)
    if family == "hy4":
        from serve import hy4_dialect
        return _ordered_levels(hy4_dialect.EFFORT.values())
    if family == "hy4-flash":
        return _ordered_levels(EFFORT_HY4_FLASH.values())
    if family == "inkling2":                                 # dedupe equal strengths, preferring canonical max over xhigh
        from serve import inkling_dialect
        order = {level: i for i, level in enumerate(_CANONICAL_LEVELS)}
        by_strength: dict[object, str] = {}
        for word, strength in inkling_dialect.EFFORT_LEVEL.items():
            level = _reasoning_level(word)
            if strength not in by_strength or order.get(level, -1) > order.get(by_strength[strength], -1):
                by_strength[strength] = level
        return _ordered_levels(by_strength.values())
    if family == "ling32":                                   # thinking is only off or on
        from strata_control import ling32_family
        targets = ("high" if _reasoning_level(word) not in ("none", "off") else "none"
                   for word in ling32_family.THINKING)
        return _ordered_levels(targets)
    if family == "nemochonk":
        from strata_control import nemochonk_family
        levels = ["none"] if any(_reasoning_level(v) == "none"
                                 for v in nemochonk_family.REASONING_ALIASES.values()) else []
        levels.extend(nemochonk_family.REASONING_LEVELS)
        return _ordered_levels(levels)
    if family == "muse":
        from strata_control import glimmer_family
        return _ordered_levels(glimmer_family.REASONING_LEVELS)
    if family == "deepseek41":
        from strata_control import dsv41_family
        return _ordered_levels(dsv41_family.REASONING_LEVELS)
    return None


def reasoning_default(family: str | None) -> str | None:
    """The default reasoning level a family's server path uses."""
    if family is None:
        return _DEFAULT_EFFORT_QWEN
    if family == "qwen4":
        from strata_control import qwen4_family
        return _reasoning_level(qwen4_family.DEFAULT_EFFORT)
    if family == "hy4":
        from serve import hy4_dialect
        return _reasoning_level(hy4_dialect.normalize_effort(None))
    if family == "hy4-flash":
        return _DEFAULT_EFFORT_HY4_FLASH
    if family == "inkling2":
        from serve import inkling_dialect
        levels = reasoning_levels(family) or ()
        default = _reasoning_level(inkling_dialect.normalize_effort(None))
        if default == "xhigh":
            default = "max"
        return default if default in levels else "low"
    if family == "ling32":
        from serve import ling32_dialect
        return "high" if ling32_dialect.default_on() else "none"
    if family == "nemochonk":
        from serve import nemochonk_dialect
        from strata_control import nemochonk_family
        return nemochonk_family.reasoning_level(nemochonk_dialect.default_effort()) or "none"
    if family == "muse":
        from strata_control import glimmer_family
        return _reasoning_level(glimmer_family.DEFAULT_REASONING)
    if family == "deepseek41":
        from strata_control import dsv41_family
        return _reasoning_level(dsv41_family.DEFAULT_REASONING)
    return None


def generic_reasoning_metadata(template) -> tuple[tuple[str, ...], str]:
    """(levels, default) for a reasoning template that is not a known family.

    The Qwen-form template writes a level word (low / medium / xhigh), so those are told apart; a template that only
    toggles enable_thinking renders every "on" level the same, so it publishes none / high only (#7539)."""
    source = getattr(template, "source", "") or ""
    if any(marker in source for marker in _WORD_LEVEL_MARKERS):
        return reasoning_levels(None), reasoning_default(None)
    return ("none", "high"), "high"


def template_supports_reasoning(template) -> bool:
    """True when the template names an existing reasoning control."""
    source = getattr(template, "source", "") or ""
    return any(marker in source for marker in _REASONING_TEMPLATE_MARKERS)


def use_family(family: str | None) -> None:
    """The reasoning-effort words of the model family this server runs (module state, like ENV_TO_USER)."""
    global _FAMILY, _OFF_KWARGS, _NUMERIC_EFFORT
    _FAMILY = family
    _NUMERIC_EFFORT = family == "deepseek41"
    _OFF_KWARGS = {"reasoning_effort": "no_think"} if family == "hy4-flash" else {"enable_thinking": False}
    EFFORT.clear()
    if family == "deepseek41":                               # DeepSeek-V4.1-Flash-1214: low / medium / high / max, or int 1..100; none turns thinking off
        EFFORT.update(EFFORT_DEEPSEEK)
        return
    if family == "muse":                                     # Muse's template has no off switch; its levels are low / medium / high / xhigh
        from serve import muse_dialect
        _OFF_KWARGS = dict(muse_dialect.OFF_KWARGS)
        EFFORT.update(muse_dialect.EFFORT)
        return
    if family == "hy4-flash":
        EFFORT.update(EFFORT_HY4_FLASH)
        return
    if family == "hy4":
        from serve import hy4_dialect
        EFFORT.update(hy4_dialect.EFFORT)
        return
    if family == "inkling2":
        from serve import inkling_dialect
        EFFORT.update(inkling_dialect.EFFORT)
        return
    if family == "qwen4":                                    # Qwen4-35B-A3B: high is high (not xhigh), medium is high, max is xhigh
        from serve import qwen4_dialect
        EFFORT.update(qwen4_dialect.EFFORT)
        return
    if family == "nemochonk":                                # NemoChonk-Nano-95B-A7B: low / high / max (medium is high), none leaves the settings block out
        from strata_control import nemochonk_family
        EFFORT.update({k: v for k, v in nemochonk_family.REASONING_ALIASES.items() if k not in ("on", "true", "no")})
        return
    EFFORT.update(_EFFORT_QWEN)


def effort_kwargs(value) -> dict:
    """A reasoning effort as given by a client -> the template's kwargs."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"reasoning_effort": "none"} if _FAMILY == "inkling2" else dict(_OFF_KWARGS)
    if _FAMILY == "hy4":
        from serve import hy4_dialect
        mode = hy4_dialect.normalize_effort(value)
        return {"enable_thinking": False} if mode == "no_think" else {"reasoning_effort": mode}
    if _FAMILY == "inkling2":
        from serve import inkling_dialect
        return {"reasoning_effort": inkling_dialect.normalize_effort(value)}
    if _FAMILY == "qwen4":
        from serve import qwen4_dialect
        return qwen4_dialect.effort_kwargs(value)
    if _FAMILY == "muse":
        from serve import muse_dialect
        return muse_dialect.effort_kwargs(value)
    if _FAMILY == "nemochonk":
        key = str(value).strip().lower()
        if key not in EFFORT:
            raise ValueError(f"unknown reasoning effort {value!r}: use none, low, high or max")
        return {"reasoning_effort": EFFORT[key] or "none"}
    if _NUMERIC_EFFORT and isinstance(value, int) and not isinstance(value, bool):
        if not 1 <= value <= 100:
            raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium, high, max or 1..100")
        return {"reasoning_effort": value}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium or high"
                         + (", max or 1..100" if _NUMERIC_EFFORT else ""))
    level = EFFORT[key]
    return dict(_OFF_KWARGS) if level is None else {"reasoning_effort": level}


def effort_to_level(value) -> str | None:
    """The canonical level a client's effort actually renders as, through this family's own kwargs (None: not mappable).

    /v1/models' default reports a configured effort as the published level it runs at, not the word written: hy4 runs
    "medium" at high and "xhigh" at max, qwen4 runs "medium" at high, so the word alone would misreport them (#7539)."""
    kwargs = effort_kwargs(value)
    if kwargs.get("enable_thinking") is False:
        return "none"
    word = kwargs.get("reasoning_effort")
    if word is None:
        return None
    level = _reasoning_level(word)
    if _FAMILY == "ling32" and level != "none":
        return "high"                                    # Ling-3.2-Air tells off from on only: every "on" effort runs at high
    if _FAMILY is None and level == "xhigh":
        return "high"                                    # the Qwen-form template's xhigh IS its high: reasoning_levels(None) renames it
    return level


#: Claude Code's default thinking budget on /v1/messages (`thinking: {type: enabled, budget_tokens: 31999}`; its maximum output tokens, 32,000, less one). Only this exact
#: number marks a request as "the client's default" (#7133); any other budget is a number somebody chose.
CLIENT_DEFAULT_THINKING_BUDGET = 31999


def _flag(value) -> bool:
    """A boolean a client may write as `true`/`false` or as the text "true"/"false"/"1"/"0".

    `chat_template_kwargs` reaches this function from JSON, where a real boolean is usual, but a client that builds
    the body by hand writes the text form.  Anything unrecognised reads as off, the safe reading of an explicit
    opt-in."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def preserve_kwargs(chat_template_kwargs) -> dict:
    """`preserved_thinking` / `preserve_thinking` / `preserve_reasoning` -> the template's kwargs, under ALL THREE names.

    Multiple names exist for one thing and the templates differ: `--reasoning-preserve` / `--no-reasoning-preserve` set
    `preserve_reasoning` (common/arg.cpp), Qwen's own templates test `preserve_thinking`, and Hy4.1-Flash's official
    `chat_template.jinja` tests `preserved_thinking` (with a `d`). All three are set to the same value, so a request
    means the same thing whichever template the pack carries.

    False drops the reasoning of the turns BEFORE the current one and keeps the current turn's (the tool-call loop
    the model is in the middle of).  A request that says nothing gets the template's own default (preserve), which
    is also the standard default, so this only ever narrows."""
    if not isinstance(chat_template_kwargs, dict):
        return {}
    for key in ("preserved_thinking", "preserve_reasoning", "preserve_thinking"):
        if key in chat_template_kwargs:
            keep = _flag(chat_template_kwargs[key])
            return {"preserve_thinking": keep, "preserve_reasoning": keep, "preserved_thinking": keep}
    return {}


def budget_effort(tokens) -> dict:
    """Anthropic's thinking budget (budget_tokens) -> a level: under 2K low, under 8K medium, else high (clamped through EFFORT for Hy4-Flash)."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    level = EFFORT.get("low", "low") if n < 2048 else EFFORT.get("medium", "medium") if n < 8192 else EFFORT["high"]
    return {"reasoning_effort": level}


def thinking_enabled(kwargs: dict) -> bool:
    """The parser's initial state must match the model's rendered generation prefix."""
    if _FAMILY == "qwen4":                                   # the generation prompt ends inside <think> unless thinking is off (serve/qwen4_dialect.py)
        from serve import qwen4_dialect
        return qwen4_dialect.thinking_enabled(qwen4_dialect.template_kwargs(kwargs))
    if _FAMILY == "nemochonk":                               # no [MODEL_SETTINGS] block (and the empty thinking in the prompt) is thinking off
        from serve import nemochonk_dialect
        return nemochonk_dialect.wants_thinking(kwargs)
    return kwargs.get("enable_thinking") is not False and not (_FAMILY in ("hy4-flash", "hy4") and kwargs.get("reasoning_effort") == "no_think")


def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as one string: a data: URL, an http(s) URL or a local file path.
    OpenAI: {"type": "image_url", "image_url": {"url": ...}} (or "image_url": "..."), Responses-style
    {"type": "input_image", "image_url": ...}; Anthropic: {"type": "image", "source": {"type": "base64",
    "media_type": ..., "data": ...}} or {"source": {"type": "url", "url": ...}}."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _parts_of(content):
    """Message content for the template: a string when there is no image (unchanged behaviour), otherwise the
    template's list form - text items and image items, in order - whose image items carry their source."""
    if not _has_image(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in TEXT_PARTS and "text" in part:
            items.append({"type": "text", "text": part.get("text", "")})
    return items


# The blocks a messages request may carry: text, the image parts, thinking, tool_use and tool_result.
# redacted_thinking is allowed only to be dropped without an error: another server's encrypted reasoning, which
# carries nothing this server can read - the same reason responses.py's _reasoning_text gives for another server's
# encrypted_content.
ANTHROPIC_BLOCKS = ("text",) + IMAGE_PARTS + ("thinking", "tool_use", "tool_result", "redacted_thinking",
                                               "tool_addition")


def _check_parts(content, path: str, kinds):
    """A request's content parts (on chat) or content blocks (on messages), looked at while the request is converted.
    A part whose type this server does not read (a file, audio, a document, Anthropic's tool_reference,
    search_result, server_tool_use / web_search_tool_result blocks, ...) is left out of the prompt exactly as it always
    was, with a debug line: real clients (Claude Code, Codex, opencode, Cline, Continue, Open WebUI) send such parts
    next to text the model can answer from, so refusing them would break requests that work.  A "refusal" part is read
    as its text, as /v1/responses does.  A part that is not an object inside the array passes through unchanged.
    Content itself must be a string or an array of parts, and a text part's "text" a string: another shape (a number,
    a boolean, an object, a non-string text) is a 400 naming the field, as messages (#460) and tools (#592) are,
    instead of a TypeError later in _text_of / the messages join, caught by the generic malformed-request handler."""
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError(f"{path} must be a string or an array of content parts")
    out = content
    for j, part in enumerate(content):
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in TEXT_PARTS and "text" in part and not isinstance(part["text"], str):
            raise ValueError(f"{path}[{j}].text must be a string")
        if kind == "refusal":
            if out is content:
                out = list(content)
            refusal = part.get("refusal") or ""
            if not isinstance(refusal, str):
                raise ValueError(f"{path}[{j}].refusal must be a string")
            out[j] = {"type": "text", "text": refusal}
        elif kind not in kinds:
            LOGGER.debug("%s[%d].type: content part of type %r is not read by this server; left out of the prompt",
                         path, j, kind)
    return out


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the rendered conversation, in prompt order (the template renders one
    <|vision_start|><|image_pad|><|vision_end|> per image item, message by message)."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


# #537: a literal <think> / </think> inside a message's text is plain text, not the model's reasoning markers.  The
# tokenizer matches those two strings as their special tokens everywhere (GGUF token type 4, as llama.cpp does), so
# a user quoting "</think>" used to hand the model a real end-of-reasoning token.  Before the template is rendered
# they are swapped for these private-use characters, and the server encodes the spans they mark as ordinary text.
THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}
# #554: the vision markers the same way.  They are special tokens only where the template writes them for an image
# item; the same strings in a message's text (an agent reading chat_template.jinja, a tool result quoting it) became
# the same special ids, so text with <|vision_start|><|image_pad|> before a picture took that picture's embeddings
VISION_TAGS = {"<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
               "<|video_pad|>": "\U000F0E06"}
# #2026: `</tool_call>` the same way.  A user asking for the string verbatim handed the model the real end-of-call token
# (type 4, matched everywhere); it copied that token into its answer and the reply came back empty.  An assistant
# message keeps its own: a client replaying the model's raw call text sends the tokens the model wrote.
# 0.1.44: `<tool_call>`, `<tool_response>` and `</tool_response>` are type 4 too (ids 248058, 248066, 248070), so a quoted
# one handed the model the real call / tool-result marker in the same way (found by 47Hunter47 in #2026).  The template
# writes the tool-result markers around a tool message itself; only the text inside a message is marked.
TOOL_LITERAL_TAGS = {"</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
                     "</tool_response>": "\U000F0E0A", "｜DSML｜": "\U000F0E0B",
                     "<dsml:": "\U000F0E0C", "</dsml:": "\U000F0E0D"}
LITERAL_TAGS = {**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}
THINK_MARKS = {v: k for k, v in LITERAL_TAGS.items()}
CONTROL_MARK0 = 0xF0E10      # the control tokens' marks start here, clear of the two sets above
_LITERAL_ESC = "\U000F0E00"  # escapes any pre-existing sentinel PUA char in message text before marking


def literal_tags(controls) -> dict[str, str]:
    """LITERAL_TAGS plus a mark for each control token's text (`controls`: the tokenizer's CONTROL literals,
    <|im_start|>, <|im_end|>, <|endoftext|>, ...).  The rendered prompt is encoded with those literals parsed, so one
    written inside a message - a file an agent reads, a pasted chat template - opened or ended a turn there.  Longest
    first, as the tokenizer matches them: a literal inside a longer one is not marked before it."""
    tags = {**LITERAL_TAGS, **{c: chr(CONTROL_MARK0 + k) for k, c in enumerate(c for c in controls
                                                                                if c not in LITERAL_TAGS)
                               if CONTROL_MARK0 + k < 0x10FFFE}}
    return dict(sorted(tags.items(), key=lambda t: -len(t[0])))


def _escape_sentinels(text: str, sentinels: frozenset[str]) -> str:
    """Prefix pre-existing sentinel PUA characters in user/tool text with `_LITERAL_ESC` so `unmark_think_literals`
    restores them verbatim instead of expanding them into a literal tag."""
    if not text or text.isascii():
        return text
    if _LITERAL_ESC in text:
        text = text.replace(_LITERAL_ESC, _LITERAL_ESC + _LITERAL_ESC)
    if any(ch in text for ch in sentinels):
        out = []
        for ch in text:
            if ch in sentinels:
                out.append(_LITERAL_ESC)
            out.append(ch)
        return "".join(out)
    return text


def _mark(text: str, tags: dict[str, str] = LITERAL_TAGS, sentinels: frozenset[str] | None = None) -> str:
    if sentinels:
        text = _escape_sentinels(text, sentinels)
    for tag, mark in tags.items():
        text = text.replace(tag, mark)
    return text


def _mark_deep(v, tags: dict[str, str] = LITERAL_TAGS, sentinels: frozenset[str] | None = None):
    if isinstance(v, str):
        return _mark(v, tags, sentinels)
    if isinstance(v, dict):
        return {k: _mark_deep(x, tags, sentinels) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep(x, tags, sentinels) for x in v]
    return v


_HAS_TAG_RE_CACHE: dict[tuple[str, ...], re.Pattern] = {}


def _has_tag(v, tags: dict[str, str] = LITERAL_TAGS) -> bool:
    if isinstance(v, str):
        key = tuple(tags)
        rx = _HAS_TAG_RE_CACHE.get(key)
        if rx is None:
            rx = re.compile("|".join(map(re.escape, key))) if key else re.compile(r"(?!)")
            _HAS_TAG_RE_CACHE[key] = rx
        return rx.search(v) is not None
    if isinstance(v, dict):
        return any(_has_tag(x, tags) for x in v.values())
    if isinstance(v, list):
        return any(_has_tag(x, tags) for x in v)
    return False


_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE = "<tool_response>", "</tool_response>"


def _keep_tool_result_wrap(content, tags: dict[str, str], sentinels: frozenset[str] | None = None):
    """A user message whose whole text is <tool_response>...</tool_response> (a client that formats a tool result the way
    the template does for a tool message) keeps that outer pair as the markers - the template tells such a turn from a
    real question by exactly that pair - and only the text inside is marked.  None: not such a message."""
    o, c = _TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE

    def wrap(text: str, first: bool, last: bool) -> str:
        i = text.index(o) + len(o) if first else 0
        j = text.rindex(c) if last else len(text)
        head = _mark(text[:i - len(o)], tags, sentinels) + o if first else ""
        tail = c + _mark(text[j + len(c):], tags, sentinels) if last else ""
        return head + _mark(text[i:j], tags, sentinels) + tail

    if isinstance(content, str):
        body = content.strip()
        if len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c):
            return wrap(content, True, True)
        return None
    if not (isinstance(content, list) and content and all(isinstance(x, dict) and "text" in x for x in content)):
        return None
    texts = [x["text"] for x in content]
    if not all(isinstance(t, str) for t in texts):
        return None
    body = "".join(texts).strip()
    if not (len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c)):
        return None
    if not (texts[0].lstrip().startswith(o) and texts[-1].rstrip().endswith(c)):
        return None          # the pair is split across parts: mark it all, as before
    if len(content) == 1:
        return [{**content[0], "text": wrap(texts[0], True, True)}]
    return ([{**content[0], "text": wrap(texts[0], True, False)}] +
            [_mark_deep(x, tags, sentinels) for x in content[1:-1]] +
            [{**content[-1], "text": wrap(texts[-1], False, True)}])


def mark_json_literals(value, tags: dict[str, str] = LITERAL_TAGS, *, force: bool = False):
    """(value, changed): a JSON structure (a tool list, a response schema) with every literal control tag marked in its string VALUES and in its dict KEYS.  mark_think_literals marks
    values only; a property named like a control token would still become the control token when the prompt is encoded with the literals parsed."""
    sentinels = frozenset(tags.values())

    def has(v):
        if isinstance(v, str):
            return any(tag in v for tag in tags)
        if isinstance(v, dict):
            return any(has(k) or has(x) for k, x in v.items())
        if isinstance(v, list):
            return any(has(x) for x in v)
        return False

    def mark(v):
        if isinstance(v, str):
            return _mark(v, tags, sentinels)
        if isinstance(v, dict):
            return {mark(k): mark(x) for k, x in v.items()}
        if isinstance(v, list):
            return [mark(x) for x in v]
        return v
    return (mark(value), True) if (force or has(value)) else (value, False)


def mark_think_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str] = LITERAL_TAGS,
                        *, force: bool = False):
    """#537: (messages, tools) with every literal <think> / </think> (#554: and vision marker) in their text swapped for
    LITERAL_TAGS' marks (or `tags`': literal_tags() adds the control tokens' texts), and
    whether there was one (None: no change, the same objects back - a prompt without them renders as it always did).
    An assistant message whose content opens with a whole <think>...</think> block (clients that send the reasoning
    inline) keeps that one block as the model's markers, as before. An assistant's thinking is a field a client reads
    back as text, so its tool tags are marked like any other role's."""
    if not force and not _has_tag(messages, tags) and not _has_tag(tools, tags):
        return messages, tools, False
    out = []
    sentinels = frozenset(tags.values())
    own = {t: v for t, v in tags.items() if t not in TOOL_LITERAL_TAGS}     # what an assistant message keeps as written
    for m in messages:
        m = dict(m)
        content = m.get("content")
        assistant = m.get("role") == "assistant"
        mine = own if assistant else tags
        for k, v in m.items():
            if k == "role":
                continue
            # (its thinking is private text: a tag in it is what the model wrote about, never markup)
            m[k] = _mark_deep(v, tags if assistant and k == "reasoning_content" else mine, sentinels)
        if m.get("role") == "user":
            kept = _keep_tool_result_wrap(content, tags, sentinels)
            if kept is not None:
                m["content"] = kept
        if m.get("role") == "assistant" and isinstance(content, str) and content.lstrip().startswith("<think>") \
                and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            # Inside inline <think>...</think> apply the full `tags` map (matching `reasoning_content`);
            # keep `own` after `</think>` so raw tool-call replay stays intact.
            m["content"] = (_escape_sentinels(content[:i], sentinels) + _mark(content[i:j], tags, sentinels)
                            + "</think>" + _mark(content[j + len("</think>"):], own, sentinels))
        out.append(m)
    return out, _mark_deep(tools, tags, sentinels), True


_THINK_MARK_RE = re.compile("|".join(THINK_MARKS))


def unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
    """The rendered prompt with THINK_TAGS' marks turned back into the tags' text, and the (start, end) spans of those
    tags in it: the server encodes them as ordinary text (the tokenizer's encode_plain_spans)."""
    marks = THINK_MARKS if tags is LITERAL_TAGS else {v: k for k, v in tags.items()}
    if _LITERAL_ESC in prompt:
        mark_pat = re.escape(_LITERAL_ESC) + "(.)|" + "|".join(map(re.escape, marks))
        mark_re = re.compile(mark_pat, re.S)
    else:
        mark_re = _THINK_MARK_RE if tags is LITERAL_TAGS else re.compile("|".join(map(re.escape, marks)))
    out, spans, pos, n = [], [], 0, 0
    for m in mark_re.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        esc = m.group(1) if m.lastindex else None
        if esc is not None:
            out.append(esc)
            n += len(esc)
        else:
            tag = marks[m.group(0)]
            out.append(tag)
            spans.append((n, n + len(tag)))
            n += len(tag)
        pos = m.end()
    out.append(prompt[pos:])
    return "".join(out), spans


# Config "env_to_user" (opt-in): opencode writes its <env> block (working directory, today's date) near the START of
# the system message, before ~40K characters of instructions and tool definitions that are the same in every session.
# The prefix cache only reuses a prompt's start, so a new folder or a new day read all of it again (~14K tokens, 8-11 s).
# Moved to the front of the first user message, the system turn (and the tools the template writes into it) is the same
# for every session and the disk prefix cache restores it.  The model still sees the same lines, one turn later.
ENV_TO_USER = False
_ENV_BLOCK = re.compile(r"(?:[^\n]*environment you are running in:\n)?<env>\n.*?\n</env>\n?", re.S)


def _env_to_user(messages: list[dict]) -> list[dict]:
    if not ENV_TO_USER or not messages or messages[0].get("role") != "system":
        return messages
    sys_text = messages[0].get("content")
    if not isinstance(sys_text, str):
        return messages
    m = _ENV_BLOCK.search(sys_text)
    if m is None:
        return messages
    for i in range(1, len(messages)):
        if messages[i].get("role") != "user":
            continue
        block = m.group(0).rstrip("\n")
        c = messages[i].get("content")
        if isinstance(c, str):
            nc = block + "\n\n" + c
        elif isinstance(c, list):
            nc = [{"type": "text", "text": block + "\n\n"}] + c
        else:
            return messages
        out = list(messages)
        out[0] = dict(messages[0], content=sys_text[:m.start()] + sys_text[m.end():])
        out[i] = dict(messages[i], content=nc)
        return out
    return messages


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """The chat template takes a system message only at the start ("System message must be at the beginning").
    Clients also send them mid-conversation - Claude Code's hook context as {"role": "system"} after the first user
    turn, some OpenAI clients a late "developer" message (issue #56) - so those become user messages, in place:
    merging them into the first one would change the prompt's start and cost the conversation cache every turn."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]


def _object_list(value, name: str) -> list[dict]:
    """#460: a request's "messages" (or a message's "tool_calls") as a list of objects.  Some clients send the array
    double-encoded, as a JSON string, which used to be iterated character by character and crashed on m.get: such a
    string is decoded.  Anything that is still not a list of objects is a ValueError, which the server answers with
    a 400 naming the field.  None (or no field) is an empty list, as a missing field always was."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"{name} must be a list of objects (a string was sent that is not JSON)") from None
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError(f"{name} must be a list of objects")
    return value


_TOOL_ORDERS: "OrderedDict[frozenset, tuple]" = OrderedDict()   # a set of tool names -> the order it first came in
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def _stable_tool_order(tools: list[dict], name_of) -> list[dict]:
    """The same set of tools comes back in the order it was first seen.  Clients send their tools in the order their
    MCP servers finished registering, which can differ from one request (or one client restart) to the next, and the
    template renders the tool list before the system prompt: one swap moves the shared prefix back thousands of
    tokens and the whole conversation is read again (opencode issue 23571).  A request's first sight of a tool set
    is untouched (so its prompt is byte for byte what the client sent); later requests with the same names in
    another order are put back in that first order.  Duplicate names, or a single tool: left as sent."""
    if len(tools) < 2:
        return tools
    names = [name_of(t) for t in tools]
    if len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _TOOL_ORDERS_LOCK:
        order = _TOOL_ORDERS.get(key)
        if order is None:
            _TOOL_ORDERS[key] = tuple(names)
            while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
                _TOOL_ORDERS.popitem(last=False)
            return tools
        _TOOL_ORDERS.move_to_end(key)
    pos = {n: k for k, n in enumerate(order)}
    return sorted(tools, key=lambda t: pos[name_of(t)])


def _tool_list(value, wrapper: str | None) -> list[dict]:
    """#592: a request's "tools" as a list of tool objects, each with a name - in the OpenAI shape
    {"type": "function", "function": {"name": ...}} (`wrapper` "function"; a bare {"name": ...} is still taken), or
    in the Anthropic shape {"name": ...} (`wrapper` None).  A value that is not (a string such as "auto", a list of
    names, an object without a name) is a ValueError - a 400 naming the field - where it used to take the request
    thread down with no reply at all.  No value (or an empty one) is no tools, as always.  A tool's schema -
    "parameters" in the OpenAI shape, "input_schema" in the Anthropic one - is an object when it is there, for the
    same reason: a string or a list passed and raised later instead, on the model's first call of that tool."""
    if not value:
        return []
    shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
             '{"name": ..., "input_schema": {...}}')
    try:
        tools = _object_list(value, "tools")
    except ValueError:
        raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
    key = "parameters" if wrapper else "input_schema"
    for i, t in enumerate(tools):
        fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
        schema = fn.get(key)
        if schema is not None and not isinstance(schema, dict):
            # it reached parse_tool_call and the stream parser as the tool's schema, whose .get("properties") raised
            # AttributeError in the request thread - after the 200 and whatever the model had said before the call
            raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}" must be an object (the JSON schema of its '
                             f"parameters), not {type(schema).__name__}")
    return _stable_tool_order(tools, lambda t: (t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t)["name"])


def declared_parameters(tools, name):
    """The parameter names a request declares for the tool `name` (the OpenAI, Anthropic and Responses tool shapes, a
    Responses namespace included): a set, empty when the tool declares none; None when the request does not declare it."""
    for t in tools if isinstance(tools, list) else ():
        if not isinstance(t, dict):
            continue
        fn = t["function"] if isinstance(t.get("function"), dict) else t
        if isinstance(t.get("tools"), list):                          # a namespace of tools
            found = declared_parameters(t["tools"], name)
            if found is not None:
                return found
        if isinstance(name, str) and name and (fn.get("name") == name or (isinstance(fn.get("name"), str) and name.endswith("." + fn["name"]))):
            schema = fn.get("parameters") or fn.get("input_schema")
            props = schema.get("properties") if isinstance(schema, dict) else None
            return set(props) if isinstance(props, dict) else set()
    return None


def tool_arguments(raw, declared=None) -> dict:
    """A call's arguments from a client's history -> the mapping the template renders (all three APIs).  A JSON object
    (as text or already parsed) is used as it is; empty is {}.  Text that starts like an object but is not valid JSON, a
    call max_tokens cut short, gives the members it still holds (cut_arguments): the model sees the call it wrote, with
    its parameters, not a parameter called "arguments" it would then write itself (soak 11-17: after a dozen cut calls in
    a history the model wrote {"arguments": "<json>"} calls).  `declared` = the tool's parameter names
    (declared_parameters), None when unknown: a tool that really has a parameter "arguments" keeps the old form.
    Anything else (a list, a number, prose) is kept as text under "arguments" instead of refusing the whole
    conversation (#510)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError:
            if declared is None or "arguments" not in declared:
                cut = cut_arguments(raw)
                if cut is not None:
                    return cut
            return {"arguments": raw}
        return value if isinstance(value, dict) else {"arguments": raw}
    return {"arguments": json.dumps(raw, ensure_ascii=False)}


def require_messages(messages: list) -> None:
    """A chat request with no message at all is a 400 (OpenAI: "empty array. Expected an array with minimum length 1"); the
    template would otherwise render just the assistant turn and the model would answer nothing."""
    if not messages:
        raise ValueError("messages must be a non-empty list: send at least one message")


def _name_tool_results(messages: list[dict]) -> None:
    """Give each tool result the name of the function whose call it answers (#7051), while the call ids are still here.

    Inkling and Muse write the tool header from `message.name`. A template fallback by `tool_call_id` cannot
    match: ids are private to this conversion. The calls are those of the assistant message before the whole
    run of results; a result whose id matches no call, or more than one, stays unnamed."""
    if _FAMILY not in ("inkling2", "muse"):
        return
    for i, m in enumerate(messages):
        if m["role"] != "tool" or m.get("name"):
            continue
        j = i
        while j and messages[j - 1]["role"] == "tool":
            j -= 1
        prev = messages[j - 1] if j else {}
        if prev.get("role") != "assistant" or not m.get("_call_id"):
            continue
        named = [(c.get("function") or {}).get("name") for c in prev.get("tool_calls") or [] if c.get("_call_id") == m["_call_id"]]
        if len(named) == 1 and isinstance(named[0], str) and named[0]:
            m["name"] = named[0]


def _order_chat_tool_results(messages: list[dict]) -> None:
    """The template pairs results by position, so restore call order while IDs are still available.

    Only a complete, unambiguous run of results is reordered. Legacy or incomplete histories keep their
    received order. IDs are private to this conversion and never reach the template.
    """
    _name_tool_results(messages)
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i + 1
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        prev = messages[i - 1] if i else {}
        calls = [c.get("_call_id") for c in prev.get("tool_calls") or []] if prev.get("role") == "assistant" else []
        results = [m.get("_call_id") for m in messages[i:j]]
        if len(calls) == len(results) and all(isinstance(cid, str) and cid for cid in calls + results):
            if len(set(calls)) == len(calls) and len(set(results)) == len(results) and set(calls) == set(results):
                rank = {cid: n for n, cid in enumerate(calls)}
                messages[i:j] = sorted(messages[i:j], key=lambda m: rank[m["_call_id"]])
        i = j
    for message in messages:
        message.pop("_call_id", None)
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            got = WRITTEN_CALLS.lookup_call(call.pop("_call_id", None), fn.get("name"), fn.get("arguments"))
            if got:
                call["_written"], call["_order"] = got   # ChatTemplate.render uses them (the values: an XML-form template only)


# Names the renderer or the thinking-level mapping already own (a client's `chat_template_kwargs` may not set them directly),
# and the two history switches that change what the model sees of earlier turns: those are #4932's (and #5346's) to add.
_RESERVED_TEMPLATE_KWARGS = frozenset({"messages", "tools", "add_generation_prompt", "enable_thinking", "reasoning_effort",
                                       "thinking_mode", "preserve_thinking", "preserve_reasoning", "preserved_thinking"})


def custom_template_kwargs(ctk: dict) -> dict:
    """The switches of a model's own (embedded or fine-tuned) chat template that a client sets per request, e.g. the Sharp
    Qwen4 template's `terse: false` (the Nail GGUFs embed it).  Only plain values (bool / number / string) under
    a valid template variable name pass; the thinking level keeps its own mapping (effort_kwargs).  A name the loaded
    template never reads is ignored by Jinja, so passing it is harmless."""
    return {k: v for k, v in ctk.items()
            if isinstance(k, str) and k.isidentifier() and k not in _RESERVED_TEMPLATE_KWARGS
            and isinstance(v, (bool, int, float, str))}


def openai_to_messages(req: dict) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs)."""
    messages = []
    for i, m in enumerate(_object_list(req.get("messages"), "messages")):
        role = m.get("role")
        if role == "developer":
            role = "system"
        # an image is read in a user, tool or assistant message; the system prompt takes text only, as _text_of reads
        images = role in ("user", "tool", "assistant")
        content = _check_parts(m.get("content"), f"messages[{i}].content",
                               TEXT_PARTS + IMAGE_PARTS if images else TEXT_PARTS)
        if _FAMILY == "qwen4" and isinstance(content, list):
            for j, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "video_url":
                    raise ValueError(f"messages[{i}].content[{j}]: video_url is not supported on Qwen4. "
                                     "With vision enabled, send individual frames as image_url parts.")
        out = {"role": role, "content": _parts_of(content) if images else _text_of(content)}
        if role == "tool":
            out["_call_id"] = m.get("tool_call_id")
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
                fn = c.get("function", c)
                if not isinstance(fn, dict):
                    raise ValueError("tool_calls must be a list of objects (each with a \"function\" object)")
                calls.append({"function": {"name": fn.get("name"),
                                           "arguments": tool_arguments(fn.get("arguments"), declared_parameters(req.get("tools"), fn.get("name")))},
                              "_call_id": c.get("id")})
            out["tool_calls"] = calls
        messages.append(out)
    _order_chat_tool_results(messages)
    tools = [t.get("function", t) if t.get("type") == "function" else t
             for t in _tool_list(req.get("tools"), "function")] or None
    kwargs = {}
    # OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    given = req.get("reasoning_effort")
    # `false` is a level (thinking off, effort_kwargs): an `or` between the two fields dropped it
    kwargs.update(effort_kwargs(given if given is not None and given != "" else reasoning.get("effort")))
    # the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}
    # A truthy non-object ("x", 5, [1]) has no .items(): name the field as a 400, as messages (#460) and tools (#592)
    # do, instead of an AttributeError caught by the generic malformed-request handler. Falsy values stay ignored.
    ctk = req.get("chat_template_kwargs") or {}
    if not isinstance(ctk, dict):
        raise ValueError("chat_template_kwargs must be an object")
    for k, v in ctk.items():
        if k == "enable_thinking" and not v:
            kwargs = dict(_OFF_KWARGS)
        elif k == "enable_thinking" and _FAMILY == "ling32":     # Ling's default is OFF (the launcher's --thinking), so a client's `true` has to reach the template
            kwargs = {"enable_thinking": True}
        elif k in ("reasoning_effort", "thinking_mode") and "enable_thinking" not in kwargs:
            kwargs.update(effort_kwargs(v))
    if (req.get("chat_template_kwargs") or {}).get("enable_thinking") is False:
        kwargs = dict(_OFF_KWARGS)
    if _FAMILY == "qwen4":
        kwargs.update(custom_template_kwargs(ctk))
    if _FAMILY in ("hy4-flash", "hy4") and "add_vision_id" in ctk:
        kwargs["add_vision_id"] = _flag(ctk["add_vision_id"])
    kwargs.update(preserve_kwargs(req.get("chat_template_kwargs")))
    messages = _env_to_user(_late_system_to_user(messages))
    mark_continuation(messages, req)
    return messages, tools, kwargs


CONTINUE_KEY = "_continue"      # on the last message: the reply goes on from where it stops (continue_final_message)


def mark_continuation(messages: list[dict], req: dict) -> None:
    """vLLM's `continue_final_message` (opt-in): the last message is a reply that is not finished, and the model goes
    on from its last character instead of starting a new turn.  A last message with text continues the answer; one
    with only `reasoning_content` continues the thinking.  vLLM's `add_generation_prompt: false` is accepted with it.
    Without the option nothing changes: `add_generation_prompt` is ignored then, as before."""
    want = req.get("continue_final_message")
    if want is None or want is False:       # (identity, not ==: 0 and 0.0 are not false here)
        return
    if want is not True:
        raise ValueError("continue_final_message must be true or false")
    if req.get("add_generation_prompt") is True:
        raise ValueError("continue_final_message: true and add_generation_prompt: true cannot be used together")
    last = messages[-1] if messages else None
    if not isinstance(last, dict) or last.get("role") != "assistant":
        raise ValueError("continue_final_message: the last message must be from the assistant")
    if last.get("tool_calls"):
        raise ValueError("continue_final_message: the last message cannot have tool calls")
    if _has_image(last.get("content")):
        raise ValueError("continue_final_message: the last message must be text only")
    if not _text_of(last.get("content")) and not last.get("reasoning_content"):
        raise ValueError("continue_final_message: the last message has no text and no reasoning_content to go on from")
    last[CONTINUE_KEY] = True


def continuation_of(messages) -> str | None:
    """"answer", "reasoning" or None: what a continue_final_message request goes on writing."""
    last = messages[-1] if messages else None
    if not isinstance(last, dict) or not last.get(CONTINUE_KEY):
        return None
    return "answer" if _text_of(last.get("content")) else "reasoning"


BILLING_HEADER = "x-anthropic-billing-header:"


def pin_billing_stamp(system: str) -> str:
    """Claude Code starts its system prompt with `x-anthropic-billing-header: cc_version=2.1.170.bf4;
    cc_entrypoint=sdk-cli; cch=b145e;`.  cch changes on EVERY request and the version's 4th part on every session, so
    the prompt changed ~22K tokens in (after the tool list) on every turn and the conversation cache could only reuse
    up to its last 16K checkpoint: half of every agent prompt was read again.  Both stamps are pinned to f's, as
    llama.cpp does (ggml-org/llama.cpp#21793); only a header at the very start of the system text is touched, and
    only inside its first 160 characters."""
    if not system.startswith(BILLING_HEADER):
        return system
    s = list(system)
    cch = system.find("cch=", len(BILLING_HEADER))
    if 0 <= cch <= 160:
        v, end = cch + 4, system.find(";", cch + 4)
        if end > v and end - v <= 16:
            s[v:end] = "f" * (end - v)
    cv = system.find("cc_version=")
    if 0 <= cv <= 160:
        v, end = cv + len("cc_version="), system.find(";", cv)
        if v < end and end - v <= 64:
            parts = system[v:end].split(".")
            if len(parts) > 3:
                tail = v + len(".".join(parts[:3])) + 1
                s[tail:end] = "f" * (end - tail)
    return "".join(s)


def _anthropic_tool(t: dict) -> dict:
    """An Anthropic tool -> the template's form of it (also what the output parser reads its schema from)."""
    return {"name": t["name"], "description": t.get("description", ""), "parameters": t.get("input_schema", {})}


def anthropic_tools(req: dict) -> tuple[list[dict] | None, bool]:
    """#4663, Anthropic's tool search: (every tool the request declared, the `defer_loading` ones included, whether any
    tool is deferred).  A deferred tool is callable although the prompt does not list it.  A client that defers tools
    (Claude Code) holds back more than it declares - it names the rest in the conversation and runs a call for any of
    them - so with one deferred tool a call for an undeclared name is a call too (OutputParser's `deferred`)."""
    tools = _anthropic_callables(req)
    return [_anthropic_tool(t) for t in tools] or None, any(t.get("defer_loading") for t in tools)


def _anthropic_callables(req: dict) -> list[dict]:
    """#5952: the request's callable tools, each name once where it comes from a tool_addition: the top-level `tools`
    first (as declared, `defer_loading` ones included), then each name a system message's tool_addition adds, its
    FIRST definition.  A name the top level declares keeps the top-level definition (a later addition of it adds
    nothing).  The prompt shows an added tool with this same definition (anthropic_to_messages), so what the model
    reads and what the parser takes a call against are one schema."""
    tools = list(_tool_list(req.get("tools"), None))      # a copy: the request's own list is not changed
    names = {t["name"] for t in tools}
    for d in _tool_additions(req):
        if d["name"] not in names:
            names.add(d["name"])
            tools.append(d)
    return tools


def _tool_addition(block) -> dict | None:
    """#5952: a `tool_addition` block's tool definition ({"name", "description", "input_schema"}), or None when the
    block does not carry one in that shape.  Claude Code sends some tools (MCP servers that connect after the session
    started) this way, in a system message inside `messages`, instead of in the top-level `tools`:
    {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {"name": ..., "input_schema": ...}}}.
    The outer `tool` must say "tool_definition"; the name a non-empty string; a description, when there, a string; a
    schema, when there, an object."""
    tool = block.get("tool") if isinstance(block, dict) else None
    if not isinstance(tool, dict) or tool.get("type") != "tool_definition":
        return None
    d = tool.get("definition")
    if (isinstance(d, dict) and isinstance(d.get("name"), str) and d["name"]
            and isinstance(d.get("input_schema", {}), dict) and isinstance(d.get("description", ""), str)):
        return d
    return None


def _tool_additions(req: dict) -> list[dict]:
    """#5952: every tool definition a SYSTEM message of the conversation adds with a `tool_addition` block, in order.
    The block is the client's (Claude Code puts it in a system message); one in a user or assistant turn - text a
    user pasted, a tool's output echoed back - adds no tool."""
    out = []
    messages = req.get("messages")
    for m in messages if isinstance(messages, list) else []:
        if not isinstance(m, dict) or m.get("role") != "system":
            continue
        content = m.get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_addition":
                d = _tool_addition(block)
                if d is not None:
                    out.append(d)
    return out


def _tool_references(content, deferred: dict):
    """A tool_result's tool_reference blocks (a tool search's results) -> the referenced deferred tools' definitions,
    in the form the prompt lists tools: the model sees a tool where it was loaded, and the prompt's start (its tool
    list) stays the same, so the prompt cache does too.  Any other reference is left out as before (_check_parts): a
    listed tool is in the prompt already, and an old one (its MCP server gone) must not fail the rest of the session."""
    if not isinstance(content, list):
        return content
    return [{"type": "text", "text": "<tools>\n" + json.dumps(deferred[p.get("tool_name")], ensure_ascii=False) + "\n</tools>"}
            if isinstance(p, dict) and p.get("type") == "tool_reference" and isinstance(p.get("tool_name"), str)
            and p["tool_name"] in deferred else p
            for p in content]


def _collect_tool_references(content, deferred: dict) -> list[dict]:
    """The deferred tool dicts referenced by `tool_reference` blocks inside a tool_result (in order, deduped)."""
    if not isinstance(content, list) or not deferred:
        return []
    out, seen = [], set()
    for p in content:
        name = p.get("tool_name") if isinstance(p, dict) and p.get("type") == "tool_reference" else None
        if isinstance(name, str) and name in deferred and name not in seen:
            seen.add(name)
            out.append(deferred[name])
    return out


def anthropic_to_messages(req: dict, think_unasked: bool = True) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, template tools, template kwargs).  `think_unasked`: a request
    without "thinking", an effort or a budget gets the template's default (it thinks), as through 0.1.31; False
    renders it without thinking (#278, the config's "anthropic_thinking": "on_request")."""
    declared = _tool_list(req.get("tools"), None)
    # #4663: a `defer_loading` tool stays out of the prompt's tool list until a tool_reference loads it
    deferred = {t["name"]: _anthropic_tool(t) for t in declared if t.get("defer_loading")}
    # #5952: the names the prompt already shows the model (its tool list); a tool_addition of one of them adds nothing.
    # An added name is shown with its one callable definition (_anthropic_callables: a deferred top-level tool's own,
    # else the first addition's), where the first addition of it stands.
    shown = {t["name"] for t in declared if t["name"] not in deferred}
    callable_defs = {}
    for t in _anthropic_callables(req):
        callable_defs.setdefault(t["name"], t)
    messages = []
    system = req.get("system")
    if system:
        messages.append({"role": "system",
                         "content": pin_billing_stamp(_text_of(_check_parts(system, "system", TEXT_PARTS)))})
    for i, m in enumerate(_object_list(req.get("messages"), "messages")):
        content = _check_parts(m.get("content"), f"messages[{i}].content", ANTHROPIC_BLOCKS)
        if isinstance(content, str):
            messages.append({"role": m["role"], "content": content})
            continue
        if m.get("role") == "user" and _has_image(content) and not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            messages.append({"role": "user", "content": _parts_of(content)})
            continue
        text, reasoning, calls, parts, added_tools = [], [], [], [], []
        for j, block in enumerate(content or []):
            if not isinstance(block, dict):       # a non-object block is skipped leniently, as _text_of / _check_parts
                continue                          # do on OpenAI; it used to raise AttributeError here (a generic 400)
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text", ""))
                parts.append(block)
            elif kind in IMAGE_PARTS:
                parts.append(block)
            elif kind == "thinking":
                thinking = block.get("thinking", "")
                if not isinstance(thinking, str):     # a non-string value crashed "".join(reasoning) below; name the
                    raise ValueError(f"messages[{i}].content[{j}].thinking must be a string")   # field, as text (#6098)
                reasoning.append(thinking)
            elif kind == "tool_addition":
                # #5952: the added tool's definition where the client added it, in the form a tool_reference loads
                # one (_tool_references): the prompt's start (its tool list) stays the same, and so does its cache
                d = _tool_addition(block)
                if d is None or m.get("role") != "system":
                    LOGGER.debug("messages[%d].content[%d]: tool_addition %s; left out of the prompt", i, j,
                                 "without a tool definition" if d is None else f"in a {m.get('role')} message")
                elif d["name"] not in shown:
                    shown.add(d["name"])
                    tdef = _anthropic_tool(callable_defs[d["name"]])
                    added_tools.append(tdef)
                    added = "<tools>\n" + json.dumps(tdef, ensure_ascii=False) + "\n</tools>"
                    text.append(added)
                    parts.append({"type": "text", "text": added})
            elif kind == "tool_use":
                calls.append({"function": {"name": block.get("name"),
                                           "arguments": tool_arguments(block.get("input"), declared_parameters(req.get("tools"), block.get("name")))},
                              "_call_id": block.get("id")})
            elif kind == "tool_result":
                # A tool's image (Claude Code's Read of a picture) reaches the encoder like a user's, as the OpenAI
                # path's tool messages already do; a text-only result is one string, as before.
                raw_content = block.get("content")
                refs = _collect_tool_references(raw_content, deferred)
                tmsg = {"role": "tool", "content": _parts_of(_check_parts(
                    _tool_references(raw_content, deferred),
                    f"messages[{i}].content[{j}].content", TEXT_PARTS + IMAGE_PARTS)),
                        "_call_id": block.get("tool_use_id")}
                if refs:
                    tmsg["added_tools"] = refs
                messages.append(tmsg)
        if text or calls or reasoning or parts:
            # an image sent beside tool results stays in this turn instead of being dropped
            out = {"role": m["role"], "content": _parts_of(parts) if _has_image(parts) else "".join(text)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            if added_tools:
                out["added_tools"] = added_tools
            messages.append(out)
    # A client may send results in the order its tools finished (Claude Code does for parallel calls)
    _order_chat_tool_results(messages)
    tools = [_anthropic_tool(t) for t in declared if t["name"] not in deferred] or None
    kwargs = {}
    # Anthropic: "thinking": {"type": "disabled"} or {"type": "enabled", "budget_tokens": N};
    # "output_config": {"effort": "low" | "medium" | "high"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    # 0.1.45: Anthropic's budget_tokens is a real budget, not only a level: the thinking is closed (wrap-up, </think>,
    # the answer) after that many tokens.  A reasoning_budget_tokens of the request's own wins.
    bt = thinking.get("budget_tokens") if isinstance(thinking, dict) and thinking.get("type") != "disabled" else None
    if isinstance(bt, int) and not isinstance(bt, bool) and bt > 0 and req.get("reasoning_budget_tokens") is None:
        req["reasoning_budget_tokens"] = bt
        if bt == CLIENT_DEFAULT_THINKING_BUDGET:
            req["strata_default_thinking_budget"] = True       # #7133: Claude Code's own default, not a number somebody chose (Service.reasoning_budget caps only this one)
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs.update(_OFF_KWARGS)
    elif effort:
        kwargs.update(effort_kwargs(effort))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    elif thinking is None and not req.get("reasoning_budget_tokens") and not think_unasked:
        # Opt-in (the config's "anthropic_thinking": "on_request"; the default thinks as 0.1.31 did, since a
        # client that never asks would otherwise lose the thinking on every turn).  Anthropic's thinking is
        # opt-in there. Claude Code's helper calls (a session title, a topic check) ask for none
        # and allow a few dozen tokens, which the model otherwise spent thinking and answered with no text at all.
        # A config's reasoning_effort still applies: Service.with_shared sets output_config before this runs.  A
        # request that gives its own reasoning_budget_tokens (#123) asks for thinking, so it thinks as before.
        kwargs.update(_OFF_KWARGS)
    kwargs.update(preserve_kwargs(req.get("chat_template_kwargs")))
    return _env_to_user(_late_system_to_user(messages)), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])
    # A parameter whose value the model spelled otherwise than the template writes it back (`True` for true, `1.50`,
    # `{"a":1}`, ...): its text as written.  See WrittenCalls.
    written: dict = field(default_factory=dict, repr=False, compare=False)


class WrittenCalls:
    """The text a model wrote for its tool calls' non-string values, kept by call id, so a call that comes back in the
    history is rendered as the model wrote it.

    The parser reads `<parameter=pin>\nTrue\n</parameter>` as the boolean true (#5979) and the client sends back
    `"pin": true`; the template renders `arg_value | tojson`, which is `true`.  The prompt then differs from what the
    slot holds at that token, and a hybrid model (Qwen4: its linear-attention state cannot be rolled back to a
    position) reads the whole conversation again.  The same happens to every non-string value json.dumps spells
    otherwise (`1.50`, `+4`, `{"a":1}`, a pretty-printed object, `None`, ...).  A client cannot help: the response
    carries only the parsed value.  So the server keeps the written text of such values, keyed by the id it gave the
    call, and when a call comes back with that id, the same name and the same arguments, the template gets the written
    text (a string, which an XML-form template writes as it is).  Anything else - another id, changed arguments, a
    client that already sends strings - renders as before.  Bounded (oldest dropped); STRATA_TOOL_ARGS_AS_WRITTEN=0
    turns it off."""

    MAX = 4096

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._calls: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _key(name, arguments) -> str | None:
        try:
            return json.dumps([name, arguments], sort_keys=True, ensure_ascii=False)
        except (TypeError, ValueError):
            return None

    def remember(self, call: "ToolCall") -> None:
        # kept when a value is spelled otherwise, or when there are two arguments or more: their written order
        # (the stream sends a call's strings first, so the client's JSON can have another order than the model's)
        if not self.enabled or not call.id or not (call.written or len(call.arguments or {}) > 1):
            return
        key = self._key(call.name, call.arguments)
        if key is None:
            return
        with self._lock:
            self._calls[call.id] = (key, dict(call.written), list(call.arguments))
            self._calls.move_to_end(call.id)
            while len(self._calls) > self.MAX:
                self._calls.popitem(last=False)

    def lookup(self, call_id, name, arguments) -> dict | None:
        """The written text of a history call's values, or None when this server did not write that exact call."""
        if not self.enabled or not isinstance(call_id, str) or not isinstance(arguments, dict):
            return None
        with self._lock:
            got = self._calls.get(call_id)
        if got is None or got[0] != self._key(name, arguments):
            return None
        return got[1] or None

    def lookup_call(self, call_id, name, arguments) -> tuple | None:
        """(written values, written order) of a history call, or None when this server did not write that exact call."""
        if not self.enabled or not isinstance(call_id, str) or not isinstance(arguments, dict):
            return None
        with self._lock:
            got = self._calls.get(call_id)
        if got is None or got[0] != self._key(name, arguments):
            return None
        return dict(got[1]), list(got[2])


WRITTEN_CALLS = WrittenCalls(os.environ.get("STRATA_TOOL_ARGS_AS_WRITTEN", "1") != "0")


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
FUNCTION_CALLS_START = "<function_calls>"     # #6022: Claude's dialect's wrapper around its `<invoke>` calls (recover)
FUNCTION_CALLS_END = "</function_calls>"


PARAM_END = "</parameter>"
FUNC_START = "<function="
FUNC_END = "</function>"
# #3441: the opener a model writes when it drifts by a token inside the envelope the template documents:
# `<=NAME>` (the word `function` dropped), `<function:NAME>`, `<function =NAME>`, or the bare `<NAME>`
_LOOSE_OPEN = re.compile(r"<\s*(?:function\s*[=:]\s*|=\s*)?([A-Za-z0-9_.\-]+)\s*>")
# A live Pi turn omitted only the opening angle bracket: `function=write>`.
# Recovery accepts it only immediately inside an explicit wrapper and only for
# a declared tool; the ordinary content path never scans for this spelling.
_MISSING_FUNC_OPEN = re.compile(r"function\s*=\s*([A-Za-z0-9_.\-]+)\s*>")
_PREFIX_LOOKBACK = 256     # how far before a new delta a prefixed name or a misspelt opener can start (see OutputParser._prefixed)
# #5409: `<function=tools actio>` / `<function=tools>`; the prefixes are the ones of #4751
_PREFIX_SPACED = re.compile(r"(<function=\s*(?:tools|functions|default_api)[ \t]+)([^<>\s]+)\s*>")
_PREFIX_PART = re.compile(r"<function=\s*(?:tools|functions|default_api)[ \t]+[^<>\s]{0,80}\s*$")
_PREFIX_BARE = re.compile(r"(<tool_call>\s*)<function=\s*(tools|functions|default_api)\s*>(.*?)</function>", re.S)
_PREFIX_BARE_OPEN = re.compile(r"<tool_call>\s*<function=\s*(tools|functions|default_api)\s*>(?!.*</function>)", re.S)
# #5276: `<toolcall>` / `<tool-call>` as the opener (then whitespace, `<function=NAME>`), and such an opener still arriving
_MISSPELT_OPEN = re.compile(r"<tool-?call>(\s*)<function=(\s*[^<>\s]+\s*)>")
_MISSPELT_PART = re.compile(r"<tool-?call>\s*<function=[^<>]{0,80}$|<tool-?call>\s*(?:<(?:f(?:u(?:n(?:c(?:t(?:i(?:o(?:n)?)?)?)?)?)?)?)?)?$")
# #5969 (recover): Claude's `<invoke name="NAME"><parameter name="K">V</parameter></invoke>` dialect inside the wrapper
_INVOKE_OPEN = re.compile(r'<invoke\s+name="([^"<>\n]+)"\s*>')
_INVOKE_PART = re.compile(r'<(?:i(?:n(?:v(?:o(?:k(?:e(?:\s+(?:n(?:a(?:m(?:e(?:=(?:"[^"<>\n]*"?)?)?)?)?)?)?)?)?)?)?)?)?)?\s*$')
_INVOKE_PARAM = re.compile(r'((?:<invoke\s+name="[^"<>\n]+"\s*>|</parameter>)\s*)<parameter\s+name="([^"<>\n]+)"\s*>')
# the call's end: `</invoke>` right after a value's `</parameter>` or the opener (a value may hold the words)
_INVOKE_END = re.compile(r'(?:</parameter>|<invoke\s+name="[^"<>\n]+"\s*>)\s*</invoke>')


def invoke_to_template(raw: str) -> str:
    """#5969: an `<invoke ...>` call body (up to its `</invoke>`) in the template's form: `<function=T>`,
    `<parameter=K>`, `</function>`; the tags are rewritten only where the call's structure has them."""
    m = _INVOKE_OPEN.match(raw.lstrip())
    body = raw.lstrip()
    body = _INVOKE_PARAM.sub(lambda p: p.group(1) + PARAM_START + p.group(2) + ">", body)
    body = _INVOKE_PARAM.sub(lambda p: p.group(1) + PARAM_START + p.group(2) + ">", body)   # (overlapping neighbours)
    body = FUNC_START + m.group(1) + ">" + body[m.end():]
    return body[:len(body) - len("</invoke>")] + FUNC_END if body.endswith("</invoke>") else body


_LOOSE_PART = re.compile(r"<\s*(?:function[ \t]*[=:]?\s*|=\s*)?[A-Za-z0-9_.\-]*\s*$")


# a quoted call's opener in a value: `<function=NAME>` and its first parameter or close; a bare FUNC_START is text
_QUOTED_OPEN = re.compile(r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)")


#: #4701: how much text after a closing sequence is looked at before the value is taken as ended there (a call followed by a long sentence)
CLOSE_LOOKAHEAD_CHARS = 1500


def _close_verdict(after: str, final: bool) -> str:
    """`after` starts with `</function>` and/or `</tool_call>` right after a `</parameter>`.  A file that documents the call format has those
    three tags on lines of its own inside a value (#4701), so the sequence only ends the value when what follows is the end of the turn, another
    call, or prose with no closing tag after it.  "end": the value ends here; "continue": it goes on to the next `</parameter>`; "hold": not
    decidable yet (streaming): wait for more text.  Bounded: the end of the turn (`final`), a new `<tool_call>`, or CLOSE_LOOKAHEAD_CHARS of
    text decide, so a call is never held longer than that."""
    m = re.match(r"(?:</function>)?\s*</tool_call>", after)
    if not m:
        tail = after[len(FUNC_END):].lstrip() if after.startswith(FUNC_END) else after
        if not final and CALL_END.startswith(tail):
            return "hold"                                  # #5040: `</tool_call>` is still arriving: a streamed view must not end the value yet
        if not after.startswith(FUNC_END) or tail.startswith((CALL_START, FUNC_START)):
            return "end"                                   # the call is cut, or the next call follows without this one's `</tool_call>`
        if not final and (CALL_START.startswith(tail) or FUNC_START.startswith(tail)):
            return "hold"                                  # that next opener is still arriving
        # A file in a value (an XML file, a test of a parser) can have `</parameter>` and then `</function>` on the next line, and then
        # its own next element: the wrapped call goes on, so the sequence is part of the value when closing tags follow later (#4701's rule)
        if PARAM_END in tail or FUNC_END in tail or CALL_END in tail:
            return "continue"
        if final or len(tail) > CLOSE_LOOKAHEAD_CHARS:
            return "end"                                   # the call is cut, or its `</tool_call>` was left out before prose: as before
        return "hold"
    rest = after[m.end():].lstrip()
    if not rest:
        return "end" if final else "hold"                  # the usual call: the turn ends right after it
    if rest.startswith(CALL_START):
        return "end"
    if not final and CALL_START.startswith(rest):
        return "hold"                                      # `<tool_c` of a second call is arriving
    if CALL_START in rest:
        return "end"                                       # prose, then another call: this one is complete
    if PARAM_END in rest or CALL_END in rest or FUNC_END in rest:
        return "continue"                                  # prose, then closing tags again: the text was part of the value
    if final or len(rest) > CLOSE_LOOKAHEAD_CHARS:
        return "end"
    return "hold"



_LOOSE_OPENER = re.compile(r"<parameter=([^<>\n]*)>[ \t]*(\r?\n)?")
_LINE_CLOSER = re.compile(r"^</(?:function|tool_call)>", re.M)


def loose_end(text: str, final: bool, names) -> tuple[str, int] | None:
    """#10203 (recover): where the value at the start of `text` ends when the model wrote no `</parameter>` for it (Hy4-Flash writes
    `<parameter=a>` + value, `<parameter=b>` + value, `</tool_call>` and no closer at all).  Only text before the first `</parameter>` of
    `text` (_first_close) is looked at, and a candidate stands only when what follows it is the no-closer shape: a file that documents the call format has
    the same lines inside a value, but its pair is closed (`</parameter>`) before anything else follows.  The value ends at
      - the start of a line that is the opener of a declared parameter not set yet (`names`) and ends its line (`<parameter=newString>` + line break;
        `<parameter=limit>25</parameter>` inside a value is a quoted pair), provided the next thing after that opener is another such opener or the
        call's end - not a `</parameter>`; or
      - a `</function>` / `</tool_call>` that starts a line and ends the call: nothing, another call, or the end of the turn after it (_close_verdict).
    -> ("end", position); ("hold", position) while the text from there may still become an end (streaming: a partial opener, an opener whose
    follower has not arrived, a closing tag awaiting its own); None for neither.  The earliest candidate decides; at the end of the turn (`final`)
    an opener with nothing after it counts as the end."""
    f1 = _first_close(text)
    limit = len(text) if f1 < 0 else f1
    names = set(names or ())

    def closing(start: int):
        for c in (_LINE_CLOSER.finditer(text, start, limit) if FUNC_END in text or CALL_END in text else ()):
            verdict = _close_verdict(text[c.start():] if final else text[c.start():c.start() + CLOSE_LOOKAHEAD_CHARS], final)
            if verdict == "end" and not final and not re.match(r"</function>\s*<function=", text[c.start():c.start() + 64]):
                verdict = "hold"        # a streamed call is ended by its closing tags only when the turn is over (or its next function follows): a quoted format may go on
            if verdict != "continue":
                return ("end" if verdict == "end" else "hold", c.start())
        return None

    def openers(start: int, allowed: set):
        """the line-start openers at or after `start` and before `limit` -> (match, name, complete: its line ends)"""
        for m in (_LOOSE_OPENER.finditer(text, start, limit) if PARAM_START in text else ()):
            if m.start() and text[m.start() - 1] != "\n":
                continue
            name = param_name(m.group(1), allowed)
            if name in allowed:
                yield m, name, bool(m.group(2))

    found = None
    for m, name, complete in openers(0, names):
        if not complete:
            if m.end() == len(text) and not final:
                found = ("hold", m.start())            # its line break has not arrived
                break
            continue
        if any(c for _, _, c in openers(m.end(), names - {name})):
            found = ("end", m.start())                   # another opener of the no-closer shape follows
        else:
            after = closing(m.end())
            if after is not None:
                found = (after[0], m.start())            # "end", or "hold" while the closing tag's follower has not arrived
            elif f1 < 0:
                found = ("end" if final else "hold", m.start())      # nothing has followed it so far
            # else a `</parameter>` came first: it closes this opener's pair, a quotation in the value, and so does every opener after it
        break
    first = closing(0)
    if first is not None and (found is None or first[1] < found[1]):
        return first
    if found:
        return found
    if not final:
        tail_at = text.rfind("\n") + 1
        if tail_at < limit and loose_tail(text[tail_at:], names):
            return ("hold", tail_at)
    return None


def loose_tail(tail: str, names) -> bool:
    """#10203: `tail`, the last line of a value that is still arriving, may become the opener of a declared parameter or a closing tag of the call."""
    return tail.startswith("<") and (
        PARAM_START.startswith(tail) or FUNC_END.startswith(tail) or CALL_END.startswith(tail)
        or (tail.startswith(PARAM_START) and ">" not in tail and "<" not in tail[1:]
            and any(n.startswith(tail[len(PARAM_START):].strip()) for n in names or ())))


def param_end(text: str, final: bool = False, name: str | None = None, hold: bool = True,
              allow_reopen: bool = False, names=None, closer: str | None = None) -> int:
    """Where a parameter value in `text` ends (param_end_strict's rule).  #10203 (recover: `names` is a set): a value the model wrote without
    its `</parameter>` ends where loose_end says, when that is before the strict answer's closer; -2 while the text may still become that."""
    at = param_end_strict(text, final, name, hold, allow_reopen, names, closer)
    if names is None or closer is not None or not hold:
        return at
    loose = loose_end(text, final, names)
    if loose is None or 0 <= at < loose[1]:      # (the strict answer comes first only at an element the value holds)
        return at
    return loose[1] if loose[0] == "end" else -2


def param_end_strict(text: str, final: bool = False, name: str | None = None, hold: bool = True,
                     allow_reopen: bool = False, names=None, closer: str | None = None, *, held_ok: bool = True) -> int:
    """Where a parameter value in `text` ends: the first PARAM_END followed (after whitespace) by the next
    PARAM_START or FUNC_END, or by the wrapper's CALL_END when the call's `</function>` was left out (#4427) - the
    same text inside a value (a file that documents the call format, #210) is
    part of the value.  #4078: a close inside a call the value itself quotes (more _QUOTED_OPEN than FUNC_END before
    it), or one followed by the same string parameter `name` again, is part of the value too.  `text` starts at the value.
    #6032 R4: `closer` (`</NAME>` of a value opened as the element `<NAME>`) ends it too, under the same follower rule;
    close_len() says which closer stands at the answer.
    -1: none yet; -2: a candidate whose follower has not arrived (streaming; `final` accepts it)."""
    def nxt(start):
        a = text.find(PARAM_END, start)
        b = text.find(closer, start) if closer else -1
        return a if b < 0 or 0 <= a < b else b
    at, held = nxt(0), -1
    if at < 0:
        return -1
    # where the quoted openers and FUNC_END are, found once: counting them again before every close was quadratic
    opens = [m.start() for m in _QUOTED_OPEN.finditer(text)]
    closes = [m.start() for m in re.finditer(FUNC_END, text)] if opens else []
    elements = _element_closes(text)
    while at >= 0:
        if bisect.bisect_left(opens, at) <= bisect.bisect_left(closes, at):
            if hold and text.startswith(PARAM_END, at) and _nested_close(text, at):
                # #5756: this `</parameter>` closes a `<parameter=X>` the value itself holds (a file that documents the format) on the same
                # line, so it is value text.  The model often skips the value's own closer after such a pair: then the call's end (or the
                # next declared parameter) follows the nested closer, and the value ends AFTER it (close_len is 0 there).
                skip_to = at + len(PARAM_END)
                nafter = text[skip_to:].lstrip()
                if nafter.startswith((FUNC_END, CALL_END)):
                    verdict = _close_verdict(nafter, final)
                    if verdict == "end":
                        return skip_to
                    if verdict == "hold":
                        return -2
                elif nafter.startswith(PARAM_START):
                    gt = nafter.find(">")
                    if gt < 0:
                        return skip_to if final else -2
                    if not names or param_name(nafter[len(PARAM_START):gt]) in names:
                        return skip_to
                elif not final and (not nafter or FUNC_END.startswith(nafter) or CALL_END.startswith(nafter) or PARAM_START.startswith(nafter)):
                    return -2                                   # what follows has not arrived
                at = nxt(at + 1)
                continue
            after = text[at + close_len(text, at, closer):].lstrip()
            if after.startswith(PARAM_START):
                gt = after.find(">")
                if gt < 0:
                    return at if final else -2
                if not allow_reopen or name is None or after[len(PARAM_START):gt].strip() != name:
                    return at
            elif after.startswith((FUNC_END, CALL_END)):          # #4427: the model left out its `</function>`
                verdict = _close_verdict(after, final) if hold else "end"      # hold=False: a call inside the reasoning keeps its old rule
                if verdict == "end":
                    return at
                if verdict == "hold":
                    return -2
            elif names and (opener := opener_at(after, names, final)) is not None:
                return -2 if opener == "pending" else at     # #6032 R2: `<NAME>` / `</NAME>` of a declared parameter not set yet
            elif after.startswith(FOLLOWERS) or _follower_form(after) or (names is not None and _stub_follows(after)):
                # #6032 R1: the damaged followers; R5 (recover): the model's empty stub, or a repeated closer
                if at not in elements or not _ELEMENT_NEXT.match(after):
                    return at
                if not final and PARAM_START.startswith(after[re.match(r"<[^<>]*(?:>\s*)?", after).end():]):
                    return -2        # the call's next `<parameter=` may still follow this tag
                later = re.search(r"</parameter>|<parameter name=|<tool_call>", after)
                if later and later[0] == CALL_START:
                    return at        # no other close before the next call: the value ends here
                if held < 0 and not later:
                    held = at
            elif not after or PARAM_START.startswith(after) or FUNC_END.startswith(after) or CALL_END.startswith(after) \
                    or any(t.startswith(after) for t in FOLLOWERS) or _follower_form(after) is None \
                    or (names is not None and _stub_follows(after) is None):
                return at if final else -2
        elif held_ok and held < 0 and text.startswith(PARAM_END, at) and _ends_call(text[at + len(PARAM_END):], final):
            held = at        # an unclosed quote would keep the call open for ever; a later close above still wins
        at = nxt(at + 1)
    return -1 if held < 0 else held if final else -2


def _ends_call(text: str, final: bool) -> bool:
    """#4078: whether `text`, what follows a value's PARAM_END, is only the rest of the call - parameters, FUNC_END,
    CALL_END and nothing after them but the next call; before `final` (the output may still go on) a start of that
    counts too."""
    pos = 0
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith(PARAM_START):
            gt = text.find(">", pos)
            if gt < 0:
                return not final
            end = param_end_strict(text[gt + 1:], final, text[pos:gt].split("=", 1)[1].strip(), held_ok=False)
            if end < 0:
                return not final
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            s = s[len(FUNC_END):].lstrip()
            if s.startswith(CALL_END):
                s = s[len(CALL_END):].lstrip()
            elif not final and CALL_END.startswith(s):
                return True
            return (not s or s.startswith((CALL_START, FUNC_START))
                    or not final and (CALL_START.startswith(s) or FUNC_START.startswith(s)))
        else:
            return not final and (not s or PARAM_START.startswith(s) or FUNC_END.startswith(s))


def _nested_close(text: str, at: int) -> bool:
    """#5756: the `</parameter>` at `at` closes a `<parameter=` opener inside the value that is still open, on the same line (`<parameter=limit>25</parameter>`).
    The value's own closer comes after a line break, so a closer on the opener's own line is the nested pair's."""
    opens = [m.start() for m in re.finditer(re.escape(PARAM_START), text[:at])]
    if len(opens) <= text.count(PARAM_END, 0, at):
        return False
    return "\n" not in text[opens[-1]:at]


_ELEMENT_TAG = re.compile(r"<(?:/parameter>|parameter[\s>=](?![^<>]*/>))")      # (`<parameter .../>` opens nothing)
# what can follow an element in a value: a tag (not a stray `<`, `</<` or `<=NAME>`), but not one before the call's next `<parameter=`
_ELEMENT_NEXT = re.compile(r"</parameter>|(?!<[^<>]*>\s*<parameter=)</?\w")


def _element_closes(text: str) -> dict[int, int]:
    """Where a `</parameter>` closes a `<parameter ...>` element the value itself holds (an XML file, a quoted call): its opener is on
    the same line, or is the first text or follows a tag on its own line.  An opener further into a sentence is only a mention."""
    opens, found = [], {}
    for m in _ELEMENT_TAG.finditer(text):
        if m[0] != PARAM_END:
            opens.append(m.start())
        elif opens:
            start = opens.pop()
            before = text[text.rfind("\n", 0, start) + 1:start].rstrip()
            if "\n" not in text[start:m.start()] or not before or before.endswith(">"):
                found[m.start()] = start
    return found


def _first_close(text: str) -> int:
    """Where the first `</parameter>` is that closes no XML element of the value (a `<parameter=X>` pair is not one here); -1: nowhere."""
    if PARAM_END not in text:
        return -1
    elements = _element_closes(text)
    return next((at for at in (m.start() for m in re.finditer(PARAM_END, text))
                 if at not in elements or text.startswith(PARAM_START, elements[at])), -1)


def close_len(text: str, at: int, closer: str | None = None) -> int:
    """#6032 R4: the length of the value closer param_end found at `at`: `</parameter>`, or the element's `</NAME>`.  0 where no closer stands (#5756:
    the value ended after a nested pair whose own closer the model left out)."""
    if text.startswith(PARAM_END, at):
        return len(PARAM_END)
    if closer and text.startswith(closer, at):
        return len(closer)
    return 0


# #6032 R1: what else ends a value after its `</parameter>` (Gyro / Coder-L recordings): the Anthropic XML form's
# `</invoke>` and `<parameter name=` written in place of the call format's own tags, and a garbled `</<`
FOLLOWERS = ("</<", "</invoke>", "<parameter name=")
_DAMAGED_OPENER = re.compile(r"<=[^<>\s]+>")          # `<=NAME>`: a damaged parameter opener
_STRAY_CLOSER = re.compile(r"</(?!parameter>|function>|tool_call>)[^<>\s=/]+>\s*")


def _follower_form(after: str):
    """#6032 R1: `after` (what follows a `</parameter>`, no leading whitespace) starts with a damaged opener `<=NAME>`,
    or with a stray closer `</NAME>` standing where `</function>` belongs (then `</tool_call>`): True; None while it
    may still become one (streaming); False otherwise (a tag of the value itself: the value goes on)."""
    if _DAMAGED_OPENER.match(after):
        return True
    if re.fullmatch(r"<=[^<>\s]*", after):
        return None
    m = _STRAY_CLOSER.match(after)
    if m:
        rest = after[m.end():]
        if rest.startswith(CALL_END):
            return True
        return None if not rest or CALL_END.startswith(rest) else False
    return None if re.fullmatch(r"</(?!parameter>|function>|tool_call>)[^<>\s=/]*", after) else False


# #6032 R5: the model's empty stub after a value (Gyro / Coder-L recordings): a lone `<` or `</` line, a line of one tag
# (`</head_after>`), either closed by a `</parameter>` or followed by the next opener; and a closer written again
_STUB = re.compile(r"(?:</?[ \t]*\n|<[/=]?[^<>\s=/]+>[ \t]*\n)\s*")
_STUB_NEXT = (PARAM_END, "<parameter=", "</function>", "</tool_call>") + ("</<", "</invoke>", "<parameter name=")


def _stub_follows(after: str):
    """#6032 R5: `after` (what follows a value's `</parameter>`, no leading whitespace) is a closer written again, or
    an empty stub line followed by a closer or an opener: True; None while it may still become one; False otherwise."""
    if after.startswith(PARAM_END):
        return True
    m = _STUB.match(after)
    if m:
        rest = after[m.end():]
        if rest.startswith(_STUB_NEXT):
            return True
        return None if not rest or any(t.startswith(rest) for t in _STUB_NEXT) else False
    return None if re.fullmatch(r"</?[ \t]*|<[/=]?[^<>\s=/]*>?[ \t]*", after) else False


NOT_PARAMS = ("function", "think", "parameter")


def param_name(opener: str, declared=None) -> str | None:
    """#6032 R1: the parameter a `<parameter=` opener names (`opener`: what follows `=` up to the `>` found): the name
    cut at its first whitespace, `<` or `>` (the model ran a closer or `</think>` into it, or put a space before the
    `>`); None - the value is read and dropped - when that leaves nothing, a placeholder (null / none) or one of the
    call format's own tag names."""
    name = re.split(r"[\s<>]", opener.lstrip(), maxsplit=1)[0]
    if declared and name in declared:        # #6461: a tool may declare a parameter called `function` (Playwright's browser_evaluate)
        return name
    if not name or name in NOT_PARAMS or name.lower() in ("null", "none"):
        return None
    return name


ARGS_START = "<arguments>"


def json_args(s: str, props=None, notes: list | None = None):
    """#6032 R3 (recover): `s` starts with `<arguments>` + a JSON object (Gyro / Coder-L wrote the call's arguments so,
    instead of `<parameter=` tags), closed by `</arguments>`, by the stray `</parameter>` the model wrote, or by
    nothing.  -> (arguments, length read) with each string value of a declared non-string parameter read by its type
    (coerce_value); None while the object is not whole (a call cut inside it is never run with partial strings)."""
    t = s[len(ARGS_START):]
    body = t.lstrip()
    try:
        obj, end = json.JSONDecoder().raw_decode(body)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    tail = re.match(r"\s*(?:</arguments>|" + re.escape(PARAM_END) + r")?", body[end:])
    args = {}
    for k, v in obj.items():
        declared = declared_type((props or {}).get(k))
        if isinstance(v, str) and declared is not None and not _declares(declared, "string"):
            v = coerce_value(v, declared, notes)
            if v is _SKIP:
                continue
        args[k] = v
    return args, len(ARGS_START) + len(t) - len(body) + end + tail.end()


_COLON_OPENER = re.compile(r"<parameter=([^<>\s:=]+):[ \t]*([^\n<>]*)\n")
_BARE_OPENER = re.compile(r"<(?:/|=)?([^<>\s=/]+)>")
# #5969: the Anthropic XML form's parameter opener written inside the call format's `<function=NAME>` (a declared parameter)
_NAMED_OPENER = re.compile(r'<parameter\s+name\s*=\s*"?([^"<>\s]+)"?\s*>')


def opener_at(s: str, names=None, final: bool = False):
    """#6032 R2: the parameter opener `s` starts with (no leading whitespace), at a point where one may begin (after
    the function opener or a value's `</parameter>`).  -> (name, length, inline value): name None = read and dropped;
    inline value: the colon form's own value, the rest None.  "pending": it may still become one (streaming; `final`
    decides); None: no opener here.
      `<parameter=NAME>`: the call format's own (the name as param_name reads it);
      `<parameter=NAME: value` + line break (no `>` on the line): NAME with that value, quotes around it dropped,
          then its `</parameter>` (Gyro / Coder-L, recorded);
      `<NAME>`, `</NAME>`, `<=NAME>`: an opener of NAME when NAME is in `names` (the call's declared parameters not
          set yet); any other such tag is no opener (a tag of the text, or one R1 drops)."""
    if s.startswith(PARAM_START):
        line = s.split("\n", 1)[0]
        gt = line.find(">")
        if gt >= 0:
            return param_name(s[len(PARAM_START):gt], names), gt + 1, None
        m = _COLON_OPENER.match(s)
        if m:
            value = m.group(2).strip()
            if value.startswith('"'):
                value = value[1:]
                value = value[:-1] if value.endswith('"') else value
            tail = re.match(r"\s*" + re.escape(PARAM_END), s[m.end():])
            if tail is None and not final and PARAM_END.startswith(s[m.end():].lstrip()):
                return "pending"
            return param_name(m.group(1), names), m.end() + (tail.end() if tail else 0), value
        if "\n" not in s:
            # the `>` still arriving, or a long name: held, except that the call's own scan reads it as before when
            # the line ends (a `<parameter=` line with neither `>` nor a colon form is no opener)
            if s.find(">") < 0 and not final:
                return "pending"
            gt = s.find(">")
            return (param_name(s[len(PARAM_START):gt], names), gt + 1, None) if gt >= 0 else None
        return None, len(line), None        # #6032 R5: an opener cut before its `>` (its line ends first): dropped
    if names:
        m = _NAMED_OPENER.match(s)
        if m:                                # #5969: `<parameter name="NAME">` inside a `<function=` call
            return (m.group(1), m.end(), None) if m.group(1) in names else None
        if not final and any(f'<parameter name="{n}">'.startswith(s) or f"<parameter name={n}>".startswith(s)
                             for n in names):
            return "pending"
        m = _BARE_OPENER.match(s)
        if m:
            return (m.group(1), m.end(), None) if m.group(1) in names else None
        if not final and re.fullmatch(r"<[/=]?[^<>\s=/]*", s) and any(
                n.startswith(s.lstrip("</=")) for n in names):
            return "pending"
    return None


def call_end(text: str, final: bool = False, hold: bool = True, names=None) -> int:
    """Where a tool call's body ends (#210): the `</tool_call>` after the call's own `</function>`, found by walking
    its parameters with param_end, so a value may contain either tag.  -1: not complete yet.  A body that is not in
    the call format ends at the first `</tool_call>`, as before.  #6032 R4 (recover): `names` - the declared
    parameters of the call's tool - lets the walk step over damaged openers and elements as parse_tool_call reads them."""
    seen = set()
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith("<function="):
        return text.find(CALL_END) if not "<function=".startswith(s) else -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        # #6032 R2-R5 (recover, the tool's names known): every opener as parse_tool_call reads it - a damaged one, an
        # element, the colon form, one cut before its `>` - so the walk never runs one call's end into the next call
        got = opener_at(s, set(names) - seen, final) if names and not s.startswith(FUNC_END) else None
        if got == "pending":
            return -1
        if got is not None and got[2] is not None:            # the colon form: its value and closer are read
            seen.add(got[0])
            pos += got[1]
        elif s.startswith("<parameter=") and got is None:
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            pname = param_name(text[pos:gt].split("=", 1)[1], names)
            end = param_end(text[gt + 1:], final, pname, hold, allow_reopen=True,
                            names=(set(names) - seen - {pname}) if names else None)
            if end < 0:
                return -1
            seen.add(pname)
            pos = gt + 1 + end + close_len(text[gt + 1:], end)
        elif got is not None:                                 # #6032 R2 / R4 / R5: any opener, an element too
            pname, length, _ = got
            closer = "</%s>" % pname if pname and s.startswith("<%s>" % pname) else None
            end = param_end(text[pos + length:], final, pname, hold, allow_reopen=True,
                            names=set(names) - seen - {pname}, closer=closer)
            if end < 0:
                return -1
            seen.add(pname)
            pos = pos + length + end + close_len(text[pos + length:], end, closer)
        elif s.startswith(FUNC_END):
            rest = text[pos + len(FUNC_END):]
            s = rest.lstrip()
            if s.startswith(CALL_END):
                return pos + len(FUNC_END) + len(rest) - len(s)
            return -1 if CALL_END.startswith(s) else text.find(CALL_END, pos)
        elif not s or "<parameter=".startswith(s) or FUNC_END.startswith(s):
            return -1
        else:
            return text.find(CALL_END, pos)


def tool_choice_of(tool_choice) -> tuple[str, str | None]:
    """A client's `tool_choice` in either API's shape -> ("auto" | "none" | "required" | "named", name).  OpenAI:
    "auto" / "none" / "required", {"type": "function", "function": {"name": N}} or the flat {"type": "function",
    "name": N}; Anthropic: {"type": "auto" | "any" | "none"} and {"type": "tool", "name": N}.  A value it does not
    know is ("unknown", None)."""
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        return (tool_choice, None) if tool_choice in ("auto", "none", "required") else ("unknown", None)
    if isinstance(tool_choice, dict):
        kind = tool_choice.get("type")
        if kind in ("auto", "none"):
            return kind, None
        if kind in ("any", "required"):
            return "required", None
        if kind in ("function", "tool"):
            fn = tool_choice.get("function")
            name = (fn.get("name") if isinstance(fn, dict) else None) or tool_choice.get("name")
            if isinstance(name, str) and name:
                return "named", name
    return "unknown", None


def forced_call(tool_choice, tools: list[dict] | None, callable_tools: list[dict] | None = None) -> str | None:
    """`tool_choice` -> the text that opens the call the reply must make, or None (the model decides).
    There is no grammar here: the server writes this opening itself, so the model can only go on with a call.
    "required" / Anthropic "any": any of the tools; a named function: that one.  A value it cannot honour (an
    unknown shape, a name that is not one of the tools, "required" with no tools) is logged and acts as "auto",
    not a 400: a client's odd choice must not stop its request.  "none" is handled by the caller (no tools).
    `callable_tools` (Anthropic: the tools added in the conversation and the deferred ones as well, #5952): a name
    among them may be named too; "required" still picks from the prompt's own list."""
    kind, name = tool_choice_of(tool_choice)
    def declared(t):
        if not isinstance(t, dict):
            return None
        fn = t.get("function")
        return (fn.get("name") if isinstance(fn, dict) else None) or t.get("name")
    names = {n for t in tools or [] if (n := declared(t))}
    if kind == "named" and name not in names and any(declared(t) == name for t in callable_tools or []):
        return CALL_START + f"\n<function={name}>\n"
    if kind in ("auto", "none"):
        return None
    if kind == "required" and len(names) == 1:     # one tool to call: name it, the model cannot invent another
        kind, name = "named", next(iter(names))
    if kind == "required" and names:               # the model writes "<function=NAME>": from a written "<function=", Qwen3.8 went on with names no tool has
        return CALL_START + "\n"
    if kind == "named" and name in names:
        return CALL_START + f"\n<function={name}>\n"
    print(f"[strata] tool_choice {json.dumps(tool_choice)[:200]} is not supported here (or names no tool of the "
          "request): the model decides, as with \"auto\"", flush=True)
    return None


PARAM_START = "<parameter="


def function_end(text: str, names=None, final: bool = False) -> int:
    """Where a `<function=NAME>...</function>` at the start of `text` ends (just past `</function>`), walking its
    parameters with param_end like call_end does; -1: not complete (or not in the call format).  #10203 (recover): `names`, the declared
    parameters of the call's tool, lets a value the model wrote without its `</parameter>` end where loose_end says."""
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith(FUNC_START):
        return -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    seen = set()
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith(PARAM_START):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            pname = param_name(text[pos:gt].split("=", 1)[1])
            end = param_end(text[gt + 1:], final, name=pname, hold=False, allow_reopen=True)   # a bare or unwrapped call: the old rule
            if end < 0 and names is not None:
                lo = loose_end(text[gt + 1:], final, set(names) - seen - {pname})
                if lo is not None and lo[0] == "end":
                    seen.add(pname)
                    pos = gt + 1 + lo[1]
                    continue
            if end < 0:
                return -1
            seen.add(pname)
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            return pos + len(FUNC_END)
        else:
            return -1


_JSON_FENCE = re.compile(r"```[ \t]*(?:json)?[ \t]*\r?\n\s*", re.I)


def json_tool_call(body: str, schemas: dict) -> ToolCall | None:
    """`{"name": N, "arguments": {...}}` (or "parameters", or the arguments as a JSON string) of a declared tool -> its
    call; anything else -> None.  #2037: the object may sit in a Markdown fence (```json ... ```)."""
    body = body.strip()
    m = _JSON_FENCE.match(body)
    if m:
        body = body[m.end():].rstrip()
        body = body[:-3] if body.endswith("```") else body
    try:
        obj = json.loads(body)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or obj["name"] not in schemas:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if args is None:
        args = {}
    return ToolCall(name=obj["name"], arguments=args) if isinstance(args, dict) else None


def _finite(text: str) -> float:
    n = float(text)
    if not math.isfinite(n):
        raise ValueError("not a JSON number")
    return n


def strict_json(text: str):
    """json.loads, but ValueError for NaN, Infinity and 1e999 at any depth: written back they are not JSON (#11144)."""
    return json.loads(text, parse_float=_finite, parse_constant=_finite)


LENIENT_MAX = 1 << 20           # the longest value lenient_json will try (it is a python loop)


class _Lenient:
    """A JSON reader for the slips a model makes inside an array or object argument (#4427): a trailing or doubled comma,
    single quotes and Python's True/False/None, a bare string between two members of an object (`"status": "pending",
    "in_progress", "pending": false`), brackets left open at the end, extra closers at the end.  It is only asked about
    text json.loads has refused.  It never guesses at a value: a string cut short, an unknown word, a missing colon
    after a key, anything else raises ValueError."""

    _WORDS = {"true": True, "false": False, "null": None, "True": True, "False": False, "None": None}
    _ESC = {'"': '"', "'": "'", "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
    _TOKEN = re.compile(r"[^\s,\]}:]+")

    def __init__(self, text: str):
        self.s, self.i = text, 0
        self.cut_ok = False        # cut_arguments: a string the text ends inside is returned as far as it goes (and `cut` says so)
        self.cut = False

    def peek(self) -> str:
        s, n = self.s, len(self.s)
        while self.i < n and s[self.i] in " \t\r\n":
            self.i += 1
        return s[self.i:self.i + 1]

    def string(self) -> str:
        s, q = self.s, self.s[self.i]
        self.i += 1
        out = []
        while self.i < len(s):
            c = s[self.i]
            if c == q:
                self.i += 1
                return "".join(out)
            if c == "\\":
                self.i += 1
                e = s[self.i:self.i + 1]
                if self.cut_ok and (not e or (e == "u" and len(s) - self.i - 1 < 4 and re.fullmatch(r"[0-9a-fA-F]*", s[self.i + 1:]))):
                    self.i = len(s)                 # cut inside an escape: the half escape is not text
                    self.cut = True
                    return "".join(out)
                if e == "u" and re.fullmatch(r"[0-9a-fA-F]{4}", s[self.i + 1:self.i + 5]):
                    out.append(chr(int(s[self.i + 1:self.i + 5], 16)))
                    self.i += 5
                    continue
                if e not in self._ESC:
                    raise ValueError("bad escape")
                out.append(self._ESC[e])
            else:
                out.append(c)
            self.i += 1
        if self.cut_ok:
            self.cut = True
            return "".join(out)
        raise ValueError("string not closed")

    def value(self, depth: int = 0):
        if depth > 64:
            raise ValueError("too deep")
        c = self.peek()
        if c == "{":
            return self.obj(depth + 1)
        if c == "[":
            return self.arr(depth + 1)
        if c in ('"', "'"):
            return self.string()
        m = self._TOKEN.match(self.s, self.i)
        if not m:
            raise ValueError("no value")
        self.i = m.end()
        if m.group() in self._WORDS:
            return self._WORDS[m.group()]
        return (json.loads if self.cut_ok else strict_json)(m.group())            # a number, or ValueError

    def obj(self, depth: int):
        self.i += 1
        out: dict = {}
        while True:
            c = self.peek()
            if not c or c == "}":               # (no closer: the brackets were left open at the end)
                self.i += 1
                return out
            if c == ",":
                self.i += 1
                continue
            if c not in ('"', "'"):
                raise ValueError("object member")
            key = self.string()
            if self.peek() == ":":
                self.i += 1
                out[key] = self.value(depth)
            elif self.peek() not in (",", "}", ""):     # a bare string where a member belongs is dropped
                raise ValueError("object member")

    def arr(self, depth: int):
        self.i += 1
        out: list = []
        while True:
            c = self.peek()
            if not c or c == "]":
                self.i += 1
                return out
            if c == ",":
                self.i += 1
                continue
            out.append(self.value(depth))
            if self.peek() not in (",", "]", ""):
                raise ValueError("array element")


def lenient_json(text: str):
    """The JSON array or object `text` was meant to be, read past the slips of _Lenient; ValueError for anything else
    (and for text that is not an array or object).  Valid JSON is not its business: callers try json.loads first."""
    t = text.strip()
    m = _JSON_FENCE.match(t)
    if m:
        t = t[m.end():].rstrip()
        t = t[:-3].rstrip() if t.endswith("```") else t
    if not t.startswith(("[", "{")) or len(t) > LENIENT_MAX:
        raise ValueError("not an array or object")
    r = _Lenient(t)
    v = r.value()
    if t[r.i:].strip("]}) \t\r\n"):
        raise ValueError("text after the value")
    return v


def cut_arguments(text: str):
    """The members a call's JSON-object arguments got before the output ended inside them (a client replays what it was
    sent, and max_tokens cuts a call short), as a dict: every complete `"key": value` pair, and a string value the text
    ends inside as far as it goes.  A value that is cut short and is not a string (a number, an array, an object) and a
    cut key are left out.  {} when nothing is recoverable (`{`, `{"pa`); None when the text is not an object cut short
    (it does not start with `{` and then a key or the end: `{cut`, prose, a list).
    It reads with _Lenient, so the slips that class forgives (single quotes, a trailing comma) are forgiven here too."""
    t = text.strip()
    if not t.startswith("{") or len(t) > LENIENT_MAX:
        return None
    r = _Lenient(t)
    r.cut_ok = True
    r.i = 1
    first = r.peek()
    if first and first not in ('"', "'"):
        return None                             # `{cut`, `{malformed_json`: not a JSON object cut short, kept as text (#510)
    out: dict = {}
    while True:
        c = r.peek()
        if not c or c == "}":
            break
        if c == ",":
            r.i += 1
            continue
        if c not in ('"', "'"):
            break
        try:
            key = r.string()
            if r.cut or r.peek() != ":":
                break
            r.i += 1
            value = r.value()
        except (ValueError, RecursionError):
            break
        if r.cut:
            if isinstance(value, str):
                out[key] = value
            break
        if r.i >= len(t) and not isinstance(value, str):
            break                               # a number or word the text ends in: it may be cut
        out[key] = value
    return out


def declared_type(prop, depth: int = 0):
    """#2371: a parameter's declared JSON type(s) for coerce_value: its "type", or the union of its anyOf / oneOf
    branches' types (["boolean", "null"] for {"anyOf": [{"type": "boolean"}, {"type": "null"}]}, a nested branch
    included).  None when a branch names no type (a $ref, an open schema): the value is then read as with no schema.
    Callers used to read the top-level "type" only, so a boolean declared through anyOf / oneOf stayed the text "True"."""
    if not isinstance(prop, dict) or depth > 8:
        return None
    t = prop.get("type")
    if t is not None:
        return t
    for key in ("anyOf", "oneOf"):
        branches = prop.get(key)
        if isinstance(branches, list) and branches:
            out = []
            for b in branches:
                bt = declared_type(b, depth + 1)
                if bt is None:
                    return None
                for x in bt if isinstance(bt, list) else [bt]:
                    if x not in out:
                        out.append(x)
            return out[0] if len(out) == 1 else out
    return None


_SKIP = object()          # #5493: coerce_value's "leave this parameter out"


def sanitize_json_value(value):
    """#11177: recursively replace non-finite floats (NaN, Infinity, -Infinity) inside containers with None (JSON null)
    so serialized tool arguments are always valid RFC 8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_json_value(v) for v in value]
    if isinstance(value, tuple):
        return [sanitize_json_value(v) for v in value]
    return value


def safe_json_dumps(value, *, ensure_ascii: bool = False, **kw) -> str:
    """#11177: json.dumps with allow_nan=False after sanitizing any NaN/Infinity floats to null."""
    return json.dumps(sanitize_json_value(value), ensure_ascii=ensure_ascii, allow_nan=False, **kw)


def _declares(declared, kind: str) -> bool:
    return declared == kind or (isinstance(declared, list) and kind in declared)


def coerce_value(value: str, declared, notes: list | None = None):
    """A non-string parameter's text -> its value by the tool's declared type: JSON when it parses; else an array or an
    object read with lenient_json (a note says so in `notes`); else the text itself, as before.  An array or object that
    arrived as a JSON string of itself is decoded once more.  #5493: a declared non-string parameter written empty or as
    a null placeholder (null / None) is null when its type allows null, else _SKIP (left out, not sent as the text)."""
    if declared == "string" or declared == ["string"]:
        return value
    boolean = declared == "boolean" or (isinstance(declared, list) and "boolean" in declared and "string" not in declared)
    if boolean and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"         # #5979: the model's Python spelling (True / False) of a declared boolean is the boolean
    s = value.strip()
    if declared is not None and not _declares(declared, "string") and (not s or s.lower() in ("null", "none")):
        return None if _declares(declared, "null") else _SKIP
    try:
        v = strict_json(value)
    except ValueError:
        if not _declares(declared, "string"):
            # Python-form numbers JSON refuses (+10, 010, .5) are the declared integer / number
            if _declares(declared, "integer") and re.fullmatch(r"[+-]?[0-9]+", s):
                return int(s)
            if _declares(declared, "number") and re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", s):
                n = float(s)
                if math.isfinite(n):
                    return n
        if not value.lstrip().startswith(("[", "{", "`")) or _declares(declared, "string"):
            return value
        try:
            v = lenient_json(value)
        except (ValueError, RecursionError):
            return value
        if notes is not None:
            notes.append("a damaged JSON " + ("array" if isinstance(v, list) else "object") + " argument was read as written")
        return sanitize_json_value(v)
    if isinstance(v, float) and not math.isfinite(v):
        return value
    if isinstance(v, (dict, list)):
        v = sanitize_json_value(v)
    if isinstance(v, str) and (_declares(declared, "array") or _declares(declared, "object")) and v.lstrip().startswith(("[", "{")):
        try:
            return sanitize_json_value(strict_json(v))
        except ValueError:
            return coerce_value(v, declared, notes)
    return v


def _tool_params(schema):
    """#6285: the (properties, required) a tool's schema declares; ({}, []) when it declares none."""
    params = schema.get("parameters") if isinstance(schema, dict) else None
    if not isinstance(params, dict):
        return {}, []
    props = params.get("properties")
    required = params.get("required")
    return (props if isinstance(props, dict) else {}), (required if isinstance(required, list) else [])


def without_plural(name):
    """#6285: the parameter name a model writes when it drops the plural of a declared one (`commands` -> `command`,
    `queries` -> `query`); None when `name` carries no plural to drop."""
    if not isinstance(name, str) or len(name) < 2 or name.endswith("ss"):
        return None
    if name.endswith("ies") and len(name) > 3:
        return name[:-3] + "y"
    if name.endswith("s"):
        return name[:-1]
    return None


def is_string_array(prop):
    """#6285 / #11031: a parameter declared `array` whose items are strictly strings (not objects or unions allowing objects)."""
    if not isinstance(prop, dict) or declared_type(prop) != "array":
        return False
    items = prop.get("items")
    if not isinstance(items, dict):
        return False
    for combo in ("anyOf", "oneOf", "allOf"):
        opts = items.get(combo)
        if isinstance(opts, list) and any(isinstance(o, dict) and declared_type(o) != "string" for o in opts):
            return False
    t = declared_type(items)
    if isinstance(t, list):
        return bool(t) and all(x == "string" for x in t)
    return t == "string"


def borrowed_parameter(written, props, required):
    """#6285: the declared parameter a `<parameter=WRITTEN>` opener means when the model wrote its name without the
    plural `s`: only when the tool declares exactly one required parameter, that parameter is an array of strings, and
    WRITTEN is its name minus the `s` (`command` for `commands`, `file` for `files`).  Any other write is left alone: a
    tool that declares `command` itself has no slip to guess, and neither has one with two required parameters."""
    if not isinstance(written, str) or not written or written in props or len(required) != 1:
        return None
    name = required[0]
    if not isinstance(name, str) or not is_string_array(props.get(name)) or without_plural(name) != written:
        return None
    return name


def string_items(value, name):
    """#6285: an array of strings a model wrote as an array of objects: the object's field named the parameter's
    singular (`{"query": "x", ...}` for `queries`), or the one string field it carries (`{"cmd": "ls",
    "is_background": false}`); a string member stays itself.  None when a member leaves the reading open (no such field,
    or more than one string field)."""
    singular = without_plural(name)
    out = []
    for item in value:
        if isinstance(item, str):
            out.append(item)
            continue
        if not isinstance(item, dict):
            return None
        if singular is not None and isinstance(item.get(singular), str):
            out.append(item[singular])
            continue
        strings = [v for v in item.values() if isinstance(v, str)]
        if len(strings) != 1:
            return None
        out.append(strings[0])
    return out


def repair_arguments(args, schema=None, notes=None):
    """#6285: the arguments a call wrote in a shape the tool's schema does not declare, read as the call it meant.
    Three slips, each only when the schema settles the reading:
      * the call's parameters inside one JSON object under an undeclared `arguments` (the OpenAI call shape),
      * a parameter named without its plural `s` (borrowed_parameter), its text read as the array of one string,
      * an array of strings written as an array of objects (string_items).
    The envelope itself can carry the slips: the parameters inside an undeclared `arguments` object are read with the
    same rules (the envelope unwraps only when the schema then settles every key), and an envelope that holds a plain
    string or list is the content of the one declared array-of-strings parameter. A string in the envelope that itself
    parses as JSON is read as that JSON first: an object or list then settles by the same rules (so the JSON text never
    becomes a command's own text), and a string it parses to is the array's one string - JSON-level quoting at the
    envelope's outer level comes off (a quoted command is the same bytes whether it was JSON text or plain text written
    with stray quotes; quotes further inside parse as nothing and stay). Anything the schema does not settle stays as
    written; each repair is noted in `notes`
    (the server's repaired-line, #4427)."""
    props, required = _tool_params(schema)
    if not props or not isinstance(args, dict) or not args:
        return args
    out = dict(args)
    inner = out.get("arguments")
    if inner is not None and "arguments" not in props:
        held_json = False
        if isinstance(inner, str):
            try:
                parsed = json.loads(inner)
            except ValueError:
                parsed = None
            if isinstance(parsed, (dict, list, str)):
                inner, held_json = parsed, True    # the envelope held JSON text: read it as that JSON
        if isinstance(inner, dict) and inner and all(k in props for k in inner):
            del out["arguments"]
            for k, v in inner.items():
                declared = declared_type(props.get(k))
                if isinstance(v, str) and declared is not None and not _declares(declared, "string"):
                    v = coerce_value(v, declared, notes)
                    if v is _SKIP:
                        continue
                out[k] = v
            if notes is not None:
                notes.append("an `arguments` object was read as the call's own parameters")
        elif isinstance(inner, dict) and inner:
            # the envelope's own parameters written in the slips the call itself makes (the runs behind #6285: most of
            # its refused calls carried {"arguments": {"command": ...}}): the same rules read the inner mapping, and
            # the envelope unwraps only when the schema then settles every key of the result
            cand = dict(inner)
            for k in [k for k in inner if k not in props]:
                name = borrowed_parameter(k, props, required)
                if name is None or name in cand:
                    cand = None
                    break
                v = cand[k]
                del cand[k]
                cand[name] = [v] if isinstance(v, str) else v    # borrowed_parameter: the text is the one-string array
            if cand is not None:
                for k, v in list(cand.items()):
                    if isinstance(v, list) and v and any(not isinstance(x, str) for x in v) and is_string_array(props.get(k)):
                        flat = string_items(v, k)
                        if flat is None:
                            cand = None
                            break
                        cand[k] = flat
            if cand is not None and all(k in props for k in cand):
                out = cand
                if notes is not None:
                    notes.append("the slips inside the `arguments` object were read as the call's parameters")
        elif isinstance(inner, (str, list)) and len(required) == 1 and is_string_array(props.get(required[0])):
            # the envelope carries the declared array's content itself: its text is the array's one string, its list
            # is the array (its objects read as the strings they carry); otherwise it stays as written
            v = [inner] if isinstance(inner, str) else inner
            if not all(isinstance(x, str) for x in v):
                flat = string_items(v, required[0])
                v = flat if flat is not None else None
            if v is not None:
                out = {required[0]: v}
                if notes is not None:
                    notes.append("the `arguments` envelope carried the declared array's own content")
        if held_json and out != args and notes is not None:
            notes.insert(0, "the JSON text in the `arguments` envelope was read as that JSON")
    borrowed = False
    for k in [k for k in out if k not in props]:
        name = borrowed_parameter(k, props, required)
        if name is None:
            continue
        v = out.pop(k)
        if isinstance(v, str):
            v = [v]                    # the text is the one-string array the parameter was declared to be
        if name not in out:            # a call that also wrote the declared name keeps its own write
            out[name] = v
            borrowed = True
    if borrowed and notes is not None:
        notes.append("a parameter named without its plural `s` was read as the declared one")
    flattened = 0
    for k, v in out.items():
        if isinstance(v, list) and v and any(not isinstance(x, str) for x in v) and is_string_array(props.get(k)):
            flat = string_items(v, k)
            if flat is not None:
                out[k] = flat
                flattened += 1
    if flattened and notes is not None:
        notes.append("an array of objects was read as the strings it carries")
    return out


def parse_tool_call(body: str, schema: dict | None = None, notes: list | None = None, recover: bool = False) -> ToolCall:
    """`<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>...</function>` -> ToolCall. Values are JSON-decoded
    when the tool's schema says the parameter is not a string (or, without a schema, when they parse as JSON
    objects/arrays/numbers/booleans)."""
    body = body.strip()
    if not body.startswith("<function=") or ">" not in body:
        raise ValueError("malformed tool call: " + body[:80])
    name = body[len("<function="):body.index(">")].strip()      # `<function= capture>`: the model's stray space
    rest = body[body.index(">") + 1:]
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    args = {}
    written = {}
    if recover and rest.lstrip().startswith(ARGS_START):     # #6032 R3: the arguments as one JSON object
        got = json_args(rest.lstrip(), props, notes)
        if got is None:
            raise ValueError("malformed tool call: " + body[:80])
        args.update(got[0])
        rest = rest.lstrip()[got[1]:]
    elif recover and rest.lstrip().startswith("{"):
        # #6022 (recover): `<function=T>{"k": v}</function>` - a JSON object as the body is the call's arguments (it was run with none)
        got = json_args(ARGS_START + rest.lstrip(), props, notes)
        if got is not None and re.fullmatch(r"\s*(?:</function>)?\s*", rest.lstrip()[got[1] - len(ARGS_START):]):
            args.update(got[0])
            rest = ""
    openers = dropped = 0
    while True:
        # #6032 R2 (recover): where a parameter may begin, a damaged opener of a declared parameter not set yet
        # counts (opener_at); anything else is skipped to the next `<parameter=`, as before
        unset = {n for n in props if n not in args} if recover else None
        s = rest.lstrip()
        got = opener_at(s, unset, final=True) if (recover and not s.startswith(PARAM_START)) else None
        if got is None:
            if "<parameter=" not in rest:
                break
            rest = rest[rest.index("<parameter="):]
            if recover:
                got = opener_at(rest, unset, final=True)
            if got is None:                                  # the old reading (a `<parameter=` with no `>` raises)
                got = (param_name(rest[len(PARAM_START):rest.index(">")], props), rest.index(">") + 1, None)
            s = rest
        pname, length, inline = got
        openers += 1
        dropped += pname is None
        closer = "</%s>" % pname if recover and pname and s.startswith("<%s>" % pname) else None   # #6032 R4: an element
        rest = s[length:]
        declared = declared_type(props.get(pname)) if pname else None
        if inline is not None:                               # the colon form carries its value on the opener's line
            value = inline
        else:
            # #5493: a close followed by the same name again is part of a STRING value (#4078); a non-string parameter
            # written twice is two writes of it, and the later one counts
            end = param_end(rest, final=True, name=pname, allow_reopen=(declared is None or _declares(declared, "string")),
                            names={n for n in props if n not in args and n != pname} if recover else None, closer=closer)
            value = rest[:end] if end >= 0 else rest
            rest = rest[end + close_len(rest, end, closer):] if end >= 0 else ""
            if value.startswith("\n"):
                value = value[1:]
            if value.endswith("\n"):
                value = value[:-1]
        v = coerce_value(value, declared, notes) if pname else _SKIP
        if v is not _SKIP:
            args[pname] = v
            # the template writes a string as it is and anything else as json.dumps: keep the model's own text when
            # that differs (WrittenCalls); a value written again later replaces it, as in args
            if inline is None and not isinstance(v, str) and value != _template_json(v):
                written[pname] = value
            else:
                written.pop(pname, None)
    if recover and openers and dropped == openers and not args:
        # #6032 R5: every parameter the model began was unreadable (an opener cut before its `>`, a stub): the call is
        # not run with no arguments at all - it goes back as the text it is
        raise ValueError("malformed tool call: no readable parameter: " + body[:80])
    if recover and unwrap_arguments(args, props):
        args, written = args["arguments"], {}
    repaired = sanitize_json_value(repair_arguments(args, schema, notes))
    if repaired != args:
        written = {k: t for k, t in written.items() if k in repaired and repaired[k] == args.get(k)}
        args = repaired
    return ToolCall(name=name, arguments=args, written={k: t for k, t in written.items() if k in args})


def _template_json(value) -> str | None:
    """How the chat templates write a non-string argument: transformers' tojson (ChatTemplate's own filter)."""
    try:
        return safe_json_dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return None


def unwrap_arguments(args: dict, props: dict) -> bool:
    """#5804 (recover): the model wrote the whole argument object as one `<parameter=arguments>` (a JSON object) and the tool has no parameter of that
    name: that object is the call's arguments.  True when `args` is exactly that one parameter."""
    return list(args) == ["arguments"] and isinstance(args["arguments"], dict) and "arguments" not in props


RCALL_MAX = 32768        # the most of a `<tool_call>` inside the reasoning that is held while waiting for its end (#804)

_CLOSING_TAGS = ("</tool_call>", "</function>", "</parameter>", "</think>")
_CLOSING_HOLD = _CLOSING_TAGS[:3]   # held in an answer; `</think>` only after thinking, as THINK_END itself (after_think)


def _closing_tag_stub(text: str) -> bool:
    """Is `text` only whitespace and the first characters of a closing tag ("</", "</tool", "</function>")?"""
    s = text.strip()
    return len(s) >= 2 and any(tag.startswith(s) for tag in _CLOSING_TAGS)


class _AliasMap(dict):
    """#5904 + #10785: tool-name alias map that normalizes invisible Unicode format characters (category Cf, e.g.
    U+200B ZERO WIDTH SPACE) on lookup so `tools\\u200bwrite`, `tools.\\u200bwrite`, or `wri\\u200bte` still
    resolves to the declared tool name (emitted under the declared name, never the corrupted spelling), while
    rejecting ambiguous separator collisions when multiple declared tools match."""
    _INVISIBLE_CHARS = frozenset("\u200b\u200c\u200d\u2060\ufeff\u00ad")

    def __init__(self, mapping=(), *, declared=()):
        super().__init__(mapping)
        self._declared = frozenset(k for k in declared if isinstance(k, str))

    @classmethod
    def _is_invisible(cls, ch: str) -> bool:
        return ch in cls._INVISIBLE_CHARS or unicodedata.category(ch) == "Cf"

    @classmethod
    def _candidates(cls, name):
        if not isinstance(name, str):
            return (name,)
        if not any(cls._is_invisible(c) for c in name):
            return (name,)
        stripped = "".join(c for c in name if not cls._is_invisible(c))
        out = [name]
        if stripped not in out:
            out.append(stripped)
        for sep in (".", "_", " "):
            parts: list[str] = []
            in_cf = False
            for ch in name:
                if cls._is_invisible(ch):
                    if not in_cf:
                        parts.append(sep)
                        in_cf = True
                else:
                    parts.append(ch)
                    in_cf = False
            cand = "".join(parts)
            if cand not in out:
                out.append(cand)
        return tuple(out)

    def _resolve_invisible(self, name):
        if not isinstance(name, str):
            return None
        if name in self._declared:
            return name
        exact = dict.get(self, name, None)
        if exact is not None:
            return exact
        # #11406: strip `=suffix` on undeclared tool names when the prefix before `=` matches a declared tool
        # (e.g. `exec_command=cmd` -> `exec_command`), after exact declared / dotted `namespace=member` aliases above.
        if "=" in name:
            head = name.split("=", 1)[0]
            if head in self._declared:
                return head
        cands = self._candidates(name)
        if len(cands) <= 1:
            return None
        targets: set[str] = set()
        for c in cands[1:]:
            if c in self._declared:
                targets.add(c)
            else:
                value = dict.get(self, c, None)
                if value is not None:
                    targets.add(value)
                elif "=" in c and c.split("=", 1)[0] in self._declared:
                    targets.add(c.split("=", 1)[0])
        return next(iter(targets)) if len(targets) == 1 else None

    def get(self, name, default=None):
        resolved = self._resolve_invisible(name)
        return resolved if resolved is not None else default

    def __contains__(self, name):
        return self._resolve_invisible(name) is not None


class OutputParser:
    """Incremental parser of the model's text. Feed deltas; get events. A tag split across deltas is held back
    until it is complete, so clients never see `<tool_` or `</thi`."""

    # Optional tool-argument display-field filter (serve.server_parts.opencc_filter.ToolArgDisplayFilter).
    # Set by the server when OpenCC is active; None (default) leaves every tool call byte-for-byte untouched.
    display_filter = None

    @classmethod
    def tool_call_openers(cls) -> tuple[str, ...]:       # the special tokens that open a call in this parser's dialect
        return (CALL_START,)                             # (tool_choice "none" bans them, see Service.tool_call_ban_ids)

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False,
                 parse_tools: bool = True):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.lead = False
        self.schemas = {t.get("name"): t for t in tools or []}
        # #4663: the request defers tools (Anthropic's tool search, see anthropic_tools): the client holds back more tools
        # than it declares, so a call for an undeclared name is a call too - Claude Code runs it, where text ended the turn.
        self.deferred = deferred
        # #804/#3075: in the answer too, a call counts only for a tool the request declared.  With tools declared a
        # call for another name stays text (the Responses spelling `namespace__tool` of a `namespace.tool` counts as
        # that tool); `declared_only` extends the rule to a request that declared none (Chat Completions, Anthropic:
        # the client has no tool to run).  The Responses route leaves it off: a Codex compaction request keeps its
        # conversation's tools in the prompt only, and its calls come back as before.
        self.declared_only = declared_only
        # A declared namespace.member tool is also accepted as namespace__member (PR #3556),
        # namespace=member (Qwen writes the <function= tag's equals sign into the name),
        # namespace_member (one underscore dropped), and the bare member when exactly one
        # declared tool has it. Only an unambiguous alias counts, and an exactly declared
        # name always wins over an alias.
        aliases = {}
        for name in self.schemas:
            if isinstance(name, str) and "." in name:
                namespace, member = name.rsplit(".", 1)
                for alias in (f"{namespace}__{member}", f"{namespace}={member}",
                              f"{namespace}_{member}", member):
                    aliases.setdefault(alias, set()).add(name)
        # #3796: the same tool written with every `__` collapsed to `_` (`mcp__playwright__browser_navigate` as
        # `mcp_playwright_browser_navigate`, the way Qwen often flattens a name) is that tool.  Only a spelling of a declared
        # name: a reordered or renamed tool (`server1_label_values` for `label_values_mcp_server1`) is not guessed.
        for name in self.schemas:
            if isinstance(name, str) and "__" in name:
                aliases.setdefault(name.replace("__", "_"), set()).add(name)
                # #5281: a namespaced MCP tool (`mcp__assets__get_asset_info`) written with its last segment only (`get_asset_info`),
                # as the bare member of a dotted name is accepted above; only when exactly one declared tool ends that way
                last = name.rsplit("__", 1)[1]
                if last:
                    aliases.setdefault(last, set()).add(name)
        # #4751: a programmatic-tool-calling harness (the DeepSeek Harness's PTC mode) shows the model its tools as `tools.write(...)`
        # inside code, and the model then writes the native call with that spelling (`tools.write`, also `functions.write`).  The
        # prefix is not part of the declared name; the same unambiguous-alias rule applies, an exactly declared name always wins.
        for name in self.schemas:
            if isinstance(name, str) and name:
                for prefix in ("tools.", "functions.", "default_api."):
                    aliases.setdefault(prefix + name, set()).add(name)
                # Muse-Glimmer sometimes writes the tool's name as its own namespace: `to=run`, then `invoke name="run.run"`.
                aliases.setdefault(f"{name}.{name}", set()).add(name)
        # A client that declares MCP tools as `mcp__server__tool` next to plain tools (`web_fetch`, `memory`): Qwen carries
        # the prefix over to a plain tool (`mcp__web_fetch`), drops it from an MCP tool (`server__tool`), or keeps it and
        # drops the server (`mcp__tool`, the #5281 last segment with its prefix).  Spellings of a declared name, under the
        # same unambiguous-alias rule; a server name that differs (`mcp__serevr__tool`) is not guessed.
        for name in self.schemas:
            if not isinstance(name, str) or not name or "." in name:
                continue
            if name.startswith("mcp__"):
                rest = name[len("mcp__"):]
                if "__" in rest:
                    aliases.setdefault(rest, set()).add(name)
                    aliases.setdefault("mcp__" + rest.rsplit("__", 1)[1], set()).add(name)
            elif "__" not in name:
                aliases.setdefault("mcp__" + name, set()).add(name)
        # #11406: unambiguous prefix-boundary aliases (e.g. `exec` -> `exec_command`, `read` -> `read_file`):
        # only when the prefix is >= 3 chars, not already declared, and matches exactly one declared tool.
        # Specific aliases above (exact declared names, namespace/MCP spellings) keep priority.
        if "exec_command" in self.schemas:
            aliases.setdefault("exec", {"exec_command"})
        prefix_aliases: dict[str, set[str]] = {}
        for name in self.schemas:
            if isinstance(name, str) and "_" in name and "." not in name and not name.startswith("mcp__"):
                parts = name.split("_")
                for cut in range(1, len(parts)):
                    prefix = "_".join(parts[:cut])
                    if len(prefix) >= 3 and prefix not in self.schemas and prefix not in aliases:
                        prefix_aliases.setdefault(prefix, set()).add(name)
        for prefix, names in prefix_aliases.items():
            if len(names) == 1:
                aliases.setdefault(prefix, names)
        self.aliases = _AliasMap({alias: next(iter(names)) for alias, names in aliases.items()
                                  if len(names) == 1 and alias not in self.schemas},
                                 declared=self.schemas)
        self.unread = 0              # #3441: `<tool_call>` blocks that opened like a call and were returned as text
        self.unread_names: list[str] = []   # the names (first few) of those that named a tool the request did not declare
        # stream_tools: a tool call is also reported while it is being written - "tool_start" (its name and id) as
        # soon as the name is known, then "tool_args" pieces of its JSON arguments (string parameters character by
        # character; other types whole, once complete) - before the final "tool_call".  Without it, a client sees
        # nothing until the call is complete, which for a large file write can be many minutes.
        self.stream_tools = stream_tools
        # #804/#1058: calls found inside the reasoning wait here as [raw text, ToolCall | None] until the turn shows
        # they were acts: only whitespace (or more calls) after them, then the end of the turn or `</think>`.  The
        # reasoning text before them is tracked (code fence, inline code, current line) to tell an act from a quote.
        self.pending: list[list] = []
        self.rescued = 0             # calls delivered from the reasoning
        self.notes: list[str] = []   # #4427: what was repaired in the arguments of the calls (a damaged JSON array or object)
        self.missing_required: list[dict] = []   # calls missing schema-required arguments
        self.after_think = False     # #4077: the reasoning ended at a bare `</think>` (a second one in the answer is a stray)
        self.stray_think = 0         # ... and the strays of that kind dropped from the answer
        self.refused = 0             # declared calls kept as reasoning text (quoted, or the turn was cut)
        self.fence, self.line, self.ticks = "", "", 0
        self._prev_blank = self._indented = False   # #4703: the line before was blank / this is inside an indented (4-space) code block
        # recover (on in the server since 0.2.8, off for a bare OutputParser; the config's "tool_call_recovery": false turns it off): a declared tool's call written next to the template's
        # form is the call - `<parameter=NAME>` as the opener, JSON inside <tool_call>, a bare <function=NAME> at the
        # start of a line outside code, or a second call in the same <tool_call> (which otherwise merges into one).
        self.recover = recover
        self.bare = False            # the call being read opened with <function= alone (no <tool_call> around it)
        self.rkind = ""              # what opened the call held in the reasoning ("rcall"): "call", "bare", "invoke" or "fc"
        self.rfc = False             # inside an open `<function_calls>` wrapper in the reasoning (may hold more `<invoke>` calls before `</function_calls>`)
        self.batch = False           # the call being finished is followed by another in the same wrapper
        self._final = False          # #4701: the turn has ended: a call held for what might follow it is decided now
        self._force_think_end = False   # server-injected </think> (reasoning_close_retry / wrap-up): never a quoted tag
        self._special_think_tail: int | None = None   # distance from end of self.buf for a dedicated special </think> token (Qwen4 248069)
        self.strict_think_end = False   # #10440: when True (tokenizer has a dedicated </think> token ID), literal non-special </think> text never ends thinking
        self._held = ""              # #5276/#5409: the end of a misspelt opener or a prefixed name still arriving (see _prefixed)
        self._call_open = CALL_START # the opener text consumed when entering call/json/invoke (restored if cut off or invalid)
        # tool_choice "none" (#8649 / #7546): the request's tools stay in the prompt (the conversation's cached prefix),
        # but no call is read: an opener that arrives is the answer's text, and nothing counts as declared (the aliases
        # and the drifted openers a recovery reads need the call forms, which are off here).
        self.parse_tools = parse_tools
        if not parse_tools:
            self.schemas, self.aliases = {}, {}
            self.deferred = self.recover = False
            self.declared_only = True
        self._reset_scan()

    @property
    def clean(self) -> bool:
        """Nothing is held back: a clean point to stop the thinking at (a parser that rewrites the model's text also counts
        what it holds; #4686: so does a call body moved out of the buffer while it streams)."""
        return not self.buf and not self._held and not self._scan_parts

    @property
    def has_tool_markup_to_finalize(self) -> bool:
        """A natural stop can release a valid call held in reasoning."""
        return (self.state == "reasoning" and not (self.buf or self._held)
                and any(call is not None for _, call in self.pending))

    def _ok_at(self, p: int) -> bool:
        """self.buf[p] would open a call: at the start of a line, outside a code fence and inline code."""
        snap = self._snap()
        self._track(self.buf[:p])
        ok = self._opener_ok()
        self._restore(snap)
        return ok

    def _opens_at(self, p: int) -> bool:
        """self.buf[p] would open a call as `<tool_call>` does: in the reasoning at the start of a line outside code, in the answer
        anywhere outside code (a fence, inline code, an indented block)."""
        if self.state == "reasoning":
            return self._ok_at(p)
        snap = self._snap()
        self._track(self.buf[:p])
        ok = not self._in_code()
        self._restore(snap)
        return ok

    def _callable(self, name: str) -> bool:
        """#3075: may a call for `name` be a call?  A tool the request declared (or its Responses spelling); with
        none declared, only where `declared_only` is off."""
        if not self.schemas:
            return not self.declared_only
        return name in self.schemas or name in self.aliases or self.deferred

    def _loose_open(self, after: str):
        """#3441: `after` (text after a `<tool_call>`, whitespace dropped) opens a call in a drifted form that names a
        declared tool -> (name, length of the opener); "wait" while it may still become one; None otherwise."""
        m = _LOOSE_OPEN.match(after)
        if m:
            name = m.group(1)
            return (name, m.end()) if self._callable(name) else None
        if ">" in after or "\n" in after or not after.startswith("<"):
            return None
        if _LOOSE_PART.match(after):
            bare = after[1:].strip().lstrip("=").strip()
            if after[1:].lstrip().startswith(("=", "function")):
                return "wait"
            if any(k.startswith(bare) for k in list(self.schemas) + list(self.aliases) if isinstance(k, str)):
                return "wait"
        return None

    def _follower(self, after: str) -> str:
        """recover: what a `<tool_call>` followed (after whitespace) by `after` opens: "call" (`<function=`), "param"
        (a declared tool's name written as `<parameter=NAME>`), "json" (`{`), "wait" (not decided yet) or "text"."""
        if after.startswith(FUNC_START):
            return "call"
        missing = _MISSING_FUNC_OPEN.match(after)
        if missing:
            return "missing" if self._callable(missing.group(1)) else "text"
        if "\n" not in after:
            partial = after.strip()
            if partial and "function=".startswith(partial):
                return "wait"
            m = re.fullmatch(r"function\s*=\s*([A-Za-z0-9_.\-]*)", partial)
            if m and any(name.startswith(m.group(1)) for name in self.schemas if isinstance(name, str)):
                return "wait"
        if after.startswith(PARAM_START):
            gt = after.find(">")
            if gt < 0:
                return "wait" if "\n" not in after else "text"
            return "param" if after[len(PARAM_START):gt] in self.schemas else "text"
        if after.startswith("{"):
            return "json" if self.schemas else "text"
        if after.startswith("```") or (after and "```".startswith(after)):
            # #2037: the JSON call inside a Markdown fence (```json ... ```) in the explicit wrapper
            m = _JSON_FENCE.match(after)
            if m:
                rest = after[m.end():]
                if rest.startswith("{"):
                    return "json" if self.schemas else "text"
                return "wait" if not rest else "text"
            return "wait" if "\n" not in after else "text"
        if not after or FUNC_START.startswith(after) or PARAM_START.startswith(after):
            return "wait"
        return "text"

    def _bare_opener(self) -> tuple[int, bool]:
        """recover: the first `<function=` in self.buf that opens a call without the wrapper (start of a line, outside
        code, a declared tool) -> (position, decided); (-1, False) for none.  A name still arriving is undecided."""
        p = self.buf.find(FUNC_START)
        while p >= 0:
            if self._ok_at(p):
                gt = self.buf.find(">", p)
                raw_name = self.buf[p + len(FUNC_START):gt if gt >= 0 else len(self.buf)]
                name = raw_name.strip()
                name = self.aliases.get(name, name)
                if gt < 0 and re.fullmatch(r"\s*[^<>\s]*\s*", raw_name):
                    return p, False
                if gt >= 0 and name in self.schemas:
                    return p, True
            p = self.buf.find(FUNC_START, p + 1)
        return -1, False

    def _dialect_opener(self):
        """#6022 (recover): where Claude's dialect starts without the template's wrapper in the answer: `<function_calls>` followed by an `<invoke name="T">` of a
        declared tool (outside code), or such an `<invoke name="T">` alone at the start of a line that ends its line.  -> (position, "fc" | "invoke" | "hold") or None;
        "hold": the opener or its name is still arriving."""
        found = None
        for tag in (FUNCTION_CALLS_START, "<invoke "):
            p = self.buf.find(tag)
            while p >= 0 and (found is None or p < found[0]):
                if tag == "<invoke ":
                    ok = self._ok_at(p)
                    rest = self.buf[p:]
                else:
                    ok = self._opens_at(p)
                    rest = self.buf[p + len(tag):].lstrip()
                    if ok and not rest:
                        found = (p, "hold")
                        break
                if ok:
                    m = _INVOKE_OPEN.match(rest)
                    if m:
                        line_end = rest[m.end():].lstrip(" \t")[:1]
                        if tag == "<invoke ":
                            if not line_end:
                                found = (p, "hold")
                                break
                            if line_end == "\n" and self._callable(m.group(1)):
                                found = (p, "invoke")
                                break
                        elif self._callable(m.group(1)):
                            found = (p, "fc")
                            break
                    elif _INVOKE_PART.match(rest) and "\n" not in rest:
                        found = (p, "hold")
                        break
                p = self.buf.find(tag, p + 1)
        return found

    def _bare_in_reasoning(self):
        """#5804 (recover): a `<function=NAME>` of a declared tool that opens a call in the reasoning without its wrapper (start of a line, outside code)
        -> (position, decided), None for none; a name still arriving is undecided."""
        b, decided = self._bare_opener()
        return (b, decided) if b >= 0 else None

    @property
    def line(self) -> str:
        """Materialize the current line only for a decision, newline, or state snapshot."""
        if self._line_blocks is not None:
            self._line_blocks.extend(self._line_parts)
            self._line_parts = ["".join(self._line_blocks)]
            self._line_blocks = None
        elif len(self._line_parts) > 1:
            self._line_parts = ["".join(self._line_parts)]
        return self._line_parts[0] if self._line_parts else ""

    @line.setter
    def line(self, text: str):
        self._line_parts = [text] if text else []
        self._line_blocks = None

    def _track(self, text: str) -> str:
        """Follow the reasoning text that has gone out: the open code fence, the current line and the inline-code
        parity of the paragraph.  Returns the text."""
        # Most token fragments stay on the current line. Fence and line
        # bookkeeping happens only when a newline completes that line.
        if "\n" not in text:
            if text:
                self._line_parts.append(text)
                if len(self._line_parts) == 64:
                    # Release small fragment objects in bounded groups. Completed
                    # blocks are never recopied until the full line is requested.
                    if self._line_blocks is None:
                        self._line_blocks = []
                    self._line_blocks.append("".join(self._line_parts))
                    self._line_parts.clear()
            return text
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line = self.line + part if self._line_parts or self._line_blocks else part
                self._line_parts.clear()
                self._line_blocks = None
                s = line.lstrip()
                was_fenced = bool(self.fence)
                if self.fence:
                    # #4702: a fence is closed only by a line of at least as many of the same character as opened it (CommonMark), so a
                    # ``` example inside a ```` file stays inside it
                    run = len(s) - len(s.lstrip(self.fence[0]))
                    if run >= len(self.fence):
                        self.fence = ""
                elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                    self.fence = s[0] * (len(s) - len(s.lstrip(s[0])))
                elif not s:
                    self.ticks = 0
                elif self.ticks % 2:
                    self.ticks = (self.ticks + line.count("`")) % 2      # a span opened at a line's end goes on until closed
                else:
                    # #4923 (the app lane's and FIX-ENG's fixes were the same rule; one form is kept): an unmatched backtick
                    # followed by prose on its line ("Let me use `run_commands to check.") is a stray marker, not the opening
                    # of a code span that goes on into the next line and hides every later call.  A span does go on from a
                    # backtick at the end of its line ("Use `" and the example on the next line) or one immediately followed
                    # by a tag ("Use `<tool_call>`"), the two shapes #804/#1058 keep as text.
                    # #4923: the odd count of a line with one unpaired backtick in its text ("use `run_commands to check") was carried to the end
                    # of the paragraph, so every `<tool_call>` after it read as quoted inline code and the turn ended with no call.  Only a
                    # backtick that ends its line, or is followed on it by markup (`<tool_call>`), opens a span that goes on to the next line
                    # (the quote "`" + line break + call + "`").
                    self.ticks = 1 if line.count("`") % 2 and line[line.rfind("`") + 1:].strip()[:1] in ("", "<") else 0
                # #4703: an indented (4 spaces or a tab) code block starts after a blank line and goes on until a line that is not indented
                if was_fenced or self.fence:
                    self._prev_blank = self._indented = False
                elif not s:
                    self._prev_blank = True
                elif line.startswith(("    ", "\t")):
                    self._indented = self._prev_blank or self._indented
                    self._prev_blank = False
                else:
                    self._prev_blank = self._indented = False
            else:
                if part:
                    self._line_parts.append(part)
        return text

    def _opener_ok(self) -> bool:
        """The reasoning text so far puts a `<tool_call>` at the start of a line, outside a code fence and outside
        inline code (`_in_code`)."""
        return not self.fence and not self.line.strip() and self.ticks % 2 == 0 and not self._in_indented_block()

    def _inline_open(self, p: int):
        """#10174 (recover): the `<tool_call>` at self.buf[p] stands in the middle of a line of the reasoning, and may still be the model's call: it is written
        right behind its prose or behind a closed tag (`...in the tests:<tool_call>`, `<actokens>19</actokens><tool_call>`: a model that drops the line
        break before its call), or after whitespace that follows a sentence's end (`.`, `:`, `!`, `?`).  Outside a code fence, inline code and an indented block, and the call's
        own `<function=` must follow (a tag the prose only names is no call).  The other gates are the call's: a declared tool, closing tags,
        nothing but whitespace or more calls after it, a natural stop (see `pending` and `finish`).  "A call mentioned in a sentence" (`I could run <tool_call>`: a word, then a
        space) stays reasoning text.  -> True; False; None while what follows the tag has not arrived."""
        snap = self._snap()
        self._track(self.buf[:p])
        line, in_code = self.line, self._in_code()
        self._restore(snap)
        if in_code or not line.strip():
            return False
        if line[-1:].isspace() and line.rstrip()[-1:] not in (".", ":", "!", "?"):
            return False
        kind = self._follower(self.buf[p + len(CALL_START):].lstrip())
        return None if kind == "wait" else kind == "call"

    def _in_indented_block(self) -> bool:
        """#4703: the current line is part of an indented code block: four spaces or a tab, after a blank line or another such line."""
        return (self._prev_blank or self._indented) and self.line.startswith(("    ", "\t"))

    def _snap(self) -> tuple:
        return (self.fence, self.line, self.ticks, self._prev_blank, self._indented)

    def _restore(self, snap: tuple) -> None:
        self.fence, self.line, self.ticks, self._prev_blank, self._indented = snap

    def _reset_track(self) -> None:
        self.fence, self.line, self.ticks = "", "", 0
        self._prev_blank = self._indented = False

    def _in_code(self) -> bool:
        """The text so far leaves the next character inside a code fence, inline code or an indented code block."""
        return bool(self.fence) or (self.ticks + self.line.count("`")) % 2 == 1 or self._in_indented_block()

    def _quoted_think_end(self, i: int) -> bool | None:
        """#537: the `</think>` at self.buf[i] is the model quoting the tag while it thinks, not the end of the
        thinking: written right after an OPENING quote or backtick and followed by anything but a line break, as in
        `</think>` or "</think>...", or closed by the same quote right after it.  A quote that closes a sentence
        (`...number only."</think>2`) is no quoting of the tag: GLM ends short reasoning that way and answers on the
        same line, which the old test kept as reasoning, leaving the answer empty.  None while the character after the
        tag has not arrived."""
        head = self.line + self.buf[:i]
        before = self.buf[i - 1] if i else self.line[-1:]
        after = self.buf[i + len(THINK_END):]
        if self.schemas and after and before in ('"', "'", "`"):
            # PR #10195: a call glued to the tag (`...code;` + tag + `<tool_call>` + `<function=`) is the real end of the thinking, not a quote of the tag:
            # the span before it is closed, and the model went on to its call.  A partial opener is held until the next characters show whether it is one.
            if after.startswith(CALL_START):
                kind = self._follower(after[len(CALL_START):].lstrip())
                if kind == "wait":
                    return None
                if kind == "call":
                    return False
            elif CALL_START.startswith(after):
                return None
        if before == "`" and len(head) - len(head.rstrip("`")) >= 3:
            # EMPTY-0229: three backticks or more right before the tag are a code fence the model closed (a draft block in the thinking, then
            # `</think>` glued to its fence, then the answer: GSQ-RCO-IQ3_XXS writes "```</think>```python ..." in about a quarter of the turns), not
            # an inline quote of the tag.  Quoting the tag in inline code is one backtick; the old pair rule made the answer reasoning and the reply empty.
            return False
        if before not in ('"', "'", "`"):
            # #6218: a backtick span the model opened (an odd count in the paragraph so far) that the tag sits inside, written on its own line:
            # "the marker `" + line break + tag + line break + "`" - the backtick after the tag closes the span the tag is quoted in
            # EMPTY-0229: the parity is taken from the tracked state, as `_in_code` does, not from the backticks of `head`: a delta that holds a closing
            # fence, the tag on the next line and the answer (several tokens at once, MTP drafts) counted that fence's three backticks as an open span
            # when the fence's own opener had gone out in an earlier delta, and the thinking never ended (the same text in one piece, or token by token, ended it).
            snap = self._snap()
            self._track(self.buf[:i])
            line_now, ticks_now = self.line, self.ticks
            self._restore(snap)
            if (line_now.rstrip().endswith("`") or not line_now.strip()) and (ticks_now + line_now.count("`")) % 2 == 1:
                if not after.strip():
                    return None
                after_s = after.lstrip()
                if not self._final and after_s in ("`", "``"):
                    return None                              # wait for a 3rd char so a ``` code fence opener is never taken for a closing single backtick
                return after_s.startswith("`") and not after_s.startswith("```")
            return False
        # Count unescaped delimiters (handling consecutive backslashes like \\" vs \").
        def _count_unescaped(text: str, ch: str) -> int:
            total = 0
            bs = 0
            for c in text:
                if c == "\\":
                    bs += 1
                    continue
                if c == ch and bs % 2 == 0:
                    total += 1
                bs = 0
            return total

        if before == '"' and _count_unescaped(head, '"') % 2 == 0:
            # the double quote before the tag pairs with an earlier one on this line, so it closes a quotation: the tag
            # is not inside one.  A candidate the model weighs often ends in a space (`pick "thanks. "` + tag + answer),
            # which the after-a-space test below reads as an opening quote, keeping the answer as reasoning.  The count is
            # the unescaped one (an escaped `\"` inside an earlier string on the line must not pair the tag's quote, as in
            # `prefix = "a\"b"; x=r"` + tag: that tag is inside the r"..." literal and stays reasoning).
            return False
        # #5605: a quote that CLOSES a sentence ("... said "Reply with the number only."" + tag + answer) is not the opening of a quotation the tag
        # is in: a quote right after a non-space character (a full stop, a letter) closes one.  A quote after a space, a bracket, an `=` or at the
        # start of a line opens one, as in `returns "</think>`.
        # The closing-quote rule comes first: a reasoning that ends on a quoted value while the answer opens with the same quote
        # (`KEY = "x"` + tag + `"x"`; a ``` line that closes the open fence, then a new fence) is a real end, not the tag in a pair
        # of quotes.  A run of quotes or backticks is judged by the character before the run; a double quote that is the line's
        # second (fourth...) closes whatever comes before it, as in `PARAM_START = "<parameter="` and `"header:"`.  #8084: so does a
        # backtick right after text that closes the line's inline code, as in `` `this.sound.tearOff();` ``.
        if not after:
            return None
        after_s = after.lstrip(" \t")
        if not self._final and after_s in ("`", "``"):
            return None                                      # hold 1-2 backticks so a ``` code fence arriving char-by-char matches full-chunk delivery
        if after_s.startswith("```"):
            return False                                     # a fenced code block right after </think> is the answer, never a closing inline/string quote
        run = len(head) - len(head.rstrip(before))
        prev = head[-run - 1:-run] if len(head) > run else ""
        *done, last = head.split("\n")
        fence, ticks = self.fence, self.ticks
        for line in done:                            # lines not yet tracked: the fence and the open span as _track will find them
            s = line.lstrip()
            if fence:
                fence = "" if len(s) - len(s.lstrip(fence[0])) >= len(fence) else fence
            elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                fence = s[0] * (len(s) - len(s.lstrip(s[0])))
            elif not s:
                ticks = 0
            elif ticks % 2:
                ticks = (ticks + line.count("`")) % 2
            else:
                ticks = 1 if line.count("`") % 2 and line[line.rfind("`") + 1:].strip()[:1] in ("", "<") else 0
        # Even-length quote runs (e.g. `x = ""</think>Answer.` or `x = ''</think>Answer.`) close themselves.
        if before in ('"', "'") and run % 2 == 0:
            return False
        # String-prefixed opening quotes (e.g. r"</think>", x+r"</think>", `r"</think>"`): only apply when this quote
        # actually OPENS a quote on the line (odd unescaped count), never when closing an earlier quote like `x = "use r"`.
        prefixed_open = False
        if before in ('"', "'") and run % 2 == 1 and len(head) > run and _count_unescaped(last, before) % 2 == 1:
            stem = head[:-run]
            low = stem.lower()
            for pfx in ("rb", "br", "fr", "rf", "r", "b", "u", "f"):
                if low.endswith(pfx):
                    before_pfx = stem[-len(pfx) - 1] if len(stem) > len(pfx) else ""
                    if not before_pfx or not (before_pfx.isalnum() or before_pfx == "_"):
                        prev = before_pfx
                        prefixed_open = True
                        break
        pair_closed = before in ('"', "'") and _count_unescaped(last, before) % 2 == 0 and prev and not prev.isspace()
        code_closed = before == "`" and run < 3 and not fence and (ticks + last.count("`")) % 2 == 0 and (
            (bool(prev) and not prev.isspace()) or (run == 2 and last.count("`") > run)
        )
        if pair_closed or code_closed or (not prefixed_open and prev and not prev.isspace() and prev not in "([{<=:,;"):
            return False
        return after[0] not in "\r\n"                # an opening quote: "</think>" / `</think>` and the like are quotes

    def _stray_think_at(self) -> int:
        """#4077: where self.buf has a `</think>` at the start of a line, in the answer of a turn whose reasoning
        already ended at one; -1 for none.  A fence or backtick is no reason to keep it: the reasoning may have left
        one open, and the answer's own tracking of code is wrong from there on."""
        k = self.buf.find(THINK_END)
        while k >= 0:
            before = self.buf[:k]
            if not (before.rsplit("\n", 1)[1] if "\n" in before else self.line + before).strip():
                return k
            k = self.buf.find(THINK_END, k + 1)
        return -1

    def _release(self, deliver: bool) -> list[Event]:
        """Settle the calls waiting in self.pending: events for real calls, or all of it back as reasoning text."""
        out = []
        for raw, call in self.pending:
            if call is not None and deliver:
                out.append(self._emit_call(call))
                self.rescued += 1
            elif call is None or not deliver:
                if call is not None:
                    self.refused += 1
                if raw:
                    out.append(Event("reasoning", self._track(raw)))
        self.pending = []
        self.rfc = False
        return out

    def _reset_scan(self):
        self._call_end_checked = 0   # closing-tag search progress for the current wrapped call
        self._function_end_checked = 0
        self._scan_parts = []        # consumed call body, kept in chunks until the final call needs the whole text
        self.sp = 0                  # how much of self.buf (the call body) the scanner has consumed
        self.ss = "name"             # name -> between -> str|raw -> ... -> function_done -> done
        self.scall = None            # the ToolCall being streamed (its id is reused by the final event)
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.sheld: dict = {}        # #5493: the non-string parameters, sent when the call closes (a later write wins)
        self.sset: set = set()       # #6032 R2: the parameters set so far (a damaged opener counts only for the others)
        self.snames = None           # ... the declared ones not set yet, for the current value's end (recover only)
        self.scloser = None          # #6032 R4: `</NAME>` when the current value was opened as the element `<NAME>`
        self.spname = None
        self.sraw_pname = ""
        self.svstart = 0
        self._sstream = None         # OpenCC stream filter for the current display-field string value (None when inactive)
        self._sstream_prefix = ""    # leading characters buffered briefly to detect path/URL values before streaming conversion

    def _restore_scan_body(self) -> None:
        """Put compacted call text back before a structural walk or the final parse."""
        if not self._scan_parts:
            return
        prefix = "".join(self._scan_parts)
        shift = len(prefix)
        self.buf = prefix + self.buf
        self.sp += shift
        if self.ss == "str" and self.sval_started:
            self.svstart += shift
        if self._call_end_checked >= 0:
            self._call_end_checked += shift
        if self._function_end_checked >= 0:
            self._function_end_checked += shift
        self._scan_parts.clear()

    def _compact_scan_body(self) -> None:
        """Move streamed, consumed call text out of the string that grows on every token."""
        cut = self.sp
        if self.ss == "str" and self.sval_started:
            # the open string value is walked from its start (param_end over buf[svstart:]) each time a closer may have arrived: its text stays in
            # self.buf, so only what lies before it can move out (cutting at sp left svstart negative: buf[svstart:] then read the end of the
            # buffer, and the value's </parameter> was not seen once the scan position passed 4096)
            cut = min(cut, self.svstart)
        if cut < 4096:
            return
        self._scan_parts.append(self.buf[:cut])
        self.buf = self.buf[cut:]
        self.sp -= cut
        if self.ss == "str" and self.sval_started:
            self.svstart -= cut
        if self._call_end_checked >= 0:
            self._call_end_checked = max(0, self._call_end_checked - cut)
        if self._function_end_checked >= 0:
            self._function_end_checked = max(0, self._function_end_checked - cut)

    def _function_end(self) -> int:
        """Run the full function walk only when newly appended text contains a possible closer."""
        start = max(0, self._function_end_checked - len(FUNC_END) + 1)
        if not self._final and self.buf.find(FUNC_END, start) < 0:
            self._function_end_checked = len(self.buf)
            return -1
        self._restore_scan_body()
        end = function_end(self.buf, self._call_names(), self._final)
        self._function_end_checked = -1 if end >= 0 else len(self.buf)
        return end

    def _call_names(self):
        """#6032 R4 (recover): the declared parameters of the tool the call in self.buf names, for call_end's walk."""
        if not self.recover:
            return None
        m = re.match(r"\s*<function=([^<>\n]*)>", self.buf)
        if not m:
            return None
        name = m.group(1).strip()
        name = self.aliases.get(name, name)
        props = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
        return set(props) or None

    def _wrapped_call_end(self) -> int:
        # Without a closing tag the structural walk cannot finish. Search only
        # newly appended text plus enough overlap for a tag split across feeds.
        # A literal closing tag inside a value needs structural disambiguation:
        # once a candidate appears, restore compacted text for the structural walk. If it was a literal tag in a
        # value, wait for another newly appended candidate instead of walking the unchanged body for every token.
        if self._call_end_checked >= 0:
            start = max(0, self._call_end_checked - len(CALL_END) + 1)
            if self.buf.find(CALL_END, start) < 0:
                self._call_end_checked = len(self.buf)
                return -1
        self._restore_scan_body()
        names = self._call_names()
        end = call_end(self.buf, self._final, names=names)
        # #4701: a complete closing sequence may be waiting for lookahead or finish(), not another closing tag.
        pending = end < 0 and not self._final and call_end(self.buf, final=True, names=names) >= 0
        self._call_end_checked = -1 if end >= 0 or pending else len(self.buf)
        return end

    def _scan(self) -> list[Event]:
        """Advance the streaming view of the call body in self.buf (see stream_tools)."""
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            rest = self.buf[self.sp:]
            if self.ss == "name":
                a = rest.find("<function=")
                b = rest.find(">", a + 10) if a >= 0 else -1
                if b < 0:
                    return out
                raw_name = rest[a + 10:b]
                name = raw_name.strip()
                name = self.aliases.get(name, name)
                if raw_name != raw_name.strip() and name not in self.schemas:
                    return out
                self.scall = ToolCall(name=name, arguments={})
                props = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
                self.sdeclared = {k: declared_type(v) for k, v in props.items()}
                out.append(Event("tool_start", call=self.scall))
                args("{")
                self.sp += b + 1
                self.ss = "between"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                got = None
                if self.recover and stripped.startswith("{") and not self.sset:
                    # #6022: `<function=T>{"k": v}</function>`: the JSON object is the call's arguments (as parse_tool_call reads it), held until whole
                    props = ((self.schemas.get(self.scall.name) or {}).get("parameters") or {}).get("properties") or {}
                    whole = json_args(ARGS_START + stripped, props)
                    if whole is None:
                        return out
                    tail = stripped[whole[1] - len(ARGS_START):].strip()
                    if tail == "" or tail.startswith(FUNC_END) or FUNC_END.startswith(tail):
                        for k, v in whole[0].items():
                            self.sheld.pop(k, None)
                            self.sheld[k] = v
                            self.sset.add(k)
                        self.sp += whole[1] - len(ARGS_START)
                        continue
                if self.recover and (stripped.startswith(ARGS_START) or (stripped and ARGS_START.startswith(stripped))):
                    # #6032 R3: the arguments as one JSON object: held until it is whole, then sent with the call's
                    # other non-string values when it closes (as parse_tool_call reads it); a cut one sends nothing
                    props = ((self.schemas.get(self.scall.name) or {}).get("parameters") or {}).get("properties") or {}
                    whole = json_args(stripped, props) if stripped.startswith(ARGS_START) else None
                    if whole is None:
                        return out
                    for k, v in whole[0].items():
                        self.sheld.pop(k, None)
                        self.sheld[k] = v
                        self.sset.add(k)
                    self.sp += whole[1]
                    continue
                if self.recover and not stripped.startswith(FUNC_END):
                    # #6032 R2: the opener parse_tool_call reads here (a damaged one of a declared parameter not set
                    # yet, or the colon form); other text up to the next `<parameter=` is skipped, as there
                    got = opener_at(stripped, set(self.sdeclared) - self.sset, self._final)
                    if got == "pending":
                        return out
                    if got is None and not stripped.startswith("<parameter="):
                        k = stripped.find("<parameter=")
                        if k < 0:
                            return out          # trailing text, or a tag still arriving: wait
                        self.sp += k
                        continue
                if got is not None or stripped.startswith("<parameter="):
                    if got is None:
                        b = stripped.find(">")
                        if b < 0:
                            return out
                        got = (param_name(stripped[11:b], self.sdeclared), b + 1, None)  # #6032 R1: as parse_tool_call names it
                    pname, length, inline = got
                    self.sp += length
                    self.sraw_pname = pname
                    self.spname = pname
                    self.snames = (set(self.sdeclared) - self.sset - {pname}) if self.recover else None
                    # #6032 R4: a value opened as the element `<NAME>` may end at `</NAME>` (as parse_tool_call reads it)
                    self.scloser = "</%s>" % pname if self.recover and pname and stripped.startswith("<%s>" % pname) else None
                    if inline is not None:      # the colon form: its value is on the opener's line
                        declared = self.sdeclared.get(pname) if pname else None
                        v = coerce_value(inline, declared) if pname else _SKIP
                        if v is not _SKIP and declared == "string":
                            if self.display_filter is not None:
                                v = self.display_filter.convert_value(pname, v)
                            args(("" if self.sfirst else ",") + json.dumps(pname, ensure_ascii=False) + ":"
                                 + json.dumps(v, ensure_ascii=False))
                            self.sfirst = False
                            self.sset.add(pname)
                        elif v is not _SKIP:
                            self.sheld.pop(pname, None)
                            self.sheld[pname] = v
                            self.sset.add(pname)
                        continue
                    if pname is not None and self.sdeclared.get(pname) == "string":
                        self.sset.add(pname)
                        args(("" if self.sfirst else ",") + json.dumps(pname, ensure_ascii=False) + ':"')
                        self.sfirst = False
                        self.ss, self.sval_started = "str", False
                        self._sstream = (self.display_filter.new_stream()
                                         if self.display_filter is not None and self.display_filter.is_display_field(pname)
                                         else None)
                        self._sstream_prefix = ""
                    else:
                        self.ss = "raw"
                elif stripped.startswith("</function>"):
                    self.sp += len("</function>")
                    self.ss = "function_done"
                else:
                    return out          # a tag still arriving (or trailing text): wait
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the value's leading newline is not part of it
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                    self.svstart = self.sp
                # the walk starts at the value (a quoted call's opener counts); only a close in the new text can end it
                closers = (PARAM_END, self.scloser) if self.scloser else (PARAM_END,)
                # #10203 (recover): a value the model wrote without its `</parameter>` ends at the next declared opener or at the call's end
                loose = self.snames is not None and self.scloser is None
                end = param_end(self.buf[self.svstart:], self._final, name=self.spname, allow_reopen=True,
                                names=self.snames, closer=self.scloser) \
                    if any(c in rest for c in closers) or (loose and (PARAM_START in rest or FUNC_END in rest or CALL_END in rest)) else -1
                end = end - (self.sp - self.svstart) if end >= 0 else end
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n"):
                        value = value[:-1]
                    if self._sstream is not None:
                        piece = self._stream_display_finish(value)
                    else:
                        piece = value
                    args(json.dumps(piece, ensure_ascii=False)[1:-1] + '"')
                    self.sp += end + close_len(rest, end, self.scloser)
                    self.ss = "between"
                    continue
                # an undecided </parameter> (-2) is held from its start, like a tag still arriving
                held_at = [k for k in (rest.find(c) for c in closers) if k >= 0]
                safe = min(held_at) if end == -2 and held_at else len(rest) if end == -2 else len(rest) - self._hold(rest, closers)
                if loose and not self._final:
                    # ... and so is text that may still become the end of a value that has no closer: an opener or closing tag awaiting its follower, or a tag
                    # starting at the beginning of the last line (only a tag at the start of a line can end a value; no `</parameter>` before it)
                    lh = None
                    tail = rest[rest.rfind("\n") + 1:]
                    if PARAM_START in rest or FUNC_END in rest or CALL_END in rest:
                        lh = loose_end(self.buf[self.svstart:], self._final, self.snames)
                    elif loose_tail(tail, self.snames) and _first_close(self.buf[self.svstart:]) < 0:
                        lh = ("hold", len(self.buf) - len(tail) - self.svstart)
                    if lh is not None and lh[0] == "hold":
                        safe = min(safe, max(0, lh[1] - (self.sp - self.svstart)))
                if safe > 0 and rest[safe - 1] == "\n":   # may be the trailing newline before </parameter>
                    safe -= 1
                if safe > 0:
                    chunk = rest[:safe]
                    if self._sstream is not None:
                        chunk = self._stream_display_feed(chunk)
                    if chunk:
                        args(json.dumps(chunk, ensure_ascii=False)[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "raw":
                declared = self.sdeclared.get(self.sraw_pname)
                end = param_end(rest, self._final, name=self.spname,         # the rule of parse_tool_call (#5493)
                                allow_reopen=(declared is None or _declares(declared, "string")), names=self.snames,
                                closer=self.scloser)
                if end < 0:
                    return out
                value = rest[:end]
                if value.startswith("\n"):
                    value = value[1:]
                if value.endswith("\n"):
                    value = value[:-1]
                v = coerce_value(value, declared) if self.sraw_pname is not None else _SKIP   # the note comes with the final call
                if v is not _SKIP:
                    # #5493: held until the call closes, so a parameter the model writes again (anywhere later in the
                    # call) streams once, with the value the final call has (the later write), not as two JSON keys
                    self.sheld.pop(self.sraw_pname, None)
                    self.sheld[self.sraw_pname] = v
                    self.sset.add(self.sraw_pname)
                self.sp += end + close_len(rest, end, self.scloser)
                self.ss = "between"
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """Close streamed JSON only after its call boundary has been confirmed."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str":
            if self._sstream is not None:
                flushed = self._stream_display_finish("")
                if flushed:
                    tail += json.dumps(flushed, ensure_ascii=False)[1:-1]
            tail += '"'
        elif self.ss == "raw" and self.sraw_pname is not None:   # a value the output ended inside: its text, as before
            self.sheld.pop(self.sraw_pname, None)
            self.sheld[self.sraw_pname] = self.buf[self.sp:].strip("\n")
        held = self.sheld
        if self.recover and self.sfirst and unwrap_arguments(held, self.sdeclared):   # #5804: a lone `<parameter=arguments>` object is the call's arguments
            held = held["arguments"]
        # #6285: the held parameters are the ones a repair can change (a plain string streams as it is), so the call
        # streamed to the client is the call the final event carries
        held = sanitize_json_value(repair_arguments(held, self.schemas.get(self.scall.name)))
        for k, v in held.items():               # #5493: the non-string parameters, each once, the later write
            if self.display_filter is not None:
                v = self.display_filter.convert_value(k, v)
            tail += ("" if self.sfirst else ",") + json.dumps(k) + ":" + safe_json_dumps(v, ensure_ascii=False)
            self.sfirst = False
        self.sheld = {}
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        best = 0
        size = len(text)
        for tag in tags:
            if len(tag) <= 1:
                continue
            # Only a suffix beginning with the tag's first character can match.
            # Ordinary token deltas contain no '<': one C-level search replaces
            # checking every possible prefix. Earliest candidate is the longest.
            start = text.find(tag[0], max(0, size - len(tag) + 1))
            while start >= 0 and size - start > best:
                if tag.startswith(text[start:]):
                    best = size - start
                    break
                start = text.find(tag[0], start + 1)
        return best

    def _prefixed(self, fresh: int) -> str:
        """#5409: a call written `<function=tools NAME>` (a space for the dot of `tools.NAME`) is the call NAME, and one written
        `<function=tools>` (the bare prefix) is the one declared tool that takes the call's parameters.  Rewrites the complete
        ones in self.buf to `<function=NAME>` and returns the tail of a call still arriving, which feed() holds back until the next
        delta.  Only a declared name is ever the result; with none, or with two that fit, the text is left as it was.
        `fresh`: the length of the text just added; only the end of the buffer (that and a little before it) can hold a new match,
        so a long call is not scanned again with every token."""
        held = self._opener(fresh)
        start = max(0, len(self.buf) - fresh - _PREFIX_LOOKBACK)
        buf = self.buf[start:]
        if "<function=" in buf:
            def spaced(m):
                name = m.group(2).strip()
                return f"<function={name}>" if name in self.schemas else m.group(0)
            buf = _PREFIX_SPACED.sub(spaced, buf)
            m = _PREFIX_PART.search(buf)
            if m and not held:
                held, buf = buf[m.start():], buf[:m.start()]
            if self.recover:
                def bare(m):
                    body = m.group(3)
                    names = re.findall(r"<parameter=\s*([^<>\s]+?)\s*>", body)
                    tool = None if m.group(2) in self.schemas else self._tool_by_params(names)
                    return f"{m.group(1)}<function={tool}>{body}</function>" if tool else m.group(0)
                buf = _PREFIX_BARE.sub(bare, buf)
                m = _PREFIX_BARE_OPEN.search(buf)
                if m and m.group(1) not in self.schemas and not held and len(buf) - m.start() <= RCALL_MAX:
                    held, buf = buf[m.start():], buf[:m.start()]
            if buf != self.buf[start:]:
                self.buf = self.buf[:start] + buf
        return held

    def _opener(self, fresh: int) -> str:
        """#5276: `<toolcall>` / `<tool-call>` (the opener written as text, misspelled) followed by `<function=NAME>` of a declared
        tool is `<tool_call>`, where a `<tool_call>` would open a call (in the reasoning the start of a line, outside code; in the
        answer outside code).  Prose that names the misspelled tag, or any other follower, is left as it was.  Returns the tail of
        an opener still arriving (held back by feed)."""
        start = max(0, len(self.buf) - fresh - _PREFIX_LOOKBACK)
        if "<tool" not in self.buf[start:]:
            return ""
        buf = self.buf
        pos, out = start, []
        for m in _MISSPELT_OPEN.finditer(buf, start):
            name = m.group(2).strip()
            name = self.aliases.get(name, name)
            if name in self.schemas and self._opens_at(m.start()):
                out.append(buf[pos:m.start()] + CALL_START + m.group(1) + FUNC_START + m.group(2) + ">")
                pos = m.end()
        buf = buf[:start] + "".join(out) + buf[pos:] if out else buf
        held = ""
        m = _MISSPELT_PART.search(buf, start)
        tail = buf[m.start():] if m else ""
        if not tail:                                        # the opener itself still arriving: a prefix of `<toolcall>`
            for k in range(min(len(buf), 11), 5, -1):
                if any(w.startswith(buf[-k:]) for w in ("<toolcall>", "<tool-call>")) and buf[-k:] != "<tool_":
                    tail = buf[-k:]
                    break
        if tail:
            held, buf = tail, buf[:len(buf) - len(tail)]
        self.buf = buf
        return held

    def _tool_by_params(self, names: list[str]) -> str | None:
        """The one declared tool whose properties hold every one of `names` and whose required parameters are all in them."""
        found = []
        for tname, schema in self.schemas.items():
            params = (schema or {}).get("parameters") or {}
            props = params.get("properties") or {}
            if names and all(n in props for n in names) and all(r in names for r in params.get("required") or []):
                found.append(tname)
        return found[0] if len(found) == 1 else None

    def feed(self, delta: str) -> list[Event]:
        if self._held:
            delta, self._held = self._held + delta, ""
        self.buf += delta
        if self.schemas and delta:
            self._held = self._prefixed(len(delta))
        return self._feed()

    def feed_token(self, piece: str, *, is_special: bool = False) -> list[Event]:
        """Feed one decoded token; when `is_special=True` on a dedicated `</think>` token (e.g. Qwen4 248069),
        close reasoning directly without running the text-quoting heuristic on that token."""
        if not is_special or THINK_END not in piece:
            return self.feed(piece)
        # #12756: flush any buffered _prefixed() tail before a real special </think> token and skip _prefixed()
        # re-holding on this call so the special </think> is never tucked back into _held with is_special stripped.
        if self._held:
            self.buf += self._held
            self._held = ""
        self.buf += piece
        prev = self._special_think_tail
        self._special_think_tail = len(piece) - piece.index(THINK_END)
        try:
            return self._feed()
        finally:
            self._special_think_tail = prev

    def _feed(self) -> list[Event]:
        out: list[Event] = []
        while True:
            if self.state == "rcall":
                # #804: a `<tool_call>` inside the reasoning, with tools declared.  It is held whole (never streamed
                # as a call) until it ends: a declared name is then a tool call, anything else stays reasoning text.
                lead = 0 if self.rkind in ("bare", "invoke") else len(FUNCTION_CALLS_START) if self.rkind == "fc" else len(CALL_START)
                body = self.buf[lead:]
                think = body.find(THINK_END)
                # Claude's `<invoke name="T">...</invoke>` dialect inside the reasoning (bare, `<function_calls>` or `<tool_call>`)
                s = body.lstrip()
                m_open = _INVOKE_OPEN.match(s) if self.recover else None
                is_invoke = self.rkind in ("invoke", "fc") or (
                    self.rkind == "call" and m_open is not None and s[m_open.end():].lstrip(" \t")[:1] in ("", "\n", "<")
                )
                if is_invoke:
                    m_end = _INVOKE_END.search(body)
                    if m_end is not None and (think < 0 or think >= m_end.end()):
                        end, drop = m_end.end(), 0
                        if self.rkind == "call":
                            rest = body[end:]
                            tail = rest.lstrip()
                            if not self._final and len(body) <= RCALL_MAX and (not tail or CALL_END.startswith(tail)):
                                return out
                            if tail.startswith(CALL_END):
                                drop = len(rest) - len(tail) + len(CALL_END)
                        call = None
                        try:
                            if m_open is not None:
                                name = self.aliases.get(m_open.group(1), m_open.group(1))
                                if self._callable(name):
                                    call = parse_tool_call(invoke_to_template(body[:end]), self.schemas.get(name), self.notes, recover=True)
                                    call.name = name
                        except (ValueError, AttributeError):
                            call = None
                        raw = self.buf[:lead + end + drop]
                        if call is not None or self.pending:
                            self.pending.append([raw, call])    # settled by what follows it (see __init__)
                        else:
                            out.append(Event("reasoning", self._track(raw)))
                            self.rfc = False
                        self.buf = body[end + drop:]
                        self.state, self.rkind = "reasoning", ""
                        continue
                    if think >= 0:                              # the thinking ended inside it: it never was a call
                        out += self._release(False)
                        out.append(Event("reasoning", self._track(self.buf[:lead + think])))
                        self.buf = body[think:]
                        self.state, self.rkind, self.rfc = "reasoning", "", False
                    elif len(body) > RCALL_MAX:                 # a tag in the prose that never closes: stop holding the thinking back
                        out += self._release(False)
                        out.append(Event("reasoning", self._track(self.buf)))
                        self.buf = ""
                        self.state, self.rkind, self.rfc = "reasoning", "", False
                    else:
                        return out
                    continue
                end, drop = call_end(body, self._final, hold=False), len(CALL_END)
                f = function_end(body, final=self._final)               # #4427: as in the answer, a following call opener confirms an omitted closer
                if f >= 0 and (end < 0 or f < end) and re.match(r"<tool_call>\s*<function=\s*[^<>\s]+\s*>", body[f:].lstrip()):
                    end, drop = f, 0
                if self.rkind == "bare":
                    end, drop = f, 0                 # ... it ends at its own `</function>`
                if end >= 0 and (think < 0 or think >= end):
                    call = None
                    try:
                        name = body[:end].strip()[len("<function="):].split(">", 1)[0].strip()
                        name = self.aliases.get(name, name)
                        if self._callable(name):
                            call = parse_tool_call(body[:end], self.schemas.get(name), self.notes, recover=self.recover)
                            call.name = name
                    except ValueError:
                        pass
                    raw = self.buf[:lead + end + drop]
                    if call is not None or self.pending:
                        self.pending.append([raw, call])    # settled by what follows it (see __init__)
                    else:
                        out.append(Event("reasoning", self._track(raw)))
                    self.buf = body[end + drop:]
                    self.state, self.rkind = "reasoning", ""
                elif think >= 0:                     # the thinking ended inside it: it never was a call
                    out += self._release(False)
                    out.append(Event("reasoning", self._track(self.buf[:lead + think])))
                    self.buf = body[think:]
                    self.state, self.rkind, self.rfc = "reasoning", "", False
                elif len(body) > RCALL_MAX:          # a tag in the prose that never closes: stop holding the thinking back
                    out += self._release(False)
                    out.append(Event("reasoning", self._track(self.buf)))
                    self.buf = ""
                    self.state, self.rkind, self.rfc = "reasoning", "", False
                else:
                    return out
            elif self.state == "reasoning":
                if self.pending:
                    # calls wait for what follows: more calls or whitespace keep them, `</think>` makes them acts,
                    # any other text means they were quoted
                    stripped = self.buf.lstrip()
                    if len(stripped) < len(self.buf):
                        self.pending[-1][0] += self.buf[:len(self.buf) - len(stripped)]
                        self.buf = stripped
                    if not self.buf:
                        return out
                    if self.rfc:
                        if self.buf.startswith(FUNCTION_CALLS_END):
                            self.pending[-1][0] += FUNCTION_CALLS_END
                            self.buf = self.buf[len(FUNCTION_CALLS_END):]
                            self.rfc = False
                            continue
                        if self.buf.startswith("<invoke "):
                            m = _INVOKE_OPEN.match(self.buf)
                            if m:
                                if self._callable(m.group(1)):
                                    self.state, self.rkind = "rcall", "invoke"
                                    continue
                            elif _INVOKE_PART.match(self.buf) and "\n" not in self.buf:
                                return out
                        if FUNCTION_CALLS_END.startswith(self.buf) or "<invoke ".startswith(self.buf):
                            return out
                    bare = self._bare_in_reasoning() if self.recover and self.schemas else None
                    dialect = self._dialect_opener() if self.recover and self.schemas else None
                    if self.buf.startswith(CALL_START):
                        self.state, self.rkind, self.rfc = "rcall", "call", False
                    elif bare is not None and bare[0] == 0:          # #5804: a bare `<function=` call after a call
                        if not bare[1]:
                            return out
                        self.state, self.rkind, self.rfc = "rcall", "bare", False
                    elif dialect is not None and dialect[0] == 0:    # #6022: Claude's `<function_calls>` / `<invoke>` after a call
                        if dialect[1] == "hold":
                            return out
                        self.state, self.rkind = "rcall", dialect[1]
                        self.rfc = dialect[1] == "fc"
                    elif self.buf.startswith(THINK_END) and (
                            not self.strict_think_end or self._force_think_end
                            or (self._special_think_tail is not None and len(self.buf) == self._special_think_tail)):
                        out += self._release(True)
                    elif CALL_START.startswith(self.buf) or THINK_END.startswith(self.buf) \
                            or (self.recover and self.schemas and (
                                (bare is None and FUNC_START.startswith(self.buf))
                                or (dialect is None and (FUNCTION_CALLS_START.startswith(self.buf) or "<invoke ".startswith(self.buf))))):
                        return out
                    else:
                        out += self._release(False)
                    continue
                i = self.buf.find(THINK_END)
                tool = self.buf.find(CALL_START) if self.schemas else -1
                bare = self._bare_in_reasoning() if self.recover and self.schemas else None
                dialect = self._dialect_opener() if self.recover and self.schemas else None
                if bare is not None and (i < 0 or bare[0] < i) and (tool < 0 or bare[0] < tool) and (dialect is None or bare[0] < dialect[0]):
                    # #5804 (recover): a declared tool's `<function=NAME>` at the start of a line, outside code, is a call in the reasoning too
                    if bare[0]:
                        out.append(Event("reasoning", self._track(self.buf[:bare[0]])))
                        self.buf = self.buf[bare[0]:]
                    if not bare[1]:                  # the name has not arrived: held
                        return out
                    self.state, self.rkind = "rcall", "bare"
                    continue
                if dialect is not None and (i < 0 or dialect[0] < i) and (tool < 0 or dialect[0] < tool) and (bare is None or dialect[0] < bare[0]):
                    # #6022 (recover): Claude's `<function_calls>` / bare `<invoke name="T">` at the start of a line, outside code, in the reasoning
                    p, what = dialect
                    if p:
                        out.append(Event("reasoning", self._track(self.buf[:p])))
                        self.buf = self.buf[p:]
                    if what == "hold":               # the opener or its name has not arrived: held
                        return out
                    self.state, self.rkind = "rcall", what
                    self.rfc = what == "fc"
                    continue
                if tool >= 0 and (i < 0 or tool < i):
                    inline = False
                    if self.recover and not self._ok_at(tool):
                        inline = self._inline_open(tool)      # #10174: a call written right behind prose, on the same line
                        if inline is None:
                            return out                        # held, prose and tag, until its `<function=` has arrived
                    if tool:
                        out.append(Event("reasoning", self._track(self.buf[:tool])))
                    if inline or self._opener_ok():
                        self.buf = self.buf[tool:]
                        self.state, self.rkind = "rcall", "call"
                    else:                            # mid-sentence, in a fence or in inline code: a quote
                        out.append(Event("reasoning", self._track(CALL_START)))
                        self.buf = self.buf[tool + len(CALL_START):]
                    continue
                if i < 0:
                    tags = (THINK_END, CALL_START, FUNC_START, FUNCTION_CALLS_START, "<invoke ") if self.recover else (THINK_END, CALL_START)
                    keep = self._hold(self.buf, tags if self.schemas else (THINK_END,))
                    if len(self.buf) > keep:
                        out.append(Event("reasoning", self._track(self.buf[:len(self.buf) - keep])))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                is_special_end = self._special_think_tail is not None and (len(self.buf) - i) == self._special_think_tail
                if self.strict_think_end and not (self._force_think_end or is_special_end):
                    quoted = True                    # #10440: tokenizer has a dedicated </think> token ID; literal text </think> stays in reasoning
                else:
                    quoted = False if (self._force_think_end or is_special_end) else self._quoted_think_end(i)
                if quoted is None:                   # held like a partial tag until the character after it is here
                    if i:
                        out.append(Event("reasoning", self._track(self.buf[:i])))
                        self.buf = self.buf[i:]
                    return out
                if quoted:                           # #537: a quoted `</think>` is reasoning text
                    out.append(Event("reasoning", self._track(self.buf[:i + len(THINK_END)])))
                    self.buf = self.buf[i + len(THINK_END):]
                    continue
                if i:
                    out.append(Event("reasoning", self._track(self.buf[:i])))
                self.buf = self.buf[i + len(THINK_END):]
                self.state, self.lead, self.after_think = "content", True, True
                self._reset_track()                               # the answer's own text starts here
            elif self.state == "content":
                if self.lead:                                   # newlines right after </think> or a call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(CALL_START) if self.parse_tools else -1
                stray = self._stray_think_at() if self.after_think else -1
                if stray >= 0 and (i < 0 or stray < i):
                    # #4077: the reasoning ended at a `</think>` the model wrote while thinking (quoting the format on a
                    # line of its own), and this is the one that ends it.  What came between was reasoning, already sent
                    # as the answer; the tag is dropped and the text after it starts over, so a call that follows is
                    # not taken for a quote by the code fence or backtick the reasoning left open.
                    if stray:
                        out.append(Event("content", self._track(self.buf[:stray])))
                    self.buf = self.buf[stray + len(THINK_END):]
                    self._reset_track()
                    self.lead = True
                    self.stray_think += 1
                    continue
                b, decided = self._bare_opener() if self.recover and self.schemas else (-1, False)
                if b >= 0 and (i < 0 or b < i):
                    # recover: <function=NAME> alone at the start of a line - the call without its <tool_call>.
                    # Until the name has arrived it is held.
                    j = b
                    while j > 0 and self.buf[j - 1] in "\n \t":     # the line break and an indent before the opener
                        j -= 1
                    if j > 0 and self.buf[:j].strip():
                        out.append(Event("content", self._track(self.buf[:j])))
                    if not decided:
                        self.buf = self.buf[j:]
                        return out
                    self.buf = self.buf[b:]
                    self.state, self.bare = "call", True
                    continue
                dialect = self._dialect_opener() if self.recover and self.schemas else None
                if dialect is not None and (i < 0 or dialect[0] < i):
                    # #6022 (recover): Claude's dialect without the template's wrapper - `<function_calls>` around `<invoke>`, or a bare `<invoke name="T">`
                    # alone at the start of a line (a declared tool): the wrapper is put in front and the "invoke" state reads it
                    p, what = dialect
                    if what == "hold":
                        j = p
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                        return out
                    if what == "fc":
                        self.buf = self.buf[:p] + CALL_START + self.buf[p + len(FUNCTION_CALLS_START):]
                        q = self.buf.find(FUNCTION_CALLS_END, p)
                        if q >= 0:
                            self.buf = self.buf[:q] + CALL_END + self.buf[q + len(FUNCTION_CALLS_END):]
                    else:
                        self.buf = self.buf[:p] + CALL_START + "\n" + self.buf[p:]
                    continue
                if i < 0:
                    # Hold a partial tag AND the newlines before it: if a tool call follows, they are dropped,
                    # so emitting them early would make streamed and whole outputs differ.
                    if self.parse_tools:
                        tags = (CALL_START, THINK_END) if self.after_think else (CALL_START,)
                        if self.recover and self.schemas:
                            tags += (FUNCTION_CALLS_START, "<invoke ")
                        # the start of a closing tag waits for the next characters too, so a reply that ends on one ("\n</"
                        # after its calls) can drop it at finish() instead of having already sent it
                        tags += _CLOSING_HOLD
                    else:                                        # tool_choice "none": no call can open here, only a stray `</think>` can
                        tags = (THINK_END,) if self.after_think else ()
                    j = len(self.buf) - self._hold(self.buf, tags)
                    if self.recover and self.schemas:            # a line that may be becoming a bare <function=
                        k = self.buf.rfind("\n") + 1
                        tail = self.buf[k:]
                        opener = tail.lstrip(" \t")         # indented like _opener_ok allows: whole parsing takes it
                        if tail and FUNC_START.startswith(opener) and self._ok_at(k + len(tail) - len(opener)):
                            j = min(j, k)
                    while tags and j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # #1058: an opener inside a code fence or inline code is text (a quoted example), never a call.  The
                # text before it decides, so streamed and whole outputs agree.  Mid-sentence openers still count.
                snap = self._snap()
                self._track(self.buf[:i])
                in_code = self._in_code()
                self._restore(snap)
                if in_code:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                # A call is `<tool_call>` and then (after whitespace) `<function=`; the tag with anything else after
                # it is prose that names the format ("I'll use a <tool_call> block") - content, not a malformed call
                # that ends the request.  Until its follower has arrived it is held, like a partial tag.
                body_start = i + len(CALL_START)
                after = self.buf[body_start:].lstrip()
                if self.recover:
                    # recover: repeated `<tool_call>` openers (e.g. `<tool_call><tool_call>\n<function=...>`) are skipped
                    # only if a valid call follows; non-call prose or cut-off output keeps every tag verbatim.
                    while after.startswith(CALL_START):
                        body_start = len(self.buf) - len(after) + len(CALL_START)
                        after = self.buf[body_start:].lstrip()
                    if after and CALL_START.startswith(after):
                        j = i
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                            self.buf = self.buf[j:]
                        return out
                if self.recover and self.schemas and after.startswith("<i"):
                    # #5969 (recover): Claude's `<invoke name="NAME">` dialect for a declared tool, its opener ending its
                    # line: held whole as the "invoke" state reads it (a cut one, an undeclared name, or prose that only
                    # names the tag - more text on the opener's line - stays the text it is)
                    m = _INVOKE_OPEN.match(after)
                    line_end = after[m.end():].lstrip(" \t")[:1] if m else ""
                    if m and not line_end:
                        return out                       # what follows the opener decides
                    if m and line_end == "\n" and self._callable(m.group(1)):
                        if i and self.buf[:i].strip():
                            out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                        self._call_open = self.buf[i:body_start]
                        self.buf = self.buf[body_start:]
                        self.state = "invoke"
                        continue
                    if not m and _INVOKE_PART.match(after) and "\n" not in after:
                        j = i
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                            self.buf = self.buf[j:]
                        return out
                if self.schemas and not after.startswith(FUNC_START):
                    loose = self._loose_open(after)
                    if loose == "wait":                  # may still become one: held like a partial tag
                        j = i
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                            self.buf = self.buf[j:]
                        return out
                    if loose:                            # #3441: `<=NAME>` etc. is `<function=NAME>`
                        at = len(self.buf) - len(after)
                        self.buf = self.buf[:at] + FUNC_START + loose[0] + ">" + after[loose[1]:]
                        continue
                kind = self._follower(after) if self.recover else None
                if (after.startswith("<") and kind is None and not FUNC_START.startswith(after)
                        and not after.startswith(FUNC_START)):
                    self.unread += 1
                if kind in ("param", "json", "missing"):
                    raw_lead = self.buf[:i]
                    if i and raw_lead.strip():
                        stripped = raw_lead.rstrip("\n")
                        self._json_lead = raw_lead[len(stripped):] if kind == "json" else ""
                        out.append(Event("content", self._track(stripped)))
                    else:
                        self._json_lead = raw_lead if kind == "json" else ""
                    self._call_open = self.buf[i:body_start]
                    rest = self.buf[body_start:]
                    if kind == "param":                  # <parameter=NAME> as the opener: the call's <function=NAME>
                        at = len(rest) - len(after)
                        rest = rest[:at] + FUNC_START + after[len(PARAM_START):]
                    elif kind == "missing":              # `function=NAME>`: the opening angle bracket was dropped
                        match = _MISSING_FUNC_OPEN.match(after)
                        at = len(rest) - len(after)
                        rest = rest[:at] + FUNC_START + match.group(1) + ">" + after[match.end():]
                    self.buf = rest
                    self.state = "json" if kind == "json" else "call"
                    continue
                if kind == "wait":
                    after = ""
                cut = re.match(r"<function=([^<>\s]+)[ \t]*\n", after) if self.recover else None
                if cut and self.aliases.get(cut.group(1), cut.group(1)) in self.schemas:
                    # #6032 R6 (recover): `<function=NAME` + line break - the `>` left out - of a declared tool
                    at = len(self.buf) - len(after)
                    self.buf = self.buf[:at] + FUNC_START + cut.group(1) + ">\n" + after[cut.end():]
                    continue
                is_call = re.match(r"<function=(\s*[^<>\s]+\s*)>", after)
                if is_call:
                    raw_name = is_call.group(1)
                    name = raw_name.strip()
                    name = self.aliases.get(name, name)
                    if raw_name != raw_name.strip() and name not in self.schemas:
                        is_call = None     # only declared names gain whitespace normalization
                is_partial = FUNC_START.startswith(after) or re.fullmatch(r"<function=\s*[^<>\s]*\s*", after)
                if not is_call and not is_partial:
                    out.append(Event("content", self._track(self.buf[:body_start])))
                    self.buf = self.buf[body_start:]
                    continue
                if not is_call:
                    j = i
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                if self.schemas or self.declared_only:
                    # #3075: a call counts only for a declared tool; the name must be complete to tell
                    gt = after.find(">")
                    nl = after.find("\n")
                    if gt < 0 and nl < 0:
                        j = i
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                            self.buf = self.buf[j:]
                        return out
                    if gt >= 0 and (nl < 0 or gt < nl) and not self._callable(after[len(FUNC_START):gt].strip()):
                        self.unread += 1                 # logged by the server: otherwise "the model ignored my tool" is the only clue
                        if len(self.unread_names) < 5:
                            self.unread_names.append(after[len(FUNC_START):gt].strip()[:80])
                        out.append(Event("content", self._track(self.buf[:body_start])))
                        self.buf = self.buf[body_start:]
                        continue
                if i and self.buf[:i].strip():
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                self._call_open = self.buf[i:body_start]
                self.buf = self.buf[body_start:]
                self.state = "call"
            elif self.state == "json":
                # recover: `{"name": ..., "arguments": {...}}` inside the wrapper is the call once its </tool_call> has
                # arrived and it names a declared tool; anything else is the text it is
                i = self.buf.find(CALL_END)
                if i < 0:
                    return out
                call = json_tool_call(self.buf[:i].strip(), self.schemas)
                lead_nl, self._json_lead = getattr(self, "_json_lead", ""), ""
                opener, self._call_open = self._call_open, CALL_START
                if call is None:
                    self.unread += 1
                    out.append(Event("content", self._track(lead_nl + opener + self.buf[:i + len(CALL_END)])))
                else:
                    out.append(self._emit_call(call))
                self.buf = self.buf[i + len(CALL_END):]
                self.state, self.lead = "content", call is not None
            elif self.state == "invoke":
                # #5969 (recover): `<invoke name="T">` + `<parameter name="K">V</parameter>` ... `</invoke>`, its
                # `</tool_call>` after it or left out at the end of the output: read in the template's form; a body that
                # does not read, or one the output ends inside, is the text it is
                m = _INVOKE_END.search(self.buf)
                if m is None:
                    return out                          # not whole yet; at the end, finish() returns it as text
                rest = self.buf[m.end():]
                tail = rest.lstrip()
                if not tail and not self._final:
                    return out                          # its `</tool_call>` may still come
                if tail and (CALL_END.startswith(tail) or FUNCTION_CALLS_END.startswith(tail)) and not self._final:
                    return out
                closer = CALL_END if tail.startswith(CALL_END) else FUNCTION_CALLS_END if tail.startswith(FUNCTION_CALLS_END) else None   # #6022: `</function_calls>` too
                drop = len(rest) - len(tail) + len(closer) if closer else 0
                raw = self.buf[:m.end()]
                call = None
                try:
                    name = _INVOKE_OPEN.match(raw.lstrip()).group(1)
                    name = self.aliases.get(name, name)
                    call = parse_tool_call(invoke_to_template(raw), self.schemas.get(name), self.notes, recover=True)
                    call.name = name
                except (ValueError, AttributeError):
                    call = None
                opener, self._call_open = self._call_open, CALL_START
                if call is None:
                    out.append(Event("content", self._track(opener + raw + (CALL_END if drop else ""))))
                else:
                    out.append(self._emit_call(call))
                self.buf = self.buf[m.end() + drop:]
                self.state, self.lead = "content", call is not None
            else:
                drop = None
                if self.bare:                       # no wrapper: the call ends at its </function>; a stray
                    i = self._function_end()        # </tool_call> after it is the wrapper's closer, dropped
                    if i >= 0:
                        after = self.buf[i:].lstrip()
                        if after.startswith(CALL_END):
                            drop = len(self.buf[i:]) - len(after) + len(CALL_END)
                        elif after and not CALL_END.startswith(after):
                            drop = 0
                else:
                    i = self._wrapped_call_end()
                    if i >= 0:
                        drop = len(CALL_END)
                    # Only a following call opener confirms an omitted wrapper closer.
                    f = self._function_end()
                    nxt = self.buf[f:].lstrip() if f >= 0 else ""
                    if re.match(r"<tool_call>\s*<function=\s*[^<>\s]+\s*>", nxt):
                        i, drop = f, 0
                    if self.recover:                # a batch in one wrapper: the next call follows </function>
                        if nxt.startswith(PARAM_START) and self._follower(nxt) == "param":
                            at = len(self.buf) - len(nxt)
                            self.buf = self.buf[:at] + FUNC_START + nxt[len(PARAM_START):]
                            nxt = self.buf[at:]
                        if nxt.startswith(FUNC_START):
                            i, drop, self.batch = f, 0, True
                if self.stream_tools:
                    if i >= 0:
                        whole, self.buf = self.buf, self.buf[:i]     # scan only the body
                        final, self._final = self._final, True      # the structural walk confirmed this body's boundary
                        try:
                            out += self._scan()
                            out += self._close_scan()
                        finally:
                            self.buf, self._final = whole, final
                    else:
                        out += self._scan()
                if i < 0 or drop is None:
                    if self.stream_tools:
                        self._compact_scan_body()
                    return out
                body = self.buf[:i]
                self.buf = self.buf[i + drop:]
                batch, self.batch = self.batch, False
                out += self._finish_call(body)
                if batch and out[-1].kind == "tool_call":
                    self.state, self.lead = "call", False

    def finish(self, reason: str | None = None) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content; one that was
        already announced stays unfinished: its JSON is not closed and no "tool_call" follows it, #211).  `reason` is
        how the turn ended: calls waiting from the reasoning become real calls only on a natural stop (None = stop);
        a turn cut by max tokens (or cancelled, or failed) keeps them as reasoning text (#1058)."""
        out = []
        self._restore_scan_body()               # #4686: the call body moved out while it streamed comes back first
        if self._held:
            self.buf, self._held = self.buf + self._held, ""
        self._final = True                      # Decide boundaries held by #4078 and #4701 at the end of the turn.
        if self.buf and self.state in ("call", "rcall", "invoke"):
            out += self.feed("")
        # The final feed may compact a still-incomplete streamed call again.
        self._restore_scan_body()
        if self.state == "rcall" and self.rkind in ("call", "bare") and reason in (None, "stop"):
            # #4427: a call in the reasoning whose `</function>` is the end of the output (the `</tool_call>` left out)
            # is as whole as one in the answer: it waits for the turn's end like the others
            body = self.buf[0 if self.rkind == "bare" else len(CALL_START):]
            f = function_end(body, final=True)
            name = body.lstrip()[len(FUNC_START):].split(">", 1)[0].strip() if f >= 0 else ""
            name = self.aliases.get(name, name)
            if f >= 0 and not body[f:].strip() and self._callable(name):
                try:
                    call = parse_tool_call(body[:f], self.schemas.get(name), self.notes, recover=self.recover)
                    call.name = name
                    self.pending.append([self.buf, call])
                    self.buf, self.state, self.rkind = "", "reasoning", ""
                except ValueError:
                    pass
        if self.state == "rcall":               # OutputParser.feed: a subclass's feed has had its say before finish
            out += OutputParser.feed(self, "")
        if self.pending:
            out += self._release(reason in (None, "stop") and self.state == "reasoning" and not self.buf)
        if self.state == "call":
            out += OutputParser.feed(self, "")
            self._restore_scan_body()
        if self.state == "call" and self.bare and function_end(self.buf, self._call_names(), True) >= 0:
            i = function_end(self.buf, self._call_names(), True)          # recover: a bare call is whole at its </function>
            body, rest = self.buf[:i], self.buf[i:].strip()
            self.buf = ""
            out += self._finish_call(body)
            if rest and not CALL_END.startswith(rest):
                out.append(Event("content", self._track(rest)))
            return out
        if self.state == "call" and self.stream_tools and self.scall is not None:
            out += self._scan()                 # the output ended inside a call that was already announced
            if self.ss == "function_done" and not self.buf[self.sp:].strip() and reason in (None, "stop"):
                # A natural end immediately after </function> retains native streaming recovery.
                out += self._close_scan()
                call = self.scall
                try:            # the final event carries the call's arguments, as the one _finish_call sends does
                    call = parse_tool_call(self.buf, self.schemas.get(call.name), self.notes, recover=self.recover)
                    call.name, call.id = self.scall.name, self.scall.id
                except ValueError as e:
                    if "no readable parameter" in str(e):
                        call = None             # #6032 R5: never run with no arguments (it stays announced, unfinished)
                if call is not None:
                    out.append(self._emit_call(call))
            elif self.ss == "function_done":
                out.append(Event("content", self._track(self._call_open + self.buf)))
            self._call_open = CALL_START
            self.buf = ""
            self._reset_scan()
            return out
        if self.state == "reasoning" and self.buf == THINK_END:   # the output ends on a held `</think>`: its end
            self.buf, self.state = "", "content"
        if self.parse_tools and self.state == "content" and reason in (None, "stop") and _closing_tag_stub(self.buf):
            # a reply that ends on the first characters of a closing tag it never wrote out ("\n</" after its calls, seen
            # with Qwen4-35B-A3B through OpenCode): held as a possible tag, it would come out here as the answer's last
            # text, a lone "</" in the chat; an answer never ends on a bare closing tag's first characters
            self.buf = ""
        if self.buf:
            # an unfinished call inside the reasoning (#804) is reasoning text, never a call
            kind = {"reasoning": "reasoning", "rcall": "reasoning", "content": "content"}.get(self.state, "content")
            text = self._call_open + self.buf if self.state in ("call", "json", "invoke") and not self.bare else self.buf
            self._call_open = CALL_START
            out.append(Event(kind, text))
            self.buf = ""
            if self.state == "rcall":
                self.state, self.rkind, self.rfc = "reasoning", "", False
        return out

    def _stream_display_feed(self, chunk: str) -> str:
        """Feed a streamed display-field string chunk through self._sstream, skipping conversion if the value starts
        like a path or URL (matching ToolArgDisplayFilter._looks_like_path)."""
        from serve.server_parts.opencc_filter import _looks_like_path
        if self._sstream_prefix is not None:
            buf = self._sstream_prefix + chunk
            # Wait up to 8 ASCII chars to recognize scheme prefixes like `https://` or drive paths like `C:\`.
            if len(buf) < 8 and buf.isascii() and not _looks_like_path(buf) and " " not in buf:
                self._sstream_prefix = buf
                return ""
            self._sstream_prefix = None
            if _looks_like_path(buf):
                self._sstream = None
                return buf
            return self._sstream.feed(buf)
        return self._sstream.feed(chunk)

    def _stream_display_finish(self, tail: str) -> str:
        """Finish a streamed display-field string value, flushing self._sstream and resetting stream state."""
        from serve.server_parts.opencc_filter import _looks_like_path
        filt = self._sstream
        prefix = self._sstream_prefix
        self._sstream = None
        self._sstream_prefix = None
        if prefix is not None:
            whole = prefix + tail
            if _looks_like_path(whole):
                return whole
            return filt.feed(whole) + filt.flush()
        return filt.feed(tail) + filt.flush()

    def _emit_call(self, call: ToolCall) -> Event:
        """Emit a tool_call event, converting display-field arguments when display_filter is active."""
        if self.display_filter is not None and call is not None and isinstance(call.arguments, dict):
            call.arguments = self.display_filter.convert_obj(call.arguments)
        return Event("tool_call", call=call)

    def _finish_call(self, body: str) -> list[Event]:
        """A whole call body in the template's form -> its tool_call event.  With recover, one that still does not
        parse is the text it is instead of an error that ends the request."""
        raw_name = body.strip()[len(FUNC_START):].split(">", 1)[0]
        name = raw_name.strip()
        name = self.aliases.get(name, name)
        bare, self.bare = self.bare, False
        opener, self._call_open = self._call_open, CALL_START
        try:
            if raw_name != raw_name.strip() and name not in self.schemas:
                raise ValueError("whitespace tool name is not declared")
            call = parse_tool_call(body, self.schemas.get(name), self.notes, recover=self.recover)
            call.name = name
        except ValueError:
            if not self.recover:
                raise
            self._reset_scan()
            self.state = "content"
            return [Event("content", self._track(body if bare else opener + body + CALL_END))]
        if self.scall is not None:
            call.id = self.scall.id
        req_fields = ((self.schemas.get(call.name) or {}).get("parameters") or {}).get("required") or []
        if req_fields and isinstance(call.arguments, dict):
            missing = [r for r in req_fields if r not in call.arguments]
            if missing:
                self.missing_required.append({"name": call.name, "missing": missing})
        self._reset_scan()
        self.state, self.lead = "content", True
        return [self._emit_call(call)]


class JsonOutputParser(OutputParser):
    """The parser for a model whose chat template tells it to write each call as JSON inside the wrapper:
    `<tool_call>\n{"name": NAME, "arguments": {...}}\n</tool_call>` (Qwen3, Hermes).  OutputParser already reads that form, but only
    as a recovery for a model that drifted off the XML form; for a JSON template it is the form itself, so it is read whether or
    not the server's tool_call_recovery is on.  Everything else (reasoning, code fences, declared-tool rules) is OutputParser's."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False,
                 parse_tools: bool = True):
        super().__init__(thinking=thinking, tools=tools, stream_tools=stream_tools, recover=True,
                         declared_only=declared_only, deferred=deferred, parse_tools=parse_tools)


class Hy4OutputParser(OutputParser):
    """The parser for Hy4-Flash: the model writes its reasoning and its calls with tagged tokens (`<think:opensource>`, `<tool_calls:opensource>`, `<arg_key:opensource>` ...);
    serve/hy4_dialect.py turns them into the form OutputParser reads as the text arrives, and everything else (reasoning, content, declared-tool rules, recovery) is
    OutputParser's.  A call is in the declared-tool form once translated, so the recovery that reads a drifted opener is on, as for the JSON form."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False,
                 parse_tools: bool = True):
        super().__init__(thinking=thinking, tools=tools, stream_tools=stream_tools, recover=recover,
                         declared_only=declared_only, deferred=deferred, parse_tools=parse_tools)
        from serve import hy4_dialect
        self._dialect = hy4_dialect.Hy4Dialect(parse_tools=parse_tools)

    @classmethod
    def tool_call_openers(cls) -> tuple[str, ...]:               # the dialect's own openers (both :opensource and :6124c78e)
        from serve import hy4_dialect                            # (imported here, as in __init__: no eager cycle)
        return (*hy4_dialect.CALLS_TAGS, *hy4_dialect.CALL_TAGS)

    @property
    def has_tool_markup_to_finalize(self) -> bool:
        return self._dialect.state == "text" and not self._dialect.buf and super().has_tool_markup_to_finalize

    def feed(self, delta: str) -> list[Event]:
        return super().feed(self._dialect.feed(delta))

    def finish(self, reason: str | None = None) -> list[Event]:
        tail = self._dialect.feed("", final=True)
        out = super().feed(tail) if tail else []
        return out + super().finish(reason)


class Ling32OutputParser(OutputParser):
    """The parser for Ling-3.2-Air: the model writes its calls as `<tool_call>NAME\\n<arg_key>K</arg_key>\\n<arg_value>V</arg_value>\\n</tool_call>` and its reasoning as
    `<think>...</think>`; serve/ling32_dialect.py turns the first into the form OutputParser reads as the text arrives, and everything else (reasoning, content, declared-tool
    rules, recovery) is OutputParser's.  Thinking ON ends the prompt with `<think>`, so the reply starts in the reasoning state (`thinking=True`); OFF starts in the answer."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False,
                 parse_tools: bool = True):
        super().__init__(thinking=thinking, tools=tools, stream_tools=stream_tools, recover=recover,
                         declared_only=declared_only, deferred=deferred, parse_tools=parse_tools)
        from serve import ling32_dialect
        self._dialect = ling32_dialect.Ling32Dialect(thinking=thinking, parse_tools=parse_tools)

    @classmethod
    def tool_call_openers(cls) -> tuple[str, ...]:               # the dialect's own opener
        from serve import ling32_dialect                         # (imported here, as in __init__: no eager cycle)
        return (ling32_dialect.CALL,)

    def feed(self, delta: str) -> list[Event]:
        return super().feed(self._dialect.feed(delta))

    def finish(self, reason: str | None = None) -> list[Event]:
        tail = self._dialect.feed("", final=True)
        out = super().feed(tail) if tail else []
        return out + super().finish(reason)


class NemochonkOutputParser(JsonOutputParser):
    """The parser for NemoChonk-Nano-95B-A7B: the model writes `[THINK]..[/THINK]` for its reasoning and `[TOOL_CALLS]NAME[ARGS]{json}` for each call (serve/nemochonk_dialect.py).  The
    dialect splits the stream into reasoning and content chunks and writes a whole call as `<tool_call><function=NAME><arguments>{json}</arguments></function></tool_call>` (the arguments keep
    their types; parse_tool_call reads that form in recovery mode, which this parser always has on).  The reply starts in the content state: the model opens its own `[THINK]`.

    EVERY feed reaches OutputParser.feed, empty ones too: OutputParser.finish() flushes a held call by feeding "" (#4701), and a subclass that skips an empty feed leaves a final call as raw content
    (the community dialect's bug, PR #10138)."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False,
                 parse_tools: bool = True):
        super().__init__(thinking=False, tools=tools, stream_tools=stream_tools, recover=True,
                         declared_only=declared_only, deferred=deferred, parse_tools=parse_tools)
        from serve import nemochonk_dialect
        self._dialect = nemochonk_dialect.NemochonkDialect(stream_args=stream_tools, parse_tools=parse_tools)
        self._live_call: ToolCall | None = None
        self.wrap_up = nemochonk_dialect.WRAP_UP                     # what closes the thinking when its budget is spent
        self.wrap_up_short = nemochonk_dialect.WRAP_UP_SHORT

    def open_thinking(self) -> None:
        """The prompt ended with `[THINK]` (nemochonk_dialect.THINK_FIRST): the reply starts inside the block."""
        self._dialect.open_thinking()

    @classmethod
    def tool_call_openers(cls) -> tuple[str, ...]:               # the dialect's own opener ([TOOL_CALLS])
        from serve import nemochonk_dialect                      # (imported here, as in __init__: no eager cycle)
        return (nemochonk_dialect.CALLS,)

    @property
    def reasoning_now(self) -> bool:
        """The model is inside a `[THINK]` block (the base parser's own state stays "content": the reasoning is a channel here)."""
        return self._dialect.in_think

    @property
    def clean(self) -> bool:
        """A clean point to close the thinking at: nothing held in the base parser and no half tag or half call in the dialect."""
        return super().clean and self._live_call is None and not self._dialect.buf and self._dialect.state in ("text", "think")

    def _dispatch(self, chunks: list[tuple[str, object]]) -> list[Event]:
        from serve import nemochonk_dialect
        out: list[Event] = []
        saw = False
        for kind, chunk in chunks:
            if kind == "reasoning":
                out.append(Event("reasoning", chunk))
            elif kind == "call_open":
                saw = True
                raw_name = str(chunk).strip()
                name = self.aliases.get(raw_name, raw_name)
                if self._callable(raw_name) or self._callable(name):
                    self._live_call = ToolCall(name=name, arguments={})
                    out.append(Event("tool_start", call=self._live_call))
                else:
                    self._live_call = None
            elif kind == "call_args":
                saw = True
                if self._live_call is not None and chunk:
                    out.append(Event("tool_args", chunk, call=self._live_call))
            elif kind == "call_done":
                saw = True
                raw_name, raw_json = chunk
                if self._live_call is not None:
                    live = self._live_call
                    self._live_call = None
                    call = ToolCall(name=live.name, arguments=json.loads(raw_json), id=live.id)
                    req_fields = ((self.schemas.get(call.name) or {}).get("parameters") or {}).get("required") or []
                    if req_fields and isinstance(call.arguments, dict):
                        missing = [r for r in req_fields if r not in call.arguments]
                        if missing:
                            self.missing_required.append({"name": call.name, "missing": missing})
                    self.state, self.lead = "content", True
                    out.append(self._emit_call(call))
                else:
                    out.extend(super().feed(nemochonk_dialect.call_text(raw_name, raw_json)))
            elif kind == "call_abort":
                saw = True
                if self._live_call is not None:
                    # #211 / #10532: already announced tool_start; leave the unfinished call unexecuted.
                    self._live_call = None
                else:
                    out.extend(super().feed(chunk))
            else:
                saw = True
                out.extend(super().feed(chunk))
        if not saw:
            out.extend(super().feed(""))                              # always: a held call / tag of the base parser is looked at on every feed
        return out

    def feed(self, delta: str) -> list[Event]:
        return self._dispatch(self._dialect.feed_channels(delta))

    def finish(self, reason: str | None = None) -> list[Event]:
        out = self._dispatch(self._dialect.feed_channels("", final=True, reason=reason))
        return out + super().finish(reason)


class InklingOutputParser(JsonOutputParser):
    """The parser for Inkling-2-Mini: translates `<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`,
    `<|content_invoke_tool_text|>`, and `<|content_xml|>` channels via serve/inkling_dialect.py.
    Starts in content mode (`thinking=False`) because Inkling-2-Mini opens and closes thinking explicitly with `<|content_thinking|>`,
    so `reasoning_effort=none`, interleaved thinking, and direct tool calls all parse cleanly."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False,
                 parse_tools: bool = True):
        super().__init__(thinking=False, tools=tools, stream_tools=stream_tools, recover=True,
                         declared_only=declared_only, deferred=deferred, parse_tools=parse_tools)
        from serve import inkling_dialect
        self._dialect = inkling_dialect.InklingDialect(parse_tools=parse_tools)
        self.wrap_up = inkling_dialect.REASONING_WRAP_UP       # what closes the thinking when its budget is spent (#6734)
        self.wrap_up_short = inkling_dialect.END_MSG          # ... and when the room left to answer is short: just the block's end

    @classmethod
    def tool_call_openers(cls) -> tuple[str, ...]:               # the channel tags that carry a call (the base's CALL_START never arrives)
        from serve import inkling_dialect                        # (imported here, as in __init__: no eager cycle)
        return (inkling_dialect.CONTENT_TOOL_JSON, inkling_dialect.CONTENT_TOOL_TEXT)

    @property
    def reasoning_now(self) -> bool:
        """#6734: the model is inside a `<|content_thinking|>` block.  The base parser starts in content mode (the dialect hides the
        thinking and sends only a truncated one as an event), so its own `state` never says "reasoning"; the server's thinking
        budget reads this instead."""
        return self._dialect.state in ("think", "think_end")

    @property
    def clean(self) -> bool:
        """A clean point to close the thinking at: nothing held in the base parser, the dialect holds no half tag, and the
        block's end is not waiting to be confirmed (`think_end`: the next token decides whether `<|end_message|>` was quoted)."""
        return super().clean and not self._dialect.buf and self._dialect.state != "think_end"

    def _dispatch(self, chunks: list[tuple[str, str]]) -> list[Event]:
        out: list[Event] = []
        for kind, chunk in chunks:
            if kind == "reasoning":
                out.append(Event("reasoning", chunk))
            elif chunk:
                out.extend(super().feed(chunk))
        return out

    def feed(self, delta: str) -> list[Event]:
        return self._dispatch(self._dialect.feed_channels(delta))

    def feed_token(self, piece: str, *, is_special: bool) -> list[Event]:
        return self._dispatch(self._dialect.feed_token(piece, is_special=is_special))

    def finish(self, reason: str | None = None) -> list[Event]:
        out = self._dispatch(self._dialect.feed_channels("", final=True, reason=reason))
        return out + super().finish(reason)


class MuseOutputParser(JsonOutputParser):
    """The parser for Muse Glimmer: the template's channels write the reply as ` to=self<|message|>reasoning<|eom|> to=user<|message|>answer<|eot|>`, with a tool call sent to the
    tool's own name in ATEM spelling (serve/muse_dialect.py).  The reply opens its channel itself, so the base parser starts in content mode; a whole call is translated to the XML form
    the base parser reads in recovery mode."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = True, declared_only: bool = False, deferred: bool = False,
                 parse_tools: bool = True):
        super().__init__(thinking=False, tools=tools, stream_tools=stream_tools, recover=True,
                         declared_only=declared_only, deferred=deferred, parse_tools=parse_tools)
        from serve import muse_dialect
        self._dialect = muse_dialect.MuseDialect(tools if parse_tools else None, parse_tools=parse_tools,
                                                 stream_args=stream_tools and parse_tools,
                                                 aliases=self.aliases if parse_tools else None,
                                                 recover=recover)
        self._reset_live()
        self.wrap_up = muse_dialect.WRAP_UP                 # close to=self and open to=user at the budget
        self.wrap_up_short = muse_dialect.WRAP_UP_SHORT
        self.wrap_up_for_force = muse_dialect.EOM + muse_dialect._START  # reopen assistant header before forced ` to=NAME` (#11555)

    @classmethod
    def tool_call_openers(cls) -> tuple[str, ...]:               # the dialect's own call wrappers
        from serve import muse_dialect                           # (imported here, as in __init__: no eager cycle)
        return (muse_dialect.CALLS_OPEN, muse_dialect.TOOL_OPEN)

    def _is_string_parameter(self, name, key):
        schema = self.schemas.get(self.aliases.get(name, name)) or {}
        props = (schema.get("parameters") or {}).get("properties") or {}
        return _declares(declared_type(props.get(key)), "string")

    @property
    def reasoning_now(self) -> bool:
        """The model is inside its `to=self` channel (the base parser's own state stays "content": the reasoning is a channel here)."""
        return self._dialect.in_reasoning

    @property
    def channel_open(self) -> bool:
        """The model is inside an open channel (reasoning or answer/commentary)."""
        return self._dialect.state in ("reasoning", "content")

    @property
    def unread_tool_channel_chars(self) -> int:
        return self._dialect.unread_tool_channel_chars

    @property
    def clean(self) -> bool:
        """A safe place to close the reasoning channel: nothing held, and either between channels or inside
        `to=self` with no partial tag/value waiting."""
        return super().clean and self._live_call is None and not self._dialect.buf and self._dialect.state in ("lead", "reasoning")

    @property
    def force_open(self) -> bool:
        """A forced call opens here: any channel boundary, the answer channel included (the base parser's own state
        stays "content", so `clean` alone never allows it there).  Never in the middle of a call."""
        return super().clean and self._live_call is None and not self._dialect.buf and self._dialect.state in ("lead", "reasoning", "content")

    def _reset_live(self) -> None:
        self._live_call: ToolCall | None = None
        self._live_in_code = self._live_skip = False
        self._live_first, self._live_emitted = True, set()

    def _flush_buf(self, out: list[Event]) -> None:
        if self.state == "content" and (self.buf or self._held):
            out.append(Event("content", self._track(self.buf + self._held)))
            self.buf = self._held = ""

    def _buf_in_code(self) -> bool:
        snap = self._snap()
        if self.state == "content" and (self.buf or self._held):
            self._track(self.buf + self._held)
        in_code = self._in_code()
        self._restore(snap)
        return in_code

    def _open_live_call(self, raw_name: str, out: list[Event]) -> None:
        raw_name = raw_name.strip()
        name, in_code = self.aliases.get(raw_name, raw_name), self._buf_in_code()
        self._reset_live()
        self._live_in_code = in_code
        if self.state == "content" and not in_code and "<" not in raw_name and (self._callable(raw_name) or self._callable(name)):
            if (pending := self.buf + self._held).strip():
                out.append(Event("content", self._track(pending.rstrip("\n"))))
            self.buf, self._held, self._live_call = "", "", ToolCall(name=name, arguments={})
            out.extend((Event("tool_start", call=self._live_call), Event("tool_args", "{", call=self._live_call)))

    def _stream_live_str(self, kind: str, chunk, out: list[Event]) -> None:
        if self._live_call is None:
            return
        if kind == "call_str_start":
            self._live_skip = bool(self.display_filter and self.display_filter.is_display_field(chunk))
            if not self._live_skip:
                out.append(Event("tool_args", ("" if self._live_first else ",") + json.dumps(chunk, ensure_ascii=False) + ':"', call=self._live_call))
                self._live_first = False
                self._live_emitted.add(chunk)
            return
        if self._live_skip:
            self._live_skip = kind != "call_str_end"
            return
        if tail := (json.dumps(chunk, ensure_ascii=False)[1:-1] if kind == "call_str_chunk" else '"'):
            out.append(Event("tool_args", tail, call=self._live_call))

    def _finish_live_call(self, calls: list[str], raw_block: str, streamed: dict[str, str], out: list[Event]) -> None:
        in_code, first, live, emitted = self._live_in_code, self._live_first, self._live_call, self._live_emitted
        self._reset_live()
        if live is None:
            if self.state == "content" and (in_code or self._buf_in_code()):
                self._flush_buf(out)
                out.append(Event("content", self._track(raw_block)))
            else:
                for c in calls:
                    out.extend(super().feed(c))
            return
        self.scall = live
        body = calls[0].strip().removeprefix(CALL_START).removesuffix(CALL_END)
        ev = self._finish_call(body)[0]
        if ev.kind == "tool_call" and emitted <= ev.call.arguments.keys():
            tail = "".join(("" if first and not i else ",") + json.dumps(k, ensure_ascii=False) + ":" + safe_json_dumps(v, ensure_ascii=False)
                           for i, (k, v) in enumerate((k, v) for k, v in ev.call.arguments.items() if k not in emitted or streamed[k] != v))
            out.extend((Event("tool_args", tail + "}", call=live), ev))
        for extra in calls[1:]:
            out.extend(super().feed(extra))

    def _dispatch(self, chunks: list[tuple[str, object]]) -> list[Event]:
        out: list[Event] = []
        saw = False
        for kind, chunk in chunks:
            if kind not in ("reasoning", "literal", "boundary"):
                saw = True
            if kind == "reasoning":
                out.append(Event("reasoning", chunk))
            elif kind == "literal":
                self._flush_buf(out)
                out.append(Event("content", chunk))                  # rejected/quoted/fenced block: bypass recover=True
            elif kind == "boundary":
                self._reset_live()
                self._reset_track()                                  # clear markdown fence state at EOM/EOT
            elif kind == "call_open":
                self._open_live_call(str(chunk), out)
            elif kind in ("call_str_start", "call_str_chunk", "call_str_end"):
                self._stream_live_str(kind, chunk, out)
            elif kind == "call_done":
                calls, raw_block, streamed = chunk
                self._finish_live_call(calls, raw_block, streamed, out)
            elif kind == "call_abort":
                in_code, live = self._live_in_code, self._live_call
                self._reset_live()
                if live is None and chunk:
                    self._flush_buf(out)
                    out.append(Event("content", self._track(chunk) if in_code else chunk))
            else:
                out.extend(super().feed(chunk))
        if not saw and self._live_call is None:
            out.extend(super().feed(""))                             # a held call / tag of the base parser is looked at on every feed
        return out

    def feed(self, delta: str) -> list[Event]:
        return self._dispatch(self._dialect.feed_events(delta))

    def feed_token(self, piece: str, *, is_special: bool) -> list[Event]:
        return self._dispatch(self._dialect.feed_token(piece, is_special=is_special))

    def finish(self, reason: str | None = None) -> list[Event]:
        out = self._dispatch(self._dialect.feed_events("", final=True, reason=reason))
        return out + super().finish(reason)


def parser_for_template(source: str | None):
    """The OutputParser class for a chat template's text, by the tool-call form the template documents (serve/toolformat.py):
    the JSON form gets JsonOutputParser; the XML form every Strata model ships with, templates without tools, and forms nothing
    here reads keep OutputParser (the same class as before this existed)."""
    from serve import toolformat
    kind = toolformat.tool_format(source or "")
    if kind == "hy4":
        return Hy4OutputParser
    if kind == "ling32":
        return Ling32OutputParser
    if kind == "nemochonk":
        return NemochonkOutputParser
    if kind == "inkling2":
        return InklingOutputParser
    if kind == "muse":
        return MuseOutputParser
    if kind == "dsml":
        from serve.dsml import DsmlOutputParser
        return DsmlOutputParser
    return JsonOutputParser if kind == "json" else OutputParser
