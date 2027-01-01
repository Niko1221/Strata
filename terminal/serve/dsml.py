"""serve/dsml.py - DeepSeek-V4.1-Flash-1214's tool-call text (DSML) for the server.

DeepSeek-V4.1 writes parallel or single tool calls as (matching the official 1214 chat_template.jinja / encoding.py):

    <｜DSML｜ calls>
    <｜DSML｜ invoke name="get_weather">
    <｜DSML｜ parameter name="city" string="true">Zagreb</｜DSML｜ parameter>
    <｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>
    </｜DSML｜ invoke>
    </｜DSML｜ calls>

`｜DSML｜` is one token (id 128825, a user-defined one, so it is also text when a request is tokenized). String
values are written as they are; every other type is JSON (string="false").

The server's OutputParser (serve/frontend.py) reads the Qwen form `<tool_call><function=NAME><parameter=P>...`, with
its streaming of tool arguments, its calls inside the thinking and its recovery rules. DsmlTranslator rewrites the
DSML text into that form as it streams (holding back only a tag that is still arriving), and DsmlOutputParser is the
OutputParser behind it.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from serve.frontend import Event, OutputParser, TemplateRequestError

DSML = "｜DSML｜"
_OPEN = "<" + DSML
_CLOSE = "</" + DSML
_TAG_MAX = 600                  # a tag (a tool name, a parameter name) longer than this is text, not held any further

_CALLS = re.compile(r"<｜DSML｜\s*(?:tool_|function_)?calls\s*>")
_CALLS_END = re.compile(r"</｜DSML｜\s*(?:tool_|function_)?calls\s*>")
_INVOKE = re.compile(r'<｜DSML｜\s*invoke\s+name\s*=\s*"([^"]*)"\s*>')
_INVOKE_END = re.compile(r"</｜DSML｜\s*invoke\s*>")
_PARAM = re.compile(r'<｜DSML｜\s*parameter\s+name\s*=\s*"([^"]*)"(?:\s+string\s*=\s*"(true|false)")?\s*>')
_PARAM_END = re.compile(r"</｜DSML｜\s*parameter\s*>")
# a tag cut short is held while it can still become one of those: "<", "<｜DS", '<｜DSML｜ invoke name="get_we'
_PARTIAL = re.compile(r"^</?(?:｜(?:D(?:S(?:M(?:L(?:｜[^<>]*)?)?)?)?)?)?$")


def _could_still_be_a_tag(s: str) -> bool:
    """`s` starts with '<' and has no '>' yet: it may be the start of a DSML tag."""
    return len(s) <= _TAG_MAX and _PARTIAL.match(s) is not None


class DsmlTranslator:
    """DSML text -> the Qwen tool-call text, a delta at a time. Text outside a call passes through unchanged.

    on_param(tool, name, is_string) is called when a parameter tag is read, before its text is returned, so the parser
    behind it can treat a string="true" value as the string it is.
    """

    def __init__(self, on_param=None, on_invoke=None):
        self.buf = ""
        self.state = "text"        # text | calls (inside the block) | invoke | param (inside a value)
        self.tool = None
        self.on_param = on_param
        self.on_invoke = on_invoke

    @property
    def held(self) -> str:
        """Text held back because it may be the start of a tag."""
        return self.buf

    def feed(self, delta: str) -> str:
        return "".join(self.parts(delta))

    def flush(self) -> str:
        """The end of the output: whatever is held is text."""
        return "".join(self.parts("", final=True))

    # ------------------------------------------------------------------------------------------------
    def parts(self, delta: str, final: bool = False) -> Iterator[str]:
        """Let the parser finish each call before the next one's parameter tags change its schema."""
        self.buf += delta
        out: list[str] = []
        while self.buf:
            lt = self.buf.find("<")
            if lt < 0:
                self._text(self.buf, out)
                self.buf = ""
                break
            if lt:
                self._text(self.buf[:lt], out)
                self.buf = self.buf[lt:]
            tag = self._tag(out)
            if tag == "wait":
                if final:
                    self._text(self.buf, out)
                    self.buf = ""
                break
            if tag == "invoke":
                # OutputParser can hold a closing tag until the next opener confirms it.
                # Send that opener before changing the schema, and the new name after.
                yield "".join(out)
                if self.on_invoke is not None:
                    self.on_invoke(self.tool)
                out = [f"<function={self.tool}>\n"]
            elif tag is None:                   # an ordinary '<'
                self._text("<", out)
                self.buf = self.buf[1:]
        yield "".join(out)

    def _text(self, text: str, out: list[str]) -> None:
        if self.state in ("calls", "invoke"):
            if text.strip() == "":
                return                          # the layout between tags
            # stray text inside the block: it is shown as text, and the block goes on
        out.append(text)

    def _tag(self, outl: list[str]):
        """Return "invoke" for a new call, True for another tag, "wait" for a partial tag or None for text."""
        s = self.buf
        gt = s.find(">")
        if gt < 0:
            return "wait" if _could_still_be_a_tag(s) else None
        head = s[:gt + 1]
        if not (head.startswith(_OPEN) or head.startswith(_CLOSE)):
            return None
        out = outl.append
        m = _PARAM_END.fullmatch(head)
        if m:
            if self.state == "param":
                self.buf = s[gt + 1:]
                self.state = "invoke"
                out("\n</parameter>\n")
                return True
            return None
        m = _INVOKE_END.fullmatch(head) or _CALLS_END.fullmatch(head)
        if m:
            closing_invoke = bool(_INVOKE_END.fullmatch(head))
            if self.state == "param":           # the value's closing tag was left out
                out("\n</parameter>\n")
                self.state = "invoke"
            if closing_invoke and self.state == "invoke":
                self.buf = s[gt + 1:]
                self.state = "calls"
                out("</function>\n</tool_call>\n")
                return True
            if not closing_invoke and self.state in ("calls", "invoke"):
                if self.state == "invoke":
                    out("</function>\n</tool_call>\n")
                self.buf = s[gt + 1:]
                self.state = "text"
                return True
            return None
        if self.state == "param":
            return None                         # inside a value only a closing tag means anything
        m = _CALLS.fullmatch(head)
        if m:
            self.buf = s[gt + 1:]
            self.state = "calls"
            return True
        m = _INVOKE.fullmatch(head)
        if m:
            if self.state == "invoke":          # the previous call's closing tag was left out
                out("</function>\n</tool_call>\n")
            self.buf = s[gt + 1:]
            self.state, self.tool = "invoke", m.group(1)
            out("<tool_call>\n")
            return "invoke"
        m = _PARAM.fullmatch(head)
        if m and self.state in ("calls", "invoke"):
            self.buf = s[gt + 1:]
            self.state = "param"
            if self.on_param is not None:
                self.on_param(self.tool, m.group(1), m.group(2) != "false")
            out(f"<parameter={m.group(1)}>\n")
            return True
        return None


class DsmlOutputParser(OutputParser):
    """OutputParser for DeepSeek-V4.1-Flash-1214: parallel DSML calls are read as template-form calls."""

    @classmethod
    def tool_call_openers(cls) -> tuple[str, ...]:               # the single special token that opens every DSML tag
        return (DSML,)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._declared_schemas = self.schemas.copy()
        self.dsml = DsmlTranslator(self._on_param, self._on_invoke)
        self._reasoning: list[str] = []
        self._answered = False

    def _watch(self, evs):
        for ev in evs:
            if ev.kind == "reasoning":
                self._reasoning.append(ev.text)
            elif ev.kind in ("tool_start", "tool_call") or (ev.kind == "content" and ev.text.strip()):
                self._answered = True
        return evs

    def _on_invoke(self, tool) -> None:
        # A string="true" override belongs only to the call that wrote it.
        if tool in self._declared_schemas:
            self.schemas[tool] = self._declared_schemas[tool]

    def _on_param(self, tool, name, is_string) -> None:
        """string="true": the value is a string whatever it looks like ("123", "true"), as the template wrote it."""
        if not is_string:
            return
        spec = self.schemas.get(tool)
        if spec is None:
            return
        params = dict(spec.get("parameters") or {})
        props = dict(params.get("properties") or {})
        if (props.get(name) or {}).get("type") != "string":
            props[name] = {**(props.get(name) or {}), "type": "string"}
            params["properties"] = props
            self.schemas[tool] = {**spec, "parameters": params}
        if self.scall is not None and self.scall.name == tool:
            self.sdeclared[name] = "string"

    def feed(self, delta: str):
        if not self.parse_tools:
            return self._watch(super().feed(delta))
        out = []
        for part in self.dsml.parts(delta):
            out.extend(super().feed(part))
        return self._watch(out)

    def finish(self, reason: str | None = None):
        if not self.parse_tools:
            out = self._watch(super().finish(reason))
        else:
            rest = self.dsml.flush()
            out = self._watch(super().feed(rest) if rest else [])
            out += self._watch(super().finish(reason))
        text = "".join(self._reasoning).strip()
        if reason in (None, "stop") and text and not self._answered:
            self._answered = True
            out.append(Event("content", text))
        return out

    @property
    def clean(self) -> bool:
        """No tag is held back anywhere: a clean point to stop the thinking at."""
        return not self.buf and (not self.parse_tools or not self.dsml.held)


FIXTURE_TEMPLATE = Path(__file__).resolve().parent / "fixtures" / "deepseek41" / "chat_template.jinja"

_FAST_TEMPLATE_SHA256 = "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910"
_IMG = "<｜deepseek_image｜>"
_UNSET = object()
_EFFORT_MAP = {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}
_TASK_TOKENS = {
    "action": "<｜action｜>", "query": "<｜query｜>", "authority": "<｜authority｜>",
    "domain": "<｜domain｜>", "title": "<｜title｜>", "read_url": "<｜read_url｜>",
}
_TOOLS_HEADER = (
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. "
    "You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
    "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
    "...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\n"
    "String parameters should be specified as is and set `string=\"true\"`. "
    "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> "
    "BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n"
)
_TOOLS_FOOTER = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"


class _FallbackToJinja(Exception):
    pass


def _is_map(v) -> bool:
    return isinstance(v, dict) or isinstance(v, Mapping)


def _is_blocks(v) -> bool:
    if v is None or isinstance(v, (str, bytes, dict)):
        return False
    return isinstance(v, (list, tuple)) or (isinstance(v, Iterable) and not isinstance(v, Mapping))


def _check_block_text(txt) -> str:
    if not isinstance(txt, str):
        raise _FallbackToJinja()
    if _IMG in txt:
        raise TemplateRequestError(f"Text block contains image placeholder {_IMG}. Images should be separate content blocks.")
    return txt


def _render_blocks(blocks, *, keep_unsupported: bool) -> str:
    parts: list[str] = []
    for b in blocks:
        if not _is_map(b):
            raise _FallbackToJinja()
        bt = b["type"] if "type" in b else _UNSET
        if bt == "text":
            parts.append(_check_block_text(b.get("text") or ""))
        elif bt in ("image", "image_url"):
            parts.append(_IMG)
        elif keep_unsupported:
            parts.append(f"[Unsupported {'' if bt is _UNSET else bt}]")
    return "\n\n".join(parts)


def _qualified_name(name, ns) -> str:
    if _is_map(ns):
        if "name" not in ns:
            raise _FallbackToJinja()
        ns = ns["name"]
    if not isinstance(name, str) or (ns is not None and not isinstance(ns, str)):
        raise _FallbackToJinja()
    parts = name.split("::", 1)
    if len(parts) == 2:
        if ns is not None and ns != parts[0]:
            raise TemplateRequestError(f"Conflicting tool namespaces: {ns} != {parts[0]}")
        ns, name = parts[0], parts[1]
    if "::" in name:
        raise TemplateRequestError(f"Tool name must not contain '::': {name}")
    if ns is not None and "::" in ns:
        raise TemplateRequestError(f"Tool namespace must not contain '::': {ns}")
    return name if ns is None else f"{ns}::{name}"


def _render_tools(tool_list) -> str:
    if not isinstance(tool_list, (list, tuple)):
        raise _FallbackToJinja()
    schemas: list[str] = []
    for tool in tool_list:
        if not _is_map(tool):
            raise _FallbackToJinja()
        fn = tool["function"] if "function" in tool else tool
        if not _is_map(fn) or "name" not in fn:
            raise _FallbackToJinja()
        ns = tool["namespace"] if ("namespace" in tool and tool["namespace"] is not None) else fn.get("namespace")
        schema = {k: v for k, v in fn.items() if k != "namespace"}
        schema["name"] = _qualified_name(fn["name"], ns)
        if _is_map(ns) and ns.get("description"):
            schema["description"] = f'{ns["description"]}\n{fn.get("description") or ""}'
        schemas.append(json.dumps(schema, ensure_ascii=False))
    return _TOOLS_HEADER + "\n".join(schemas) + _TOOLS_FOOTER


def render_v41_fast(messages, tools=None, add_generation_prompt: bool = False, **kwargs) -> str | None:
    """Linear-time pure-Python renderer matching `fixtures/deepseek41/chat_template.jinja` verbatim.

    Avoids the Jinja2 sandbox's quadratic `list = list + [x]` rebuilds on long multi-turn histories.
    Returns None when an exotic non-mapping input should fall back to Jinja2.
    """
    if not isinstance(messages, (list, tuple)) or (tools is not None and not isinstance(tools, (list, tuple))):
        return None
    thinking_mode = kwargs.get("thinking_mode", _UNSET)
    thinking_arg, enable_thinking = kwargs.get("thinking", _UNSET), kwargs.get("enable_thinking", _UNSET)
    reasoning_effort = kwargs.get("reasoning_effort", _UNSET)
    if thinking_mode is _UNSET:
        if thinking_arg is not _UNSET and thinking_arg is not None:
            thinking_mode = "thinking" if thinking_arg else "chat"
        elif enable_thinking is not _UNSET and enable_thinking is not None:
            thinking_mode = "thinking" if enable_thinking else "chat"
        else:
            thinking_mode = "chat" if (reasoning_effort is not _UNSET and reasoning_effort == "none") else "thinking"
    if thinking_mode not in ("chat", "thinking"):
        raise TemplateRequestError(f'Invalid thinking_mode `{thinking_mode}`, should be "chat" or "thinking"')
    drop_thinking = True if kwargs.get("drop_thinking", _UNSET) is _UNSET else kwargs["drop_thinking"]
    if reasoning_effort is _UNSET or reasoning_effort is None:
        reasoning_effort = "high"
    if isinstance(reasoning_effort, str) and reasoning_effort in _EFFORT_MAP:
        budget = _EFFORT_MAP[reasoning_effort]
    elif isinstance(reasoning_effort, int) and not isinstance(reasoning_effort, bool) and 1 <= reasoning_effort <= 100:
        budget = reasoning_effort
    else:
        raise TemplateRequestError(
            f'Invalid reasoning effort: {reasoning_effort}, should be int within [1,100] or one of "low", "high", "max"'
        )
    try:
        # 1. Merge tool results and consecutive user turns into content_blocks in O(M).
        merged: list[dict] = []
        for msg in messages:
            if not _is_map(msg):
                raise _FallbackToJinja()
            role, content = msg.get("role"), msg.get("content")
            if role == "user" and msg.get("content_blocks") is not None:
                content = msg["content_blocks"]
            elif role == "tool" and msg.get("content_blocks") and not isinstance(content, str):
                content = msg["content_blocks"]
            is_blocks = _is_blocks(content)
            if isinstance(content, str) and _IMG in content:
                raise TemplateRequestError(
                    f"Message content contains image special token {_IMG}. Images should be provided as image content blocks."
                )
            rc = msg["reasoning_content"] if msg.get("reasoning_content") is not None else msg.get("thinking")
            if isinstance(rc, str) and _IMG in rc:
                raise TemplateRequestError(f"reasoning_content contains image special token {_IMG}")
            prev = merged[-1] if merged else None
            if role == "tool":
                tb = {"type": "tool_result", "tool_use_id": msg.get("tool_call_id", ""),
                      "content": content if is_blocks else (content or "")}
                if prev is not None and prev.get("role") == "user":
                    prev["content_blocks"].append(tb)
                else:
                    merged.append({"role": "user", "content_blocks": [tb]})
            elif role == "user":
                blocks = list(content) if is_blocks else [{"type": "text", "text": content or ""}]
                if prev is not None and prev.get("role") == "user" and prev.get("task") is None:
                    prev["content_blocks"].extend(blocks)
                else:
                    merged.append({**msg, "content_blocks": blocks})
            else:
                merged.append(msg)

        if tools:
            if merged and merged[0].get("role") == "system":
                if not merged[0].get("tools"):
                    merged[0] = {**merged[0], "tools": tools}
            else:
                merged.insert(0, {"role": "system", "content": "", "tools": tools})

        # 2. Reorder tool_result blocks to match preceding assistant tool_calls order in O(M).
        call_order: dict[str, int] = {}
        last_user, has_tools = -1, False
        for idx, m in enumerate(merged):
            role = m.get("role")
            if role == "assistant" and m.get("tool_calls"):
                tcs = m["tool_calls"]
                if not isinstance(tcs, (list, tuple)):
                    raise _FallbackToJinja()
                call_order = {}
                for ci, tc in enumerate(tcs):
                    if not _is_map(tc) or not _is_map(tc.get("function", {})):
                        raise _FallbackToJinja()
                    tc_id = tc.get("id") or tc.get("function", {}).get("id", "")
                    if tc_id:
                        if not isinstance(tc_id, str):
                            raise _FallbackToJinja()
                        call_order[tc_id] = ci
            elif role == "user" and m.get("content_blocks"):
                cblocks = m["content_blocks"]
                tbs: list[tuple[int, dict]] = []
                for b in cblocks:
                    if not _is_map(b):
                        raise _FallbackToJinja()
                    if b.get("type") == "tool_result":
                        uid = b.get("tool_use_id", "")
                        if uid and not isinstance(uid, str):
                            raise _FallbackToJinja()
                        tbs.append((call_order.get(uid, 0) if uid else 0, b))
                if len(tbs) > 1:
                    tbs.sort(key=lambda pair: pair[0])
                    it = iter(tbs)
                    m["content_blocks"] = [next(it)[1] if b.get("type") == "tool_result" else b for b in cblocks]
            starts_turn = role == "system" and idx > 0
            if role == "user":
                cblocks = m.get("content_blocks") or []
                starts_turn = (not cblocks) or any(
                    _is_map(b) and b.get("type") in ("text", "image", "image_url") for b in cblocks
                )
            if starts_turn:
                last_user = idx
            if m.get("tools"):
                has_tools = True

        effective_drop = bool(drop_thinking) and not has_tools
        thinking = thinking_mode == "thinking"

        # 3. Render messages in one linear join.
        out: list[str] = ["<｜begin▁of▁sentence｜>"]
        n_msgs = len(merged)
        for idx, m in enumerate(merged):
            role, content = m.get("role"), m.get("content")
            if role != "user" and not isinstance(content, str) and m.get("content_blocks"):
                content = m["content_blocks"]
            if _is_blocks(content):
                content = _render_blocks(content, keep_unsupported=False)
            if idx == 0:
                if thinking or role == "system":
                    out.append("<｜System｜>")
                if thinking:
                    out.append(f"Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
            if role == "system":
                if idx > 0:
                    out.append("<｜System｜>")
                if content:
                    out.append(content if isinstance(content, str) else str(content))
                if m.get("tools"):
                    out.append("\n\n" + _render_tools(m["tools"]))
                if m.get("response_format"):
                    out.append("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n"
                               + json.dumps(m["response_format"], ensure_ascii=False))
            elif role == "user":
                out.append("<｜User｜>")
                up: list[str] = []
                for b in m["content_blocks"]:
                    if not _is_map(b):
                        raise _FallbackToJinja()
                    bt = b["type"] if "type" in b else _UNSET
                    if bt == "text":
                        up.append(_check_block_text(b.get("text") or ""))
                    elif bt in ("image", "image_url"):
                        up.append(_IMG)
                    elif bt == "tool_result":
                        tc_val = b.get("content", "")
                        tc_str = (_render_blocks(tc_val, keep_unsupported=True) if _is_blocks(tc_val)
                                  else (tc_val if isinstance(tc_val, str) else str(tc_val)))
                        up.append(f"<tool_result>{tc_str}</tool_result>")
                    else:
                        up.append(f"[Unsupported {'' if bt is _UNSET else bt}]")
                out.append("\n\n".join(up))
            elif role == "latest_reminder":
                out.append(f"<｜latest_reminder｜>{content}")
            elif role == "assistant":
                prev_has_task = idx > 0 and merged[idx - 1].get("task") is not None
                if thinking and not prev_has_task and (not effective_drop or idx > last_user):
                    rc = m["reasoning_content"] if m.get("reasoning_content") is not None else m.get("thinking")
                    out.append(f"{rc or ''}</think>")
                if content:
                    out.append(content if isinstance(content, str) else str(content))
                if m.get("tool_calls"):
                    tc_lines: list[str] = []
                    for tc in m["tool_calls"]:
                        if not _is_map(tc) or "function" not in tc:
                            raise _FallbackToJinja()
                        fn = tc["function"]
                        if not _is_map(fn) or "name" not in fn or "arguments" not in fn:
                            raise _FallbackToJinja()
                        raw_args = fn["arguments"]
                        if isinstance(raw_args, str):
                            raise TemplateRequestError("Tool call arguments must be a dict, not a JSON string")
                        args = raw_args if _is_map(raw_args) else {"arguments": raw_args}
                        param_lines = [
                            f'<{DSML} parameter name="{k}" string="{"true" if isinstance(v, str) else "false"}">'
                            f'{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}</{DSML} parameter>'
                            for k, v in args.items()
                        ]
                        name = _qualified_name(fn["name"], tc.get("namespace") or fn.get("namespace"))
                        tc_lines.append(f'<{DSML} invoke name="{name}">\n' + "\n".join(param_lines) + f"\n</{DSML} invoke>")
                    out.append(f"\n\n<{DSML} calls>\n" + "\n".join(tc_lines) + f"\n</{DSML} calls>")
                if not m.get("wo_eos", False):
                    out.append("<｜end▁of▁sentence｜>")
            else:
                raise TemplateRequestError(f"Unknown role: {'' if 'role' not in m else role}")

            is_last = idx == n_msgs - 1
            if is_last or merged[idx + 1].get("role") in ("assistant", "latest_reminder"):
                task = m.get("task")
                if task is not None:
                    tok = _TASK_TOKENS.get(task) if isinstance(task, str) else None
                    if tok is None:
                        raise TemplateRequestError(f"Invalid task: '{task}'")
                    if task == "action":
                        out.append("<｜Assistant｜>" + ("<think>" if thinking else "</think>"))
                    out.append(tok)
                elif (role == "user" or (role == "system" and idx > 0)) and (add_generation_prompt or not is_last):
                    out.append("<｜Assistant｜>" + ("<think>" if thinking and (not effective_drop or idx >= last_user) else "</think>"))
        return "".join(out)
    except _FallbackToJinja:
        return None


def fast_renderer(template_source: str):
    """Return `render_v41_fast` iff `template_source` matches the verified 1214 fixture verbatim."""
    return render_v41_fast if hashlib.sha256(template_source.encode("utf-8")).hexdigest() == _FAST_TEMPLATE_SHA256 else None


def v41_template_ok(text: str) -> bool:
    """True when the template carries DeepSeek-V4.1's `<｜DSML｜ calls>` spelling and 1214 updates."""
    return " calls>" in text and 'msg.get("content_blocks")' in text


def pick_template(pack_template: Path | None) -> tuple[Path, bool]:
    """(the template file to render with, True when it replaced an older template with the official 1214 fixture)."""
    if pack_template is not None and pack_template.exists():
        try:
            if v41_template_ok(pack_template.read_text(encoding="utf-8")):
                return pack_template, False
        except OSError:
            return pack_template, False
        return FIXTURE_TEMPLATE, True
    return FIXTURE_TEMPLATE, False


def to_dsml_force(force: str | None) -> str | None:
    """forced_call's opening of a call in the Qwen form -> the same opening in DSML (the model's own spelling)."""
    if not force:
        return force
    head = _OPEN + " calls>\n"
    marker = "<function="
    at = force.find(marker)
    name = force[at + len(marker):] if at >= 0 else ""
    if name.endswith(">\n"):
        return head + f'{_OPEN} invoke name="{name[:-2]}">\n'
    return head + f'{_OPEN} invoke name="{name}'
