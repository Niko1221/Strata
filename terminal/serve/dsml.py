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

import re
from collections.abc import Iterator
from pathlib import Path

from serve.frontend import Event, OutputParser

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
        self._in_calls = False
        self._layout = False
        self._after_bare_invoke = False
        self._pending_ws = ""
        self.on_param = on_param
        self.on_invoke = on_invoke

    @property
    def held(self) -> str:
        """Text held back because it may be the start of a tag."""
        return self.buf + self._pending_ws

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
        if final and self._pending_ws:
            out.append(self._pending_ws)
            self._pending_ws = ""
            self._after_bare_invoke = False
        yield "".join(out)

    def _text(self, text: str, out: list[str]) -> None:
        if self.state == "text" and self._after_bare_invoke:
            if not text.strip():
                self._pending_ws += text
                return
            if self._pending_ws:
                out.append(self._pending_ws)
                self._pending_ws = ""
            self._after_bare_invoke = False
            out.append(text)
            return
        if self.state in ("calls", "invoke") and self._layout:
            text = text.lstrip()
            if not text:
                return                          # the layout between tags
            self._layout = False                # stray prose started: keep its spaces and newlines across chunks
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
                self._layout = True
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
                self.state = "calls" if self._in_calls else "text"
                self._layout = self._in_calls
                self._after_bare_invoke = not self._in_calls
                self._pending_ws = ""
                out("</function>\n</tool_call>\n")
                return True
            if not closing_invoke and (self.state in ("calls", "invoke") or self._after_bare_invoke):
                if self.state == "invoke":
                    out("</function>\n</tool_call>\n")
                self.buf = s[gt + 1:]
                self.state = "text"
                self._in_calls = False
                self._layout = False
                self._after_bare_invoke = False
                self._pending_ws = ""
                return True
            return None
        if self.state == "param":
            return None                         # inside a value only a closing tag means anything
        m = _CALLS.fullmatch(head)
        if m:
            self.buf = s[gt + 1:]
            self.state = "calls"
            self._in_calls = True
            self._layout = True
            self._after_bare_invoke = False
            self._pending_ws = ""
            return True
        m = _INVOKE.fullmatch(head)
        if m:
            if self.state == "invoke":          # the previous call's closing tag was left out
                out("</function>\n</tool_call>\n")
            self.buf = s[gt + 1:]
            self.state, self.tool = "invoke", m.group(1)
            self._layout = True
            self._after_bare_invoke = False
            self._pending_ws = ""
            out("<tool_call>\n")
            return "invoke"
        m = _PARAM.fullmatch(head)
        if m and self.state in ("calls", "invoke"):
            self.buf = s[gt + 1:]
            self.state = "param"
            self._layout = False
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
