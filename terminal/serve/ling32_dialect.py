"""Ling-3.2-Air's text spelling, translated to the Qwen form serve's OutputParser reads.

Ling's chat template documents (and the model writes) a tool call as XML with plain-text tags (`<tool_call>`, `<arg_key>`, `<arg_value>` are ordinary added tokens, not special
ones, so a tag may arrive split across two deltas):

    <tool_call>NAME
    <arg_key>K</arg_key>
    <arg_value>V</arg_value>
    <arg_key>K2</arg_key>
    <arg_value>V2</arg_value>
    </tool_call>

(a string value as it is, any other value as JSON), and its reasoning as `<think> ... </think>`.  serve's OutputParser reads `<think>` / `</think>` and
`<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>`.  `Ling32Dialect.feed()` turns the first into the second as the text arrives (a tag
split across deltas is held back until it is complete; a value is passed on as it comes, so a long file write still streams), `<think>` and `</think>` and everything else pass through
unchanged, and nothing else changes: the parser, the three HTTP frontends (OpenAI tool_calls, Anthropic tool_use, Responses function_call) and the tool-call recovery see the form
they were written for.  The model's own template still renders the history in Ling's spelling (the prompt side is not touched).

Thinking: the template turns thinking ON when `enable_thinking` is not passed, so every render passes it (`template_kwargs`).  Thinking ON ends the generation prompt with `<think>`,
so the reply starts inside the reasoning (the parser starts in "reasoning"); OFF ends it with `<think></think>` and the reply is the answer.  The default is the launcher's
`--thinking on|off` (cfg "thinking"), off unless it says on; a request's `enable_thinking`, `reasoning_effort` (none / off = off, any level = on) or Anthropic `thinking` overrides it.
"""
from __future__ import annotations

THINK, THINK_END = "<think>", "</think>"
CALL, CALL_END = "<tool_call>", "</tool_call>"
KEY, KEY_END = "<arg_key>", "</arg_key>"
VAL, VAL_END = "<arg_value>", "</arg_value>"
MAX_NAME_CHARS = 256

#: the tags each state looks for (anything else is text; a `<` in a value is part of the value)
_TAGS = {
    "think": (THINK_END,),
    "text": (THINK, CALL),
    "name": (KEY, CALL_END, CALL, THINK_END),
    "key": (KEY_END,),
    "afterkey": (VAL,),
    "value": (VAL_END,),
    "args": (KEY, CALL_END),
}
_MAX_TAG = max(len(t) for ts in _TAGS.values() for t in ts)


class Ling32Dialect:
    """Stateful: one per reply."""

    def __init__(self, *, thinking: bool = False):
        self.state = "think" if thinking else "text"
        self.buf = ""
        self.name = ""
        self.acc = ""
        self.key = ""
        self.opened = False
        self.calls = 0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _valid_name(raw: str) -> str:
        name = raw.strip()
        if not name or len(name) > MAX_NAME_CHARS or any(c.isspace() or c in "<>" for c in name):
            return ""
        return name

    def _abort_name(self, out: list) -> None:
        out.append(CALL + self.acc)
        self.acc = ""
        self.state = "text"

    def _open(self) -> str:
        self.opened = True
        self.calls += 1
        return f"<tool_call>\n<function={self.name.strip()}>\n"

    def _split(self, tags):
        """-> (index of the earliest complete tag or -1, that tag, index where a possible partial tag starts or -1)."""
        best, which = -1, None
        for t in tags:
            i = self.buf.find(t)
            if i >= 0 and (best < 0 or i < best):
                best, which = i, t
        if best >= 0:
            return best, which, -1
        start = max(0, len(self.buf) - _MAX_TAG + 1)
        j = self.buf.find("<", start)
        while j >= 0:
            tail = self.buf[j:]
            if any(t.startswith(tail) for t in tags):
                return -1, None, j
            j = self.buf.find("<", j + 1)
        return -1, None, -1

    # ------------------------------------------------------------------ the stream
    def feed(self, text: str = "", final: bool = False) -> str:
        self.buf += text
        out: list[str] = []
        while True:
            prev = self.state
            tags = _TAGS[prev]
            i, tag, hold = self._split(tags)
            if tag is None:
                end = len(self.buf) if (hold < 0 or final) else hold
                chunk, self.buf = self.buf[:end], self.buf[end:]
                self._text(chunk, out)
                break
            chunk, self.buf = self.buf[:i], self.buf[i + len(tag):]
            self._text(chunk, out)
            if self.state != prev:
                self.buf = tag + self.buf
                continue
            self._tag(tag, out)
        if final:
            out.append(self._finish())
        return "".join(out)

    def _text(self, chunk: str, out: list) -> None:
        if not chunk:
            return
        if self.state in ("think", "text", "value"):
            out.append(chunk)
        elif self.state == "name":
            self.acc += chunk
            if len(self.acc) > MAX_NAME_CHARS:
                self._abort_name(out)
        elif self.state == "key":
            self.acc += chunk
        # "afterkey" / "args": the whitespace between the tags is dropped

    def _tag(self, tag: str, out: list) -> None:
        s = self.state
        if s == "think":
            out.append(THINK_END)
            self.state = "text"
        elif s == "text":
            if tag == THINK:
                out.append(THINK)
                self.state = "think"
            elif tag == CALL:
                self.state, self.acc, self.name, self.opened = "name", "", "", False
        elif s == "name":
            if tag == CALL:
                self._abort_name(out)
                self.state, self.acc, self.name, self.opened = "name", "", "", False
                return
            if tag == THINK_END:
                self._abort_name(out)
                out.append(THINK_END)
                return
            name = self._valid_name(self.acc)
            if not name:
                self._abort_name(out)
                out.append(tag)
                return
            self.name, self.acc = name, ""
            out.append(self._open())
            if tag == KEY:
                self.state = "key"
            else:
                out.append("</function>\n</tool_call>")
                self.state = "text"
        elif s == "key":
            self.key, self.acc, self.state = self.acc.strip(), "", "afterkey"
        elif s == "afterkey":
            out.append(f"<parameter={self.key}>\n")
            self.state = "value"
        elif s == "value":
            out.append("\n</parameter>\n")
            self.state = "args"
        elif s == "args":
            if tag == KEY:
                self.state = "key"
            else:
                out.append("</function>\n</tool_call>")
                self.state = "text"

    def _finish(self) -> str:
        """The reply ended inside a call: say what was open, so the parser sees a cut call the way it would see a cut Qwen call."""
        tail = ""
        if self.state == "name":
            name = self._valid_name(self.acc)
            if name:
                self.name, self.acc = name, ""
                tail = self._open().rstrip("\n")
            else:
                tail = CALL + self.acc
                self.acc = ""
        # a cut value: the parser's own rules for a cut value apply to the text that was passed on
        self.state = "text"
        return tail


def force_text(force):
    """forced_call's opening of the call the reply must make (Qwen's spelling) in Ling's: `<tool_call>\\n<function=NAME>\\n` -> `<tool_call>NAME\\n`.  It is written into the prompt
    (and fed to the parser, which reads it through the translator)."""
    if not isinstance(force, str):
        return force
    import re
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    return CALL + (m.group(1) or "") + ("\n" if m.group(1) else "")


def translate(text: str, *, thinking: bool = False) -> str:
    """The whole text at once (tests, the Monitor's views)."""
    return Ling32Dialect(thinking=thinking).feed(text, final=True)


# ---- thinking: the template defaults to ON when `enable_thinking` is missing, so serve always passes it ----

#: what a request that names no thinking gets: set once at start from the run config (`set_default`); off unless the config says on
_DEFAULT_ON = False
_OFF_WORDS = frozenset({"none", "off", "no_think", "disabled", "false", "0", "no", "minimal"})


def set_default(word) -> None:
    """The run config's thinking default: "on" or "off" (anything but on-like words is off)."""
    global _DEFAULT_ON
    _DEFAULT_ON = str(word or "off").strip().lower() in ("on", "true", "1", "yes", "high")


def default_on() -> bool:
    return _DEFAULT_ON


def wants_thinking(kwargs: dict | None) -> bool:
    """Does a render with these kwargs think?  enable_thinking wins; then reasoning_effort / thinking_mode (none / off = off, any level = on); else the config's default."""
    kwargs = kwargs or {}
    en = kwargs.get("enable_thinking")
    if isinstance(en, bool):
        return en
    if en is not None:
        return str(en).strip().lower() not in _OFF_WORDS
    for key in ("reasoning_effort", "thinking_mode"):
        value = kwargs.get(key)
        if value is None or value == "":
            continue
        if value is False or value == 0:
            return False
        if value is True:
            return True
        return str(value).strip().lower() not in _OFF_WORDS
    return _DEFAULT_ON


def template_kwargs(kwargs: dict | None) -> dict:
    """The kwargs the Ling template reads, from the ones the frontends build (they say `enable_thinking: false` or `reasoning_effort: <level>`): `enable_thinking` is always set
    (the template's own default is ON), and the effort words the template does not read are dropped."""
    out = dict(kwargs or {})
    out["enable_thinking"] = wants_thinking(out)
    out.pop("reasoning_effort", None)
    out.pop("thinking_mode", None)
    return out
