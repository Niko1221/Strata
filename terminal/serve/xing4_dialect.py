"""Xing4.0's text spelling, translated to the Qwen form serve's OutputParser reads.

Xing4's chat template documents (and the model writes) a tool call as:

    <tool_call>NAME<param_key>K</param_key><param_value>V</param_value>...</tool_call>

and its reasoning as the `reasoning...` tokens.  A value is a string as it is, any other
value as JSON.  serve's OutputParser reads
`<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>`;
`Xing4Dialect.feed()` turns the first into the second as the text arrives (a tag split across deltas is held
back until complete; a value is passed on as it comes, so a long file write still streams).  The model's own
template still renders history in Xing4's spelling.

Thinking: the template turns thinking ON when `enable_thinking` is missing, so every render passes it.  ON ends
the generation prompt with ` thinking`, so the reply starts inside the reasoning; OFF ends it with `</think>`
and the reply is the answer.
"""
from __future__ import annotations

CALL, CALL_END = "<tool_call>", "</tool_call>"
KEY, KEY_END = "<param_key>", "</param_key>"
VAL, VAL_END = "<param_value>", "</param_value>"

#: A tool-call spelling this template does not use.  The model sometimes leaks the other
#: families' special tokens (`<｜DSML｜tool_calls>`, `<｜tool_calls>`) into its answer; they are
#: never valid Xing4 syntax, and keeping them out of the stream also lets serve stop at once.
BAD_MARKERS = (
    "<｜tool_calls", "<|tool_calls", "<｜tool_call", "<|tool_call",
    "<｜DSML", "<|DSML", "<｜dsml", "<|dsml",
)

#: the tags each state looks for (anything else is text; a `<` in a value is part of the value)
_TAGS = {
    "text": (CALL,) + BAD_MARKERS,
    "name": (KEY, CALL_END),
    "key": (KEY_END,),
    "afterkey": (VAL,),
    "value": (VAL_END,),
    "args": (KEY, CALL_END),
}
_MAX_TAG = max(len(t) for ts in _TAGS.values() for t in ts)


class Xing4Dialect:
    """Stateful: one per reply."""

    def __init__(self):
        self.state = "text"
        self.buf = ""
        self.name = ""
        self.acc = ""
        self.key = ""
        self.opened = False
        self.calls = 0
        self.bad = False
        self.bad_markers = 0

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

    def feed(self, text: str = "", final: bool = False) -> str:
        if self.bad:
            return ""
        self.buf += text
        out: list[str] = []
        while True:
            tags = _TAGS[self.state]
            i, tag, hold = self._split(tags)
            if tag is None:
                end = len(self.buf) if (hold < 0 or final) else hold
                chunk, self.buf = self.buf[:end], self.buf[end:]
                self._text(chunk, out)
                break
            chunk, self.buf = self.buf[:i], self.buf[i + len(tag):]
            self._text(chunk, out)
            self._tag(tag, out)
            if self.bad:
                self.buf = ""
                break
        if final:
            out.append(self._finish())
        return "".join(out)

    def _text(self, chunk: str, out: list) -> None:
        if not chunk or self.bad:
            return
        if self.state in ("text", "value"):
            out.append(chunk)
        elif self.state in ("name", "key"):
            self.acc += chunk

    def _tag(self, tag: str, out: list) -> None:
        s = self.state
        if s == "text":
            if tag == CALL:
                self.state, self.acc, self.name, self.opened = "name", "", "", False
            else:
                self.bad = True
                self.bad_markers += 1
        elif s == "name":
            self.name, self.acc = self.acc, ""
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
        """The reply ended inside a call: pass on what was open, so the parser sees a cut call."""
        if self.bad:
            return ""
        tail = ""
        if self.state == "name":
            self.name, self.acc = self.acc, ""
            tail = self._open().rstrip("\n")
        self.state = "text"
        return tail


def force_text(force):
    """forced_call's opening of the call the reply must make (Qwen's spelling) in Xing4's."""
    if not isinstance(force, str):
        return force
    import re
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    return CALL + (m.group(1) or "")


def translate(text: str) -> str:
    """The whole text at once (tests, the Monitor's views)."""
    return Xing4Dialect().feed(text, final=True)


# ---- thinking: the template defaults to ON when `enable_thinking` is missing, so serve always passes it ----

_DEFAULT_ON = True
_OFF_WORDS = frozenset({"none", "off", "no_think", "disabled", "false", "0", "no", "minimal"})


def set_default(word) -> None:
    """The run config's thinking default: "on" or "off"."""
    global _DEFAULT_ON
    _DEFAULT_ON = str(word or "on").strip().lower() in ("on", "true", "1", "yes", "high")


def default_on() -> bool:
    return _DEFAULT_ON


def wants_thinking(kwargs: dict | None) -> bool:
    """enable_thinking wins; then reasoning_effort / thinking_mode; else the config's default."""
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
    """The template's own Boolean switch, always set, with the unread effort words dropped."""
    out = dict(kwargs or {})
    out["enable_thinking"] = wants_thinking(out)
    out.pop("reasoning_effort", None)
    out.pop("thinking_mode", None)
    return out
