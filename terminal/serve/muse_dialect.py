"""Muse Glimmer's channel spelling (Meta's Llama-4-style chat format as the pack's template writes it), translated for serve's OutputParser.

The generation prompt ends at `<|start|>assistant`, so the reply starts in a channel header of its own:

     to=self<|message|>reasoning<|eom|> to=user<|message|>answer<|eot|>
     to=self<|message|>reasoning<|eom|> to=commentary<|message|>body<|eom|> to=NAME<|message|><atem:function_calls>...</atem:function_calls><|eot|>

`to=self` is the reasoning channel, `to=user` / `to=commentary` are the answer, any other recipient is a tool call whose name is the recipient.  A turn's end is `<|eot|>` (the tokenizer's eot
token, a stop for serve); `<|eom|>` is one channel's end and the next channel follows.  A tool call is Meta's own ATEM spelling, `<atem:invoke name="F"><atem:parameter name="K">V</atem:parameter></atem:invoke>`
(parameters: scalars as written, booleans true/false, lists and objects as JSON; a declared string keeps its text even when it reads true or {json}).

`MuseDialect.feed_events()` turns the stream into typed events, ('reasoning'|'content'|'literal', text) and a ('boundary', '') at each channel end; `feed_channels()` is the older
two-kind view of the same stream.  A whole tool call is a content chunk in the XML form OutputParser reads,
`<tool_call>\n<function=NAME>\n<arguments>{json}</arguments>\n</function>\n</tool_call>`, and the chunks of one call are held until the wrapper's or the invoke's own close tag
(a half-written call is never run).  The model also writes calls inside the answer channel, as that same XML
spelling (or `<parameter=K>V</parameter>` children), with or without a channel header at all; the content pass translates those too,
so a client declaring tools sees them wherever the pack spells them.
A literal ` to=...<|message|>` that is not at a channel boundary is text: the dialect only reads a header at the
start of the reply or after a `<|eom|>`.  A call written bare in the reasoning channel is surfaced as a call
(this family sometimes puts its only call there; hiding it would drop the request) unless it sits in a fenced or
quoted example, and the same call repeated in a tool or answer channel is one tool use, never two.
"""
from __future__ import annotations

import json
import math
import re

MSG = "<|message|>"
EOM, EOT = "<|eom|>", "<|eot|>"
LEAD = " to="
_START = "<|start|>assistant"
CALLS_OPEN, CALLS_CLOSE = "<atem:function_calls>", "</atem:function_calls>"
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
MAX_HEADER = 256             # a "recipient" longer than this is not one: the header was prose
_INVOKE = re.compile(r'<atem:invoke\s+name="?([^"\s>]+)"?\s*>(.*?)</atem:invoke>', re.S)
_PARAM = re.compile(r'<atem:parameter\s+name="?([^"\s>]+)"?\s*>(.*?)</atem:parameter>', re.S)
_OPEN = re.compile(r'<function(?:=([^>\s]+)|\s+name="?([^"\s>]+)"?)\s*>', re.S)
_OPENS = re.compile(r'<atem:invoke\s+name="?([^"\s>]+)"?\s*>|<function=([^>\s]+)\s*>|<function\s+name="?([^"\s>]+)"?\s*>', re.S)
# A parameter's opening tag (ATEM's, or the `<parameter=K` spelling), or a JSON `<arguments>` block.
_P_OPEN = re.compile(r'<atem:parameter\s+name="?([^"\s>]+)"?[^>]*>'
                     r'|<parameter\s*=\s*([^>\s]+)\s*>'
                     r'|<parameter\s+name="?([^"\s>]+)"?[^>]*>'
                     r'|<arguments>')
# What ends a value's region: the next parameter, a call's close tag.  A bare opener is not one: it may be the value's text.
_P_LIMIT = re.compile(r'<atem:parameter\b|<parameter\b|<arguments>|</atem:invoke>|</function>|</atem:function_calls>|</tool_call>')
_BARE_OPEN_PREFIXES = ("<atem:invoke", "<function=", "<function ")
_CLOSES_ATEM = ("</atem:invoke>",)
_CLOSES_FUNC = ("</function>", "</atem:invoke>")
_HEADER_RE = re.compile(r"^(?:(?:<\|start\|>)?assistant)?\s*to=([^\s<]+)\s*$")


def flat_tool_template(source: str) -> str | None:
    """Adapt the pack's two namespaced examples for requests with only flat tools.

    Otherwise even a correct `to=Bash` can turn into `invoke name="Bash.Bash"`.
    Change only the known examples in the template source, never rendered client text.
    """
    note = ("(If the tool namespace is not specified, invoke the function directly as "
            "`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)")
    if source.count(note) != 1:
        return None
    source = source.replace(note, "(These tools have no namespace. Use each function name exactly as declared.)")
    for i in (1, 2):
        name = f"example_function_name_{i}"
        qualified = f"example_tool_name_{i}.{name}"
        for prefix in ("to=", '<atem:invoke name="'):
            if source.count(prefix + qualified) != 1:
                return None
            source = source.replace(prefix + qualified, prefix + name)
    return source


def flat_tools(tools: list[dict]) -> bool:
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") == "namespace":
            return False
        fn = tool.get("function", tool)
        if not isinstance(fn, dict):
            return False
        name = fn.get("name")
        if not isinstance(name, str) or not name or "." in name:
            return False
    return bool(tools)


# The pack's template takes one of low / medium / high / xhigh (Reasoning strength 8 / 32 / 256 / 512).
# It has no off switch: the closest request is low.
EFFORT = {"none": "low", "off": "low", "minimal": "low", "disabled": "low", "false": "low",
          "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh",
          "max": "xhigh", "maximum": "xhigh"}
OFF_KWARGS = {"reasoning_effort": "low"}
# What closes the reasoning channel and opens the answer channel when its budget is spent.
WRAP_UP = EOM + LEAD + "user" + MSG
WRAP_UP_SHORT = WRAP_UP


def effort_kwargs(value) -> dict:
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium, high or xhigh")
    return {"reasoning_effort": EFFORT[key]}


def force_text(force):
    """`forced_call`'s Qwen-shaped opening in Muse's channel/ATEM spelling.

    A named call opens ` to=NAME<|message|><atem:function_calls>` and its `atem:invoke`; the model writes
    the parameters. With no name (`required` over several tools), the prompt ends after ` to=` so the
    model must choose a declared recipient itself.
    """
    if not isinstance(force, str):
        return force
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    name = m.group(1)
    if not name:
        return LEAD
    return f'{LEAD}{name}{MSG}<atem:function_calls>\n<atem:invoke name="{name}">\n'


def _reject_nonfinite(token: str):
    raise ValueError(f"non-finite JSON constant: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {token}")
    return value


def _parse_json(text: str):
    return json.loads(text, parse_float=_parse_finite_float, parse_constant=_reject_nonfinite)


def _typed(value: str):
    """A parameter's text as the value it means: true / false / null literal, JSON for a list or object, else the text itself."""
    s = value.strip()
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "null":
        return None
    if s[:1] in ("[", "{"):
        try:
            return _parse_json(s)
        except ValueError:
            pass
    return value


def call_text(name: str, args: str) -> str:
    """One whole call in the form OutputParser reads."""
    # Escape a bare open-angle as JSON < so a literal close tag inside arguments cannot truncate the wrapper XML.
    safe_args = args.replace("<", "\\u003c")
    return f"<tool_call>\n<function={name.strip()}>\n<arguments>{safe_args}</arguments>\n</function>\n</tool_call>"


def tool_types(tools) -> dict:
    """The declared JSON type of each property, per tool: a string stays a string even when it reads true or {json}.
    A declared name is also found under its unambiguous aliases (the frontend's rules): the bare member of a dotted
    name (`test.echo` is invoked as `echo`), the `__` / `_` / `=` spellings, and the `tools.` / `functions.` prefixes."""
    out: dict[str, dict[str, str]] = {}
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        schema = fn.get("parameters")
        props = schema.get("properties") if isinstance(schema, dict) else None
        parsed = {}
        if isinstance(props, dict):
            for key, value in props.items():
                kind = value.get("type") if isinstance(value, dict) else None
                if isinstance(kind, list):
                    others = [t for t in kind if t != "null"]
                    kind = others[0] if len(others) == 1 else None
                if isinstance(kind, str):
                    parsed[key] = kind
        out[fn["name"].strip()] = parsed
    exact = dict(out)
    claimed: dict[str, set] = {}
    for name in exact:
        if "." in name:
            ns, member = name.rsplit(".", 1)
            for alias in (f"{ns}__{member}", f"{ns}={member}", f"{ns}_{member}", member):
                claimed.setdefault(alias, set()).add(name)
        if "__" in name:
            claimed.setdefault(name.replace("__", "_"), set()).add(name)
            last = name.rsplit("__", 1)[1]
            if last:
                claimed.setdefault(last, set()).add(name)
        for prefix in ("tools.", "functions.", "default_api."):
            claimed.setdefault(prefix + name, set()).add(name)
    for alias, names in claimed.items():
        if len(names) == 1 and alias not in out:
            out[alias] = exact[next(iter(names))]
    return out


def _key(k: str) -> str:
    return k.strip().lower().replace("-", "_")


def _declares(types: dict | None, key: str):
    """The declared type for `key`, matching case and hyphen/underscore aliases when the exact name is not declared."""
    if not types:
        return None
    if key in types:
        return types[key]
    want = _key(key)
    for k, v in types.items():
        if _key(k) == want:
            return v
    return None


def _coerced(value: str, want: str | None):
    """A parameter's value where the tool declares its type; text otherwise (`_typed`)."""
    text = value.strip()
    if want == "string":
        return value
    if want in ("boolean", "bool"):
        return text == "true" if text in ("true", "false") else value
    if want in ("object", "array"):
        try:
            return _parse_json(text)
        except ValueError:
            return value
    if want in ("number", "integer"):
        try:
            return int(text) if want == "integer" else _parse_finite_float(text)
        except ValueError:
            return value
    return _typed(value)


def _scan(text: str):
    """(start, end, name, value, closed) for every parameter or `<arguments>` block of `text`.

    A value is text up to the last closing tag before the next parameter or the call's own close, so a literal
    close tag the model writes inside a value stays part of the value.  A block still arriving is part of the
    stream to the end of `text` (`closed` False): a close tag after its opener is its text, too."""
    pos = 0
    while True:
        m = _P_OPEN.search(text, pos)
        if m is None:
            return
        name = next((g for g in m.groups() if g), None)
        close = ("</arguments>" if name is None else
                 "</atem:parameter>" if m.group(1) is not None else "</parameter>")
        # The value ends at its close before the next parameter opener; an opener with no close before it sits
        # inside this value, so the window extends past it and the search repeats.
        limit_pos = len(text)
        search = m.end()
        while True:
            lim = _P_LIMIT.search(text, search)
            if lim is None:
                break
            if text.rfind(close, m.end(), lim.start()) >= 0:
                limit_pos = lim.start()
                break
            search = lim.end()
        j = text.rfind(close, m.end(), limit_pos)
        if j < 0:
            j = text.find(close, m.end())
            if j < 0:
                yield m.start(), len(text), name, text[m.end():], False
                return
        yield m.start(), j + len(close), name, text[m.end():j], True
        pos = j + len(close)          # an opener inside a value was consumed with it


def _params(inner: str, types: dict | None = None) -> dict:
    scanned = [s for s in _scan(inner) if s[4]]
    for _, _, name, value, _ in scanned:
        if name is None:                                     # a JSON arguments block
            try:
                params = _parse_json(value)
            except ValueError:
                params = {"input": value.strip()}
            return params if isinstance(params, dict) else {"input": params}
    return {k: _coerced(v, _declares(types, k)) for _, _, k, v, _ in scanned}


def calls_in(block: str, types: dict | None = None) -> list[str]:
    """Every call the block spells, in order, as the XML call texts OutputParser reads. Each opener (`<atem:invoke`,
    `<function=F`, `<function name=F`) takes the text up to the next opener, so whichever spelling of parameters follows is
    read by `_params` (JSON in `<arguments>`, or `<parameter=K`, or `<atem:parameter name=K`).  An invocation without its
    matching closing tag is rejected and never emitted."""
    out: list[str] = []
    spans = [(a, b) for a, b, _, _, _ in _scan(block)]       # an opener inside a value is the value's text
    inside = lambda i: any(a <= i < b for a, b in spans)
    ms = [m for m in _OPENS.finditer(block) if not inside(m.start())]
    for i, m in enumerate(ms):
        name = next(g for g in m.groups() if g)
        inner = block[m.end(): ms[i + 1].start() if i + 1 < len(ms) else len(block)]
        closes = _CLOSES_ATEM if m.group(1) is not None else _CLOSES_FUNC
        values = [(a, b) for a, b, _, _, _ in _scan(inner)]
        if not any(not any(a <= match.start() < b for a, b in values)
                   for c in closes for match in re.finditer(re.escape(c), inner)):
            continue                                          # incomplete invocation: text, never a call
        out.append(call_text(name, json.dumps(_params(inner, (types or {}).get(name.strip())), ensure_ascii=False, allow_nan=False)))
    return out


calls_of = calls_xml = calls_in


def _earliest(buf: str, tags: tuple[str, ...]) -> tuple[int, str | None]:
    best, which = -1, None
    for t in tags:
        i = buf.find(t)
        if i >= 0 and (best < 0 or i < best):
            best, which = i, t
    return best, which


def _hold(buf: str, tags: tuple[str, ...]) -> int:
    """The index where a proper prefix of one of `tags` starts at the end of `buf` (-1: none): that tail waits for more text."""
    longest = max(len(t) for t in tags)
    for i in range(max(0, len(buf) - longest + 1), len(buf)):
        tail = buf[i:]
        if any(t.startswith(tail) and t != tail for t in tags):
            return i
    return -1


def _hold_opener(buf: str) -> int:
    """The index of a bare opener's open-angle still arriving at the end of `buf` (-1: none): no call text leaks before its tag.
    (`_hold_bare` is the same rule under its older name.)"""
    i = buf.rfind("<")
    if i < 0:
        return -1
    tail = buf[i:]
    if ">" in tail:
        return -1
    return i if any(t.startswith(tail) or tail.startswith(t) for t in _BARE_OPEN_PREFIXES) else -1


_hold_bare = _hold_opener


def _header_ok(b: str) -> bool:
    """`b` can still become a channel header (`<|start|>assistant to=NAME<|message|>`, sometimes without the `<|start|>assistant` part)."""
    if _START.startswith(b):
        return True
    h = (b[len(_START):] if b.startswith(_START) else b).lstrip()
    return h == "" or "to=".startswith(h) or h.startswith("to=") or "assistant".startswith(h) or h.startswith("assistant")


class MuseDialect:
    """Stateful: one per reply."""

    def __init__(self, tools=None):
        self.state = "lead"          # lead | reasoning | content | tool | end
        self.buf = ""
        self.recipient = ""
        self.types = tool_types(tools)
        self._call_seen = {}         # call text -> "reasoning" | "channel": a repeat across the channel split is one tool use
        self._in_fence = 0
        self._in_inline_ticks = 0
        self._in_quote = ""
        self._in_blockquote = False
        self._at_line_start = True
        self._prev_char = "\n"
        self._pending_calls_close = False
        self._pending_ws = ""

    def _reset_content_state(self) -> None:
        self._in_fence = 0
        self._in_inline_ticks = 0
        self._in_quote = ""
        self._in_blockquote = False
        self._at_line_start = True
        self._prev_char = "\n"
        self._pending_calls_close = False
        self._pending_ws = ""

    def _emit_content(self, out: list, text: str, kind: str = "content") -> None:
        if not text:
            return
        out.append((kind, text))
        self._prev_char = text[-1]
        self._at_line_start = (text[-1] == "\n")

    def _emit_calls(self, out: list, calls: list[str], *, from_reasoning: bool) -> None:
        """Calls as the XML texts OutputParser reads.  The same call written both bare in `to=self` and again in a
        tool or answer channel is one tool use: the repeat is dropped, and so is a reasoning call that repeats one
        the tool channel already ran (never two events for one call)."""
        kind = "reasoning" if from_reasoning else "channel"
        for c in calls:
            seen = self._call_seen.get(c)
            if seen is not None and seen != kind:
                continue
            self._call_seen[c] = kind
            out.append(("content", c))

    @property
    def in_reasoning(self) -> bool:
        return self.state == "reasoning"

    def feed_events(self, text: str = "", final: bool = False, reason=None) -> list[tuple[str, str]]:
        """Stream events: ('reasoning'|'content'|'literal'|'boundary', text).
        'literal' blocks bypass frontend tool-call recovery; 'boundary' signals EOM/EOT."""
        self.buf += text
        out: list[tuple[str, str]] = []
        while self._step(out, final=final):
            pass
        if final:
            self._flush(out)
        return [(k, t) for k, t in out if t or k == "boundary"]

    def feed_channels(self, text: str = "", final: bool = False, reason=None) -> list[tuple[str, str]]:
        return [("content" if k == "literal" else k, t)
                for k, t in self.feed_events(text, final=final, reason=reason)
                if k != "boundary" and t]

    # ------------------------------------------------------------------ the stream
    def _consume_pending_wrapper_close(self, out: list, *, final: bool) -> bool | None:
        """Handle optional orphan `</atem:function_calls>` following hybrid `<function ...</atem:invoke>`.
        Returns True if state moved, False if waiting for more input, None if nothing pending."""
        if not self._pending_calls_close:
            return None
        if not self.buf:
            if final:
                self._emit_content(out, self._pending_ws)
                self._pending_ws = ""
                self._pending_calls_close = False
                return True
            return False
        i = 0
        n = len(self.buf)
        while i < n and self.buf[i] in " \t\r\n":
            i += 1
        if i:
            self._pending_ws += self.buf[:i]
            self.buf = self.buf[i:]
            if not self.buf:
                if final:
                    self._emit_content(out, self._pending_ws)
                    self._pending_ws = ""
                    self._pending_calls_close = False
                    return True
                return False
        if self.buf.startswith(CALLS_CLOSE):
            self.buf = self.buf[len(CALLS_CLOSE):]
            self._pending_ws = ""
            self._pending_calls_close = False
            return True
        if not final and CALLS_CLOSE.startswith(self.buf):
            return False
        ws = self._pending_ws
        self._pending_ws = ""
        self._pending_calls_close = False
        if ws:
            self._emit_content(out, ws)
        return True

    def _step(self, out: list, *, final: bool = False) -> bool:
        if self.state == "end":
            self.buf = ""
            return False
        pend = self._consume_pending_wrapper_close(out, final=final)
        if pend is not None:
            return pend
        if self.state == "lead":
            return self._step_lead(out)
        if self.state in ("reasoning", "content"):
            return self._pass_channel(out, final=final, reasoning=self.state == "reasoning")
        if self.state == "tool":
            return self._step_tool(out)
        return False

    def _step_lead(self, out: list) -> bool:
        while True:                                      # a channel end with no channel after it is no text
            if self.buf.startswith(EOM):
                self.buf = self.buf[len(EOM):]
            elif self.buf.startswith(EOT):
                self.buf = self.buf[len(EOT):]
                self.state = "end"
                return True
            elif _hold(self.buf, (EOM, EOT)) == 0:
                return False                             # a half tag waits
            else:
                break
        if not self.buf:
            return False
        i = self.buf.find(MSG)
        if i >= 0:
            head = self.buf[:i]
            hm = _HEADER_RE.match(head) if len(head) <= MAX_HEADER else None
            if hm is not None:
                self.buf = self.buf[i + len(MSG):]
                self.recipient = hm.group(1).strip().strip("\"'")
                self.state = ("reasoning" if self.recipient == "self" else
                              "tool" if self.recipient and self.recipient not in ("user", "commentary") else "content")
                self._reset_content_state()
                return True
            # `<|message|>` after non-header prose: the head is text (with its literal marker), never a channel
            self.state = "content"
            return True
        if len(self.buf) <= MAX_HEADER and _header_ok(self.buf):
            return False                                     # the header is still arriving
        if _earliest(self.buf, (TOOL_OPEN, CALLS_OPEN))[1] is not None:
            self.state = "content"                           # no header but a call: the content pass reads it
            return True
        bare = _OPENS.search(self.buf)
        if bare is not None:                                 # ... and so does a bare function opener
            if bare.start():
                self._emit_content(out, self.buf[:bare.start()])
                self.buf = self.buf[bare.start():]
                return True
            self.state = "content"
            return True
        cut = _hold_opener(self.buf)
        if cut >= 0:                                         # a bare opener still arriving waits with it
            if cut:
                self._emit_content(out, self.buf[:cut])
                self.buf = self.buf[cut:]
                return True
            return False
        self._emit_content(out, self.buf)                    # no header: the reply is plain content
        self.buf = ""
        self.state = "content"
        return True

    def _block_end(self, close: str, start: int = 0) -> int:
        """`close`'s first index at or after `start` that is not inside a parameter or `<arguments>` value."""
        spans = [(a, b) for a, b, _, _, _ in _scan(self.buf)]
        j = self.buf.find(close, start)
        while j >= 0 and any(a <= j < b for a, b in spans):
            j = self.buf.find(close, j + 1)
        return j

    def _block_end_any(self, open_len: int, closes: tuple[str, ...]) -> tuple[int, str | None]:
        """Earliest close tag in `closes` after `open_len` that is not inside a parameter value."""
        spans = [(a, b) for a, b, _, _, _ in _scan(self.buf)]
        best, which = -1, None
        for c in closes:
            j = self.buf.find(c, open_len)
            while j >= 0 and any(a <= j < b for a, b in spans):
                j = self.buf.find(c, j + 1)
            if j >= 0 and (best < 0 or j < best):
                best, which = j, c
        return best, which

    def _boundary_out(self, out: list, upto: int, tag: str, *, reasoning: bool) -> None:
        """Release `buf[:upto]` at a channel boundary (an unclosed call block is text, as written), then the boundary."""
        if upto:
            self._emit_content(out, self.buf[:upto], kind="reasoning" if reasoning else "literal")
        self.buf = self.buf[upto + len(tag):]
        self.state = "lead" if tag == EOM else "end"
        self._reset_content_state()
        out.append(("boundary", ""))

    def _step_tool(self, out: list) -> bool:
        i = self.buf.find(CALLS_OPEN)
        t = self.buf.find(TOOL_OPEN)
        m = _OPENS.search(self.buf)
        k, tag = _earliest(self.buf, (EOM, EOT))
        opens = [x for x in (i, t) if x >= 0]
        if m is not None:
            opens.append(m.start())
        fo = min(opens) if opens else -1
        # a wrapper's close with no open anywhere before it: a stray protocol tag, not text
        _, close = _earliest(self.buf, (CALLS_CLOSE, TOOL_CLOSE))
        j = self.buf.find(close) if close else -1
        if j >= 0 and (fo < 0 or j < fo) and (k < 0 or j < k):
            if j:
                self._emit_content(out, self.buf[:j])
            self.buf = self.buf[j + len(close):]
            return True
        # a channel terminator before any opener ends the channel first
        if tag is not None and (fo < 0 or k < fo):
            self._boundary_out(out, k, tag, reasoning=False)
            return True
        if t >= 0 and (i < 0 or t < i) and (m is None or t < m.start()):   # the answer's own wrapper: the content pass reads it
            self.state = "content"
            return True
        if m is not None and (i < 0 or m.start() < i):        # a bare call in the tool channel, no wrapper
            if m.start():
                self._emit_content(out, self.buf[:m.start()])   # prose before the call is content
                self.buf = self.buf[m.start():]
                return True
            return self._bare_call(out)
        if i < 0:
            cut = _hold(self.buf, (EOM, EOT, TOOL_OPEN, CALLS_OPEN, CALLS_CLOSE, TOOL_CLOSE))
            bcut = _hold_opener(self.buf)
            if bcut >= 0 and (cut < 0 or bcut < cut):
                cut = bcut
            if cut < 0:
                if self.buf:
                    self._emit_content(out, self.buf)
                    self.buf = ""
                    return True
                return False
            if cut:
                self._emit_content(out, self.buf[:cut])
                self.buf = self.buf[cut:]
                return True
            return False
        if i:
            self._emit_content(out, self.buf[:i])
            self.buf = self.buf[i:]
            return True
        j = self._block_end(CALLS_CLOSE)
        if j < 0:
            if k >= 0 and tag == EOM:                          # unclosed wrapper ended at a channel boundary: text, as written
                self._boundary_out(out, k, tag, reasoning=False)
                return True
            return False                                       # half-written: it waits (through EOT too: finish() flushes it)
        body = self.buf[:j + len(CALLS_CLOSE)]
        self.buf = self.buf[j + len(CALLS_CLOSE):]
        calls = calls_in(body, self.types)
        self._emit_calls(out, calls, from_reasoning=False)
        if not calls:
            self._emit_content(out, body, kind="literal")      # a call block nothing could read: text, never recovery
        return True

    def _bare_call(self, out: list, *, reasoning: bool = False) -> bool:
        """`self.buf` starts at a bare opener (ATEM invoke or function tag): emit its own complete call.
        A literal closing tag inside a value never terminates the call early.  Prose after the invoke's close stays
        in the buffer.  An incomplete invocation is literal text, never a call."""
        m = _OPENS.match(self.buf)
        if m is None:
            return False
        closes = _CLOSES_ATEM if m.group(1) is not None else _CLOSES_FUNC
        j, close_tag = self._block_end_any(m.end(), closes)
        k, tag = _earliest(self.buf, (EOM, EOT))
        if j < 0 or (tag is not None and k < j):
            if tag is None:
                return False                                # a bare call runs to its close or the channel's end
            block = self.buf[:k]
            self.buf = self.buf[k + len(tag):]
            self.state = "lead" if tag == EOM else "end"
            self._reset_content_state()
            self._emit_content(out, block,
                               kind="reasoning" if reasoning else "literal")   # incomplete invocation: never recovery
            out.append(("boundary", ""))
            return True
        end = j + len(close_tag)
        block = self.buf[:end]
        self.buf = self.buf[end:]
        if m.group(1) is None and close_tag == "</atem:invoke>":
            self._pending_calls_close = True
            self._pending_ws = ""
        calls = calls_in(block, self.types)
        self._emit_calls(out, calls, from_reasoning=reasoning)
        if not calls:
            self._emit_content(out, block, kind="reasoning" if reasoning else "literal")
        return True

    def _pass_channel(self, out: list, *, final: bool = False, reasoning: bool = False) -> bool:
        """Content (or reasoning) up to the next tag; fenced code blocks, inline code, blockquotes and quoted
        examples emit as literal text so frontend recovery never executes them.  In the reasoning channel a bare
        call is still surfaced (`_emit_calls`); everything else keeps the channel's own kind."""
        kind = "reasoning" if reasoning else "content"
        if not self.buf:
            return False
        # Channel boundary ends any open example region.
        if self._in_fence:
            fence = "`" * self._in_fence
            tags = (EOM, EOT, fence)
            i, tag = _earliest(self.buf, tags)
            if tag is None:
                cut = _hold(self.buf, tags)
                if cut < 0:
                    self._emit_content(out, self.buf, kind=kind if reasoning else "literal")
                    self.buf = ""
                    return True
                if cut:
                    self._emit_content(out, self.buf[:cut], kind=kind if reasoning else "literal")
                    self.buf = self.buf[cut:]
                    return True
                return False
            if tag == fence:
                run_end = i + len(fence)
                while run_end < len(self.buf) and self.buf[run_end] == "`":
                    run_end += 1
                if run_end == len(self.buf) and not final:
                    if i:
                        self._emit_content(out, self.buf[:i], kind=kind if reasoning else "literal")
                        self.buf = self.buf[i:]
                        return True
                    return False
                self._emit_content(out, self.buf[:run_end], kind=kind if reasoning else "literal")
                self.buf = self.buf[run_end:]
                self._in_fence = 0
                return True
            self._emit_content(out, self.buf[:i], kind=kind if reasoning else "literal")
            self.buf = self.buf[i + len(tag):]
            self._reset_content_state()
            self.state = "lead" if tag == EOM else "end"
            out.append(("boundary", ""))
            return True

        if self._in_inline_ticks:
            closer = "`" * self._in_inline_ticks
            tags = (EOM, EOT, closer)
            i, tag = _earliest(self.buf, tags)
            if tag is None:
                cut = _hold(self.buf, tags)
                if cut < 0:
                    self._emit_content(out, self.buf, kind=kind if reasoning else "literal")
                    self.buf = ""
                    return True
                if cut:
                    self._emit_content(out, self.buf[:cut], kind=kind if reasoning else "literal")
                    self.buf = self.buf[cut:]
                    return True
                return False
            if tag == closer:
                self._emit_content(out, self.buf[:i + len(closer)], kind=kind if reasoning else "literal")
                self.buf = self.buf[i + len(closer):]
                self._in_inline_ticks = 0
                return True
            self._emit_content(out, self.buf[:i], kind=kind if reasoning else "literal")
            self.buf = self.buf[i + len(tag):]
            self._reset_content_state()
            self.state = "lead" if tag == EOM else "end"
            out.append(("boundary", ""))
            return True

        if self._in_quote:
            q = self._in_quote
            tags = (EOM, EOT, q, "\n")
            i, tag = _earliest(self.buf, tags)
            if tag is None:
                cut = _hold(self.buf, tags)
                if cut < 0:
                    self._emit_content(out, self.buf, kind=kind if reasoning else "literal")
                    self.buf = ""
                    return True
                if cut:
                    self._emit_content(out, self.buf[:cut], kind=kind if reasoning else "literal")
                    self.buf = self.buf[cut:]
                    return True
                return False
            if tag in (q, "\n"):
                self._emit_content(out, self.buf[:i + 1], kind=kind if reasoning else "literal")
                self.buf = self.buf[i + 1:]
                self._in_quote = ""
                if tag == "\n":
                    self._at_line_start = True
                return True
            self._emit_content(out, self.buf[:i], kind=kind if reasoning else "literal")
            self.buf = self.buf[i + len(tag):]
            self._reset_content_state()
            self.state = "lead" if tag == EOM else "end"
            out.append(("boundary", ""))
            return True

        if self._in_blockquote:
            tags = (EOM, EOT, "\n")
            i, tag = _earliest(self.buf, tags)
            if tag is None:
                cut = _hold(self.buf, tags)
                if cut < 0:
                    self._emit_content(out, self.buf, kind=kind if reasoning else "literal")
                    self.buf = ""
                    return True
                if cut:
                    self._emit_content(out, self.buf[:cut], kind=kind if reasoning else "literal")
                    self.buf = self.buf[cut:]
                    return True
                return False
            if tag == "\n":
                self._emit_content(out, self.buf[:i + 1], kind=kind if reasoning else "literal")
                self.buf = self.buf[i + 1:]
                self._in_blockquote = False
                self._at_line_start = True
                return True
            self._emit_content(out, self.buf[:i], kind=kind if reasoning else "literal")
            self.buf = self.buf[i + len(tag):]
            self._reset_content_state()
            self.state = "lead" if tag == EOM else "end"
            out.append(("boundary", ""))
            return True

        # Detect Markdown blockquote at start of line (allowing up to 3 leading spaces).
        if self._at_line_start:
            sp = 0
            while sp < len(self.buf) and sp < 3 and self.buf[sp] == " ":
                sp += 1
            if sp == len(self.buf):
                if final:
                    self._emit_content(out, self.buf, kind=kind)
                    self.buf = ""
                    return True
                return False
            if self.buf[sp] == ">":
                self._emit_content(out, self.buf[:sp + 1], kind=kind if reasoning else "literal")
                self.buf = self.buf[sp + 1:]
                self._in_blockquote = True
                return True
            if self.buf[sp] == "\n":
                self._emit_content(out, self.buf[:sp + 1], kind=kind)
                self.buf = self.buf[sp + 1:]
                return True
            self._at_line_start = False

        # Scan for earliest trigger among terminators, inline/fenced backticks, quoted markup, blockquotes, and calls.
        tags = (EOM, EOT, TOOL_OPEN, CALLS_OPEN)
        i, tag = _earliest(self.buf, tags)
        bare = _OPENS.search(self.buf)
        bcut = _hold_opener(self.buf)
        best_pos = i if tag is not None else -1
        best_kind = "tag" if tag is not None else None

        if bare is not None and (best_pos < 0 or bare.start() < best_pos):
            best_pos, best_kind = bare.start(), "bare"

        nl_idx = self.buf.find("\n")
        if nl_idx >= 0 and (best_pos < 0 or nl_idx < best_pos):
            best_pos, best_kind = nl_idx, "nl"

        bt_idx = self.buf.find("`")
        if bt_idx >= 0 and (best_pos < 0 or bt_idx < best_pos):
            best_pos, best_kind = bt_idx, "tick"

        # Find an opening quote followed by an open-angle, not preceded by a word character (avoids apostrophes like
        # I'm), never scanning into an incomplete bare invocation opener such as an ATEM invoke with a name attribute.
        for idx, ch in enumerate(self.buf):
            if best_pos >= 0 and idx >= best_pos:
                break
            if bcut >= 0 and idx >= bcut:
                break
            if ch in ("'", '"'):
                prev = self._prev_char if idx == 0 else self.buf[idx - 1]
                if not (prev.isalnum() or prev in "_.,!?)]}"):
                    if idx + 1 >= len(self.buf):
                        if not final:
                            if idx > 0:
                                self._emit_content(out, self.buf[:idx], kind=kind)
                                self.buf = self.buf[idx:]
                                return True
                            return False
                    elif self.buf[idx + 1] == "<":
                        best_pos, best_kind = idx, "quote"
                        break

        if best_kind is None:
            cut = _hold(self.buf, tags)
            if bcut >= 0 and (cut < 0 or bcut < cut):
                cut = bcut
            if cut < 0:
                self._emit_content(out, self.buf, kind=kind)
                self.buf = ""
                return True
            if cut:
                self._emit_content(out, self.buf[:cut], kind=kind)
                self.buf = self.buf[cut:]
                return True
            return False

        if best_pos > 0:
            self._emit_content(out, self.buf[:best_pos], kind=kind)
            self.buf = self.buf[best_pos:]
            return True

        if best_kind == "nl":
            self._emit_content(out, "\n", kind=kind)
            self.buf = self.buf[1:]
            self._at_line_start = True
            return True

        if best_kind == "quote":
            q = self.buf[0]
            self._emit_content(out, q, kind=kind if reasoning else "literal")
            self.buf = self.buf[1:]
            self._in_quote = q
            return True

        if best_kind == "tick":
            run = 0
            while run < len(self.buf) and self.buf[run] == "`":
                run += 1
            if run == len(self.buf) and not final:
                return False
            ticks = self.buf[:run]
            self.buf = self.buf[run:]
            self._emit_content(out, ticks, kind=kind if reasoning else "literal")
            if run >= 3:
                self._in_fence = run
            else:
                self._in_inline_ticks = run
            return True

        if best_kind == "bare":
            return self._bare_call(out, reasoning=reasoning)

        # best_kind == "tag"
        if tag in (EOM, EOT):
            self.buf = self.buf[len(tag):]
            self.state = "lead" if tag == EOM else "end"
            self._reset_content_state()
            out.append(("boundary", ""))
            return True
        close = TOOL_CLOSE if tag == TOOL_OPEN else CALLS_CLOSE
        j = self._block_end(close, len(tag))
        k, btag = _earliest(self.buf, (EOM, EOT))
        if k >= 0 and (j < 0 or k < j):
            if btag == EOT and j < 0:
                return False      # the turn ends mid-call: the text waits for finish(), never leaks its end token
            self._boundary_out(out, k, btag, reasoning=reasoning)
            return True
        if j < 0:
            return False                                     # half-written: it waits for the rest
        block = self.buf[:j + len(close)]
        self.buf = self.buf[j + len(close):]
        calls = calls_in(block, self.types)
        self._emit_calls(out, calls, from_reasoning=reasoning)
        if not calls:
            self._emit_content(out, block,
                               kind="reasoning" if reasoning else "literal")   # unreadable or non-call: text, never recovery
        return True

    def _flush(self, out: list) -> None:
        if self._pending_ws:
            self._emit_content(out, self._pending_ws)
            self._pending_ws = ""
        self._pending_calls_close = False
        if not self.buf or self.state == "end":
            self.buf = ""
            self.state = "end"
            return
        text = self.buf.replace(EOT, "").replace(EOM, "")    # the turn's and the channel's end tokens are never text
        self.buf = ""
        if text:
            if self.state == "reasoning":
                out.append(("reasoning", text))
            elif self._in_fence or self._in_inline_ticks or self._in_quote or self._in_blockquote:
                self._emit_content(out, text, kind="literal")
            else:
                self._emit_content(out, text)
        self.state = "end"
