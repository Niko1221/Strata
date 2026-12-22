"""Muse Glimmer's channel spelling (Meta's Llama-4-style chat format as the pack's template writes it), translated for serve's OutputParser.

The generation prompt ends at `<|start|>assistant`, so the reply starts in a channel header of its own:

     to=self<|message|>reasoning<|eom|> to=user<|message|>answer<|eot|>
     to=self<|message|>reasoning<|eom|> to=commentary<|message|>body<|eom|> to=NAME<|message|><atem:function_calls>...</atem:function_calls><|eot|>

`to=self` is the reasoning channel, `to=user` / `to=commentary` are the answer, any other recipient is a tool call whose name is the recipient.  A turn's end is `<|eot|>` (the tokenizer's eot
token, a stop for serve); `<|eom|>` is one channel's end and the next channel follows.  A tool call is Meta's own ATEM spelling, `<atem:invoke name="F"><atem:parameter name="K">V</atem:parameter></atem:invoke>`
(parameters: scalars as written, booleans true/false, lists and objects as JSON).

`MuseDialect.feed_channels()` turns the stream into typed chunks, ("reasoning", text) and ("content", text); a whole tool call is a content chunk in the XML form OutputParser reads,
`<tool_call>\\n<function=NAME>\\n<arguments>{json}</arguments>\\n</function>\\n</tool_call>`, and the chunks of one call are held until `</atem:function_calls>` (a half-written call is never run).
The model also writes calls inside the answer channel, as `<tool_call><function=NAME><arguments>{json}</arguments></function></tool_call>` (or `<parameter=K>V</parameter>`
children), with or without a channel header at all; the content pass translates those too, so a client declaring tools sees them wherever the pack spells them.
A literal ` to=...<|message|>` that is not at a channel boundary is text: the dialect only reads a header after the start of the reply or after a `<|eom|>`.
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
    return f'{LEAD}{name}{MSG}{CALLS_OPEN}\n<atem:invoke name="{name}">\n'


def _reject_nonfinite(tok: str):
    raise ValueError(f"non-finite JSON constant: {tok}")


def _parse_finite_float(tok: str) -> float:
    val = float(tok)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float: {tok}")
    return val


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
            return json.loads(s, parse_float=_parse_finite_float, parse_constant=_reject_nonfinite)
        except ValueError:
            pass
    return value


def call_text(name: str, args: str) -> str:
    """One whole call in the form OutputParser reads."""
    # Escape `<` as JSON \u003c so literal `</tool_call>` inside arguments cannot truncate the wrapper XML.
    safe_args = args.replace("<", "\\u003c")
    return f"<tool_call>\n<function={name.strip()}>\n<arguments>{safe_args}</arguments>\n</function>\n</tool_call>"


_OPENS = re.compile(r'<atem:invoke\s+name="?([^"\s>]+)"?\s*>|<function=([^>\s]+)\s*>|'
                    r'<function\s+name="?([^"\s>]+)"?\s*>', re.S)
_PARAM_OPEN = re.compile(r'<atem:parameter\s+name="?([^"\s>]+)"?\s*>|<parameter=([^>\s]+)\s*>|<arguments>', re.S)
_ATEM_AFTER_PARAM = ("<atem:parameter", "</atem:invoke>", "</function>", "</atem:function_calls>", "</tool_call>", "<parameter=", "<arguments>")
_XML_AFTER_PARAM = ("<parameter=", "</function>", "</tool_call>", "<function", "<arguments>", "<atem:parameter", "</atem:invoke>")
_ARGS_AFTER_PARAM = ("</function>", "</tool_call>", "<function", "<arguments>", "<atem:parameter", "</atem:invoke>")
_BARE_OPEN_PREFIXES = ("<atem:invoke", "<function=", "<function ")
_HEADER_RE = re.compile(r"^(?:<\|start\|>assistant)?\s*to=([^\s<]+)\s*$")
_CLOSES_ATEM = ("</atem:invoke>",)
_CLOSES_FUNC = ("</function>", "</atem:invoke>")
# Consume a whole field before looking for the next call. A tag in the
# value is data, even if the value illustrates the tool-call syntax.
_NEXT = re.compile(_OPENS.pattern + r'|</atem:invoke>|</function>|<atem:parameter\b|<parameter=|<arguments>')


def _is_valid_param_close(buf: str, after: int, next_prefixes: tuple[str, ...], *, eof_ok: bool) -> bool | None:
    """True when `buf[after:]` (past whitespace) starts with a tag allowed after a parameter close,
    None when streaming input is too short to decide, False when the close tag was literal value text."""
    j = after
    n = len(buf)
    while j < n and buf[j] in " \t\r\n":
        j += 1
    if j == n:
        return True if eof_ok else None
    rest = buf[j:]
    if any(rest.startswith(p) for p in next_prefixes):
        return True
    if not eof_ok and any(p.startswith(rest) for p in next_prefixes):
        return None
    return False


def _find_param_end(buf: str, start: int, close_tag: str, next_prefixes: tuple[str, ...], *, eof_ok: bool) -> int | None:
    """Return index of the real `close_tag`, skipping literal occurrences inside the parameter value.
    Returns -1 if not found yet, or None if streaming needs more lookahead after a candidate close tag."""
    pos = start
    while True:
        j = buf.find(close_tag, pos)
        if j < 0:
            return -1
        ok = _is_valid_param_close(buf, j + len(close_tag), next_prefixes, eof_ok=eof_ok)
        if ok is True:
            return j
        if ok is None:
            return None
        pos = j + len(close_tag)


def _find_args_end(buf: str, start: int, *, eof_ok: bool) -> int | None:
    """Return index of `</arguments>` outside JSON double-quoted strings (-1: missing, None: need lookahead)."""
    in_str = False
    esc = False
    i = start
    n = len(buf)
    close = "</arguments>"
    clen = len(close)
    while i < n:
        ch = buf[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "<" and buf.startswith(close, i):
            ok = _is_valid_param_close(buf, i + clen, _ARGS_AFTER_PARAM, eof_ok=eof_ok)
            if ok is True:
                return i
            if ok is None:
                return None
            i += clen
            continue
        i += 1
    return -1


def _find_block_end_any(buf: str, open_len: int, close_tags: tuple[str, ...]) -> tuple[int, str | None]:
    """Find the earliest tag in `close_tags` starting after `open_len`, skipping occurrences inside
    parameter/arguments values. Returns (index, tag), or (-1, None) if incomplete / needs more input."""
    pos = open_len
    n = len(buf)
    while pos < n:
        ic, ctag = _earliest(buf[pos:], close_tags)
        if ic >= 0:
            ic += pos
        pm = _PARAM_OPEN.search(buf, pos)
        if pm is not None and (ic < 0 or pm.start() < ic):
            if pm.group(1) is not None:
                end = _find_param_end(buf, pm.end(), "</atem:parameter>", _ATEM_AFTER_PARAM, eof_ok=False)
                if end is None or end < 0:
                    return -1, None
                pos = end + len("</atem:parameter>")
            elif pm.group(2) is not None:
                end = _find_param_end(buf, pm.end(), "</parameter>", _XML_AFTER_PARAM, eof_ok=False)
                if end is None or end < 0:
                    return -1, None
                pos = end + len("</parameter>")
            else:
                end = _find_args_end(buf, pm.end(), eof_ok=False)
                if end is None or end < 0:
                    return -1, None
                pos = end + len("</arguments>")
            continue
        return ic, ctag
    return -1, None


def _find_block_end(buf: str, open_len: int, close_tag: str) -> int:
    """Find `close_tag` starting after `open_len`, skipping occurrences inside parameter/arguments values.
    Returns index of `close_tag`, or -1 if incomplete / needs more streaming input."""
    idx, _ = _find_block_end_any(buf, open_len, (close_tag,))
    return idx


def calls_in(block: str, is_string=None) -> list[str]:
    """Translate complete top-level invocations, keeping declared string parameters verbatim.
    An invocation without its matching closing tag is rejected and never emitted."""
    out: list[str] = []
    name = None
    closes: tuple[str, ...] = ()
    args = {}
    pos = 0
    while True:
        m = _NEXT.search(block, pos)
        if m is None:
            return out  # any open invocation without a matching close tag is incomplete
        if m.lastindex is not None:  # a function opener starts a new invocation (incomplete previous call is dropped)
            name = m.group(m.lastindex)
            closes = _CLOSES_ATEM if m.group(1) is not None else _CLOSES_FUNC
            args = {}
            pos = m.end()
            continue
        tok = m.group(0)
        if tok in ("</atem:invoke>", "</function>"):
            if name is not None and tok in closes:
                out.append(call_text(name, json.dumps(args, ensure_ascii=False, allow_nan=False)))
                name = None
                closes = ()
                args = {}
            pos = m.end()
            continue
        if name is None:
            pos = m.end()
            continue
        if tok == "<arguments>":
            end = _find_args_end(block, m.end(), eof_ok=True)
            if end is None or end < 0:
                return out
            raw_args = block[m.end():end]
            try:
                params = json.loads(raw_args, parse_float=_parse_finite_float, parse_constant=_reject_nonfinite)
            except ValueError:
                params = raw_args.strip()
            args = params if isinstance(params, dict) else {"input": params}
            pos = end + len("</arguments>")
            continue
        pm = _PARAM_OPEN.match(block, m.start())
        if not pm:
            pos = m.end()
            continue
        if pm.group(1) is not None:
            key = pm.group(1)
            close_tag, after_tags = "</atem:parameter>", _ATEM_AFTER_PARAM
        else:
            key = pm.group(2)
            close_tag, after_tags = "</parameter>", _XML_AFTER_PARAM
        end = _find_param_end(block, pm.end(), close_tag, after_tags, eof_ok=True)
        if end is None or end < 0:
            return out  # truncated parameter, including any example tags inside it
        value = block[pm.end():end]
        args[key] = value if is_string and is_string(name, key) else _typed(value)
        pos = end + len(close_tag)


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


def _hold_bare(buf: str) -> int:
    """Earliest index of an incomplete bare invocation opener (`<atem:invoke ...`, `<function=...`) near the end of `buf`."""
    best = _hold(buf, _BARE_OPEN_PREFIXES)
    for p in _BARE_OPEN_PREFIXES:
        idx = buf.rfind(p)
        if idx >= 0 and buf.find(">", idx) < 0 and len(buf) - idx <= MAX_HEADER:
            if best < 0 or idx < best:
                best = idx
    return best


def _header_ok(b: str) -> bool:
    """`b` can still become a channel header (`<|start|>assistant to=NAME<|message|>`, sometimes without the `<|start|>assistant` part)."""
    if not b:
        return True
    if _START.startswith(b):
        return True
    h = (b[len(_START):] if b.startswith(_START) else b).lstrip()
    if h == "" or "to=".startswith(h):
        return True
    if not h.startswith("to="):
        return False
    rec = h[3:]
    idx = rec.find("<")
    if idx >= 0:
        tag_part = rec[idx:]
        if not MSG.startswith(tag_part):
            return False
        rec = rec[:idx]
    # Recipient must be a single non-whitespace token (optional trailing whitespace before <|message|>).
    rec_stripped = rec.rstrip()
    if not rec_stripped:
        return True
    return not any(ch.isspace() for ch in rec_stripped)


class MuseDialect:
    """Stateful: one per reply."""

    def __init__(self, is_string=None):
        self.is_string = is_string
        self.state = "lead"          # lead | reasoning | content | tool | end
        self.buf = ""
        self.recipient = ""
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
    def _pass(self, out: list, kind: str, tags: tuple[str, ...]) -> bool:
        """Emit `buf` up to the next tag (its unclosed tail waits): True when something moved."""
        i, tag = _earliest(self.buf, tags)
        if tag is None:
            cut = _hold(self.buf, tags)
            if cut < 0:
                if self.buf:
                    out.append((kind, self.buf))
                    self.buf = ""
                    return True
                return False
            if cut:
                out.append((kind, self.buf[:cut]))
                self.buf = self.buf[cut:]
                return True
            return False
        if i:
            out.append((kind, self.buf[:i]))
        self.buf = self.buf[i + len(tag):]
        if tag in (EOM, EOT):
            self.state = "lead" if tag == EOM else "end"
            self._reset_content_state()
            out.append(("boundary", ""))
        return True

    def _consume_pending_wrapper_close(self, out: list, *, final: bool) -> bool | None:
        """Handle optional orphan `</atem:function_calls>` following hybrid `<function ...></atem:invoke>`.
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
            if not self.buf:
                return False
            i = self.buf.find(MSG)
            if i >= 0:
                head = self.buf[:i]
                hm = _HEADER_RE.match(head)
                if hm is not None and len(head) <= MAX_HEADER:
                    self.buf = self.buf[i + len(MSG):]
                    self.recipient = hm.group(1)
                    self.state = ("reasoning" if self.recipient == "self" else
                                  "tool" if self.recipient not in ("user", "commentary") else "content")
                    self._reset_content_state()
                    return True
                # `<|message|>` appeared after non-header prose: stay in content mode without stripping it.
                self.state = "content"
                return True
            if len(self.buf) <= MAX_HEADER and _header_ok(self.buf):
                return False                                     # the header is still arriving
            if _earliest(self.buf, (TOOL_OPEN, CALLS_OPEN))[1] is not None or _OPENS.search(self.buf) is not None:
                self.state = "content"                           # no header but a call: the content pass reads it
                return True
            cut = _hold(self.buf, (MSG, EOM, EOT, TOOL_OPEN, CALLS_OPEN))
            bcut = _hold_bare(self.buf)
            if bcut >= 0 and (cut < 0 or bcut < cut):
                cut = bcut
            if cut > 0:
                self._emit_content(out, self.buf[:cut])
                self.buf = self.buf[cut:]
            elif cut < 0:
                self._emit_content(out, self.buf)                # no header: the reply is plain content
                self.buf = ""
            self.state = "content"
            return True
        if self.state == "reasoning":
            # Keep reasoning strictly as reasoning: never synthesize tool events from quoted/fenced blocks in to=self.
            return self._pass(out, "reasoning", (EOM, EOT))
        if self.state == "content":
            return self._pass_content(out, final=final)
        if self.state == "tool":
            k, tag = _earliest(self.buf, (EOM, EOT))
            i = self.buf.find(CALLS_OPEN)
            m = _OPENS.search(self.buf)
            first_open = i
            if m is not None and (first_open < 0 or m.start() < first_open):
                first_open = m.start()
            # Always handle a channel terminator before inspecting any invocation opener past it.
            if tag is not None and (first_open < 0 or k < first_open):
                if k:
                    self._emit_content(out, self.buf[:k])
                self.buf = self.buf[k + len(tag):]
                self.state = "lead" if tag == EOM else "end"
                self._reset_content_state()
                out.append(("boundary", ""))
                return True
            if m is not None and (i < 0 or m.start() < i):        # a bare call in the tool channel, no wrapper
                if m.start():
                    self._emit_content(out, self.buf[:m.start()])   # prose before the call is content
                    self.buf = self.buf[m.start():]
                    return True
                return self._bare_call(out)
            if i < 0:
                cut = _hold(self.buf, (EOM, EOT, CALLS_OPEN))
                bcut = _hold_bare(self.buf)
                if bcut >= 0 and (cut < 0 or bcut < cut):
                    cut = bcut
                if cut < 0:
                    if self.buf:
                        self._emit_content(out, self.buf)
                        self.buf = ""
                        return True
                    return False
                if cut > 0:
                    self._emit_content(out, self.buf[:cut])
                    self.buf = self.buf[cut:]
                    return True
                return False
            if i:
                self._emit_content(out, self.buf[:i])
                self.buf = self.buf[i:]
                return True
            j = _find_block_end(self.buf, len(CALLS_OPEN), CALLS_CLOSE)
            if j < 0:
                if k >= 0:                                        # unclosed wrapper ended at channel boundary
                    self._emit_content(out, self.buf[:k], kind="literal")
                    self.buf = self.buf[k + len(tag):]
                    self.state = "lead" if tag == EOM else "end"
                    self._reset_content_state()
                    out.append(("boundary", ""))
                    return True
                return False
            body = self.buf[:j + len(CALLS_CLOSE)]
            self.buf = self.buf[j + len(CALLS_CLOSE):]
            calls = calls_in(body, self.is_string)
            for c in calls:
                self._emit_content(out, c)
            if not calls:
                self._emit_content(out, body, kind="literal")    # rejected call block: never enter recovery
            return True
        return False

    def _bare_call(self, out: list) -> bool:
        """`self.buf` starts at a bare opener (`<atem:invoke>` / `<function=...>`): emit its own complete call.
        Uses parameter-aware close scanning so literal closing tags in values never terminate the call early.
        Prose after the invoke's close stays in the buffer. Incomplete invocations emit as literal text."""
        m = _OPENS.match(self.buf)
        if m is None:
            return False
        closes = _CLOSES_ATEM if m.group(1) is not None else _CLOSES_FUNC
        j, close_tag = _find_block_end_any(self.buf, m.end(), closes)
        k, tag = _earliest(self.buf, (EOM, EOT))
        if j < 0 or (tag is not None and k < j):
            if tag is None:
                return False                                # a bare call runs to its close or channel's end
            block = self.buf[:k]
            self.buf = self.buf[k + len(tag):]
            self.state = "lead" if tag == EOM else "end"
            self._reset_content_state()
            self._emit_content(out, block, kind="literal")  # incomplete invocation: bypass frontend recovery
            out.append(("boundary", ""))
            return True
        end = j + len(close_tag)
        block = self.buf[:end]
        self.buf = self.buf[end:]
        if m.group(1) is None and close_tag == "</atem:invoke>":
            self._pending_calls_close = True
            self._pending_ws = ""
        calls = calls_in(block, self.is_string)
        for c in calls:
            self._emit_content(out, c)
        if not calls:
            self._emit_content(out, block, kind="literal")
        return True

    def _pass_content(self, out: list, *, final: bool = False) -> bool:
        """Content up to the next tag; fenced code blocks, inline code, blockquotes, quoted examples,
        and rejected calls emit as 'literal' so frontend recovery never executes them."""
        if not self.buf:
            return False
        fence = "```"
        # Channel boundary ends any open example region.
        if self._in_fence:
            fence = "`" * self._in_fence
            tags = (EOM, EOT, fence)
            i, tag = _earliest(self.buf, tags)
            if tag is None:
                cut = _hold(self.buf, tags)
                if cut < 0:
                    self._emit_content(out, self.buf, kind="literal")
                    self.buf = ""
                    return True
                if cut:
                    self._emit_content(out, self.buf[:cut], kind="literal")
                    self.buf = self.buf[cut:]
                    return True
                return False
            if tag == fence:
                run_end = i
                while run_end < len(self.buf) and self.buf[run_end] == "`":
                    run_end += 1
                if run_end == len(self.buf) and not final:
                    if i:
                        self._emit_content(out, self.buf[:i], kind="literal")
                        self.buf = self.buf[i:]
                        return True
                    return False
                self._emit_content(out, self.buf[:run_end], kind="literal")
                self.buf = self.buf[run_end:]
                self._in_fence = 0
                return True
            self._emit_content(out, self.buf[:i], kind="literal")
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
                    self._emit_content(out, self.buf, kind="literal")
                    self.buf = ""
                    return True
                if cut:
                    self._emit_content(out, self.buf[:cut], kind="literal")
                    self.buf = self.buf[cut:]
                    return True
                return False
            if tag == closer:
                self._emit_content(out, self.buf[:i + len(closer)], kind="literal")
                self.buf = self.buf[i + len(closer):]
                self._in_inline_ticks = 0
                return True
            self._emit_content(out, self.buf[:i], kind="literal")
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
                    self._emit_content(out, self.buf, kind="literal")
                    self.buf = ""
                    return True
                if cut:
                    self._emit_content(out, self.buf[:cut], kind="literal")
                    self.buf = self.buf[cut:]
                    return True
                return False
            if tag == q or tag == "\n":
                self._emit_content(out, self.buf[:i + 1], kind="literal")
                self.buf = self.buf[i + 1:]
                self._in_quote = ""
                if tag == "\n":
                    self._at_line_start = True
                return True
            self._emit_content(out, self.buf[:i], kind="literal")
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
                    self._emit_content(out, self.buf, kind="literal")
                    self.buf = ""
                    return True
                if cut:
                    self._emit_content(out, self.buf[:cut], kind="literal")
                    self.buf = self.buf[cut:]
                    return True
                return False
            if tag == "\n":
                self._emit_content(out, self.buf[:i + 1], kind="literal")
                self.buf = self.buf[i + 1:]
                self._in_blockquote = False
                self._at_line_start = True
                return True
            self._emit_content(out, self.buf[:i], kind="literal")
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
                    self._emit_content(out, self.buf)
                    self.buf = ""
                    return True
                return False
            if self.buf[sp] == ">":
                self._emit_content(out, self.buf[:sp + 1], kind="literal")
                self.buf = self.buf[sp + 1:]
                self._in_blockquote = True
                return True
            if self.buf[sp] == "\n":
                self._emit_content(out, self.buf[:sp + 1])
                self.buf = self.buf[sp + 1:]
                return True
            self._at_line_start = False

        # Scan for earliest trigger among terminators, inline/fenced backticks, quoted markup, blockquotes, and calls.
        tags = (EOM, EOT, TOOL_OPEN, CALLS_OPEN)
        i, tag = _earliest(self.buf, tags)
        bare = _OPENS.search(self.buf)
        bcut = _hold_bare(self.buf)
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

        # Find an opening quote `'<` or `"<` not preceded by a word character or closing punctuation
        # (avoids apostrophes like I'm and closing quotes like `He said "done."<tool_call>`),
        # never scanning into an incomplete bare invocation opener such as `<atem:invoke name="...`.
        for idx, ch in enumerate(self.buf):
            if best_pos >= 0 and idx >= best_pos:
                break
            if bcut >= 0 and idx >= bcut:
                break
            if ch in ("'", '"'):
                prev = self._prev_char if idx == 0 else self.buf[idx - 1]
                if not (prev.isalnum() or prev in "_.,;!?)]}'\""):
                    if idx + 1 >= len(self.buf):
                        if not final:
                            if idx > 0:
                                self._emit_content(out, self.buf[:idx])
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
                self._emit_content(out, self.buf)
                self.buf = ""
                return True
            if cut:
                self._emit_content(out, self.buf[:cut])
                self.buf = self.buf[cut:]
                return True
            return False

        if best_pos > 0:
            self._emit_content(out, self.buf[:best_pos])
            self.buf = self.buf[best_pos:]
            return True

        if best_kind == "nl":
            self._emit_content(out, "\n")
            self.buf = self.buf[1:]
            self._at_line_start = True
            return True

        if best_kind == "quote":
            q = self.buf[0]
            self._emit_content(out, q, kind="literal")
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
            self._emit_content(out, ticks, kind="literal")
            if run >= 3:
                self._in_fence = run
            else:
                self._in_inline_ticks = run
            return True

        if best_kind == "bare":
            return self._bare_call(out)

        # best_kind == "tag"
        if tag in (EOM, EOT):
            self.buf = self.buf[len(tag):]
            self.state = "lead" if tag == EOM else "end"
            self._reset_content_state()
            out.append(("boundary", ""))
            return True
        close = TOOL_CLOSE if tag == TOOL_OPEN else CALLS_CLOSE
        j = _find_block_end(self.buf, len(tag), close)
        k, btag = _earliest(self.buf, (EOM, EOT))
        if k >= 0 and (j < 0 or k < j):
            self._emit_content(out, self.buf[:k], kind="literal")
            self.buf = self.buf[k + len(btag):]
            self.state = "lead" if btag == EOM else "end"
            self._reset_content_state()
            out.append(("boundary", ""))
            return True
        if j < 0:
            return False                                     # half-written: it waits for the rest
        block = self.buf[:j + len(close)]
        self.buf = self.buf[j + len(close):]
        calls = calls_in(block, self.is_string)
        for c in calls:
            self._emit_content(out, c)
        if not calls:
            self._emit_content(out, block, kind="literal")   # rejected block: bypass frontend recovery
        return True

    def _flush(self, out: list) -> None:
        if self._pending_ws:
            self._emit_content(out, self._pending_ws)
            self._pending_ws = ""
        self._pending_calls_close = False
        if not self.buf or self.state == "end":
            self.buf = ""
            return
        if self.state == "reasoning":
            out.append(("reasoning", self.buf))
        elif self._in_fence or self._in_inline_ticks or self._in_quote or self._in_blockquote:
            self._emit_content(out, self.buf, kind="literal")
        else:
            self._emit_content(out, self.buf)
        self.buf = ""
