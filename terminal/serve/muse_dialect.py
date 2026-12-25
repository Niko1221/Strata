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
import unicodedata

MSG = "<|message|>"
EOM, EOT = "<|eom|>", "<|eot|>"
START_TOK = "<|start|>"
ALL_CHANNEL_TAGS = (EOM, EOT, MSG, START_TOK)
LEAD = " to="
_START = "<|start|>assistant"
CALLS_OPEN, CALLS_CLOSE = "<atem:function_calls>", "</atem:function_calls>"
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
MAX_HEADER = 256             # a "recipient" longer than this is not one: the header was prose
_INVOKE = re.compile(r'<atem:invoke\s+name="?([^"\s>]+)"?\s*>(.*?)</atem:invoke>', re.S)
_PARAM = re.compile(r'<atem:parameter\s+name="?([^"\s>]+)"?\s*>(.*?)</atem:parameter>', re.S)
_OPEN = re.compile(r'<function(?:=([^>\s]+)|\s+name="?([^"\s>]+)"?)\s*>', re.S)
_ARGS = re.compile(r"<arguments>(.*?)</arguments>", re.S)
_XPARAM = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.S)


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
        if tool.get("type") == "namespace":
            return False
        name = tool.get("function", tool).get("name")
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
            return json.loads(s)
        except ValueError:
            pass
    return value


def call_text(name: str, args: str) -> str:
    """One whole call in the form OutputParser reads."""
    # Escape `<` as JSON \u003c so literal `</tool_call>` inside arguments cannot truncate the wrapper XML.
    safe_args = args.replace("<", "\\u003c")
    return f"<tool_call>\n<function={name.strip()}>\n<arguments>{safe_args}</arguments>\n</function>\n</tool_call>"


_OPENS = re.compile(r'<atem:invoke\s+name="?([^"\s>]+)"?\s*>|<function=([^>\s]+)\s*>|<function\s+name="?([^"\s>]+)"?\s*>', re.S)
# A parameter's opening tag (ATEM's, or the `<parameter=K` spelling), or a JSON `<arguments>` block.
_P_OPEN = re.compile(r'<atem:parameter\s+name="?([^"\s>]+)"?[^>]*>'
                     r'|<parameter\s*=\s*([^>\s]+)\s*>'
                     r'|<parameter\s+name="?([^"\s>]+)"?[^>]*>'
                     r'|<arguments>')
# What ends a value's region: the next parameter, a call's close tag.  A bare opener is not one: it may be the value's text.
_P_LIMIT = re.compile(r'<atem:parameter\b|<parameter\b|<arguments>|</atem:invoke>|</function>|</atem:function_calls>|</tool_call>')
_BARE_OPEN_PREFIXES = ("<atem:invoke", "<function=", "<function ")
_HEADER_RE = re.compile(r"^(?:(?:<\|start\|>)?assistant)?\s*to=([^\s<]+)\s*$")
_CLOSES_ATEM = ("</atem:invoke>",)
_CLOSES_FUNC = ("</function>", "</atem:invoke>")


def _declared_types(prop, depth: int = 0) -> list[str] | None:
    """Resolve a JSON schema property's declared type(s) across plain `type`, type lists, and nested `anyOf` / `oneOf`.
    Returns None when any branch names no type (e.g. `$ref` or an open schema) so callers keep fallback parsing."""
    if not isinstance(prop, dict) or depth > 8:
        return None
    t = prop.get("type")
    if t is not None:
        if isinstance(t, str):
            return [t]
        if isinstance(t, list) and t and all(isinstance(x, str) for x in t):
            out: list[str] = []
            for x in t:
                if x not in out:
                    out.append(x)
            return out
        return None
    for key in ("anyOf", "oneOf"):
        branches = prop.get(key)
        if isinstance(branches, list) and branches:
            out = []
            for b in branches:
                bt = _declared_types(b, depth + 1)
                if bt is None:
                    return None
                for x in bt:
                    if x not in out:
                        out.append(x)
            return out
    return None


def _declared(prop) -> str | None:
    """The single non-null type `prop` declares (`kind` or `nullable <kind>`), or None for mixed/open schemas."""
    kinds = _declared_types(prop)
    if not kinds:
        return None
    nullable = "null" in kinds
    non_null = [k for k in kinds if k != "null"]
    if len(non_null) != 1:
        return None
    kind = non_null[0]
    return f"nullable {kind}" if nullable else kind


def tool_types(tools) -> dict:
    """The declared JSON type of each property, per tool: a string stays a string even when it reads true or {json}.
    A declared name is also found under its unambiguous aliases (the frontend's rules): the bare member of a dotted
    name (`test.echo` is invoked as `echo`), the `__` / `_` / `=` spellings, and the `tools.` / `functions.` prefixes."""
    out: dict[str, dict[str, str | None]] = {}
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        props = ((fn.get("parameters") or {}).get("properties") or {})
        out[fn["name"].strip()] = {k: _declared(v) for k, v in props.items() if isinstance(v, dict)}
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
    if want and want.startswith("nullable "):
        if text == "null":
            return None
        want = want[len("nullable "):]
    if want == "string":
        return value
    if want in ("boolean", "bool"):
        return text == "true" if text in ("true", "false") else value
    if want in ("object", "array"):
        try:
            return json.loads(text)
        except ValueError:
            return value
    if want == "integer":
        try:
            return int(text)
        except ValueError:
            return value
    if want == "number":
        try:
            return int(text)
        except ValueError:
            pass
        try:
            n = float(text)
            return n if math.isfinite(n) else value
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


def _params(inner: str, types: dict | None = None, *, is_string=None, tool_name: str = "") -> dict:
    scanned = [s for s in _scan(inner) if s[4]]
    for _, _, name, value, _ in scanned:
        if name is None:                                     # a JSON arguments block
            try:
                params = json.loads(value)
            except ValueError:
                params = {"input": value.strip()}
            return params if isinstance(params, dict) else {"input": params}
    out = {}
    for _, _, k, v, _ in scanned:
        if is_string is not None:
            out[k] = v if is_string(tool_name, k) else _typed(v)
        else:
            out[k] = _coerced(v, _declares(types, k))
    return out


def _lookup_tool_types(types: dict | None, name: str) -> dict | None:
    """#10785: look up a tool's parameter types with exact-name priority and unambiguous Unicode Cf normalization."""
    if not types or not isinstance(name, str):
        return None
    if name in types:
        return types[name]
    if not any(unicodedata.category(ch) == "Cf" for ch in name):
        return None
    stripped = "".join(ch for ch in name if unicodedata.category(ch) != "Cf")
    cands = [stripped]
    for sep in (".", "_", " "):
        parts: list[str] = []
        in_cf = False
        for ch in name:
            if unicodedata.category(ch) == "Cf":
                if not in_cf:
                    parts.append(sep)
                    in_cf = True
            else:
                parts.append(ch)
                in_cf = False
        cand = "".join(parts)
        if cand not in cands:
            cands.append(cand)
    matched: list[dict] = []
    for cand in cands:
        if cand in types:
            schema = types[cand]
            if not any(m is schema for m in matched):
                matched.append(schema)
    return matched[0] if len(matched) == 1 else None


def calls_in(block: str, types_or_is_string=None) -> list[str]:
    """Every call the block spells, in order, as the XML call texts OutputParser reads. Each opener (`<atem:invoke`,
    `<function=F`, `<function name=F`) takes the text up to the next opener, so whichever spelling of parameters follows is
    read by `_params` (JSON in `<arguments>`, or `<parameter=K`, or `<atem:parameter name=K`).  An invocation without its
    matching closing tag is rejected and never emitted."""
    is_string = types_or_is_string if callable(types_or_is_string) else None
    types = None if is_string is not None else types_or_is_string
    out: list[str] = []
    spans = [(a, b) for a, b, _, _, _ in _scan(block)]       # an opener inside a value is the value's text
    inside = lambda i: any(a <= i < b for a, b in spans)
    ms = [m for m in _OPENS.finditer(block) if not inside(m.start())]
    for i, m in enumerate(ms):
        name = next(g for g in m.groups() if g)
        inner = block[m.end(): ms[i + 1].start() if i + 1 < len(ms) else len(block)]
        closes = _CLOSES_ATEM if m.group(1) is not None else _CLOSES_FUNC
        inner_scanned = list(_scan(inner))
        inner_spans = [(a, b) for a, b, _, _, _ in inner_scanned]
        close_pos = -1
        for c in closes:
            j = inner.find(c)
            while j >= 0 and any(a <= j < b for a, b in inner_spans):
                j = inner.find(c, j + 1)
            if j >= 0 and (close_pos < 0 or j < close_pos):
                close_pos = j
        if close_pos < 0:
            continue                                          # incomplete invocation: text, never a call
        body_inner = inner[:close_pos]
        has_param = any(closed and b <= close_pos for _, b, _, _, closed in inner_scanned)
        if not has_param and body_inner.strip():
            continue                                          # #11237: plain-text body with no parameter or <arguments> block is prose XML, not a tool call
        params = _params(body_inner, _lookup_tool_types(types, name.strip()), is_string=is_string, tool_name=name.strip())
        out.append(call_text(name, json.dumps(params, ensure_ascii=False)))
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
        self.is_string = tools if callable(tools) else None
        self.types = {} if callable(tools) else tool_types(tools)
        self.state = "lead"          # lead | reasoning | content | tool | end
        self.buf = ""
        self.recipient = ""
        self._in_fence = False
        self._in_inline_ticks = 0
        self._in_quote = ""
        self._in_blockquote = False
        self._at_line_start = True
        self._prev_char = "\n"
        self._pending_calls_close = False
        self._pending_ws = ""
        self._in_token_feed = False
        self._saw_token_feed = False

    def _reset_content_state(self) -> None:
        self._in_fence = False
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

    def _ctrl_tags(self) -> tuple[str, ...]:
        return () if self._in_token_feed else (EOM, EOT)

    def feed_token(self, piece: str, *, is_special: bool) -> list[tuple[str, str]]:
        """Token-aware streaming entry point: ordinary BPE tokens (`is_special=False`) are
        never matched as `<|eom|>`, `<|eot|>`, `<|message|>`, or `<|start|>` channel delimiters."""
        if not piece:
            return []
        self._saw_token_feed = True
        if self.state == "end":
            self.buf = ""
            return []
        out: list[tuple[str, str]] = []
        self._in_token_feed = True
        try:
            if is_special and piece in ALL_CHANNEL_TAGS:
                if piece == START_TOK:
                    if self.state == "lead" and not self.buf:
                        self.buf = START_TOK
                        return []
                    self.buf += piece
                    while self._step(out, final=False):
                        pass
                elif piece == MSG:
                    if self.state == "lead":
                        hm = _HEADER_RE.match(self.buf) if len(self.buf) <= MAX_HEADER else None
                        if hm is not None:
                            self.buf = ""
                            self.recipient = hm.group(1).strip().strip("\"'")
                            self.state = ("reasoning" if self.recipient == "self" else
                                          "tool" if self.recipient and self.recipient not in ("user", "commentary") else "content")
                            self._reset_content_state()
                            return []
                        self.buf += piece
                        self.state = "content"
                        while self._step(out, final=False):
                            pass
                    else:
                        self.buf += piece
                        while self._step(out, final=False):
                            pass
                else:
                    # piece in (EOM, EOT)
                    while self._step(out, final=False):
                        pass
                    if self._pending_ws:
                        self._emit_content(out, self._pending_ws)
                        self._pending_ws = ""
                    self._pending_calls_close = False
                    if self.state == "lead":
                        if self.buf:
                            self._emit_content(out, self.buf, kind="literal")
                            self.buf = ""
                        self.state = "lead" if piece == EOM else "end"
                        self._reset_content_state()
                        if piece == EOT:
                            out.append(("boundary", ""))
                    elif self.state == "reasoning":
                        if self.buf:
                            out.append(("reasoning", self.buf))
                            self.buf = ""
                        self.state = "lead" if piece == EOM else "end"
                        self._reset_content_state()
                        out.append(("boundary", ""))
                    else:
                        if self.buf:
                            if (self.state == "tool" or self._in_fence or self._in_inline_ticks
                                    or self._in_quote or self._in_blockquote
                                    or self.buf.startswith((CALLS_OPEN, TOOL_OPEN))
                                    or _OPENS.match(self.buf)):
                                self._emit_content(out, self.buf, kind="literal")
                            else:
                                self._emit_content(out, self.buf)
                            self.buf = ""
                        self.state = "lead" if piece == EOM else "end"
                        self._reset_content_state()
                        out.append(("boundary", ""))
            else:
                self.buf += piece
                while self._step(out, final=False):
                    pass
        finally:
            self._in_token_feed = False
        return [(k, t) for k, t in out if t or k == "boundary"]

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
            return self._step_lead(out)
        if self.state == "reasoning":
            # Keep reasoning strictly as reasoning: never synthesize tool events from bare/quoted/fenced blocks in to=self.
            if self._in_token_feed:
                if self.buf:
                    out.append(("reasoning", self.buf))
                    self.buf = ""
                    return True
                return False
            return self._pass(out, "reasoning", (EOM, EOT))
        if self.state == "content":
            return self._pass_content(out, final=final)
        if self.state == "tool":
            return self._step_tool(out)
        return False

    def _call_type_arg(self):
        return self.is_string if self.is_string is not None else self.types

    def _step_lead(self, out: list) -> bool:
        if not self._in_token_feed:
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
        if not self._in_token_feed:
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
                # `<|message|>` appeared after non-header prose: stay in content mode without stripping it.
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
        cut = _hold(self.buf, (TOOL_OPEN, CALLS_OPEN) if self._in_token_feed else (MSG, EOM, EOT, TOOL_OPEN, CALLS_OPEN))
        bcut = _hold_opener(self.buf)
        if bcut >= 0 and (cut < 0 or bcut < cut):
            cut = bcut
        if cut >= 0:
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

    def _boundary_out(self, out: list, upto: int, tag: str) -> None:
        """Release `buf[:upto]` at a channel boundary (an unclosed call block is literal text), then the boundary."""
        if upto:
            self._emit_content(out, self.buf[:upto], kind="literal")
        self.buf = self.buf[upto + len(tag):]
        self.state = "lead" if tag == EOM else "end"
        self._reset_content_state()
        out.append(("boundary", ""))

    def _step_tool(self, out: list) -> bool:
        i = self.buf.find(CALLS_OPEN)
        t = self.buf.find(TOOL_OPEN)
        m = _OPENS.search(self.buf)
        k, tag = (-1, None) if self._in_token_feed else _earliest(self.buf, (EOM, EOT))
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
        # Always handle a channel terminator before inspecting any invocation opener past it.
        if tag is not None and (fo < 0 or k < fo):
            self._boundary_out(out, k, tag)
            return True
        if t >= 0 and (i < 0 or t < i) and (m is None or t < m.start()):   # the answer's own wrapper: content pass reads it
            self.state = "content"
            return True
        if m is not None and (i < 0 or m.start() < i):        # a bare call in the tool channel, no wrapper
            if m.start():
                self._emit_content(out, self.buf[:m.start()])   # prose before the call is content
                self.buf = self.buf[m.start():]
                return True
            return self._bare_call(out)
        if i < 0:
            cut = _hold(self.buf, self._ctrl_tags() + (TOOL_OPEN, CALLS_OPEN, CALLS_CLOSE, TOOL_CLOSE))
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
        j = self._block_end(CALLS_CLOSE, len(CALLS_OPEN))
        if j < 0:
            if k >= 0 and tag == EOM:                          # unclosed wrapper ended at channel boundary
                self._boundary_out(out, k, tag)
                return True
            return False                                       # half-written: waits (through EOT too: finish() flushes it)
        body = self.buf[:j + len(CALLS_CLOSE)]
        self.buf = self.buf[j + len(CALLS_CLOSE):]
        calls = calls_in(body, self._call_type_arg())
        for c in calls:
            self._emit_content(out, c)
        if not calls:
            self._emit_content(out, body, kind="literal")    # rejected call block: never enter recovery
        return True

    def _bare_call(self, out: list) -> bool:
        """`self.buf` starts at a bare opener (`<atem:invoke>` / `<function=...>`): emit its own complete call.
        Uses parameter-aware close scanning so literal closing tags in values never terminate the call early.
        Prose after the invoke's close stays in the buffer. Incomplete invocations emit as literal text."""
        m = _OPENS.match(self.buf)
        if m is None:
            return False
        closes = _CLOSES_ATEM if m.group(1) is not None else _CLOSES_FUNC
        j, close_tag = self._block_end_any(m.end(), closes)
        k, tag = (-1, None) if self._in_token_feed else _earliest(self.buf, (EOM, EOT))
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
        calls = calls_in(block, self._call_type_arg())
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
            tags = self._ctrl_tags() + (fence,)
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
            self._emit_content(out, self.buf[:i] + (fence if tag == fence else ""), kind="literal")
            self.buf = self.buf[i + len(tag):]
            if tag == fence:
                self._in_fence = False
            else:
                self._reset_content_state()
                self.state = "lead" if tag == EOM else "end"
                out.append(("boundary", ""))
            return True

        if self._in_inline_ticks:
            closer = "`" * self._in_inline_ticks
            tags = self._ctrl_tags() + (closer,)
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
            tags = self._ctrl_tags() + (q,)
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
            if tag == q:
                self._emit_content(out, self.buf[:i + 1], kind="literal")
                self.buf = self.buf[i + 1:]
                self._in_quote = ""
                return True
            self._emit_content(out, self.buf[:i], kind="literal")
            self.buf = self.buf[i + len(tag):]
            self._reset_content_state()
            self.state = "lead" if tag == EOM else "end"
            out.append(("boundary", ""))
            return True

        if self._in_blockquote:
            tags = self._ctrl_tags() + ("\n",)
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
        tags = self._ctrl_tags() + (TOOL_OPEN, CALLS_OPEN)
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

        # Find an opening quote `'<` or `"<` not preceded by a word character (avoids apostrophes like I'm),
        # never scanning into an incomplete bare invocation opener such as `<atem:invoke name="...`.
        for idx, ch in enumerate(self.buf):
            if best_pos >= 0 and idx >= best_pos:
                break
            if bcut >= 0 and idx >= bcut:
                break
            if ch in ("'", '"'):
                prev = self._prev_char if idx == 0 else self.buf[idx - 1]
                if not (prev.isalnum() or prev == "_"):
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
            if run == len(self.buf) and not final and run < 3:
                return False
            ticks = self.buf[:run]
            self.buf = self.buf[run:]
            self._emit_content(out, ticks, kind="literal")
            if run >= 3:
                self._in_fence = True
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
        j = self._block_end(close, len(tag))
        k, btag = (-1, None) if self._in_token_feed else _earliest(self.buf, (EOM, EOT))
        if k >= 0 and (j < 0 or k < j):
            if btag == EOT and j < 0:
                return False      # the turn ends mid-call: the text waits for finish(), never leaks its end token
            self._boundary_out(out, k, btag)
            return True
        if j < 0:
            return False                                     # half-written: it waits for the rest
        block = self.buf[:j + len(close)]
        self.buf = self.buf[j + len(close):]
        calls = calls_in(block, self._call_type_arg())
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
            self.state = "end"
            return
        text = self.buf if self._saw_token_feed else self.buf.replace(EOT, "").replace(EOM, "")    # in token mode, literal tags are preserved
        self.buf = ""
        if text:
            if self.state == "reasoning":
                out.append(("reasoning", text))
            elif self._in_fence or self._in_inline_ticks or self._in_quote or self._in_blockquote:
                self._emit_content(out, text, kind="literal")
            else:
                self._emit_content(out, text)
        self.state = "end"
