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
WRAP_UP = EOM + _START + LEAD + "user" + MSG
WRAP_UP_SHORT = EOM + LEAD + "user" + MSG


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
    return _scan_calls(block, types_or_is_string)[0]


def _scan_calls(block: str, types_or_is_string=None, target_pos: int | None = None) -> tuple[list[str], bool]:
    is_string = types_or_is_string if callable(types_or_is_string) else None
    types = None if is_string is not None else types_or_is_string
    out: list[str] = []
    first_ok = False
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
            # #11397: Muse-Glimmer sometimes stops right after complete JSON of the last ATEM parameter without closing tags.
            # Recover ONLY when at least one parameter exists and the trailing JSON value closes cleanly at end-of-block.
            tail_inner = inner.strip()
            if m.group(1) is not None and inner_scanned and tail_inner.endswith(("}", "]")):
                last_s, _last_e, _last_k, last_v, last_closed = inner_scanned[-1]
                if not last_closed:
                    cand_val = last_v.strip()
                    if cand_val.startswith(("{", "[")):
                        try:
                            json.loads(cand_val)
                            close_pos = len(inner)
                        except ValueError:
                            pass
                else:
                    close_pos = len(inner)
        if close_pos < 0:
            continue                                          # incomplete invocation: text, never a call
        body_inner = inner[:close_pos]
        has_param = any((closed and b <= close_pos) or (close_pos == len(inner) and b <= close_pos) for _, b, _, _, closed in inner_scanned)
        if not has_param and body_inner.strip():
            continue                                          # #11237: plain-text body with no parameter or <arguments> block is prose XML, not a tool call
        params = _params(body_inner, _lookup_tool_types(types, name.strip()), is_string=is_string, tool_name=name.strip())
        if not out and m.start() == target_pos:
            first_ok = True
        out.append(call_text(name, json.dumps(params, ensure_ascii=False)))
    return out, first_ok


calls_of = calls_xml = calls_in


def _earliest(buf: str, tags: tuple[str, ...], start: int = 0, end: int | None = None) -> tuple[int, str | None]:
    best, which = -1, None
    for t in tags:
        i = buf.find(t, start, end)
        if i >= 0 and (best < 0 or i < best):
            best, which = i, t
    return best, which


def _hold(buf: str, tags: tuple[str, ...], start: int = 0, end: int | None = None) -> int:
    """The index where a proper prefix of one of `tags` starts at the end of `buf[start:end]` (-1: none): that tail waits for more text."""
    end = len(buf) if end is None else end
    longest = max(len(t) for t in tags)
    for i in range(max(start, end - longest + 1), end):
        tail = buf[i:end]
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
_P_LIMIT_MAX = 22


class _ArgTap:
    def __init__(self, dialect: "MuseDialect", start: int):
        self.dialect = dialect
        self.pos = self.close_from = start
        self.phase, self.open_pos, self.name = "find_open", -1, ""
        self.closes, self.announced = _CLOSES_ATEM, False
        self.streamed: dict[str, str] = {}
        self._reset_param()

    def _reset_param(self) -> None:
        self.p_name: str | None = None
        self.p_close = self.p_mode = self.p_held_close = self.p_first = ""
        self.p_held_at = self.p_held_scan = -1
        self.p_parts: list[str] = []
        self.p_tlen = self.p_ws = 0

    def _open_live(self, out: list, key: str, initial: str = "") -> None:
        if not self.announced:
            self.announced = True
            out.append(("call_open", self.name))
        out.append(("call_str_start", key))
        if initial:
            out.append(("call_str_chunk", initial))

    def _feed_param(self, out: list, chunk: str) -> None:
        if not chunk or self.p_mode == "skip":
            return
        self.p_parts.append(chunk)
        if self.p_mode == "str":
            out.append(("call_str_chunk", chunk))
            return
        body = chunk if self.p_first else chunk.lstrip()
        if not body:
            return
        if not self.p_first:
            self.p_first = body[0]
            if self.p_mode == "maybe" and self.p_first in ("[", "{"):
                self.p_mode = "skip"
                return
        r = body.rstrip()
        self.p_tlen, self.p_ws = ((self.p_tlen, self.p_ws + len(body)) if not r
                                  else (self.p_tlen + self.p_ws + len(r), len(body) - len(r)))
        if self.p_tlen > 5:
            self.p_mode = "str"
            self._open_live(out, self.p_name, "".join(self.p_parts))

    def _close_param(self, out: list, next_pos: int) -> None:
        if self.p_mode == "str":
            out.append(("call_str_end", None))
            self.streamed[self.p_name] = "".join(self.p_parts)
        self._reset_param()
        self.pos = next_pos
        self.phase = "between"

    def _step_open(self, buf: str, limit: int) -> bool:
        m, pm = _OPENS.search(buf, self.pos, limit), _P_OPEN.search(buf, self.pos, limit)
        lt = -1 if m is not None else buf.rfind("<", self.pos, limit)
        end = m.start() if m is not None else (lt if lt >= 0 else limit)
        if ((pm is not None and (m is None or pm.start() < m.start())) or buf[self.pos:end].strip()
                or (lt >= 0 and _hold_opener(buf[lt:limit]) < 0)):
            self.phase = "done"
            return False
        if m is None:
            self.pos = end
            return False
        self.open_pos, self.pos = m.start(), m.end()
        self.name = next(g for g in m.groups() if g).strip()
        self.closes = _CLOSES_ATEM if m.group(1) is not None else _CLOSES_FUNC
        self.phase = "between"
        return True

    def _step_between(self, buf: str, limit: int, out: list, final: bool) -> bool:
        pm, nm = _P_OPEN.search(buf, self.pos, limit), _OPENS.search(buf, self.pos, limit)
        close_at, _ = _earliest(buf, self.closes, self.pos, limit)
        stop = min((p for p in (close_at, nm.start() if nm else -1) if p >= 0), default=-1)
        if stop >= 0 and (pm is None or stop < pm.start()):
            self.phase = "done"
            return False
        if pm is None:
            if not final:
                self.pos = lt if (lt := buf.rfind("<", self.pos, limit)) >= 0 else limit
            return False
        self.pos = pm.end()
        pname = next((g for g in pm.groups() if g), None)
        if pname is None:
            self.phase = "done"
            return False
        self.p_name, self.phase = pname, "param"
        self.p_close = "</atem:parameter>" if pm.group(1) is not None else "</parameter>"
        self.p_mode = self.dialect._param_mode(self.name, pname)
        if self.p_mode == "str":
            self._open_live(out, pname)
        return True

    def _step_param(self, buf: str, limit: int, out: list, final: bool) -> bool:
        scan = max(self.pos, self.p_held_scan) if self.p_held_close else self.pos
        close_at = buf.find(self.p_close, scan, limit)
        if self.p_held_close:
            lim = _P_LIMIT.search(buf, scan, limit)
            if lim is not None and (final or lim.end() < limit or lim.group(0) not in ("<parameter", "<atem:parameter")):
                if close_at < 0 or lim.start() < close_at:
                    self._close_param(out, self.p_held_at)
                    return True
        if close_at < 0:
            if final:
                if self.p_held_close:
                    self._close_param(out, limit)
                return False
            if self.p_held_close:
                self.p_held_scan = max(self.pos, limit - _P_LIMIT_MAX)
                return False
            end = limit if (cut := _hold(buf, (self.p_close, EOM, EOT), self.pos, limit)) < 0 else cut
            if end > self.pos:
                self._feed_param(out, buf[self.pos:end])
                self.pos = end
            return False
        lit = self.p_held_close
        self.p_held_close = self.p_close
        if lit or close_at > self.pos:
            self._feed_param(out, lit + buf[self.pos:close_at])
        self.pos = close_at + len(self.p_close)
        self.p_held_at = self.p_held_scan = self.pos
        return True

    def advance(self, buf: str, limit: int, out: list, *, final: bool = False) -> None:
        while self.phase != "done":
            moved = (self._step_open(buf, limit) if self.phase == "find_open" else
                     self._step_between(buf, limit, out, final) if self.phase == "between" else
                     self._step_param(buf, limit, out, final))
            if not moved:
                return


def _header_ok(b: str) -> bool:
    """`b` can still become a channel header (`<|start|>assistant to=NAME<|message|>`, sometimes without the `<|start|>assistant` part)."""
    if _START.startswith(b):
        return True
    h = (b[len(_START):] if b.startswith(_START) else b).lstrip()
    return h == "" or "to=".startswith(h) or h.startswith("to=") or "assistant".startswith(h) or h.startswith("assistant")


class _AliasTypes(dict):
    def __init__(self, base, aliases):
        super().__init__(base)
        self._aliases = aliases

    def __contains__(self, k):
        return super().__contains__(k) or (isinstance(k, str) and super().__contains__(self._aliases.get(k, k)))

    def __getitem__(self, k):
        return super().__getitem__(k) if super().__contains__(k) else super().__getitem__(self._aliases.get(k, k))


class MuseDialect:
    """Stateful: one per reply."""

    def __init__(self, tools=None, *, parse_tools: bool = True, stream_args: bool = False, aliases=None):
        self.is_string = tools if callable(tools) else None
        base_types = {} if callable(tools) else tool_types(tools)
        self._aliases = aliases
        self.types = _AliasTypes(base_types, aliases) if aliases and base_types else base_types
        self._non_str = ({fn["name"].strip(): {k for k, v in ((fn.get("parameters") or {}).get("properties") or {}).items()
                                               if (ks := _declared_types(v)) and "string" not in ks}
                          for t in (tools or ()) if isinstance(fn := (t.get("function") if isinstance(t, dict) and "function" in t else t), dict)
                          and isinstance(fn.get("name"), str)} if not callable(tools) else {})
        self.parse_tools = parse_tools
        self.stream_args = stream_args and parse_tools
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
        self._tap: _ArgTap | None = None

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

    def feed_events(self, text: str = "", final: bool = False, reason=None) -> list[tuple[str, object]]:
        """Stream events: ('reasoning'|'content'|'literal'|'boundary'|'call_*', payload).
        'literal' blocks bypass frontend tool-call recovery; 'boundary' signals EOM/EOT."""
        self.buf += text
        out: list[tuple[str, object]] = []
        while self._step(out, final=final):
            pass
        if final:
            self._flush(out)
        return [(k, t) for k, t in out if t or k in ("boundary", "call_abort", "call_str_end")]

    def feed_channels(self, text: str = "", final: bool = False, reason=None) -> list[tuple[str, object]]:
        return [("content" if k == "literal" else k, t)
                for k, t in self.feed_events(text, final=final, reason=reason)
                if k != "boundary" and (t or k in ("call_abort", "call_str_end"))]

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
            return self._pass(out, "reasoning", (EOM, EOT))
        if self.state == "content":
            return self._pass_content(out, final=final)
        if self.state == "tool":
            return self._step_tool(out)
        return False

    def _call_type_arg(self):
        return self.is_string if self.is_string is not None else self.types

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
                              "tool" if (self.parse_tools and self.recipient and self.recipient not in ("user", "commentary")) else "content")
                self._reset_content_state()
                return True
            # `<|message|>` appeared after non-header prose: stay in content mode without stripping it.
            self.state = "content"
            return True
        if len(self.buf) <= MAX_HEADER and _header_ok(self.buf):
            return False                                     # the header is still arriving
        if self.parse_tools:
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
            cut = _hold(self.buf, (MSG, EOM, EOT, TOOL_OPEN, CALLS_OPEN))
            bcut = _hold_opener(self.buf)
            if bcut >= 0 and (cut < 0 or bcut < cut):
                cut = bcut
        else:
            cut = _hold(self.buf, (MSG, EOM, EOT))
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

    def _param_mode(self, tool_name: str, pname: str) -> str:
        name = tool_name.strip()
        if self._aliases is not None:
            name = self._aliases.get(name, name)
        if self.is_string is not None:
            return "str" if self.is_string(name, pname) else ("maybe" if pname != "arguments" else "skip")
        schema = _lookup_tool_types(self.types, name)
        if schema and (pname not in schema or pname in (self._non_str.get(name) or ())):
            return "skip"
        want = schema.get(pname) if schema else None
        return ("str" if want == "string" else "maybe_str") if want in ("string", "nullable string") else (
            "maybe" if (want is None and pname != "arguments") else "skip")

    def _tap_advance(self, out: list, start: int, limit: int) -> None:
        if self._tap is None:
            self._tap = _ArgTap(self, start)
        self._tap.advance(self.buf, limit, out, final=False)

    def _finish_block(self, out: list, block: str) -> None:
        tap, self._tap = self._tap, None
        self._prev_char, self._at_line_start = ">", False
        if tap is None or not tap.announced:
            calls = calls_in(block, self._call_type_arg())
            if calls:
                out.append(("call_done", (calls, block, {})))
            else:
                self._emit_content(out, block, kind="literal")
            return
        tap.advance(block, len(block), out, final=True)
        calls, first_ok = _scan_calls(block, self._call_type_arg(), target_pos=tap.open_pos)
        if not first_ok or not calls:
            out.append(("call_abort", "" if calls else block))
            if calls:
                out.append(("call_done", (calls, block, {})))
            return
        if tap.phase == "param" and tap.p_mode == "str":
            tap._close_param(out, len(block))
        out.append(("call_done", (calls, block, tap.streamed)))

    def _block_end(self, close: str, start: int = 0) -> int:
        """`close`'s first index at or after `start` that is not inside a parameter or `<arguments>` value."""
        return self._block_end_any(start, (close,))[0]

    def _block_end_any(self, open_len: int, closes: tuple[str, ...]) -> tuple[int, str | None]:
        """Earliest close tag in `closes` after `open_len` that is not inside a parameter value."""
        cur = max(open_len, self._tap.close_from) if self._tap is not None else open_len
        if not any(self.buf.find(c, cur) >= 0 for c in closes):
            if self._tap is not None:
                self._tap.close_from = max(cur, len(self.buf) - max(len(c) for c in closes) + 1)
            return -1, None
        spans = [(a, b) for a, b, _, _, _ in _scan(self.buf)]
        best, which = -1, None
        for c in closes:
            j = self.buf.find(c, cur)
            while j >= 0 and any(a <= j < b for a, b in spans):
                j = self.buf.find(c, j + 1)
            if j >= 0 and (best < 0 or j < best):
                best, which = j, c
        if best < 0 and self._tap is not None:
            self._tap.close_from = max(cur, len(self.buf) - max(len(c) for c in closes) + 1)
        return best, which

    def _boundary_out(self, out: list, upto: int, tag: str) -> None:
        """Release `buf[:upto]` at a channel boundary (an unclosed call block is literal text), then the boundary."""
        tap = self._tap
        self._tap = None
        if tap is not None and tap.announced:
            out.append(("call_abort", self.buf[:upto]))
        elif upto:
            self._emit_content(out, self.buf[:upto], kind="literal")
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
        j = self._block_end(CALLS_CLOSE, len(CALLS_OPEN))
        if j < 0 or (k >= 0 and tag == EOM and k < j):
            if k >= 0 and tag == EOM:                          # unclosed wrapper ended at channel boundary
                self._boundary_out(out, k, tag)
                return True
            if self.stream_args:
                self._tap_advance(out, len(CALLS_OPEN), k if tag is not None else len(self.buf))
            return False                                       # half-written: waits (through EOT too: finish() flushes it)
        body = self.buf[:j + len(CALLS_CLOSE)]
        self.buf = self.buf[j + len(CALLS_CLOSE):]
        if self.stream_args:
            self._finish_block(out, body)
            return True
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
        k, tag = _earliest(self.buf, (EOM, EOT))
        if j < 0 or (tag is not None and k < j):
            if tag is None:
                if self.stream_args:
                    self._tap_advance(out, 0, len(self.buf))
                return False                                # a bare call runs to its close or channel's end
            self._boundary_out(out, k, tag)
            return True
        end = j + len(close_tag)
        block = self.buf[:end]
        self.buf = self.buf[end:]
        if m.group(1) is None and close_tag == "</atem:invoke>":
            self._pending_calls_close = True
            self._pending_ws = ""
        if self.stream_args:
            self._finish_block(out, block)
            return True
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
        if not self.parse_tools:
            return self._pass(out, "content", (EOM, EOT))
        fence = "```"
        # Channel boundary ends any open example region.
        if self._in_fence:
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
            tags = (EOM, EOT, q)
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
        k, btag = _earliest(self.buf, (EOM, EOT))
        if k >= 0 and (j < 0 or k < j):
            if btag == EOT and j < 0:
                if self.stream_args and tag == CALLS_OPEN:
                    self._tap_advance(out, len(tag), k)
                return False      # the turn ends mid-call: the text waits for finish(), never leaks its end token
            self._boundary_out(out, k, btag)
            return True
        if j < 0:
            if self.stream_args and tag == CALLS_OPEN:
                self._tap_advance(out, len(tag), len(self.buf))
            return False                                     # half-written: it waits for the rest
        block = self.buf[:j + len(close)]
        self.buf = self.buf[j + len(close):]
        if self.stream_args:
            self._finish_block(out, block)
            return True
        calls = calls_in(block, self._call_type_arg())
        for c in calls:
            self._emit_content(out, c)
        if not calls:
            self._emit_content(out, block, kind="literal")   # rejected block: bypass frontend recovery
        return True

    def _flush(self, out: list) -> None:
        tap = self._tap
        self._tap = None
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
        if tap is not None and tap.announced:
            out.append(("call_abort", text))
        elif text:
            if self.state == "reasoning":
                out.append(("reasoning", text))
            elif self._in_fence or self._in_inline_ticks or self._in_quote or self._in_blockquote:
                self._emit_content(out, text, kind="literal")
            else:
                self._emit_content(out, text)
        self.state = "end"
