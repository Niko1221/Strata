"""Muse Glimmer's channel spelling (Meta's Llama-4-style chat format as the pack's template writes it), translated for serve's OutputParser.

The generation prompt ends at `<|start|>assistant`, so the reply starts in a channel header of its own:

     to=self<|message|>reasoning<|eom|> to=user<|message|>answer<|eot|>
     to=self<|message|>reasoning<|eom|> to=commentary<|message|>body<|eom|> to=NAME<|message|><atem:function_calls>...</atem:function_calls><|eot|>

`to=self` is the reasoning channel, `to=user` / `to=commentary` are the answer, any other recipient is a tool call whose name is the recipient.  A turn's end is `<|eot|>` (the tokenizer's eot
token, a stop for serve); `<|eom|>` is one channel's end and the next channel follows.  A tool call is Meta's own ATEM spelling, `<atem:invoke name="F"><atem:parameter name="K">V</atem:parameter></atem:invoke>`
(parameters: scalars as written, booleans true/false, lists and objects as JSON).

`MuseDialect.feed_channels()` turns the stream into typed chunks, ("reasoning", text) and ("content", text); a whole tool call is a content chunk in the XML form OutputParser reads,
`<tool_call>\\n<function=NAME>\\n<arguments>{json}</arguments>\\n</function>\\n</tool_call>`, and the chunks of one call are held until `</atem:function_calls>` (a half-written call is never run;
an unclosed ATEM call that ended naturally at `<|eom|>`/`<|eot|>` after a complete JSON value or declared string parameter is recovered on natural stop, never on `length`/`cancel`).
The model also writes calls inside the answer channel, as `<tool_call><function=NAME><arguments>{json}</arguments></function></tool_call>` (or `<parameter=K>V</parameter>`
children), with or without a channel header at all; the content pass translates those too, so a client declaring tools sees them wherever the pack spells them.
A tool channel sometimes opens its call with neither ATEM opener (` to=NAME<|message|><atem:parameter name="K">V</atem:parameter></atem:invoke></atem:function_calls>`) or writes a single complete JSON argument object (` to=NAME<|message|>{"K": "V"}<|eot|>`):
that is read as one call of NAME when NAME is a declared tool's exact name, the parameters match its schema, and the model ended the channel itself.
A literal ` to=...<|message|>` that is not at a channel boundary is text: the dialect only reads a header after the start of the reply or after a `<|eom|>`.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata

from serve.frontend import strict_json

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


# #11300: The pack template's `esc` breaks every "<|" and the bare media words, so a file that merely contains such text
# reaches the model changed. Only break real Muse control tokens.
_ESC_ALL = """        | replace('<|', '< |')
        | replace('<image>', '< image>')
        | replace('<video>', '< video>') -}}"""
CONTROL = tuple(f"<|{name}|>" for name in (
    "begin_of_text", "end_of_text", "eom", "eot", "start", "message", "finetune_right_pad", "image_start", "image_end",
    "vid_start", "vid_end", "vid_frame_separator", "image", "video", "patch")) + ("<|reserved_special_token_",)
_CONTROL_RE = re.compile("|".join(map(re.escape, CONTROL)))


def exact_text(value: str) -> str:
    """`value` with only real control tokens broken (`<|eot|>` -> `< |eot|>`). An unfinished one at the very end is broken
    too: the template writes a message's text parts one after the other, and the next part could finish it."""
    text = _CONTROL_RE.sub(lambda m: "< " + m[0][1:], value)
    at = text.rfind("<")
    if at >= 0 and any(t.startswith(text[at:]) for t in CONTROL):
        text = text[:at] + "< " + text[at + 1:]
    return text


def exact_text_template(source: str) -> str:
    """The template with `exact_text` as its `esc`; unchanged when its `esc` is not the known one."""
    return source.replace(_ESC_ALL, "        | muse_exact_text -}}") if source.count(_ESC_ALL) == 1 else source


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
# "none"/"off" uses low + enable_thinking=False so render_prompt opens ` to=user<|message|>` directly (#11760).
STRENGTH_FOR_EFFORT = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh",
          "max": "xhigh", "maximum": "xhigh",
          "8": "low", "32": "medium", "256": "high", "512": "xhigh"}
OFF_KWARGS = {"reasoning_effort": "low", "enable_thinking": False}
# What closes the reasoning channel and opens the answer channel when its budget is spent.
WRAP_UP = EOM + _START + LEAD + "user" + MSG
WRAP_UP_SHORT = EOM + LEAD + "user" + MSG
# With tools offered, let the model pick its own tool recipient instead of forcing to=user (#11349, #12535).
WRAP_UP_TOOLS = EOM + _START + LEAD


def effort_kwargs(value) -> dict:
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium, high or xhigh")
    level = EFFORT[key]
    return dict(OFF_KWARGS) if level is None else {"reasoning_effort": level}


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
            return strict_json(s)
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
# a parameter block's opening in any spelling _scan reads: ATEM's `<atem:parameter name=K>`, Qwen's
# `<parameter=K>` / `<parameter name=K>`, or a JSON `<arguments>` block (#11818)
_BARE_P = re.compile(r'<atem:parameter\b|<parameter\b|<arguments>')
_BARE_P_PREFIXES = ("<atem:parameter", "<parameter", "<arguments>")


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
    name (`test.echo` is invoked as `echo`), the `__` / `_` / `=` spellings, the `tools.` / `functions.` prefixes, and the
    doubled name (`run.run`)."""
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
        claimed.setdefault(f"{name}.{name}", set()).add(name)
    for alias, names in claimed.items():
        if len(names) == 1 and alias not in out:
            out[alias] = exact[next(iter(names))]
    return out


def tool_names(tools) -> set[str]:
    """The names exactly as the tools declare them, without aliases: calls recovered from the channel header
    (`#11818`, `#11721`) must name one of these exactly."""
    out: set[str] = set()
    for t in tools if isinstance(tools, list) else []:
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
            out.add(fn["name"].strip())
    return out


def tool_schemas(tools) -> dict[str, tuple[set[str] | None, set[str]]]:
    """Exact declared tool name -> (declared property names or None when open, required property names) (#11721)."""
    out: dict[str, tuple[set[str] | None, set[str]]] = {}
    for t in tools if isinstance(tools, list) else []:
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
            continue
        params = fn.get("parameters")
        if isinstance(params, dict):
            raw_props = params.get("properties")
            props = set(raw_props.keys()) if isinstance(raw_props, dict) else set()
            raw_req = params.get("required")
            req = {r for r in raw_req if isinstance(r, str)} if isinstance(raw_req, list) else set()
        else:
            props, req = set(), set()
        out[fn["name"].strip()] = (props, req)
    return out


def _is_whole_json(value: str, declared_type: str) -> bool:
    """`value` is a complete finite JSON array or object, as declared (#11397, #11545)."""
    expected = {"array": list, "object": dict}.get(declared_type)
    if expected is None:
        return False
    try:
        return isinstance(strict_json(value), expected)
    except (ValueError, RecursionError):
        return False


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
            return strict_json(text)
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


def _params(inner: str, types: dict | None = None, *, is_string=None, tool_name: str = "", allow_unclosed: bool = False) -> dict:
    scanned = [s for s in _scan(inner) if s[4] or allow_unclosed]
    for _, _, name, value, _ in scanned:
        if name is None:                                     # a JSON arguments block
            try:
                params = strict_json(value)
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


def calls_in(block: str, types_or_is_string=None, *, allow_unclosed: bool | None = None, string_ok: bool = False) -> list[str]:
    """Every call the block spells, in order, as the XML call texts OutputParser reads. Each opener (`<atem:invoke`,
    `<function=F`, `<function name=F`) takes the text up to the next opener, so whichever spelling of parameters follows is
    read by `_params` (JSON in `<arguments>`, or `<parameter=K`, or `<atem:parameter name=K`).  An invocation without its
    matching closing tag is rejected unless `allow_unclosed=True` on a natural model stop (or a direct schema-less
    `calls_in(block)` call ending right after a complete JSON value, `#11397`)."""
    return _scan_calls(
        block,
        types_or_is_string,
        allow_unclosed=bool(allow_unclosed),
        string_ok=string_ok,
        allow_unclosed_direct=(allow_unclosed is None and types_or_is_string is None),
    )[0]


def _scan_calls(block: str, types_or_is_string=None, target_pos: int | None = None, *,
                allow_unclosed: bool = False, string_ok: bool = False,
                allow_unclosed_direct: bool = False) -> tuple[list[str], bool]:
    is_string = types_or_is_string if callable(types_or_is_string) else None
    types = None if is_string is not None else types_or_is_string
    out: list[str] = []
    first_ok = False
    spans = [(a, b) for a, b, _, _, _ in _scan(block)]       # an opener inside a value is the value's text
    inside = lambda i: any(a <= i < b for a, b in spans)
    ms = [m for m in _OPENS.finditer(block) if not inside(m.start())]
    if allow_unclosed and (len(ms) != 1 or len(list(_OPENS.finditer(block))) != 1):
        return [], False
    for i, m in enumerate(ms):
        name = next(g for g in m.groups() if g)
        inner = block[m.end(): ms[i + 1].start() if i + 1 < len(ms) else len(block)]
        closes = _CLOSES_ATEM if m.group(1) is not None else _CLOSES_FUNC
        inner_scanned = list(_scan(inner))
        inner_spans = [(a, b) for a, b, _, _, _ in inner_scanned]
        close_pos, close_len = -1, 0
        for c in closes:
            j = inner.find(c)
            while j >= 0 and any(a <= j < b for a, b in inner_spans):
                j = inner.find(c, j + 1)
            if j >= 0 and (close_pos < 0 or j < close_pos):
                close_pos, close_len = j, len(c)
        recovered_unclosed = False
        if allow_unclosed:
            tool_schema = _lookup_tool_types(types, name.strip())
            if tool_schema is None and is_string is None:
                return [], False
            if close_pos >= 0:
                # An invoke that closed inside an unclosed wrapper is only recoverable if nothing follows its close
                # (rejects a literal </atem:invoke> inside an earlier parameter value cutting the call short).
                if inner[close_pos + close_len:].strip() or not string_ok:
                    return [], False
            elif inner_scanned:
                # #11397/#11545/#12269: recover a single unclosed ATEM invocation on natural stop/EOM/EOT when no stray text
                # sits between parameters (guards against a literal close tag written inside an earlier value cutting it short).
                clean_gaps = (
                    not inner[:inner_scanned[0][0]].strip()
                    and all(not inner[end:next_start].strip()
                            for (_, end, *_), (next_start, *_) in zip(inner_scanned, inner_scanned[1:]))
                )
                if clean_gaps:
                    last_s, last_e, last_k, last_v, last_closed = inner_scanned[-1]
                    if last_closed:
                        if string_ok and last_k is not None and not inner[last_e:].strip():
                            close_pos = len(inner)
                    elif last_k is not None and inner.startswith("<atem:parameter", last_s):
                        declared_type = _declares(tool_schema, last_k) or ""
                        if _is_whole_json(last_v, declared_type.removeprefix("nullable ")):
                            close_pos = len(inner)
                            recovered_unclosed = True
                        elif string_ok and m.group(1) is not None and last_v.strip():
                            param_is_str = (
                                (is_string(name.strip(), last_k) if is_string is not None else False)
                                or (declared_type in ("string", "nullable string"))
                            )
                            if param_is_str:
                                close_pos = len(inner)
                                recovered_unclosed = True
        elif close_pos < 0 and allow_unclosed_direct:
            # #11397: direct schema-less calls_in(block) recovers a single unclosed ATEM parameter whose value is
            # complete finite JSON (still rejecting truncated JSON).
            tail_inner = inner.strip()
            if m.group(1) is not None and inner_scanned and tail_inner.endswith(("}", "]")):
                last_s, _last_e, last_k, last_v, last_closed = inner_scanned[-1]
                if not last_closed:
                    cand_val = last_v.strip()
                    if last_k is not None and cand_val.startswith(("{", "[")):
                        try:
                            strict_json(cand_val)
                            close_pos = len(inner)
                            recovered_unclosed = True
                        except (ValueError, RecursionError):
                            pass
                else:
                    close_pos = len(inner)
        if close_pos < 0:
            continue                                          # incomplete invocation: text, never a call
        body_inner = inner[:close_pos]
        has_param = any((closed and b <= close_pos) or (recovered_unclosed and b <= close_pos) for _, b, _, _, closed in inner_scanned)
        if not has_param and body_inner.strip():
            continue                                          # #11237: plain-text body with no parameter or <arguments> block is prose XML, not a tool call
        params = _params(body_inner, _lookup_tool_types(types, name.strip()), is_string=is_string, tool_name=name.strip(), allow_unclosed=recovered_unclosed)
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
    """Shadow scanner for incremental live streaming of Muse ATEM string parameters (#11990 / #12043)."""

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


class _AliasTypes(dict):
    def __init__(self, base, aliases):
        super().__init__(base)
        self._aliases = aliases

    def __contains__(self, k):
        return super().__contains__(k) or (isinstance(k, str) and super().__contains__(self._aliases.get(k, k)))

    def __getitem__(self, k):
        return super().__getitem__(k) if super().__contains__(k) else super().__getitem__(self._aliases.get(k, k))


def _header_ok(b: str) -> bool:
    """`b` can still become a channel header (`<|start|>assistant to=NAME<|message|>`, sometimes without the `<|start|>assistant` part)."""
    if _START.startswith(b):
        return True
    h = (b[len(_START):] if b.startswith(_START) else b).lstrip()
    return h == "" or "to=".startswith(h) or h.startswith("to=") or "assistant".startswith(h) or h.startswith("assistant")


class MuseDialect:
    """Stateful: one per reply."""

    def __init__(self, tools=None, *, parse_tools: bool = True, stream_args: bool = False, aliases=None, recover: bool = True):
        self.is_string = tools if callable(tools) else None
        base_types = {} if callable(tools) else tool_types(tools)
        self._aliases = aliases
        self.types = _AliasTypes(base_types, aliases) if aliases and base_types else base_types
        self.declared = tool_names(tools)     # exact declared names for header/JSON channel recovery (#11818, #11721)
        self._tool_schemas = tool_schemas(tools)
        self._non_str = ({fn["name"].strip(): {k for k, v in ((fn.get("parameters") or {}).get("properties") or {}).items()
                                               if (ks := _declared_types(v)) and "string" not in ks}
                          for t in (tools or ()) if isinstance(fn := (t.get("function") if isinstance(t, dict) and "function" in t else t), dict)
                          and isinstance(fn.get("name"), str)} if not callable(tools) else {})
        self.parse_tools = parse_tools
        self.stream_args = stream_args and parse_tools
        self.recover = recover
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
        self._tap: _ArgTap | None = None
        self._tool_channel_emitted_call = False
        self._tool_channel_emitted_text = False
        self._tool_channel_prose_chars = 0
        self._tool_channel_md_cleared = False
        self.unread_tool_channel_chars = 0
        self._shown = ""                   # tool_choice "none": the answer's text so far,
        self._left_out: list[str] = []     # ... the calls left out since its last word,
        self.left_out = False              # ... whether any was,
        self._gap = False                  # ... and a second part of the answer starts (reopen_answer)

    def _reset_content_state(self) -> None:
        self._in_fence = False
        self._in_inline_ticks = 0
        self._in_quote = ""
        self._in_blockquote = False
        self._at_line_start = True
        self._prev_char = "\n"
        self._pending_calls_close = False
        self._pending_ws = ""
        self._tool_channel_emitted_call = False
        self._tool_channel_emitted_text = False
        self._tool_channel_prose_chars = 0
        self._tool_channel_md_cleared = False

    def _emit_content(self, out: list, text: str, kind: str = "content") -> None:
        if self._gap:                                           # a paragraph of its own behind the text before the call
            text = text.lstrip()
            if text:
                self._gap, text = False, ("\n\n" if self._shown.strip() else "") + text
        if not text:
            return
        if not self.parse_tools:
            self._shown += text
            if text.strip():
                self._left_out.clear()
        out.append((kind, text))
        self._prev_char = text[-1]
        self._at_line_start = (text[-1] == "\n")

    @property
    def in_reasoning(self) -> bool:
        return self.state == "reasoning"

    def _ctrl_tags(self) -> tuple[str, ...]:
        return () if self._in_token_feed else (EOM, EOT)

    def feed_token(self, piece: str, *, is_special: bool) -> list[tuple[str, object]]:
        """Token-aware streaming entry point (#11624): ordinary BPE tokens (`is_special=False`) are
        never matched as `<|eom|>`, `<|eot|>`, `<|message|>`, or `<|start|>` channel delimiters."""
        if not piece:
            return []
        self._saw_token_feed = True
        if self.state == "end":
            self.buf = ""
            return []
        out: list[tuple[str, object]] = []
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
                                          "tool" if (self.parse_tools and self.recipient and self.recipient not in ("user", "commentary")) else "content")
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
                    # piece in (EOM, EOT): drain any completed structures first, then settle channel tail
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
                        block = self.buf
                        self.buf = ""
                        if block:
                            self._close_channel_tail(out, block, natural=True, from_boundary=True)
                        else:
                            if self.state == "tool" and self.recipient in self.declared and not self._tool_channel_emitted_call and self._tool_channel_prose_chars:
                                self.unread_tool_channel_chars += self._tool_channel_prose_chars
                            if self._tap is not None:
                                tap, self._tap = self._tap, None
                                if tap.announced:
                                    out.append(("call_abort", ""))
                        self.state = "lead" if piece == EOM else "end"
                        self._reset_content_state()
                        out.append(("boundary", ""))
            else:
                self.buf += piece
                while self._step(out, final=False):
                    pass
        finally:
            self._in_token_feed = False
        return [(k, t) for k, t in out if t or k in ("boundary", "call_abort", "call_str_end")]

    def feed_events(self, text: str = "", final: bool = False, reason=None) -> list[tuple[str, object]]:
        """Stream events: ('reasoning'|'content'|'literal'|'boundary'|'call_*', payload).
        'literal' blocks bypass frontend tool-call recovery; 'boundary' signals EOM/EOT."""
        self.buf += text
        out: list[tuple[str, object]] = []
        while self._step(out, final=final):
            pass
        if final:
            self._flush(out, reason=reason)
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
                                  "tool" if (self.parse_tools and self.recipient and self.recipient not in ("user", "commentary")) else "content")
                    self._reset_content_state()
                    return True
                # `<|message|>` appeared after non-header prose: stay in content mode without stripping it.
                self.state = "content"
                return True
        if len(self.buf) <= MAX_HEADER and _header_ok(self.buf):
            return False                                     # the header is still arriving
        if _earliest(self.buf, (TOOL_OPEN, CALLS_OPEN))[1] is not None:
            self.state = "content"                               # no header but a call: the content pass reads it
            return True
        bare = _OPENS.search(self.buf)
        if bare is not None:                                     # ... and so does a bare function opener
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
            calls = calls_in(block, self._call_type_arg(), allow_unclosed=False)
            if calls:
                if self.state == "tool":
                    self._tool_channel_emitted_call = True
                out.append(("call_done", (calls, block, {})))
            else:
                self._emit_content(out, block, kind="literal")
            return
        tap.advance(block, len(block), out, final=True)
        calls, first_ok = _scan_calls(block, self._call_type_arg(), target_pos=tap.open_pos)
        if not first_ok or not calls:
            out.append(("call_abort", "" if calls else block))
            if calls:
                if self.state == "tool":
                    self._tool_channel_emitted_call = True
                out.append(("call_done", (calls, block, {})))
            return
        if tap.phase == "param" and tap.p_mode == "str":
            tap._close_param(out, len(block))
        if self.state == "tool":
            self._tool_channel_emitted_call = True
        out.append(("call_done", (calls, block, tap.streamed)))

    def _try_emit_unclosed(self, out: list, block: str, *, string_ok: bool) -> bool:
        """#11397/#11545/#12269: recover a single unclosed ATEM invocation on natural stop/EOM/EOT,
        reusing any active `_ArgTap` live stream so clients never see duplicate tool_start events."""
        stripped = block.lstrip()
        if not self.parse_tools or not (stripped.startswith(CALLS_OPEN) or _OPENS.match(stripped) is not None):
            return False
        tap = self._tap
        target_pos = tap.open_pos if tap is not None else None
        calls, first_ok = _scan_calls(block, self._call_type_arg(), target_pos=target_pos,
                                      allow_unclosed=True, string_ok=string_ok)
        if not calls:
            return False
        self._tap = None
        if self.state == "tool":
            self._tool_channel_emitted_call = True
        if tap is not None and tap.announced and first_ok:
            tap.advance(block, len(block), out, final=True)
            if tap.phase == "param":
                if not tap.p_held_close and tap.pos < len(block):
                    tap._feed_param(out, block[tap.pos:len(block)])
                    tap.pos = len(block)
                if tap.p_mode == "str":
                    tap._close_param(out, len(block))
            out.append(("call_done", (calls, block, tap.streamed)))
            return True
        if tap is not None and tap.announced:
            out.append(("call_abort", ""))
        out.append(("boundary", ""))                           # an unpaired backtick before the call must not quote it
        if self.stream_args:
            out.append(("call_done", (calls, block, {})))
        else:
            for c in calls:
                self._emit_content(out, c)
        return True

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

    def _close_channel_tail(self, out: list, block: str, *, natural: bool, from_boundary: bool = False) -> None:
        """Settle a remaining channel tail at EOM/EOT or stream flush, running header/JSON/unclosed recovery
        only when the model ended naturally outside fences/quotes/blockquotes."""
        in_example = self._in_fence or self._in_inline_ticks or self._in_quote or self._in_blockquote
        if natural and self.parse_tools and not in_example:
            calls = self._header_call(block) or self._json_channel_call(block)
            if calls:
                tap, self._tap = self._tap, None
                if tap is not None and tap.announced:
                    out.append(("call_abort", ""))
                self._tool_channel_emitted_call = True
                for c in calls:
                    self._emit_content(out, c)
                return
            if self._try_emit_unclosed(out, block, string_ok=True):
                return
        tap, self._tap = self._tap, None
        if self.state == "tool" and self.recipient in self.declared and not self._tool_channel_emitted_call:
            chars = self._tool_channel_prose_chars + len(block.strip())
            if chars:
                self.unread_tool_channel_chars += chars
        if tap is not None and tap.announced:
            out.append(("call_abort", block))
        elif block and not self._unfinished_call(block):
            is_lit = (from_boundary or in_example or self.state == "tool"
                      or block.startswith((CALLS_OPEN, TOOL_OPEN)) or _OPENS.match(block) is not None)
            self._emit_content(out, block, kind="literal" if is_lit else "content")

    def _boundary_out(self, out: list, upto: int, tag: str) -> None:
        """Release `buf[:upto]` at a channel boundary (recovering complete header/JSON/unclosed calls), then the boundary."""
        if upto:
            self._close_channel_tail(out, self.buf[:upto], natural=True, from_boundary=True)
        else:
            if self.state == "tool" and self.recipient in self.declared and not self._tool_channel_emitted_call and self._tool_channel_prose_chars:
                self.unread_tool_channel_chars += self._tool_channel_prose_chars
            if self._tap is not None:
                tap, self._tap = self._tap, None
                if tap.announced:
                    out.append(("call_abort", ""))
        self.buf = self.buf[upto + len(tag):]
        self.state = "lead" if tag == EOM else "end"
        self._reset_content_state()
        out.append(("boundary", ""))

    def _note_tool_prose(self, text: str) -> None:
        s = text.strip()
        if s:
            self._tool_channel_emitted_text = True
            self._tool_channel_prose_chars += len(s)

    def _step_tool(self, out: list) -> bool:
        i = self.buf.find(CALLS_OPEN)
        t = self.buf.find(TOOL_OPEN)
        m = _OPENS.search(self.buf)
        k, tag = (-1, None) if self._in_token_feed else _earliest(self.buf, (EOM, EOT))
        opens = [x for x in (i, t) if x >= 0]
        if m is not None:
            opens.append(m.start())
        fo = min(opens) if opens else -1
        # a wrapper's close with no open anywhere before it: try header-only recovery (#11818), else stray protocol tag
        _, close = _earliest(self.buf, (CALLS_CLOSE, TOOL_CLOSE))
        j = self.buf.find(close) if close else -1
        if j >= 0 and (fo < 0 or j < fo) and (k < 0 or j < k):
            calls = self._header_call(self.buf[:j]) if close == CALLS_CLOSE else []
            if calls:
                self.buf = self.buf[j + len(close):]
                self._tool_channel_emitted_call = True
                for c in calls:
                    self._emit_content(out, c)
                return True
            if j:
                self._note_tool_prose(self.buf[:j])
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
                self._note_tool_prose(self.buf[:m.start()])
                self._emit_content(out, self.buf[:m.start()])   # prose before the call is content
                self.buf = self.buf[m.start():]
                return True
            if self._tool_channel_emitted_text and not self._tool_channel_md_cleared:
                self._tool_channel_md_cleared = True
                out.append(("boundary", ""))
            return self._bare_call(out)
        if i < 0:
            if self._bare_start(self.buf) or self._json_channel_start(self.buf):
                return False                                  # #11818 / #11721: wait for close or channel end
            cut = _hold(self.buf, self._ctrl_tags() + (TOOL_OPEN, CALLS_OPEN, CALLS_CLOSE, TOOL_CLOSE))
            bcut = _hold_opener(self.buf)
            if bcut >= 0 and (cut < 0 or bcut < cut):
                cut = bcut
            if cut < 0:
                if self.buf:
                    self._note_tool_prose(self.buf)
                    self._emit_content(out, self.buf)
                    self.buf = ""
                    return True
                return False
            if cut:
                self._note_tool_prose(self.buf[:cut])
                self._emit_content(out, self.buf[:cut])
                self.buf = self.buf[cut:]
                return True
            return False
        if i:
            self._note_tool_prose(self.buf[:i])
            self._emit_content(out, self.buf[:i])
            self.buf = self.buf[i:]
            return True
        if self._tool_channel_emitted_text and not self._tool_channel_md_cleared:
            self._tool_channel_md_cleared = True
            out.append(("boundary", ""))                        # unpaired backtick in earlier prose must not quote the call
        j = self._block_end(CALLS_CLOSE, len(CALLS_OPEN))
        if not self._in_token_feed:
            # Check for channel end BEFORE any later call's </atem:function_calls> (#11545/#12269).
            # When <|eot|> appears inside a value (e.g. "x<|eot|>y"), try buf[:k] for complete JSON first;
            # if not complete, fall through to <|eom|> (only cutting on unrecovered EOM when tag == EOM,
            # preserving closed calls whose value literally contains both <|eot|> and <|eom|>).
            if tag == EOT and (j < 0 or k < j):
                if self._try_emit_unclosed(out, self.buf[:k], string_ok=False):
                    self.buf = self.buf[k:]
                    return True
            eom = self.buf.find(EOM)
            if eom >= 0 and (j < 0 or eom < j):
                if self._try_emit_unclosed(out, self.buf[:eom], string_ok=True):
                    self.buf = self.buf[eom:]
                    return True
                if tag == EOM and (j < 0 or not any(a <= eom < b for a, b, _, _, cl in _scan(self.buf[:j + len(CALLS_CLOSE)]) if cl)):
                    self._boundary_out(out, eom, EOM)
                    return True
        if j < 0:
            if self.stream_args:
                self._tap_advance(out, len(CALLS_OPEN), k if tag is not None else len(self.buf))
            return False                                       # half-written: waits (through EOT too: finish() flushes it)
        body = self.buf[:j + len(CALLS_CLOSE)]
        self.buf = self.buf[j + len(CALLS_CLOSE):]
        if self.stream_args:
            self._finish_block(out, body)
            return True
        calls = calls_in(body, self._call_type_arg(), allow_unclosed=False)
        for c in calls:
            self._tool_channel_emitted_call = True
            self._emit_content(out, c)
        if not calls:
            self._emit_content(out, body, kind="literal")    # rejected call block: never enter recovery
        return True

    def _header_call(self, body: str) -> list[str]:
        """#11818: the call a tool channel wrote without its opening tags (`to=Bash<|message|><atem:parameter ...>`)."""
        name = self.recipient
        if self.state != "tool" or self._tool_channel_emitted_text or not name or name not in self.declared:
            return []
        text = body.strip()
        for close in _CLOSES_FUNC:
            if text.endswith(close):
                text = text[:-len(close)].rstrip()
                break
        blocks = list(_scan(text))
        pos = 0
        for a, b, _, _, closed in blocks:
            if not closed or text[pos:a].strip():
                return []
            pos = b
        if not blocks or text[pos:].strip() or not _BARE_P.match(text):
            return []
        block = f'{CALLS_OPEN}\n<atem:invoke name="{name}">\n{text}\n{_CLOSES_ATEM[0]}\n{CALLS_CLOSE}'
        return calls_in(block, self._call_type_arg(), allow_unclosed=False)

    def _bare_start(self, buf: str) -> bool:
        """#11818: `buf` opens a parameter block with no call opener before it in a declared tool's channel."""
        if self.state != "tool" or self._tool_channel_emitted_text or self.recipient not in self.declared:
            return False
        s = buf.lstrip()
        if not s or s[0] != "<":
            return False
        return _BARE_P.match(s) is not None or any(t.startswith(s) for t in _BARE_P_PREFIXES)

    def _json_channel_call(self, body: str) -> list[str]:
        """#11721: a declared tool's channel whose entire body is one complete finite JSON object matching its schema."""
        name = self.recipient
        if not self.recover or self.state != "tool" or self._tool_channel_emitted_text or not name or name not in self.declared:
            return []
        text = body.strip()
        if not text.startswith("{") or not text.endswith("}"):
            return []
        try:
            obj = strict_json(text)
        except (ValueError, RecursionError):
            return []
        if not isinstance(obj, dict):
            return []
        props, req = self._tool_schemas.get(name, (set(), set()))
        if props is not None and not set(obj.keys()).issubset(props):
            return []
        if not req.issubset(obj.keys()):
            return []
        return [call_text(name, json.dumps(obj, ensure_ascii=False))]

    def _json_channel_start(self, buf: str) -> bool:
        """#11721: hold `{...` in a declared tool's channel until channel end to decide if it is a complete JSON call."""
        if not self.recover or self.state != "tool" or self._tool_channel_emitted_text or self.recipient not in self.declared:
            return False
        s = buf.lstrip()
        return bool(s) and s[0] == "{"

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
        calls = calls_in(block, self._call_type_arg(), allow_unclosed=False)
        for c in calls:
            if self.state == "tool":
                self._tool_channel_emitted_call = True
            self._emit_content(out, c)
        if not calls:
            self._emit_content(out, block, kind="literal")
        return True

    def _drop_call(self, out: list, wrapper: str, *, final: bool) -> bool:
        """tool_choice "none": `self.buf` starts at a call's opener (`wrapper`: its outer tag, "" for a bare one).  A complete call is
        left out of the answer; the engine has no way to ban it, as its opener is ordinary text.  What is no call stays text."""
        at = len(wrapper)
        while at < len(self.buf) and self.buf[at].isspace():
            at += 1
        m = _OPENS.match(self.buf, at)
        if m is None:
            if not final and (at == len(self.buf) or _hold_opener(self.buf[at:]) == 0):
                return False                                # the call's name is still arriving
            self._emit_content(out, wrapper, kind="literal")    # the tag alone: the answer writes about it
            self.buf = self.buf[len(wrapper):]
            return True
        if wrapper:
            close = TOOL_CLOSE if wrapper == TOOL_OPEN else CALLS_CLOSE
            j = self._block_end(close, len(wrapper))
        else:
            j, close = self._block_end_any(m.end(), _CLOSES_ATEM if m.group(1) is not None else _CLOSES_FUNC)
        k, tag = (-1, None) if self._in_token_feed else _earliest(self.buf, (EOM, EOT))
        if k >= 0 and (j < 0 or k < j):
            if tag == EOT and j < 0:
                return False                                # as with tools: it may be a value's text, finish() decides
            self._boundary_out(out, k, tag)
            return True
        if j < 0:
            return False
        block, self.buf = self.buf[:j + len(close)], self.buf[j + len(close):]
        if not wrapper and m.group(1) is None and close == "</atem:invoke>":
            self._pending_calls_close, self._pending_ws = True, ""
        if calls_in(block, self._call_type_arg(), allow_unclosed=False):
            self._left_out.append(block)
            self.left_out = True
        else:
            self._emit_content(out, block, kind="literal")
        return True

    def answer_lost(self, asked=str) -> bool:
        """tool_choice "none": the reply ends in a call that was left out, and the text before it does not hold the result: every value
        the call was given, one of them at least not from the question (`asked()`; "I'll look up Paris." is no answer)."""
        open_end = self.buf.strip()
        if open_end and not self._unfinished_call(open_end):
            return False
        ends = self._left_out + ([open_end] if open_end else [])
        if not ends:
            return False
        todo, values = [], []
        for block in ends:
            for call in calls_in(block, self._call_type_arg(), allow_unclosed=block is open_end, string_ok=True):
                todo += [json.loads(a) for a in _ARGS.findall(call)]
        while todo:
            v = todo.pop()
            todo += v.values() if isinstance(v, dict) else v if isinstance(v, list) else ()
            if not isinstance(v, (dict, list)) and str(v).strip():
                values.append(r"(?<!\w)" + r"\s+".join(map(re.escape, str(v).split())) + r"(?!\w)")
        if not all(re.search(v, self._shown) for v in values):
            return True
        question = asked()
        return all(re.search(v, question) for v in values)

    def reopen_answer(self) -> str:
        """What follows the left-out call in the model's context: its result, which says that it was not run (without one the model
        ends at once or makes a result up), and the opening of the answer.  The parser goes on reading at that opening."""
        name = next(g for g in _OPENS.search((self._left_out or [self.buf])[-1]).groups() if g)
        self.left_out = self._gap = True
        self.buf, self.state, self.recipient = "", "content", "user"
        self._reset_content_state()
        return (f'{EOT}{START_TOK}tool {name}{MSG}<tool_output name="{name}">\nNot run: tool calls are turned off for this reply. '
                f'Answer the user in text.\n</tool_output>{EOT}{START_TOK}assistant to=user{MSG}')

    def _unfinished_call(self, block: str) -> bool:
        """tool_choice "none": the answer ends in `block`, a call without its closing tags (left open by the model, #11397, or cut by the
        token limit).  Only the wrapper, a named opener and a parameter right after it count: prose does not write them in a row."""
        if self.parse_tools or self._in_fence or self._in_inline_ticks or self._in_quote or self._in_blockquote:
            return False
        wrapper = next((t for t in (CALLS_OPEN, TOOL_OPEN) if block.startswith(t)), None)
        m = _OPENS.match(block[len(wrapper):].lstrip()) if wrapper else None
        if m is None:
            return False
        rest = m.string[m.end():].lstrip()
        return not rest or _BARE_P.match(rest) is not None or any(x.startswith(rest) for x in _BARE_P_PREFIXES)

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

        if not self.parse_tools and (best_kind == "bare" or tag in (TOOL_OPEN, CALLS_OPEN)):
            return self._drop_call(out, tag if best_kind == "tag" else "", final=final)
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
        calls = calls_in(block, self._call_type_arg(), allow_unclosed=False)
        for c in calls:
            self._emit_content(out, c)
        if not calls:
            self._emit_content(out, block, kind="literal")   # rejected block: bypass frontend recovery
        return True

    def _flush(self, out: list, reason=None) -> None:
        if self._pending_ws:
            self._emit_content(out, self._pending_ws)
            self._pending_ws = ""
        self._pending_calls_close = False
        if not self.buf or self.state == "end":
            if self.state == "tool" and self.recipient in self.declared and not self._tool_channel_emitted_call and self._tool_channel_prose_chars:
                self.unread_tool_channel_chars += self._tool_channel_prose_chars
            tap, self._tap = self._tap, None
            if tap is not None and tap.announced:
                out.append(("call_abort", ""))
            self.buf = ""
            self.state = "end"
            return
        if self._saw_token_feed:
            block = self.buf
        else:
            block = self.buf.removesuffix(EOT)                # keep any `<|eot|>` written inside a parameter value
        text = self.buf if self._saw_token_feed else self.buf.replace(EOT, "").replace(EOM, "")
        self.buf = ""
        if self.state == "reasoning":
            tap, self._tap = self._tap, None
            if tap is not None and tap.announced:
                out.append(("call_abort", ""))
            if text:
                out.append(("reasoning", text))
        else:
            natural = reason in (None, "stop")
            # Try recovery against `block` (preserving literal `<|eot|>` inside values); fall back to `text` when unrecovered.
            if natural and self.parse_tools and not (self._in_fence or self._in_inline_ticks or self._in_quote or self._in_blockquote):
                calls = self._header_call(block) or self._json_channel_call(block)
                if calls:
                    tap, self._tap = self._tap, None
                    if tap is not None and tap.announced:
                        out.append(("call_abort", ""))
                    self._tool_channel_emitted_call = True
                    for c in calls:
                        self._emit_content(out, c)
                    self.state = "end"
                    return
                if self._try_emit_unclosed(out, block, string_ok=True):
                    self.state = "end"
                    return
            tap, self._tap = self._tap, None
            if self.state == "tool" and self.recipient in self.declared and not self._tool_channel_emitted_call:
                chars = self._tool_channel_prose_chars + len(text.strip())
                if chars:
                    self.unread_tool_channel_chars += chars
            if tap is not None and tap.announced:
                out.append(("call_abort", text))
            elif text and not self._unfinished_call(block):
                if self._in_fence or self._in_inline_ticks or self._in_quote or self._in_blockquote:
                    self._emit_content(out, text, kind="literal")
                else:
                    self._emit_content(out, text)
        self.state = "end"
