"""serve/grammar.py - pancake --grammar on (TEST_LEDGER.md T-315, T-318, T-591): the `grammar=<JSON>` key of an engine request.

The engine (engine/src/program/grammar/, `strata --serve --grammar on`) holds a request's tool calls or its JSON reply to a
grammar it builds from this key: after each verify window the first sampled token the grammar refuses is drawn again under
the grammar's mask.  The server sends the key only to an engine whose READY line ends with ` grammar` (StrataEngine.grammar;
not with --batch slots: the engine refuses a grammar there), on /v1/chat/completions, /v1/messages and /v1/responses:

  * tools offered (tool_choice not "none"), in the template's XML call form -> {"kind": "tools", "tools": [...],
    "tool_choice": ...}: lazy, the engine starts at the text `<tool_call>` in the output;
  * no tools: response_format json_schema -> {"kind": "json_schema", "schema": {...}}, json_object -> {"kind": "json_object"}:
    from the first answer token;
  * anything else, and every request to an engine that did not say `grammar`: no key, the request is plain upstream's.

Port of the fork's serve/grammar.py (3d3eef53e, bcbdeb5d2; basalt 011e13d72).  Differences: the engine's READY line, not the
server's reading of its arguments, says whether it holds grammars; `strict: true` no longer sends a key on its own (an engine
with --grammar off ignores the key); the key carries only each tool's name and parameters; no tool grammar where it would
refuse a call v0.2.23 accepts (a JSON-form template, a tool the history called that this turn does not list (#4663), deferred
or undeclared tools, a tool whose arguments are an open object); a pass the engine would read wrongly goes without the key
(pass_keeps); a grammar the engine cannot build is sent again without it (strip_key).
"""
from __future__ import annotations

import json

REQUEST_KEY = "_strata_grammar"   # the request's (= the sampling dict's) key: set by attach() only, a client's own value is dropped
THINK_LOOKBACK = 16               # engine Guard::begin: an open <think> among the prompt's last 16 tokens defers the grammar
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
KEY_TEXT = " grammar="


def enabled(engine) -> bool:
    """The engine holds a request's grammar (StrataEngine.grammar: READY ... grammar, no batch slots)."""
    return getattr(engine, "grammar", False) is True


def _function(tool) -> dict | None:
    """A tool's function object in any API shape (OpenAI {"type": "function", "function": {...}}, the template's or the
    Responses {"name", "parameters"}, Anthropic {"name", "input_schema"}); None without a name."""
    fn = tool.get("function") if isinstance(tool, dict) and isinstance(tool.get("function"), dict) else tool
    return fn if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"] else None


def _parameters(fn: dict):
    """The arguments' schema, as the engine reads it (schema.cpp tool_call_gbnf: `parameters`, else `input_schema`)."""
    return fn["parameters"] if fn.get("parameters") is not None else fn.get("input_schema")


def _open_object(params) -> bool:
    """Arguments the engine's tool grammar cannot hold: an object that declares no property but says it takes others
    (additionalProperties true or a schema, patternProperties).  The grammar allows exactly the declared properties, so
    it would refuse every argument such a tool is given.  {"type": "object"} and empty properties stay a function
    without arguments, as clients send one."""
    if not isinstance(params, dict):
        return False
    props = params.get("properties")
    if isinstance(props, dict) and props:
        return False
    extra = params.get("additionalProperties")
    return extra is True or isinstance(extra, dict) or bool(params.get("patternProperties"))


def _choice(tool_choice, names: set):
    """tool_choice as sent to the engine, which reads an object's function.name, else its name, and keeps only that tool
    (schema.cpp grammar_from_request).  A name that is none of the tools would leave it an empty list ("ERR grammar:
    tools: expected a non-empty array"): it goes as "auto", the way forced_call answers such a choice."""
    if tool_choice is None:
        return "auto"
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        name = fn.get("name") if isinstance(fn, dict) else tool_choice.get("name")
        if isinstance(name, str) and name not in names:
            return "auto"
    return tool_choice


def grammar_spec(tools, tool_choice, response_format, *, xml_calls: bool = True, parser_tools=None,
                 any_name: bool = False) -> dict | None:
    """The `grammar` value for a request, or None.  `tools`: the tools the reply may call (None or empty: none);
    `response_format`: the chat path's shape ({"type": "json_schema", "json_schema": {"schema": {...}}} or
    {"type": "json_object"}; None: text).  `xml_calls`: the template writes calls in the XML form the engine's tool
    grammar spells; `parser_tools`: the tools the server's parser takes as declared (with_history_tools); `any_name`:
    the parser passes a call for any name (deferred tools, "undeclared_tool_calls": "call")."""
    if tools:
        if tool_choice == "none":
            return None
        funcs = [_function(t) for t in tools]
        if not xml_calls or any_name or any(f is None for f in funcs):
            return None
        names = {f["name"] for f in funcs}
        if any((_function(t) or {}).get("name") not in names for t in parser_tools or ()):
            return None
        if any(_open_object(_parameters(f)) for f in funcs):
            return None
        listed = [{"name": f["name"], **({"parameters": _parameters(f)} if _parameters(f) is not None else {})}
                  for f in funcs]
        return {"kind": "tools", "tools": [{"type": "function", "function": f} for f in listed],
                "tool_choice": _choice(tool_choice, names)}
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    if kind == "json_schema":
        spec = response_format.get("json_schema")
        if isinstance(spec, dict) and isinstance(spec.get("schema"), dict):
            return {"kind": "json_schema", "schema": spec["schema"]}
    elif kind == "json_object":
        return {"kind": "json_object"}
    return None


def attach(req: dict, engine, tools, response_format, **kw) -> dict:
    """Sets req[REQUEST_KEY] to the request's grammar for an engine that holds one; a value the client sent under the key
    is dropped.  Any other engine: nothing is set and the request is as it came.  `kw`: grammar_spec's options."""
    req.pop(REQUEST_KEY, None)
    if enabled(engine):
        spec = grammar_spec(tools, req.get("tool_choice"), response_format, **kw)
        if spec:
            req[REQUEST_KEY] = spec
    return req


def engine_key(spec: dict | None) -> str:
    """The engine protocol's ` grammar=<JSON>`: compact, ASCII, no space (the engine splits the line at spaces)."""
    if not spec:
        return ""
    text = json.dumps(spec, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return KEY_TEXT + text.replace(" ", "\\u0020")


def strip_key(line: str) -> str | None:
    """The request line without its grammar key, or None when it has none.  The key's JSON holds no space, and no other
    key holds the text ` grammar=` (a key never holds a space)."""
    i = line.find(KEY_TEXT)
    if i < 0:
        return None
    j = line.find(" ", i + 1)
    return line[:i] + (line[j:] if j >= 0 else "")


def think_ids(tok) -> tuple[int | None, int | None]:
    """The ids of <think> and </think> when each is one token (the engine finds them by the same texts), else None."""
    def one(text):
        try:
            ids = tok.encode(text, parse_special=True)
        except Exception:                               # noqa: BLE001 - a tokenizer without the tag: no id
            return None
        return int(ids[0]) if len(ids) == 1 else None
    return one(THINK_OPEN), one(THINK_CLOSE)


def engine_thinking(prompt, think_open, think_close) -> bool:
    """What the engine's guard takes from a pass's prompt (Guard::begin): inside a thinking block when the last think tag
    among its last THINK_LOOKBACK tokens opens one."""
    for t in reversed(prompt[-THINK_LOOKBACK:]):
        if think_close is not None and t == think_close:
            return False
        if think_open is not None and t == think_open:
            return True
    return False


def pass_keeps(spec: dict, prompt, think: tuple, reasoning: bool, answered: bool) -> bool:
    """Whether one engine pass of a request carries its grammar.  The engine reads the thinking state from the pass
    prompt's last tokens and starts a JSON grammar at the pass's first answer token.  A pass that goes on with a reply
    (the thinking budget's hold, the loop guard's passes) can end its prompt deep in the thinking, where the engine would
    take the thinking for the answer and hold it to the grammar, or inside a JSON answer, where it would start a second
    object.  Such a pass goes without the key.  `reasoning`: the server's parser is inside the thinking; `answered`:
    answer text or a call went out already."""
    if engine_thinking(prompt, *think) != bool(reasoning):
        return False
    return not (answered and spec.get("kind") != "tools")
