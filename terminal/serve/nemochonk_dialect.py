"""NemoChonk-Nano-95B-A7B's text spelling (Mistral Tekken v15), translated for serve's OutputParser.

What the model writes (the ids are the model's own tekken.json: [THINK] 34, [/THINK] 35, [TOOL_CALLS] 9, [ARGS] 32; they are control tokens, so they decode to their text):

    [THINK]reasoning[/THINK]answer text</s>
    [THINK]reasoning[/THINK][TOOL_CALLS]NAME[ARGS]{"k": "v"}</s>
    [TOOL_CALLS]NAME[ARGS]{...}[TOOL_CALLS]NAME2[ARGS]{...}</s>          (parallel calls: the tag again for each one)

and, as the integration pack's guide also documents (accepted, never written by the template): `[TOOL_CALLS][{"name": NAME, "arguments": {...}}, ...]`.

`NemochonkDialect.feed_channels()` turns the stream into typed chunks, `("reasoning", text)` and `("content", text)`; a whole tool call is a content chunk in the form OutputParser reads,
`<tool_call>\\n<function=NAME>\\n<arguments>{raw JSON}</arguments>\\n</function>\\n</tool_call>`: the arguments are the model's own JSON object, so every value keeps its type (a string "42" stays
a string, nested objects stay objects); parse_tool_call reads that form in recovery mode, which the NemochonkOutputParser always turns on.  The chunks of one call are held until its JSON object is
whole (a half-written call is never run).

What it does NOT do (each is a bug of the community engine's dialect, PR #10138, found in its review):
  * there is no `[CALLS]` tag (the token does not exist);
  * a literal `<think>` in prose or in an argument is plain text: this module never writes or strips `<think>` (the reasoning is a channel of its own);
  * inside `[THINK]...[/THINK]` a `[TOOL_CALLS]` is reasoning text: it never opens a call and never swallows the `[/THINK]` after it;
  * a malformed or empty `[ARGS]` ends in a call with no arguments (empty) or in the text as written (anything that is not a JSON object): the stream goes on, it never waits until the end;
  * the end of the reply (`final=True`) flushes everything held, and the parser always gets that call too (OutputParser.finish() calls feed("")): see frontend.NemochonkOutputParser.
"""
from __future__ import annotations

import json
import logging
import math
import re

LOGGER = logging.getLogger(__name__)
_ARRAY_OPEN = re.compile(r"\[\s*\{")
_ARRAY_WAIT = re.compile(r"\[\s+")
THINK, THINK_END = "[THINK]", "[/THINK]"
CALLS, ARGS = "[TOOL_CALLS]", "[ARGS]"
#: the control tokens a quoted message must not be able to write (serve encodes everything else of the template's own as plain): the ids and texts are strata_control/nemochonk_family.py's
MAX_NAME_CHARS = 256
MAX_ARGS_CHARS = 4 * 1024 * 1024
MAX_GAP_CHARS = 64          # whitespace after [ARGS] / [TOOL_CALLS] before anything else
WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.[/THINK]"
WRAP_UP_SHORT = THINK_END

_NAME_STOPS = (ARGS, CALLS, THINK, THINK_END)
_BLOCK_TAGS = (CALLS, THINK, THINK_END)      # outside a string, each of them ends an open call


def _partial_at(buf: str, tags) -> int:
    """Where the tail of `buf` starts a proper prefix of one of `tags` (so it must wait for more text); -1 when it does not."""
    start = max(0, len(buf) - max(len(t) for t in tags) + 1)
    j = buf.find("[", start)
    while j >= 0:
        tail = buf[j:]
        if any(t.startswith(tail) and t != tail for t in tags):
            return j
        j = buf.find("[", j + 1)
    return -1


def _earliest(buf: str, tags):
    best, which = -1, None
    for t in tags:
        i = buf.find(t)
        if i >= 0 and (best < 0 or i < best):
            best, which = i, t
    return best, which


def _scan_balanced(s: str, open_ch: str) -> int:
    """`s` starts (after whitespace) with `open_ch`: the index where the call ends, -1 while it is still open, -2 when `s` does not start with it.  It ends just past the closer that leaves
    no bracket open (strings and escapes respected), or where the next call or thinking block starts."""
    i = 0
    while i < len(s) and s[i].isspace():
        i += 1
    if i >= len(s):
        return -1
    if s[i] != open_ch:
        return -2
    depth, in_str, esc = 0, False, False
    for k in range(i, len(s)):
        c = s[k]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            if s.startswith(_BLOCK_TAGS, k):
                return k
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return k + 1
    return -1


def _reject_nonfinite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float: {token!r}")
    return val


def _reject_nonfinite(tok: str) -> None:
    raise ValueError(f"non-finite JSON constant: {tok}")


def _read_args(raw: str, cut: bool, extra_brace: int | None = None) -> str | None:
    """The arguments of a call that has ended, `raw` as the model wrote them (from the `{` on), as valid JSON; None when they are not.
    Remove a stray brace identified by the scanner only when the resulting object parses.
    A list left open at the end of its object can also be repaired, as in `{"items": ["a", "b"}`. The `]` can only belong before that `}`,
    except when the list ends with a list (`[[1, 2]}` is [[1, 2]] or [[1], 2]).  A reply that was `cut` off is not repaired: `{"list": ["a"}` may have been going on as `{"list": ["a"}, "op": 1}`."""
    if extra_brace is not None:
        if cut:
            return None
        fixed = raw[:extra_brace] + raw[extra_brace + 1:]
        try:
            json.loads(fixed, parse_constant=_reject_nonfinite, parse_float=_reject_nonfinite_float)
        except (ValueError, RecursionError):
            # A missing ] between nested objects can look like a stray }. Try the original input below.
            pass
        else:
            LOGGER.warning("NemoChonk: removed an extra brace between array objects in the arguments of a tool call")
            return fixed
    raw = fixed = raw.strip()
    while True:
        try:
            json.loads(fixed, parse_constant=_reject_nonfinite, parse_float=_reject_nonfinite_float)
        except (ValueError, RecursionError) as e:                    # RecursionError: a model in a loop, `[[[[[...`
            at = getattr(e, "pos", -1)                               # json stops at the `}` when a list is still open there
            if cut or fixed[at:at + 1] != "}" or fixed[:at].rstrip().endswith("]"):
                return None
            fixed = fixed[:at] + "]" + fixed[at:]
        else:
            if fixed != raw:
                LOGGER.warning("NemoChonk: a list was still open at the end of its object in the arguments of a tool call; closed it")
            return fixed


def call_text(name: str, args_json: str) -> str:
    """One whole call in the form OutputParser reads (the arguments as the model's own JSON object).
    Escape `</` as `\\u003c/` (valid RFC 8259 JSON string escape) so literal `</tool_call>` / `</arguments>` / `</function>` inside argument strings cannot prematurely close the wrapper (PR #10394)."""
    safe = args_json.replace("</", r"\u003c/")
    return f"<tool_call>\n<function={name.strip()}>\n<arguments>{safe}</arguments>\n</function>\n</tool_call>"


def _incomplete_escape_tail(s: str) -> int:
    """Characters to hold back at the end of an open JSON string so a `\\uXXXX` escape is not split across chunks."""
    n = len(s)
    start = max(0, n - 5)
    for idx in range(n - 1, start - 1, -1):
        if s[idx] == "\\":
            # Count consecutive backslashes ending at idx; only an odd run starts an escape.
            bs = 0
            j = idx
            while j >= 0 and s[j] == "\\":
                bs += 1
                j -= 1
            if bs % 2 == 1:
                tail = s[idx + 1:]
                if not tail:
                    return 1
                if tail[0] == "u" and len(tail) < 5 and all(c in "0123456789abcdefABCDEF" for c in tail[1:]):
                    return n - idx
            break
    return 0


class NemochonkDialect:
    """Stateful: one per reply."""

    def __init__(self, *, max_args_chars: int = MAX_ARGS_CHARS, stream_args: bool = False, parse_tools: bool = True):
        self.state = "text"          # text | think | name | args | args_object | array
        self.buf = ""
        self.name = ""
        self.calls = 0
        self._cut = False            # the reply was cut off (max_tokens, cancel): the model did not end it
        self.max_args_chars = max_args_chars
        self.stream_args = stream_args
        self.parse_tools = parse_tools
        self._call_text = ""         # what the open call has consumed so far, as written (returned as text when it turns out to be no call)
        self._s_raw = ""             # JSON object buffer
        self._s_open: list[str] = []  # the brackets still open
        self._s_mismatch = False     # a closer of the other kind came: nothing more is sent until the call has ended and _read_args has read it
        self._s_in_str = False
        self._s_esc = False
        self._s_sent = 0
        self._s_extra_brace: int | None = None

    # ------------------------------------------------------------------ the stream
    @property
    def in_think(self) -> bool:
        return self.state == "think"

    def feed_channels(self, text: str = "", final: bool = False, reason=None) -> list[tuple[str, str]]:
        self.buf += text
        self._cut = final and reason not in (None, "stop")
        out: list[tuple[str, str]] = []
        while True:
            if not self._step(out, final):
                break
        if final:
            self._flush(out)
        return [(k, t) for k, t in out if t]

    def feed(self, text: str = "", final: bool = False) -> str:
        """The stream as one text for tests and the Monitor: reasoning between <think>..</think> (a view only; serve uses feed_channels)."""
        parts, open_ = [], False
        for kind, chunk in self.feed_channels(text, final=final):
            if kind == "reasoning" and not open_:
                parts.append("<think>")
                open_ = True
            elif kind != "reasoning" and open_:
                parts.append("</think>")
                open_ = False
            parts.append(chunk)
        if open_ and not self.in_think:
            parts.append("</think>")
        return "".join(parts)

    def _hold_or_pass(self, tags, kind: str, out: list, final: bool) -> bool:
        """No tag in the buffer: pass the text on, except a partial tag at its end; True when something moved (never loops)."""
        hold = -1 if final else _partial_at(self.buf, tags)
        end = len(self.buf) if hold < 0 else hold
        if end:
            out.append((kind, self.buf[:end]))
            self.buf = self.buf[end:]
        return False

    def _step(self, out: list, final: bool) -> bool:
        s = self.state
        if s == "text":
            search_tags = (THINK, CALLS) if self.parse_tools else (THINK,)
            i, tag = _earliest(self.buf, search_tags)
            if tag is None:
                stray = self.buf.find(THINK_END)
                if stray >= 0:                                       # a stray [/THINK] outside a thinking block: dropped
                    if stray:
                        out.append(("content", self.buf[:stray]))
                    self.buf = self.buf[stray + len(THINK_END):]
                    return True
                hold_tags = (THINK, CALLS, THINK_END) if self.parse_tools else (THINK, THINK_END)
                return self._hold_or_pass(hold_tags, "content", out, final)
            stray = self.buf.find(THINK_END)
            if 0 <= stray < i:
                out.append(("content", self.buf[:stray]))
                self.buf = self.buf[stray + len(THINK_END):]
                return True
            if i:
                out.append(("content", self.buf[:i]))
            self.buf = self.buf[i + len(tag):]
            if tag == THINK:
                self.state = "think"
            else:
                self.state, self.name, self._call_text = "name", "", CALLS
            return True
        if s == "think":
            i = self.buf.find(THINK_END)
            if i < 0:
                return self._hold_or_pass((THINK_END,), "reasoning", out, final)
            if i:
                out.append(("reasoning", self.buf[:i]))
            self.buf = self.buf[i + len(THINK_END):]
            self.state = "text"
            return True
        if s == "name":
            return self._step_name(out, final)
        if s == "args":
            return self._step_args(out, final)
        if s == "args_object":
            return self._step_args_object(out, final)
        if s == "array":
            return self._step_array(out, final)
        return False

    # ------------------------------------------------------------------ a call
    def _abort(self, out: list) -> None:
        """What the call consumed so far was no call: it is text as it was written."""
        if self._call_text:
            out.append(("content", self._call_text))
        self._call_text, self.name, self.state = "", "", "text"

    def _step_name(self, out: list, final: bool) -> bool:
        stripped = self.buf.lstrip()
        if not self.name and stripped.startswith("["):                # the array form: [TOOL_CALLS][{"name": ..., "arguments": ...}]
            if _ARRAY_OPEN.match(stripped):
                self.state = "array"
                return True
            if (stripped == "[" or _ARRAY_WAIT.fullmatch(stripped)) and not final:
                return False                                           # could still become either: wait for the next character
        i, tag = _earliest(self.buf, _NAME_STOPS)
        if tag is None:
            if len(self.name) + len(self.buf) > MAX_NAME_CHARS:      # no name: text
                self._call_text += self.buf
                self.buf = ""
                self._abort(out)
                return False
            if final:
                self._call_text += self.buf
                self.name += self.buf
                self.buf = ""
                self._abort(out)
                return False
            hold = _partial_at(self.buf, _NAME_STOPS)
            end = len(self.buf) if hold < 0 else hold
            self.name += self.buf[:end]
            self._call_text += self.buf[:end]
            self.buf = self.buf[end:]
            return False
        self.name += self.buf[:i]
        self._call_text += self.buf[:i]
        self.buf = self.buf[i + len(tag):]
        if tag == ARGS:
            if not self.name.strip() or len(self.name) > MAX_NAME_CHARS or any(c in self.name for c in "<>\n"):
                self._call_text += tag
                self._abort(out)
                return True
            self._call_text += tag
            self.state = "args"
            return True
        # another structural tag before [ARGS]: the call never got its arguments, so it is not run; the text stays as it was written, the tag is read again
        self.buf = tag + self.buf
        self._abort(out)
        return True

    def _reset_stream(self) -> None:
        self._s_raw, self._s_open, self._s_mismatch, self._s_in_str, self._s_esc, self._s_sent = "", [], False, False, False, 0
        self._s_extra_brace = None

    def _step_args(self, out: list, final: bool) -> bool:
        stripped = self.buf.lstrip()
        if stripped.startswith("{"):
            first_member = stripped[1:].lstrip()
            if not first_member and not final and len(self.buf) <= self.max_args_chars:
                return False
            if first_member.startswith('"'):
                self._call_text += self.buf[:len(self.buf) - len(stripped)]
                self.buf = stripped
                self._reset_stream()
                self.state = "args_object"
                if self.stream_args:
                    # #10532: announce a non-empty object and send its arguments incrementally.
                    out.append(("call_open", self.name.strip()))
                return True
        end = _scan_balanced(self.buf, "{")
        if end == -2:                                                # not a JSON object
            stripped = self.buf.lstrip()
            nxt, tag = _earliest(stripped, (CALLS, THINK, THINK_END))
            if not final and nxt < 0 and any(t.startswith(stripped) for t in (CALLS, THINK, THINK_END)):
                return False                                         # half of the next tag: wait for the rest
            if not stripped or nxt == 0:                           # [ARGS] followed by nothing or by the next tag: a call with no arguments
                if not stripped and not final and len(self.buf) <= MAX_GAP_CHARS:
                    return False
                self.buf = stripped
                self._emit(out, "{}")
                return True
            self._call_text += self.buf[:len(self.buf) - len(stripped)]
            self.buf = stripped
            self._abort(out)                                         # non-JSON after [ARGS]: it is text; whatever follows goes on as text too
            return True
        if end == -1:
            if not self.buf.strip():
                if final or len(self.buf) > MAX_GAP_CHARS:
                    self.buf = ""
                    self._emit(out, "{}")
                    return True
                return False
            if len(self.buf) > self.max_args_chars:                  # a JSON object that never closes: not a call
                self._call_text += self.buf
                self.buf = ""
                self._abort(out)
                return False
            if not final:
                return False
            end = len(self.buf)                                      # the reply ended inside the arguments
        raw, self.buf = self.buf[:end], self.buf[end:]
        args = _read_args(raw, self._cut)
        if args is None:
            self._call_text += raw
            self._abort(out)
            return True
        self._emit(out, args)
        return True

    def _step_args_object(self, out: list, final: bool) -> bool:
        buf, ended = self.buf, final
        hold = -1 if final else _partial_at(buf, _BLOCK_TAGS)
        end = len(buf) if hold < 0 else hold
        for k, c in enumerate(buf[:end]):
            if self._s_in_str:
                if self._s_esc:
                    self._s_esc = False
                elif c == "\\":
                    self._s_esc = True
                elif c == '"':
                    self._s_in_str = False
            elif c == '"':
                self._s_in_str = True
            elif c in "{[":
                if buf.startswith(_BLOCK_TAGS, k):                   # the next call or thinking block: this call never closed
                    end, ended = k, True
                    break
                self._s_open.append(c)
            elif c in "}]":
                if (c == "}" and self._s_open[-1] == "[" and not self._s_mismatch
                        and (buf[:k].rstrip() or self._s_raw.rstrip()).endswith("}")):
                    # A second brace after an array object can also mean a missing ']'.
                    # Wait for a comma and the start of another object before removing it.
                    # Bound the lookahead across chunks of whitespace.
                    lookahead = buf[k + 1:k + 2 + MAX_GAP_CHARS]
                    tail = lookahead.lstrip()
                    if tail.startswith(","):
                        tail = tail[1:].lstrip()
                        if tail.startswith("{"):
                            self._s_extra_brace = len(self._s_raw) + k
                            self._s_mismatch = True
                            continue
                    if not tail and not final and len(lookahead) <= MAX_GAP_CHARS:
                        end, ended = k, False
                        break
                if self._s_open.pop() + c not in ("{}", "[]"):
                    self._s_mismatch = True
                if not self._s_open:
                    end, ended = k + 1, True
                    break
        self._s_raw += buf[:end]
        self.buf = buf[end:]
        if ended or len(self._s_raw) > self.max_args_chars:
            args = _read_args(self._s_raw, self._cut, self._s_extra_brace) if ended else None
            if args is None:
                if self.stream_args:
                    out.append(("call_abort", self._call_text + self._s_raw))
                else:
                    self._call_text += self._s_raw
                    self._abort(out)
            elif not self.stream_args:
                self._emit(out, args)
            else:
                out.append(("call_args", args[self._s_sent:]))
                out.append(("call_done", (self.name.strip(), args)))
                self.calls += 1
            self._reset_stream()
            self.state, self.name, self._call_text = "text", "", ""
            return True
        if not self.stream_args or self._s_mismatch:
            return False
        hold = _incomplete_escape_tail(self._s_raw) if self._s_in_str else 0
        safe_end = len(self._s_raw) - hold
        if safe_end > self._s_sent:
            out.append(("call_args", self._s_raw[self._s_sent:safe_end]))
            self._s_sent = safe_end
        return False

    def _emit(self, out: list, args_json: str) -> None:
        out.append(("content", call_text(self.name, args_json)))
        self.calls += 1
        self.state, self.name, self._call_text = "text", "", ""

    def _step_array(self, out: list, final: bool) -> bool:
        end = _scan_balanced(self.buf, "[")
        if end == -2 or (end == -1 and final):
            self._call_text += self.buf
            self.buf = ""
            self._abort(out)
            return False
        if end == -1:
            if len(self.buf) > self.max_args_chars:
                self._call_text += self.buf
                self.buf = ""
                self._abort(out)
            return False
        raw, self.buf = self.buf[:end].strip(), self.buf[end:]
        try:
            items = json.loads(raw, parse_constant=_reject_nonfinite, parse_float=_reject_nonfinite_float)
        except (ValueError, RecursionError):
            items = None
        if not isinstance(items, list) or not items or not all(isinstance(x, dict) and isinstance(x.get("name"), str) and isinstance(x.get("arguments", {}), (dict, str)) for x in items):
            self._call_text += raw
            self._abort(out)
            return True
        parsed: list[tuple[str, dict]] = []
        for x in items:
            args = x.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args, parse_constant=_reject_nonfinite, parse_float=_reject_nonfinite_float)
                except (ValueError, RecursionError):
                    args = None
                if not isinstance(args, dict):
                    self._call_text += raw
                    self._abort(out)
                    return True
            parsed.append((x["name"], args))
        for name, args in parsed:
            out.append(("content", call_text(name, json.dumps(args, ensure_ascii=False, allow_nan=False))))
            self.calls += 1
        self.state, self.name, self._call_text = "text", "", ""
        return True

    def _flush(self, out: list) -> None:
        """The reply ended: what is held goes out as what it is.  An open call has been settled by _step with final=True; text and thinking pass."""
        if self.buf:
            kind = "reasoning" if self.state == "think" else "content"
            out.append((kind, self.buf))
            self.buf = ""
        self.state = "text" if self.state != "think" else "think"


# ---- the names PR #10138's dialect had (so a merge of that PR keeps working): this module replaces it ----

THINK_OPEN, THINK_CLOSE = THINK, THINK_END
TOOL_CALLS_TAG, ARGS_TAG = CALLS, ARGS
#: client reasoning words -> the template's levels (None: no [MODEL_SETTINGS] block); the same table as strata_control/nemochonk_family.REASONING_ALIASES
EFFORT = {"none": None, "off": None, "minimal": "low", "disabled": None, "false": None, "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max", "maximum": "max"}
_CODEC = None


def render_v15_prompt(messages: list[dict], tools: list[dict] | None = None, reasoning_effort: str | None = "high", json_schema: dict | None = None) -> str:
    """Messages -> the Tekken v15 prompt text, by the pack's own chat template (data/nemochonk-chat_template.jinja) through serve's ChatTemplate: the same text serve renders.
    `reasoning_effort` low / high / max / none; `json_schema`: the response schema for `[MODEL_SETTINGS]`."""
    global _CODEC
    if _CODEC is None:
        from pathlib import Path
        from serve.frontend import ChatTemplate
        _CODEC = ChatTemplate(Path(__file__).resolve().parents[1] / "data" / "nemochonk-chat_template.jinja")
    return _CODEC.render(messages, tools=tools, reasoning_effort=reasoning_effort if reasoning_effort is not None else "none", json_schema=json_schema)


def translate(text: str) -> str:
    """The whole text at once (tests, the Monitor's views)."""
    return NemochonkDialect().feed(text, final=True)


def force_text(force):
    """forced_call's opening of the call the reply must make (Qwen's spelling) in Nemochonk's: `<tool_call>\\n<function=NAME>\\n` -> `[TOOL_CALLS]NAME[ARGS]`."""
    if not isinstance(force, str):
        return force
    import re
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    return CALLS + ((m.group(1) + ARGS) if m.group(1) else "")


# ---- reasoning effort and the template's variables ----

_OFF = frozenset({"none", "off", "no_think", "disabled", "false", "0", "no"})
_DEFAULT = "high"


def set_default(word) -> None:
    """The run config's reasoning default: low / high / max / none (anything unknown is high)."""
    global _DEFAULT
    from strata_control import nemochonk_family as fam
    w = str(word if word is not None else fam.DEFAULT_REASONING).strip().lower()
    _DEFAULT = w if w in _OFF or w in fam.REASONING_ALIASES else fam.DEFAULT_REASONING


def default_effort() -> str:
    return _DEFAULT


def effort_of(kwargs: dict | None) -> str | None:
    """The level a render with these kwargs asks for: "low" / "high" / "max", or None for none (no [MODEL_SETTINGS] block).  `enable_thinking: false` is none; `reasoning_effort` / `thinking_mode`
    name a level; else the config's default."""
    from strata_control import nemochonk_family as fam
    kwargs = kwargs or {}
    en = kwargs.get("enable_thinking")
    if en is False or (en is not None and not isinstance(en, bool) and str(en).strip().lower() in _OFF):
        return None
    for key in ("reasoning_effort", "thinking_mode"):
        value = kwargs.get(key)
        if value is None or value == "":
            continue
        return fam.reasoning_level(value)
    return fam.reasoning_level(_DEFAULT)


#: reasoning "none": the template leaves the [MODEL_SETTINGS] block out (tekken.json: `accepts_none`), and this prefill closes an empty thinking block right after the last turn, so the reply starts on
#: the answer or the call (the integration pack's guide, 04 section 2.2).  NOT yet checked against the real model: the first real chat decides (set False for the template alone).
NONE_PREFILL = True


def finish_prompt(text: str, messages, kwargs: dict, add_generation_prompt: bool = True) -> str:
    """The rendered prompt, plus the empty thinking block when the reasoning is none and the reply is next (the last message is not an assistant's).  A LAST assistant message that makes no
    tool call is a prefill (the reply goes on from its text): mistral_common writes it without `</s>` (`continue_final_message`), so the end token the template put there is taken off."""
    last = messages[-1] if messages and isinstance(messages[-1], dict) else None
    if add_generation_prompt and last is not None and last.get("role") == "assistant" and not last.get("tool_calls") and text.endswith("</s>"):
        return text[:-len("</s>")]
    if (NONE_PREFILL and add_generation_prompt and kwargs.get("reasoning_effort") is None
            and messages and isinstance(messages[-1], dict) and messages[-1].get("role") != "assistant"):
        return text + THINK + THINK_END
    return text


def wants_thinking(kwargs: dict | None) -> bool:
    return effort_of(kwargs) is not None


# ---- tools and the response schema, in the form mistral_common's Tekken v15 writes (checked against 1.13.1: tests/data/nemochonk/mistral_common_render2.json) ----

#: the SHA-256 of the pack's own chat_template.jinja (LF text): the template this module knows how to extend.  Another template is used as it is: no tool rewrite, no native json_schema.
PINNED_TEMPLATE_SHA256 = "e4e23e1b23855c04f60e1b70371cf91e6d1f925e7e720b816a5df4ec5bcbf093"
_SETTINGS_OLD = ("{%- if ns.reasoning_effort is not none -%}\n"
                 "    {{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + ns.reasoning_effort + '\"}[/MODEL_SETTINGS]' -}}\n"
                 "{%- endif -%}")
_SETTINGS_NEW = ("{%- if model_settings is defined and model_settings is not none -%}\n"
                 "    {{- '[MODEL_SETTINGS]' + model_settings + '[/MODEL_SETTINGS]' -}}\n"
                 "{%- elif ns.reasoning_effort is not none -%}\n"
                 "    {{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + ns.reasoning_effort + '\"}[/MODEL_SETTINGS]' -}}\n"
                 "{%- endif -%}")
_SYSTEM_BODY_OLD = ('    {%- if msg["role"] == "system" -%}\n'
                     '    {%- elif msg["role"] == "user" -%}')
_SYSTEM_BODY_NEW = ('    {%- if msg["role"] == "system" -%}\n'
                     '        {%- if msg.get("added_tools") -%}\n'
                     '            {{- "[AVAILABLE_TOOLS]" + (msg["added_tools"] | tojson) + "[/AVAILABLE_TOOLS]" -}}\n'
                     '        {%- endif -%}\n'
                     '    {%- elif msg["role"] == "user" -%}')
_USER_START_OLD = ('    {%- elif msg["role"] == "user" -%}\n'
                    '        {{- "[INST]" -}}')
_USER_START_NEW = ('    {%- elif msg["role"] == "user" -%}\n'
                    '        {%- if msg.get("added_tools") -%}\n'
                    '            {{- "[AVAILABLE_TOOLS]" + (msg["added_tools"] | tojson) + "[/AVAILABLE_TOOLS]" -}}\n'
                    '        {%- endif -%}\n'
                    '        {{- "[INST]" -}}')
_TOOL_START_OLD = ('    {%- elif msg["role"] == "tool" -%}\n'
                    '        {{- "[TOOL_RESULTS]" -}}')
_TOOL_START_NEW = ('    {%- elif msg["role"] == "tool" -%}\n'
                    '        {%- if msg.get("added_tools") -%}\n'
                    '            {{- "[AVAILABLE_TOOLS]" + (msg["added_tools"] | tojson) + "[/AVAILABLE_TOOLS]" -}}\n'
                    '        {%- endif -%}\n'
                    '        {{- "[TOOL_RESULTS]" -}}')
_ASSISTANT_PART_OLD = (
    '                {%- if part["type"] == "thinking" -%}\n'
    '                    {{- "[THINK]" + part["thinking"] + "[/THINK]" -}}\n'
    '                {%- elif part["type"] == "text" -%}\n'
    '                    {{- part["text"] -}}\n'
    '                {%- endif -%}'
)
_ASSISTANT_PART_NEW = (
    '                {%- if part["type"] == "thinking" -%}\n'
    '                    {{- "[THINK]" + part["thinking"] + "[/THINK]" -}}\n'
    '                {%- elif part["type"] == "text" -%}\n'
    '                    {{- part["text"] -}}\n'
    '                {%- elif part["type"] == "image" or part["type"] == "image_url" or part["type"] == "input_image" -%}\n'
    '                    {{- "[IMG]" -}}\n'
    '                {%- endif -%}'
)
_TOOL_CONTENT_OLD = (
    '    {%- elif msg["role"] == "tool" -%}\n'
    '        {{- "[TOOL_RESULTS]" -}}\n'
    '        {%- if msg["content"] is string -%}\n'
    '            {{- msg["content"] -}}\n'
    '        {%- else -%}\n'
    '            {{- msg["content"] | tojson -}}\n'
    '        {%- endif -%}\n'
    '        {{- "[/TOOL_RESULTS]" -}}'
)
_TOOL_CONTENT_NEW = (
    '    {%- elif msg["role"] == "tool" -%}\n'
    '        {{- "[TOOL_RESULTS]" -}}\n'
    '        {%- if msg["content"] is string -%}\n'
    '            {{- msg["content"] -}}\n'
    '        {%- elif msg.get("_tool_parts") is iterable -%}\n'
    '            {%- for part in msg["_tool_parts"] -%}\n'
    '                {%- if part["type"] == "text" -%}\n'
    '                    {{- part["text"] -}}\n'
    '                {%- elif part["type"] == "image" or part["type"] == "image_url" or part["type"] == "input_image" -%}\n'
    '                    {{- "[IMG]" -}}\n'
    '                {%- endif -%}\n'
    '            {%- endfor -%}\n'
    '        {%- else -%}\n'
    '            {{- msg["content"] | tojson -}}\n'
    '        {%- endif -%}\n'
    '        {{- "[/TOOL_RESULTS]" -}}'
)
#: what `response_format: {"type": "json_object"}` puts in the settings (mistral_common's own constant)
JSON_OBJECT_SCHEMA = {"anyOf": [{"type": "object"}, {"type": "array"}]}


def pinned_template(source: str) -> str | None:
    """The pack's template extended for `[MODEL_SETTINGS]` response schemas, inline `[AVAILABLE_TOOLS]` for mid-conversation `added_tools`
    (Option B lazy tool loading: zero prefix cache break), and multimodal `tool` / `assistant` image placeholders, or None when `source` is not
    the pinned template (then nothing is changed).  With no `model_settings`, `added_tools`, or images the template renders exactly as before."""
    import hashlib
    text = str(source or "").replace("\r\n", "\n")
    if (hashlib.sha256(text.encode("utf-8")).hexdigest() != PINNED_TEMPLATE_SHA256
            or text.count(_SETTINGS_OLD) != 1
            or text.count(_ASSISTANT_PART_OLD) != 1
            or text.count(_TOOL_CONTENT_OLD) != 1):
        return None
    out = (text.replace(_SETTINGS_OLD, _SETTINGS_NEW)
           .replace(_ASSISTANT_PART_OLD, _ASSISTANT_PART_NEW)
           .replace(_TOOL_CONTENT_OLD, _TOOL_CONTENT_NEW))
    if out.count(_SYSTEM_BODY_OLD) == 1 and out.count(_USER_START_OLD) == 1 and out.count(_TOOL_START_OLD) == 1:
        out = out.replace(_SYSTEM_BODY_OLD, _SYSTEM_BODY_NEW).replace(_USER_START_OLD, _USER_START_NEW).replace(_TOOL_START_OLD, _TOOL_START_NEW)
    return out


def canonical_tools(tools) -> list | None:
    """Tools in the form mistral_common writes into `[AVAILABLE_TOOLS]`: `{"type": "function", "function": {"name", "description", "parameters"}}` in that key order, `description` "" when missing,
    `strict` and any other key dropped.  serve hands the template the bare function dicts (frontend.openai_to_messages unwraps them for the Qwen templates), so this wraps them again; a wrapped tool is
    taken as it is.  A tool with no `parameters` gets an empty object schema (mistral_common refuses it)."""
    if not tools:
        return tools
    out = []
    for t in tools:
        if not isinstance(t, dict):
            out.append(t)
            continue
        fn = t["function"] if isinstance(t.get("function"), dict) else t
        params = fn.get("parameters")
        out.append({"type": "function", "function": {"name": fn.get("name", ""), "description": fn.get("description") or "",
                                                     "parameters": params if isinstance(params, dict) else {"type": "object", "properties": {}}}})
    return out


_TEXT_TYPES = (None, "text", "input_text")
_IMAGE_TYPES = ("image", "image_url", "input_image")


def _is_image_part(part) -> bool:
    return isinstance(part, dict) and part.get("type") in _IMAGE_TYPES


def _has_image_part(content) -> bool:
    return isinstance(content, list) and any(_is_image_part(p) for p in content)


def _parts_of(content) -> list[dict]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [p if isinstance(p, dict) else {"type": "text", "text": str(p)} for p in content]
    return [{"type": "text", "text": str(content)}]


def _merge_users(run: list[dict]) -> dict:
    """Consecutive user messages are ONE `[INST]..[/INST]` turn in mistral_common's Tekken v15: their texts are joined with a blank line, a message with no text adds nothing, and a picture ends the
    text run (A [IMG] then B is A[IMG]B, not A[IMG]\\n\\nB).  The text blocks of one message follow each other as they are."""
    parts, had_text, added = [], False, []
    for m in run:
        if m.get("added_tools"):
            added.extend(m["added_tools"])
        first_text = True
        for p in _parts_of(m.get("content")):
            if p.get("type") in _TEXT_TYPES:
                text = p.get("text") if isinstance(p.get("text"), str) else str(p.get("text") or "")
                if not text:
                    continue
                if first_text and had_text:
                    text = "\n\n" + text
                first_text, had_text = False, True
                parts.append({"type": "text", "text": text})
            else:
                parts.append(p)
                had_text = False
    out = {**run[0], "content": parts}
    if added:
        out["added_tools"] = added
    return out


def _merge_assistants(run: list[dict]) -> dict:
    """Consecutive assistant messages are ONE turn: each message's `[THINK]..[/THINK]` stays in front of its own text (`[THINK]R1[/THINK]A1[THINK]R2[/THINK]A2`), a text that follows a text is
    separated by a blank line, and every tool call of the run is written after all the text, before the one `</s>`."""
    parts, calls, had_text = [], [], False
    for m in run:
        reasoning = m.get("reasoning_content") or m.get("thinking")
        if reasoning:
            parts.append({"type": "thinking", "thinking": str(reasoning)})
            had_text = False
        first_text = True
        for p in _parts_of(m.get("content")):
            if p.get("type") == "thinking":
                parts.append({"type": "thinking", "thinking": str(p.get("thinking") or "")})
                had_text = False
            elif p.get("type") in _TEXT_TYPES:
                text = p.get("text") if isinstance(p.get("text"), str) else str(p.get("text") or "")
                if not text:
                    continue
                if first_text and had_text:
                    text = "\n\n" + text
                first_text, had_text = False, True
                parts.append({"type": "text", "text": text})
            elif p.get("type") in _IMAGE_TYPES:
                parts.append(p)
                had_text = False
        calls.extend(m.get("tool_calls") or [])
    merged = {k: v for k, v in run[0].items() if k not in ("reasoning_content", "thinking", "tool_calls")}
    merged["content"] = parts
    if calls:
        merged["tool_calls"] = calls
    return merged


def merge_turns(messages):
    """The messages as mistral_common's Tekken v15 reads them: a run of consecutive user messages becomes one, a run of consecutive assistant messages becomes one (see _merge_users,
    _merge_assistants).  Tool messages stay one `[TOOL_RESULTS]` each.  The same list object comes back when no run is longer than one: the pack template renders it as it always did."""
    if not isinstance(messages, list) or len(messages) < 2:
        return messages
    out, i, changed = [], 0, False
    while i < len(messages):
        m = messages[i]
        role = m.get("role") if isinstance(m, dict) else None
        j = i + 1
        if role in ("user", "assistant"):
            while j < len(messages) and isinstance(messages[j], dict) and messages[j].get("role") == role:
                j += 1
        if j - i > 1:
            out.append((_merge_users if role == "user" else _merge_assistants)(messages[i:j]))
            changed = True
        else:
            out.append(m)
        i = j
    return out if changed else messages


def canonical_arguments(arguments) -> str:
    """The text mistral_common writes after `[ARGS]` for a call kept in the history, whatever form the client sent it in: a JSON string is parsed and written again with json.dumps's own
    separators (", " and ": ") and UTF-8 kept (`{"a":1}` becomes `{"a": 1}`, `\\u00e9` becomes é); a dict the same; a string that is not JSON becomes a JSON string of itself (`"not json"`, with
    the quotes: that is what the model was trained on); nothing or an empty string is `{}`.  The model reads these from the history and writes the next call in the form it sees there: compact or
    re-ordered JSON made it invent names (a fork's BFCL run: 26/40 and prefixed tool names with compact JSON, 33/40 and none with this form)."""
    if arguments is None or arguments == "":
        return "{}"
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            pass
    return json.dumps(arguments, ensure_ascii=False)


def canonicalize_calls(messages):
    """The messages with every assistant tool call's `arguments` as canonical_arguments writes it (a string, so the template writes it as it is).  The same list comes back when nothing changes."""
    if not isinstance(messages, list):
        return messages
    out, changed = [], False
    for m in messages:
        calls = m.get("tool_calls") if isinstance(m, dict) and m.get("role") == "assistant" else None
        if not calls:
            out.append(m)
            continue
        new_calls = []
        for tc in calls:
            if not isinstance(tc, dict):
                new_calls.append(tc)
                continue
            fn = tc["function"] if isinstance(tc.get("function"), dict) else tc
            args = canonical_arguments(fn.get("arguments"))
            if fn.get("arguments") == args:
                new_calls.append(tc)
                continue
            changed = True
            new_calls.append({**tc, "function": {**fn, "arguments": args}} if fn is tc.get("function") else {**tc, "arguments": args})
        out.append({**m, "tool_calls": new_calls} if new_calls != calls else m)
    return out if changed else messages


def _rewrite_added_tools(messages):
    """For NemoChonk lazy tool loading (Option B): replace Qwen's `<tools>...</tools>` wrappers in messages carrying `added_tools`
    with clean confirmation text (or empty for system `tool_addition` so the hoisted `[SYSTEM_PROMPT]` never changes), and canonicalize
    `added_tools` into mistral_common's wrapped form so the template emits real `[AVAILABLE_TOOLS]...[ /AVAILABLE_TOOLS]` tokens in place."""
    if not isinstance(messages, list):
        return messages
    out, changed = [], False
    for m in messages:
        added = m.get("added_tools") if isinstance(m, dict) else None
        if not added:
            out.append(m)
            continue
        changed = True
        repls = []
        for t in added:
            if not isinstance(t, dict):
                continue
            name = (t.get("function") or t).get("name", "")
            raw = "<tools>\n" + json.dumps(t, ensure_ascii=False) + "\n</tools>"
            rep = "" if m.get("role") == "system" else (f"Loaded tool: {name}." if name else "")
            repls.append((raw, rep))
        content = m.get("content")
        if isinstance(content, str):
            for raw, rep in repls:
                content = content.replace(raw, rep)
        elif isinstance(content, list):
            new_parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") in _TEXT_TYPES and isinstance(p.get("text"), str):
                    txt = p["text"]
                    for raw, rep in repls:
                        txt = txt.replace(raw, rep)
                    if txt or m.get("role") != "system":
                        new_parts.append({**p, "text": txt})
                else:
                    new_parts.append(p)
            content = new_parts
        out.append({**m, "content": content, "added_tools": canonical_tools(added)})
    return out if changed else messages


def _is_text_part(part) -> bool:
    return isinstance(part, dict) and part.get("type") in _TEXT_TYPES and "text" in part


def _is_standard_tool_parts(content) -> bool:
    return _has_image_part(content) and all(_is_image_part(p) or _is_text_part(p) for p in content)


def _prepare_tool_parts(content: list) -> list[dict]:
    """Renderable parts for a multimodal `role == "tool"` content list.

    Standard text/image part lists follow mistral_common Tekken v15's `_maybe_put_image_first` rule:
    a single trailing image after text-only parts moves before the text while image-to-image order is
    always preserved. Mixed lists carrying arbitrary JSON dicts/strings keep JSON structure and order
    while replacing each image element with a real `[IMG]` control-token slot (never leaking base64/URL)."""
    if all(_is_image_part(p) or _is_text_part(p) for p in content):
        parts = []
        for p in content:
            if _is_image_part(p):
                parts.append({"type": "image"})
            else:
                text = p.get("text") if isinstance(p.get("text"), str) else str(p.get("text") or "")
                parts.append({"type": "text", "text": text})
        if len(parts) >= 2 and parts[-1]["type"] == "image" and all(p["type"] == "text" for p in parts[:-1]):
            parts = [parts[-1], *parts[:-1]]
        return parts
    parts = [{"type": "text", "text": "["}]
    for i, item in enumerate(content):
        if i:
            parts.append({"type": "text", "text": ", "})
        if _is_image_part(item):
            parts.extend(({"type": "text", "text": '"'}, {"type": "image"}, {"type": "text", "text": '"'}))
        else:
            parts.append({"type": "text", "text": json.dumps(item, ensure_ascii=False)})
    parts.append({"type": "text", "text": "]"})
    return parts


def prepare_tool_image_parts(messages):
    """Attach rendering-only `_tool_parts` on `role == "tool"` messages containing images without mutating `messages`.
    Non-image tool messages are untouched; the same list object comes back when nothing changes."""
    if not isinstance(messages, list):
        return messages
    out, changed = [], False
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "tool" and _has_image_part(m.get("content")):
            out.append({**m, "_tool_parts": _prepare_tool_parts(m["content"])})
            changed = True
        else:
            out.append(m)
    return out if changed else messages


def _is_rendered_text_part(part) -> bool:
    return isinstance(part, dict) and part.get("type") in _TEXT_TYPES and isinstance(part.get("text"), str)


def coalesce_adjacent_text(messages):
    """Merge consecutive rendered text parts within a message before literal control-token marking so a literal
    like `"[IM"` + `"G]"` split across adjacent text parts cannot assemble into a control token on render.
    Non-image and mixed JSON `role == "tool"` lists are untouched so their JSON array structure is preserved."""
    if not isinstance(messages, list):
        return messages
    out, changed = [], False
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        role = m.get("role") if isinstance(m, dict) else None
        if not isinstance(content, list) or len(content) < 2 or (role == "tool" and not _is_standard_tool_parts(content)):
            out.append(m)
            continue
        merged, msg_changed = [], False
        for p in content:
            if _is_rendered_text_part(p) and merged and _is_rendered_text_part(merged[-1]):
                merged[-1] = {"type": "text", "text": merged[-1]["text"] + p["text"]}
                msg_changed = True
            else:
                merged.append(p)
        if msg_changed:
            out.append({**m, "content": merged})
            changed = True
        else:
            out.append(m)
    return out if changed else messages


def mark_tool_json_keys(messages, tags: dict[str, str], mark_json):
    """Mark literal control-token dict keys inside non-string `role == "tool"` content and `added_tools` without mutating `messages`."""
    if not isinstance(messages, list):
        return messages, False
    out, changed = [], False
    for m in messages:
        if isinstance(m, dict):
            nm = None
            if m.get("role") == "tool" and isinstance(m.get("content"), (list, dict)):
                marked, m_changed = mark_json(m["content"], tags)
                if m_changed:
                    nm = {**m, "content": marked}
            if isinstance(m.get("added_tools"), list):
                marked_tools, t_changed = mark_json(m["added_tools"], tags)
                if t_changed:
                    nm = {**(nm or m), "added_tools": marked_tools}
            if nm is not None:
                out.append(nm)
                changed = True
                continue
        out.append(m)
    return (out, True) if changed else (messages, False)


def prepare_messages(messages):
    """What the pinned template is given: consecutive turns merged (merge_turns), call arguments in mistral_common's form (canonicalize_calls),
    mid-conversation lazy tools converted from Qwen `<tools>` text to wrapped `added_tools`,
    and multimodal tool results prepared for `[TOOL_RESULTS]...[IMG]...[/TOOL_RESULTS]` rendering."""
    return prepare_tool_image_parts(_rewrite_added_tools(canonicalize_calls(merge_turns(messages))))


def settings_json(effort: str | None, json_schema) -> str | None:
    """The text between `[MODEL_SETTINGS]` and `[/MODEL_SETTINGS]` when a response schema is given: top-level keys sorted (`json_schema` before `reasoning_effort`), the schema as the client
    wrote it (its property order is the order the model writes them in), `json.dumps` defaults, no ASCII escaping.  None when there is no schema (the template writes its own block)."""
    if json_schema is None:
        return None
    settings = {"json_schema": json_schema}
    if effort is not None:
        settings["reasoning_effort"] = effort
    return json.dumps({k: settings[k] for k in sorted(settings)}, ensure_ascii=False)


def template_kwargs(kwargs: dict | None) -> dict:
    """The variables the pack's template reads, from the ones the frontends build: `reasoning_effort` (low / high / max; None leaves the block out) and the two control texts (the template writes
    `bos_token` and `eos_token`, serve does not define them).  The words the template does not read are dropped."""
    out = dict(kwargs or {})
    out["reasoning_effort"] = effort_of(out)
    out.pop("enable_thinking", None)
    out.pop("thinking_mode", None)
    out["bos_token"], out["eos_token"] = "<s>", "</s>"
    return out
