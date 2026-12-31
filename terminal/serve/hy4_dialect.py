"""Hy4.1-Flash / Hy4-Flash text spelling, translated to the Qwen form serve's OutputParser reads.

Hy4.1-Flash's chat template documents (and the model writes) its reasoning and its tool calls with tagged special tokens.
`AngelSlim/Hy4.1-flash-GGUF` (embedded GGUF tokenizer) uses suffix `:6124c78e` while `tencent/Hy4.1-flash` (HF base)
uses `:opensource` across the exact same 24 control token IDs (`120000..120124`):

    <think:6124c78e> ... </think:6124c78e>          (or :opensource)
    <tool_calls:6124c78e>
      <tool_call:6124c78e>NAME<arg_key:6124c78e>K</arg_key:6124c78e><arg_value:6124c78e>V</arg_value:6124c78e>...</tool_call:6124c78e>
    </tool_calls:6124c78e>

serve's OutputParser reads `<think>` / `</think>` and `<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>`.  `Hy4Dialect.feed()` turns
either `:6124c78e` or `:opensource` into that canonical form as the text arrives (a tag split across deltas is held back until it is complete; a value is passed on as it comes,
so a long file write still streams), and nothing else changes: the parser, the three HTTP frontends and the tool-call recovery see the form they were written for.
"""
from __future__ import annotations

import re

HYTK = ":opensource"
HYTK_GGUF = ":6124c78e"
HYTK_SUFFIXES = (HYTK, HYTK_GGUF)

# Official Hy4.1-Flash model-card & generation_config.json defaults (never prepend extra BOS — it corrupts Engram n-gram hashes)
SAMPLING_DEFAULTS = {"temperature": 0.9, "top_p": 1.0, "top_k": -1}
ADD_BOS_TOKEN = False
DEFAULT_REASONING_EFFORT = "high"

# Backward-compatible `:opensource` constants
THINK, THINK_END = f"<think{HYTK}>", f"</think{HYTK}>"
CALLS, CALLS_END = f"<tool_calls{HYTK}>", f"</tool_calls{HYTK}>"
CALL, CALL_END = f"<tool_call{HYTK}>", f"</tool_call{HYTK}>"
KEY, KEY_END = f"<arg_key{HYTK}>", f"</arg_key{HYTK}>"
VAL, VAL_END = f"<arg_value{HYTK}>", f"</arg_value{HYTK}>"

# All 24 verified Hy4.1-Flash control & special tokens (`120000..120124`):
# token_id -> (gguf_string, hf_string, canonical_role)
CONTROL_TOKENS: dict[int, tuple[str, str, str]] = {
    120000: ("<｜hy_start:6124c78e｜>", "<｜hy_start:opensource｜>", "hy_start"),
    120001: ("<｜hy_middle:6124c78e｜>", "<｜hy_middle:opensource｜>", "hy_middle"),
    120002: ("<｜hy_pad:6124c78e｜>", "<｜hy_pad:opensource｜>", "hy_pad"),
    120003: ("<｜hy_fim▁hole｜>", "<｜hy_fim▁hole｜>", "hy_fim_hole"),
    120004: ("<｜hy_fim▁begin｜>", "<｜hy_fim▁begin｜>", "hy_fim_begin"),
    120005: ("<｜hy_fim▁end｜>", "<｜hy_fim▁end｜>", "hy_fim_end"),
    120008: ("<｜hy_EOT｜>", "<｜hy_EOT｜>", "hy_eot"),
    120009: ("<｜hy_place▁holder▁no▁120009｜>", "<｜hy_place▁holder▁no▁120009｜>", "dfly_mask"),
    120025: ("<｜hy_end:6124c78e｜>", "<｜hy_end:opensource｜>", "hy_end"),
    120029: ("<think:6124c78e>", "<think:opensource>", "think_open"),
    120030: ("</think:6124c78e>", "</think:opensource>", "think_close"),
    120033: ("<tool_call:6124c78e>", "<tool_call:opensource>", "tool_call_open"),
    120034: ("</tool_call:6124c78e>", "</tool_call:opensource>", "tool_call_close"),
    120035: ("<tool_calls:6124c78e>", "<tool_calls:opensource>", "tool_calls_open"),
    120036: ("</tool_calls:6124c78e>", "</tool_calls:opensource>", "tool_calls_close"),
    120037: ("<tool_response:6124c78e>", "<tool_response:opensource>", "tool_response_open"),
    120038: ("</tool_response:6124c78e>", "</tool_response:opensource>", "tool_response_close"),
    120039: ("<｜reasoning_mode:6124c78e｜>", "<｜reasoning_mode:opensource｜>", "reasoning_mode"),
    120040: ("<arg_key:6124c78e>", "<arg_key:opensource>", "arg_key_open"),
    120041: ("</arg_key:6124c78e>", "</arg_key:opensource>", "arg_key_close"),
    120042: ("<arg_value:6124c78e>", "<arg_value:opensource>", "arg_value_open"),
    120043: ("</arg_value:6124c78e>", "</arg_value:opensource>", "arg_value_close"),
    120118: ("<｜hy_image▁start:6124c78e｜>", "<｜hy_image▁start:opensource｜>", "image_start"),
    120119: ("<｜hy_image▁end:6124c78e｜>", "<｜hy_image▁end:opensource｜>", "image_end"),
    120120: ("<｜hy_image▁pad:6124c78e｜>", "<｜hy_image▁pad:opensource｜>", "image_pad"),
    120121: ("<｜hy_image▁newline:6124c78e｜>", "<｜hy_image▁newline:opensource｜>", "image_newline"),
    120122: ("<｜hy_video▁start:6124c78e｜>", "<｜hy_video▁start:opensource｜>", "video_start"),
    120123: ("<｜hy_video▁end:6124c78e｜>", "<｜hy_video▁end:opensource｜>", "video_end"),
    120124: ("<｜hy_video▁pad:6124c78e｜>", "<｜hy_video▁pad:opensource｜>", "video_pad"),
}

CONTROL_TAG_TO_ID: dict[str, int] = {}
CONTROL_TAG_TO_ROLE: dict[str, str] = {}
for _tid, (_gguf_s, _hf_s, _role) in CONTROL_TOKENS.items():
    CONTROL_TAG_TO_ID[_gguf_s] = _tid
    CONTROL_TAG_TO_ID[_hf_s] = _tid
    CONTROL_TAG_TO_ROLE[_gguf_s] = _role
    CONTROL_TAG_TO_ROLE[_hf_s] = _role

THINK_TAGS = tuple(f"<think{s}>" for s in HYTK_SUFFIXES)
THINK_END_TAGS = tuple(f"</think{s}>" for s in HYTK_SUFFIXES)
CALLS_TAGS = tuple(f"<tool_calls{s}>" for s in HYTK_SUFFIXES)
CALLS_END_TAGS = tuple(f"</tool_calls{s}>" for s in HYTK_SUFFIXES)
CALL_TAGS = tuple(f"<tool_call{s}>" for s in HYTK_SUFFIXES)
CALL_END_TAGS = tuple(f"</tool_call{s}>" for s in HYTK_SUFFIXES)
KEY_TAGS = tuple(f"<arg_key{s}>" for s in HYTK_SUFFIXES)
KEY_END_TAGS = tuple(f"</arg_key{s}>" for s in HYTK_SUFFIXES)
VAL_TAGS = tuple(f"<arg_value{s}>" for s in HYTK_SUFFIXES)
VAL_END_TAGS = tuple(f"</arg_value{s}>" for s in HYTK_SUFFIXES)
TURN_TAGS = (
    tuple(f"<｜hy_{p}{s}｜>" for s in HYTK_SUFFIXES for p in ("start", "middle", "pad", "end"))
    + tuple(f"<｜reasoning_mode{s}｜>" for s in HYTK_SUFFIXES)
    + tuple(f"<｜hy_image▁{p}{s}｜>" for s in HYTK_SUFFIXES for p in ("start", "end", "pad", "newline"))
    + tuple(f"<｜hy_video▁{p}{s}｜>" for s in HYTK_SUFFIXES for p in ("start", "end", "pad"))
    + tuple(f"<tool_response{s}>" for s in HYTK_SUFFIXES)
    + tuple(f"</tool_response{s}>" for s in HYTK_SUFFIXES)
    + (
        "<｜hy_EOT｜>",
        "<｜hy_fim▁hole｜>",
        "<｜hy_fim▁begin｜>",
        "<｜hy_fim▁end｜>",
        "<｜hy_place▁holder▁no▁120009｜>",
    )
)

#: the tags each state looks for (anything else is text; a `<` in a value is part of the value)
_TAGS = {
    "text": (*THINK_TAGS, *THINK_END_TAGS, *CALLS_TAGS, *CALLS_END_TAGS, *CALL_TAGS, *TURN_TAGS),
    "name": (*KEY_TAGS, *CALL_END_TAGS),
    "key": KEY_END_TAGS,
    "afterkey": VAL_TAGS,
    "value": VAL_END_TAGS,
    "args": (*KEY_TAGS, *CALL_END_TAGS),
}
_TAGS_NO_TOOLS_TEXT = (*THINK_TAGS, *THINK_END_TAGS, *TURN_TAGS)
_MAX_TAG = max(len(t) for ts in _TAGS.values() for t in ts)

_HYTK_VAR_RE = re.compile(r"""set\s+HYTK\s*=\s*(['"])(.*?)\1""")
_SUFFIX_NORM_RE = re.compile(r":(?:6124c78e|opensource)(?=[>｜])")
_EFFORT_ALLOWLIST_RE = re.compile(r"reasoning_effort\s+not\s+in\s*[\[\(]([^\]\)]+)[\]\)]")
_EFFORT_ORDER = ("no_think", "low", "medium", "high", "max")


def detect_allowed_efforts(template_source: str | None) -> tuple[str, ...]:
    """Return the canonical ordered tuple of `reasoning_effort` values accepted by a Hy4 template.
    Parses the template's `reasoning_effort not in [...]` allowlist rather than scanning bare substrings:
    - Official `tencent/Hy4.1-flash` / `ISTA-DASLab` / `Xylolabs`: `('no_think', 'high')`
    - `AngelSlim/Hy4.1-flash-GGUF`: `('no_think', 'low', 'high', 'max')`
    - Legacy Hy4.0: `('no_think', 'high', 'max')`"""
    if not template_source:
        return ("no_think", "high")
    m = _EFFORT_ALLOWLIST_RE.search(template_source)
    if m is not None:
        found = set(re.findall(r"""['"]([a-z_]+)['"]""", m.group(1)))
        ordered = tuple(e for e in _EFFORT_ORDER if e in found)
        if ordered:
            return ordered
    found = {"no_think", "high"}
    if "'low'" in template_source or '"low"' in template_source:
        found.add("low")
    if "'max'" in template_source or '"max"' in template_source:
        found.add("max")
    return tuple(e for e in _EFFORT_ORDER if e in found)


def detect_suffix(template_source: str | None) -> str:
    """Return the HYTK suffix from a Hy4 chat template (`:6124c78e` for GGUF, `:opensource` for HF base)."""
    if not template_source:
        return HYTK
    m = _HYTK_VAR_RE.search(template_source)
    if m is not None:
        return m.group(2)
    if HYTK_GGUF in template_source:
        return HYTK_GGUF
    return HYTK


def control_token_id(tag: str) -> int | None:
    """Return the canonical Hy4.1 control token ID (`120000..120124`) for either `:6124c78e` or `:opensource` tag text."""
    return CONTROL_TAG_TO_ID.get(tag)


def normalize_control_tag(tag: str, target_suffix: str = "") -> str:
    """Normalize a Hy4 control tag by replacing `:6124c78e` or `:opensource` with `target_suffix` (default: bare tag)."""
    return _SUFFIX_NORM_RE.sub(target_suffix, tag)


class Hy4Dialect:
    """Stateful: one per reply. Accepts both `:6124c78e` (GGUF) and `:opensource` (HF base) markers seamlessly."""

    def __init__(self, *, parse_tools: bool = True):
        self.state = "text"
        self.buf = ""
        self.name = ""
        self.acc = ""
        self.key = ""
        self.opened = False
        self.calls = 0
        self.parse_tools = parse_tools

    # ------------------------------------------------------------------ helpers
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
            tags = _TAGS_NO_TOOLS_TEXT if (self.state == "text" and not self.parse_tools) else _TAGS[self.state]
            i, tag, hold = self._split(tags)
            if tag is None:
                end = len(self.buf) if (hold < 0 or final) else hold
                chunk, self.buf = self.buf[:end], self.buf[end:]
                self._text(chunk, out)
                break
            chunk, self.buf = self.buf[:i], self.buf[i + len(tag):]
            self._text(chunk, out)
            self._tag(tag, out)
        if final:
            out.append(self._finish())
        return "".join(out)

    def _text(self, chunk: str, out: list) -> None:
        if not chunk:
            return
        if self.state in ("text", "value"):
            out.append(chunk)
        elif self.state in ("name", "key"):
            self.acc += chunk
        # "afterkey" / "args": the whitespace between the tags is dropped

    def _tag(self, tag: str, out: list) -> None:
        s = self.state
        if s == "text":
            if tag in THINK_TAGS:
                out.append("<think>")
            elif tag in THINK_END_TAGS:
                out.append("</think>")
            elif tag in CALL_TAGS:
                self.state, self.acc, self.name, self.opened = "name", "", "", False
            # tool_calls wrapper and echoed turn markers (<｜hy_start/middle/pad/end:...｜>) are dropped
        elif s == "name":
            self.name, self.acc = self.acc, ""
            out.append(self._open())
            if tag in KEY_TAGS:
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
            if tag in KEY_TAGS:
                self.state = "key"
            else:
                out.append("</function>\n</tool_call>")
                self.state = "text"

    def _finish(self) -> str:
        """The reply ended inside a call: say what was open, so the parser sees a cut call the way it would see a cut Qwen call."""
        tail = ""
        if self.state == "name":
            self.name, self.acc = self.acc, ""
            tail = self._open().rstrip("\n")
        elif self.state == "value":
            tail = ""            # the parser's own rules for a cut value apply to the text that was passed on
        self.state = "text"
        return tail


def force_text(force, suffix: str = HYTK):
    """forced_call's opening of the call the reply must make (Qwen's spelling) in Hy4's:
    `<tool_call>\\n<function=NAME>\\n` -> `<tool_calls{suffix}><tool_call{suffix}>NAME`.
    It is written into the prompt (and fed to the parser, which reads it through the translator)."""
    if not isinstance(force, str):
        return force
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    return f"<tool_calls{suffix}><tool_call{suffix}>" + (m.group(1) or "")


def translate(text: str) -> str:
    """The whole text at once (tests, the Monitor's views)."""
    return Hy4Dialect().feed(text, final=True)


# ---- reasoning effort (serve/frontend.py use_family): the template takes no_think | high | max ----
EFFORT = {
    "none": None, "off": None, "no_think": None, "disabled": None, "false": None,
    "minimal": "high", "min": "high", "low": "high", "medium": "high", "med": "high", "high": "high", "auto": "high", "default": "high",
    "xhigh": "max", "max": "max", "maximum": "max",
}


def normalize_effort(value, *, allow_max: bool = True, allow_low: bool = False) -> str:
    """Clamp any client reasoning_effort / thinking_mode into Hy4's valid template modes.
    Official Hy4.1-Flash templates may accept {'high', 'no_think'}, {'max', 'high', 'no_think'},
    or {'max', 'high', 'low', 'no_think'} (detected per template via allow_max / allow_low)."""
    if value is False:
        return "no_think"
    if value is True or value is None or value == "":
        return DEFAULT_REASONING_EFFORT
    key = str(value).strip().lower()
    if allow_low and key in ("low", "minimal", "min"):
        return "low"
    if key in EFFORT:
        mapped = EFFORT[key]
        if mapped is None:
            return "no_think"
        if mapped == "max" and not allow_max:
            return "high"
        return mapped
    return DEFAULT_REASONING_EFFORT


def preserved_thinking_default(tools=None, reasoning_effort: str = DEFAULT_REASONING_EFFORT) -> bool:
    """Official model-card contract: `preserved_thinking = bool(tools)` unless `reasoning_effort == 'no_think'`."""
    if normalize_effort(reasoning_effort) == "no_think":
        return False
    return bool(tools)


def template_kwargs(kwargs: dict, *, tools=None, allow_max: bool = True, allow_low: bool = False) -> dict:
    """The kwargs the Hy4 template reads, from the ones the frontends build (they say `enable_thinking: false` or `reasoning_effort: <level>`): thinking off is
    reasoning_effort=no_think; any external client effort (none, off, minimal, low, medium, xhigh, ...) is clamped before chat_template.jinja runs so
    strict Hy4 templates never raise."""
    out = dict(kwargs)
    if "thinking_mode" in out:
        tm = out.pop("thinking_mode")
        if out.get("reasoning_effort") in (None, ""):
            out["reasoning_effort"] = tm
    if out.get("enable_thinking") is False:
        out["reasoning_effort"] = "no_think"
    elif out.get("reasoning_effort") not in (None, ""):
        out["reasoning_effort"] = normalize_effort(out["reasoning_effort"], allow_max=allow_max, allow_low=allow_low)
    else:
        out.pop("reasoning_effort", None)
    if out.get("reasoning_effort") == "no_think":
        out["enable_thinking"] = False
    if "preserved_thinking" not in out:
        for _pk in ("preserve_reasoning", "preserve_thinking"):
            if _pk in out:
                out["preserved_thinking"] = bool(out[_pk])
                break
    if tools is not None and "preserved_thinking" not in out:
        out["preserved_thinking"] = preserved_thinking_default(tools, out.get("reasoning_effort") or DEFAULT_REASONING_EFFORT)
    return out
