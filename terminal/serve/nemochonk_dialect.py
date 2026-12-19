"""Mistral 5 NemoChonk (Tekken v15) dialect translator for serve's OutputParser.

Translates Mistral v15 output tags into typed `("reasoning" | "content", text)` channels
(via `feed_channels()`) and into `<think>` / `<tool_call>` text (via `feed()`):
- `[THINK]...[/THINK]` -> reasoning channel (inside `[THINK]`, `[TOOL_CALLS]` / `[CALLS]` stay
  literal reasoning text and never swallow `[/THINK]`)
- `[TOOL_CALLS]NAME[ARGS]{...}` (and legacy `[CALLS]NAME[ARGS]{...}`) ->
  `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`
"""

from __future__ import annotations

import json

THINK_OPEN, THINK_CLOSE = "[THINK]", "[/THINK]"
REASONING_CLOSE = f"\n{THINK_CLOSE}"
REASONING_WRAP_UP = f"\n\nI have thought about this long enough; time to give my answer.\n{THINK_CLOSE}"
TOOL_CALLS_TAG, CALLS_TAG, ARGS_TAG = "[TOOL_CALLS]", "[CALLS]", "[ARGS]"
_TAGS = (THINK_OPEN, THINK_CLOSE, TOOL_CALLS_TAG, CALLS_TAG)
_NAME_TAGS = (ARGS_TAG, TOOL_CALLS_TAG, CALLS_TAG, THINK_OPEN, THINK_CLOSE)
_CALL_ABORT_TAGS = (TOOL_CALLS_TAG, CALLS_TAG, THINK_OPEN, THINK_CLOSE)
_MAX_TAG = max(len(t) for t in _TAGS)
_MAX_CALL_NAME_CHARS = 256
_MAX_BAD_JSON_CHARS = 256
_MAX_ARGS_WS_CHARS = 64
_MAX_ARGS_CHARS = 512 * 1024

EFFORT = {
    "none": None,
    "off": None,
    "minimal": None,
    "disabled": None,
    "false": None,
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
    "maximum": "max",
}


def to_nemochonk_force(force: str | None) -> str | None:
    """Translate `forced_call()`'s Qwen XML opening into Mistral v15 `[TOOL_CALLS]` syntax.

    Named tool (`<tool_call>\\n<function=NAME>\\n`) -> `[TOOL_CALLS]NAME[ARGS]`.
    Required any tool (`<tool_call>\\n`) -> `[TOOL_CALLS]`.
    """
    if not force:
        return force
    marker = "<function="
    at = force.find(marker)
    if at >= 0:
        end = force.find(">", at + len(marker))
        name = (force[at + len(marker):end] if end >= 0 else force[at + len(marker):]).strip()
        if name:
            return f"{TOOL_CALLS_TAG}{name}{ARGS_TAG}"
    return TOOL_CALLS_TAG


def _append_content(content, parts: list[str], had_text: bool) -> bool:
    """Append string or multimodal content parts to `parts` and return updated `had_text` state.

    Matches `mistralai-NemoChonk.jinja`'s `content(message, state)` macro: consecutive text blocks
    across merged turns are separated by `\\n\\n`, while an `[IMG]` placeholder resets `had_text`
    to `False` so `A[IMG]` followed by `B` renders `A[IMG]B` rather than `A[IMG]\\n\\nB`.
    """
    sep = "\n\n" if had_text else ""
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind == "image":
                parts.append("[IMG]")
                sep = ""
                had_text = False
            elif kind == "text" or "text" in item:
                txt = str(item.get("text") or "")
                if txt:
                    parts.append(sep + txt)
                    sep = ""
                    had_text = True
        return had_text
    txt = str(content or "")
    if txt:
        parts.append(sep + txt)
        had_text = True
    return had_text


def _render_content(content) -> str:
    """Render string or multimodal content parts (text + `[IMG]` image placeholders in order)."""
    out: list[str] = []
    _append_content(content, out, False)
    return "".join(out)


def _v15_tool(tool: dict) -> dict:
    """Normalize an OpenAI or unwrapped Strata tool dict to Mistral v15's canonical shape.

    `frontend.openai_to_messages()` and `responses.request_tools()` unwrap OpenAI tools into bare
    function dicts for Qwen Jinja templates. Mistral v15 (`mistral-common` `InstructTokenizerV15`,
    `instruct.py:552-553`, and `mistralai-NemoChonk.jinja`) expects `{"type": "function",
    "function": {"name", "description", "parameters"}}` with `strict` and any extra keys dropped.
    """
    if not isinstance(tool, dict):
        return tool
    fn = tool["function"] if isinstance(tool.get("function"), dict) else tool
    return {
        "type": "function",
        "function": {
            "name": fn.get("name", ""),
            "description": fn.get("description") or "",
            "parameters": fn.get("parameters") if fn.get("parameters") is not None else {},
        },
    }


def render_v15_prompt(
    messages: list[dict],
    tools: list[dict] | None = None,
    reasoning_effort: str = "low",
    json_schema: dict | None = None,
    *,
    add_generation_prompt: bool = True,
) -> str:
    """Render OpenAI-style messages into Mistral v15 chat format.

    Matches `mistral-common` `InstructTokenizerV15` and `mistralai-NemoChonk.jinja`:
    `<s>`, `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]`,
    `[MODEL_SETTINGS]...[/MODEL_SETTINGS]`, merged consecutive `user`/`assistant` turns
    (`[INST]...[/INST]`, inline `[THINK]...[/THINK]`, assistant + `</s>`, `[TOOL_RESULTS]...[/TOOL_RESULTS]`),
    and trailing `[THINK][/THINK]` when `reasoning_effort == "none"` and the last turn is not `assistant`.
    """
    parts: list[str] = ["<s>"]

    sys_chunks: list[str] = []
    conv: list[tuple[str, dict]] = []
    for m in messages:
        role = m.get("role", "")
        if role in ("system", "developer"):
            txt = _render_content(m.get("content"))
            if txt:
                sys_chunks.append(txt)
        else:
            eff_role = "assistant" if role == "assistant" else ("tool" if role == "tool" else "user")
            conv.append((eff_role, m))
    if sys_chunks:
        parts.append("[SYSTEM_PROMPT]" + "\n\n".join(sys_chunks) + "[/SYSTEM_PROMPT]")
    if tools:
        v15_tools = [_v15_tool(t) for t in tools]
        parts.append("[AVAILABLE_TOOLS]" + json.dumps(v15_tools, ensure_ascii=False) + "[/AVAILABLE_TOOLS]")

    settings: dict = {}
    if json_schema is not None:
        settings["json_schema"] = json_schema
    if reasoning_effort and reasoning_effort != "none":
        eff = "max" if reasoning_effort == "xhigh" else ("high" if reasoning_effort == "medium" else reasoning_effort)
        settings["reasoning_effort"] = eff
    if settings:
        # Sort only top-level setting names (json_schema before reasoning_effort), preserving nested
        # JSON Schema property order per mistral-common InstructTokenizerV15._encode_settings.
        ordered = {k: settings[k] for k in sorted(settings)}
        parts.append("[MODEL_SETTINGS]" + json.dumps(ordered, ensure_ascii=False) + "[/MODEL_SETTINGS]")

    had_text = False
    pending_calls: list[dict] = []
    for i, (role, m) in enumerate(conv):
        first = (i == 0) or (conv[i - 1][0] != role)
        last = (i == len(conv) - 1) or (conv[i + 1][0] != role)
        if first:
            had_text = False
        if role == "assistant":
            rc = str(m.get("reasoning_content") or "")
            if rc:
                parts.append(f"[THINK]{rc}[/THINK]")
                had_text = False
            had_text = _append_content(m.get("content"), parts, had_text)
            if first:
                pending_calls = []
            pending_calls.extend(m.get("tool_calls") or [])
            if last:
                for tc in pending_calls:
                    fn = tc.get("function") or tc
                    name = fn.get("name", "")
                    args = fn.get("arguments", {})
                    if not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False)
                    parts.append(f"[TOOL_CALLS]{name}[ARGS]{args}")
                pending_calls = []
                parts.append("</s>")
        elif role == "tool":
            parts.append(f"[TOOL_RESULTS]{_render_content(m.get('content'))}[/TOOL_RESULTS]")
        else:
            if first:
                parts.append("[INST]")
            had_text = _append_content(m.get("content"), parts, had_text)
            if last:
                parts.append("[/INST]")

    if add_generation_prompt and reasoning_effort == "none" and conv and conv[-1][0] != "assistant":
        parts.append(f"{THINK_OPEN}{THINK_CLOSE}")
    return "".join(parts)


class NemochonkDialect:
    """Stateful streaming translator for Mistral v15 `[THINK]` and `[TOOL_CALLS]` / `[CALLS]`."""

    def __init__(self, *, max_args_chars: int = _MAX_ARGS_CHARS):
        self.buf = ""
        self.in_think = False
        self.in_call = False
        self.call_name = ""
        self.in_args = False
        self._call_tag = ""
        self._emitted_think = False
        self.max_args_chars = max_args_chars
        self.parsed_calls: list[dict] = []

    def _hold_start(self, tags: tuple[str, ...]) -> int:
        start = max(0, len(self.buf) - max(len(t) for t in tags) + 1)
        j = self.buf.find("[", start)
        while j >= 0:
            tail = self.buf[j:]
            if any(t.startswith(tail) for t in tags):
                return j
            j = self.buf.find("[", j + 1)
        return -1

    def _format_tool_json(self, name: str, raw_json: str) -> str:
        parts: list[str] = [f"<tool_call>\n<function={name.strip()}>\n"]
        try:
            obj = json.loads(raw_json)
            if isinstance(obj, dict):
                self.parsed_calls.append(obj)
                for k, v in obj.items():
                    vs = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                    parts.append(f"<parameter={k}>\n{vs}\n</parameter>\n")
            else:
                self.parsed_calls.append(None)
        except Exception:
            self.parsed_calls.append(None)
            if raw_json.strip():
                parts.append(f"<parameter=raw>\n{raw_json}\n</parameter>\n")
        parts.append("</function>\n</tool_call>")
        return "".join(parts)

    def _emit_tool_json(self, name: str, raw_json: str, out: list[str]) -> None:
        out.append(self._format_tool_json(name, raw_json))

    def _try_consume_json(self, s: str) -> int:
        """Inspect `s` after `[ARGS]`:
        - returns `end >= 2` when a complete JSON object `{...}` ends at `end` (or aborts cleanly
          at `end` right before a subsequent control tag outside a JSON string);
        - returns `0` to bail out immediately when non-JSON follows `[ARGS]` or an invalid/unclosed
          object hits its safety bound (so the stream never wedges until EOF);
        - returns `-1` when more bytes are still needed.
        """
        i = 0
        while i < len(s) and s[i].isspace():
            i += 1
        if i >= len(s):
            return 0 if len(s) > _MAX_ARGS_WS_CHARS else -1
        if s[i] != "{":
            return 0
        depth = 0
        in_str = False
        esc = False
        for k in range(i, len(s)):
            c = s[k]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == "[" and k > i:
                    if any(s.startswith(t, k) for t in _CALL_ABORT_TAGS):
                        return k
                if c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        return k + 1
        # Unclosed `{` so far: detect guaranteed-invalid object starts early (`{` not followed by `"` or `}`).
        j = i + 1
        while j < len(s) and s[j].isspace():
            j += 1
        if j < len(s) and s[j] not in ('"', "}"):
            if "\n" in s[j:] or len(s) > _MAX_BAD_JSON_CHARS:
                return 0
        if len(s) > self.max_args_chars:
            return 0
        return -1

    def _reset_call(self) -> None:
        self.in_call = False
        self.in_args = False
        self.call_name = ""
        self._call_tag = ""

    def feed_channels(self, text: str = "", final: bool = False) -> list[tuple[str, str]]:
        """Stream raw Mistral v15 output into typed `("reasoning" | "content", text)` chunks."""
        self.buf += text
        out: list[tuple[str, str]] = []
        while self.buf:
            if self.in_think:
                i = self.buf.find(THINK_CLOSE)
                if i < 0:
                    hold = -1 if final else self._hold_start((THINK_CLOSE,))
                    end = len(self.buf) if hold < 0 else hold
                    if end > 0:
                        out.append(("reasoning", self.buf[:end]))
                        self.buf = self.buf[end:]
                    break
                if i > 0:
                    out.append(("reasoning", self.buf[:i]))
                self.buf = self.buf[i + len(THINK_CLOSE):]
                self.in_think = False
            elif not self.in_call:
                best, which = -1, None
                for t in _TAGS:
                    i = self.buf.find(t)
                    if i >= 0 and (best < 0 or i < best):
                        best, which = i, t
                if which is None:
                    hold = -1 if final else self._hold_start(_TAGS)
                    end = len(self.buf) if hold < 0 else hold
                    if end > 0:
                        out.append(("content", self.buf[:end]))
                        self.buf = self.buf[end:]
                    break
                if best > 0:
                    out.append(("content", self.buf[:best]))
                self.buf = self.buf[best + len(which):]
                if which == THINK_OPEN:
                    self.in_think = True
                elif which == THINK_CLOSE:
                    # Stray [/THINK] outside a think block: drop cleanly.
                    pass
                elif which in (TOOL_CALLS_TAG, CALLS_TAG):
                    self.in_call = True
                    self.in_args = False
                    self.call_name = ""
                    self._call_tag = which
            elif not self.in_args:
                best, which = -1, None
                for t in _NAME_TAGS:
                    i = self.buf.find(t)
                    if i >= 0 and (best < 0 or i < best):
                        best, which = i, t
                if which is None:
                    if final:
                        name = (self.call_name + self.buf).strip()
                        if name:
                            out.append(("content", self._format_tool_json(name, "{}")))
                        self.buf = ""
                        self._reset_call()
                    else:
                        hold = self._hold_start(_NAME_TAGS)
                        end = len(self.buf) if hold < 0 else hold
                        self.call_name += self.buf[:end]
                        self.buf = self.buf[end:]
                        if len(self.call_name) > _MAX_CALL_NAME_CHARS:
                            out.append(("content", self._call_tag + self.call_name))
                            self._reset_call()
                            continue
                    break
                if which == ARGS_TAG:
                    self.call_name += self.buf[:best]
                    self.buf = self.buf[best + len(ARGS_TAG):]
                    self.in_args = True
                else:
                    # Another structural tag arrived before [ARGS]: close zero-arg call and reprocess tag.
                    name = (self.call_name + self.buf[:best]).strip()
                    if name:
                        out.append(("content", self._format_tool_json(name, "{}")))
                    self.buf = self.buf[best:]
                    self._reset_call()
            else:
                end = self._try_consume_json(self.buf)
                if end == 0:
                    # Non-JSON or malformed unclosed body after [ARGS]: close call with {} and keep stream moving.
                    if self.call_name.strip():
                        out.append(("content", self._format_tool_json(self.call_name, "{}")))
                    self._reset_call()
                    continue
                if end < 0:
                    if final:
                        raw = self.buf if self.buf.strip() else "{}"
                        if self.call_name.strip():
                            out.append(("content", self._format_tool_json(self.call_name, raw)))
                        self.buf = ""
                        self._reset_call()
                    break
                if self.call_name.strip():
                    out.append(("content", self._format_tool_json(self.call_name, self.buf[:end])))
                self.buf = self.buf[end:]
                self._reset_call()

        if final:
            if self.in_call:
                if self.in_args:
                    raw = self.buf if self.buf.strip() else "{}"
                    if self.call_name.strip():
                        out.append(("content", self._format_tool_json(self.call_name, raw)))
                else:
                    name = (self.call_name + self.buf).strip()
                    if name:
                        out.append(("content", self._format_tool_json(name, "{}")))
                self.buf = ""
                self._reset_call()
            elif self.buf:
                out.append(("reasoning" if self.in_think else "content", self.buf))
                self.buf = ""
            self.in_think = False
        return out

    def feed(self, text: str = "", final: bool = False) -> str:
        """Stream raw Mistral v15 output into `<think>...</think>` + text + `<tool_call>...</tool_call>`."""
        parts: list[str] = []
        for kind, chunk in self.feed_channels(text, final=final):
            if kind == "reasoning":
                if not self._emitted_think:
                    parts.append("<think>")
                    self._emitted_think = True
                parts.append(chunk)
            else:
                if self._emitted_think:
                    parts.append("</think>")
                    self._emitted_think = False
                parts.append(chunk)
        if (not self.in_think or final) and self._emitted_think:
            parts.append("</think>")
            self._emitted_think = False
        return "".join(parts)
