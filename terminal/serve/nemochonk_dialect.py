"""Mistral 5 NemoChonk (Tekken v15) dialect translator for serve's OutputParser.

Translates Mistral v15 output tags into the `<think>` / `<tool_call>` stream
that `serve.frontend.OutputParser` expects:
- `[THINK]` -> `<think>`
- `[/THINK]` -> `</think>`
- `[CALLS]NAME[ARGS]{...}` -> `<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>`
"""

from __future__ import annotations

import json

THINK_OPEN, THINK_CLOSE = "[THINK]", "[/THINK]"
TOOL_CALLS_TAG, CALLS_TAG, ARGS_TAG = "[TOOL_CALLS]", "[CALLS]", "[ARGS]"
_TAGS = (THINK_OPEN, THINK_CLOSE, TOOL_CALLS_TAG, CALLS_TAG)
_MAX_TAG = max(len(t) for t in _TAGS)


def render_v15_prompt(
    messages: list[dict],
    tools: list[dict] | None = None,
    reasoning_effort: str = "low",
) -> str:
    """Render OpenAI-style messages into Mistral v15 chat format."""
    parts: list[str] = ["<s>"]
    if reasoning_effort and reasoning_effort != "none":
        parts.append(f"[MODEL_SETTINGS]{{\"reasoning_effort\": \"{reasoning_effort}\"}}[/MODEL_SETTINGS]")

    sys_chunks: list[str] = []
    if tools:
        sys_chunks.append("[AVAILABLE_TOOLS]" + json.dumps(tools, ensure_ascii=False) + "[/AVAILABLE_TOOLS]")
    for m in messages:
        if m.get("role") == "system" and m.get("content"):
            sys_chunks.append(str(m["content"]))
    if sys_chunks:
        parts.append("[SYSTEM_PROMPT]" + "\n\n".join(sys_chunks) + "[/SYSTEM_PROMPT]")

    for m in messages:
        role = m.get("role", "")
        content = m.get("content") or ""
        if role == "user":
            parts.append(f"[INST]{content}[/INST]")
        elif role == "assistant":
            rc = m.get("reasoning_content") or ""
            if rc:
                parts.append(f"[THINK]{rc}[/THINK]")
            if content:
                parts.append(str(content))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or tc
                name = fn.get("name", "")
                args = fn.get("arguments", {})
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                parts.append(f"[TOOL_CALLS]{name}[ARGS]{args}")
            parts.append("</s>")
        elif role == "tool":
            parts.append(f"[TOOL_RESULTS]{content}[/TOOL_RESULTS]")
    return "".join(parts)


class NemochonkDialect:
    """Stateful streaming translator for Mistral v15 `[THINK]` and `[CALLS]`."""

    def __init__(self):
        self.buf = ""
        self.in_call = False
        self.call_name = ""
        self.in_args = False

    def _hold_start(self, tags: tuple[str, ...]) -> int:
        start = max(0, len(self.buf) - max(len(t) for t in tags) + 1)
        j = self.buf.find("[", start)
        while j >= 0:
            tail = self.buf[j:]
            if any(t.startswith(tail) for t in tags):
                return j
            j = self.buf.find("[", j + 1)
        return -1

    def _emit_tool_json(self, name: str, raw_json: str, out: list[str]) -> None:
        out.append(f"<tool_call>\n<function={name.strip()}>\n")
        try:
            obj = json.loads(raw_json)
            if isinstance(obj, dict):
                for k, v in obj.items():
                    vs = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                    out.append(f"<parameter={k}>\n{vs}\n</parameter>\n")
        except Exception:
            if raw_json.strip():
                out.append(f"<parameter=raw>\n{raw_json}\n</parameter>\n")
        out.append("</function>\n</tool_call>")

    def _try_consume_json(self, s: str) -> int:
        """Return end index of complete JSON object in `s` (starting with `{`), or -1."""
        i = 0
        while i < len(s) and s[i].isspace():
            i += 1
        if i >= len(s) or s[i] != "{":
            return -1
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
                elif c == "\"":
                    in_str = False
            else:
                if c == "\"":
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        return k + 1
        return -1

    def feed(self, text: str = "", final: bool = False) -> str:
        self.buf += text
        out: list[str] = []
        while self.buf:
            if not self.in_call:
                best, which = -1, None
                for t in _TAGS:
                    i = self.buf.find(t)
                    if i >= 0 and (best < 0 or i < best):
                        best, which = i, t
                if which is None:
                    hold = -1 if final else self._hold_start(_TAGS)
                    end = len(self.buf) if hold < 0 else hold
                    if end > 0:
                        out.append(self.buf[:end])
                        self.buf = self.buf[end:]
                    break
                if best > 0:
                    out.append(self.buf[:best])
                self.buf = self.buf[best + len(which):]
                if which == THINK_OPEN:
                    out.append("<think>")
                elif which == THINK_CLOSE:
                    out.append("</think>")
                elif which in (TOOL_CALLS_TAG, CALLS_TAG):
                    self.in_call = True
                    self.in_args = False
                    self.call_name = ""
            elif not self.in_args:
                i = self.buf.find(ARGS_TAG)
                if i < 0:
                    if final:
                        self._emit_tool_json(self.call_name + self.buf, "{}", out)
                        self.buf = ""
                        self.in_call = False
                    else:
                        hold = self._hold_start((ARGS_TAG,))
                        end = len(self.buf) if hold < 0 else hold
                        self.call_name += self.buf[:end]
                        self.buf = self.buf[end:]
                    break
                self.call_name += self.buf[:i]
                self.buf = self.buf[i + len(ARGS_TAG):]
                self.in_args = True
            else:
                end = self._try_consume_json(self.buf)
                if end < 0:
                    if final:
                        self._emit_tool_json(self.call_name, self.buf, out)
                        self.buf = ""
                        self.in_call = False
                        self.in_args = False
                    break
                self._emit_tool_json(self.call_name, self.buf[:end], out)
                self.buf = self.buf[end:]
                self.in_call = False
                self.in_args = False
                self.call_name = ""
        return "".join(out)
