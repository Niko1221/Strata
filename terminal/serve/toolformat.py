"""Which tool-call spelling a chat template documents, read from the template's text.

No imports from the rest of the server: tools/qwen4_intake.py and serve/frontend.py share this one function, so the report
that says "this model writes XML calls" and the parser the server picks cannot disagree.

    xml   `<tool_call>` around `<function=NAME>` and `<parameter=NAME>` blocks (Qwen3.6, Qwen3.8-Flash-Next: every template Strata ships)
    json  `<tool_call>` around a JSON object `{"name": ..., "arguments": {...}}` (Qwen3, Hermes)
    dsml  DeepSeek-V4's `<｜DSML｜...>` blocks
    hy4   Tencent Hy4-Flash's `<tool_calls:opensource>` / `<arg_key:opensource>` tagged tokens (serve/hy4_dialect.py translates them to the xml form)
    ling32 inclusionAI Ling-3.2-Air's `<tool_call>NAME`, `<arg_key>K</arg_key>`, `<arg_value>V</arg_value>` plain-text tags (serve/ling32_dialect.py translates them to the xml form)
    nemochonk Mistral Tekken v15 (NemoChonk-Nano-95B-A7B): `[TOOL_CALLS]NAME[ARGS]{json}` control tokens (serve/nemochonk_dialect.py translates them to the xml form)
    muse  Muse Glimmer: `<atem:function_calls>` / `<atem:invoke name=...>` in the `to=NAME` channel (serve/muse_dialect.py translates them to the xml form)
    none  the template has no tool section
    other the template documents tools in a form this module does not know
"""
from __future__ import annotations

import re

_DSML = "｜DSML｜"          # the full-width bars DeepSeek's template writes
_HY4 = "<tool_calls{}>"          # Tencent Hy4-Flash: its template builds `<tool_calls:opensource>` from this and the suffix variable
_LING32 = ("<tool_call>{function-name}", "<arg_key>{arg-key-1}</arg_key>")     # Ling-3.2-Air: the template's own example of the call (the same spelling as GLM's)
_NEMOCHONK = ("[TOOL_CALLS]", "[ARGS]", "[MODEL_SETTINGS]")      # NemoChonk-Nano-95B-A7B (Mistral Tekken v15): `[TOOL_CALLS]NAME[ARGS]{json}`, the pack's own template
_INKLING2 = "<|content_invoke_tool_json|>"   # Thinking Machines Inkling-2-Mini: tool_declare<|content_xml|> + <|content_invoke_tool_json|>
_MUSE = "<atem:function_calls>"      # Muse Glimmer: Meta's ATEM spelling, `<atem:invoke name="F"><atem:parameter name="K">V</atem:parameter>`, in a channel sent to the tool's name
_XML_OPEN = re.compile(r"<function=[^>]*>")


def tool_format(source: str) -> str:
    """The tool-call form `source` (a chat template's Jinja text) tells the model to write."""
    if not isinstance(source, str) or not source:
        return "none"
    if _DSML in source:
        return "dsml"
    if _HY4 in source:
        return "hy4"
    if all(part in source for part in _LING32) and ":opensource" not in source:
        return "ling32"
    if all(part in source for part in _NEMOCHONK):
        return "nemochonk"
    if _INKLING2 in source or "tool_declare<|content_xml|>" in source:
        return "inkling2"
    if _MUSE in source:
        return "muse"
    has_call = "<tool_call>" in source
    if has_call and _XML_OPEN.search(source) and "<parameter=" in source:
        return "xml"
    if has_call and ("tools" in source) and ('"name"' in source or "'name'" in source or "| tojson" in source or "|tojson" in source):
        return "json"
    if "tools" not in source and not has_call:
        return "none"
    return "other"


def thinking_tags(source: str) -> dict:
    """The reasoning tags the template mentions: whether it writes `<think>` itself (into the generation prompt) and takes an
    `enable_thinking` switch."""
    src = source if isinstance(source, str) else ""
    return {"has_think_tags": "<think>" in src and "</think>" in src,
            "enable_thinking_switch": "enable_thinking" in src,
            "generation_prompt_opens_think": bool(re.search(r"add_generation_prompt.*?<think>", src, re.S))}
