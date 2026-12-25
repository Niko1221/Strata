"""Qwen4-35B-A3B's chat protocol, as serve needs it (the template is tests/data/qwen4/chat_template.jinja = tokenizer-compat/chat_template.jinja of the HF repo).

What differs from the Qwen3.8-Flash-Next template serve already knows (checked by tools/qwen4_tok_intake.py against the reference encoder and the owner's BF16
transcripts: every prompt token count equal, 8 turns up to 55,708 tokens):

  * Effort words are `xhigh`, `high`, `low`, `off` (default `high`).  The template writes `Reasoning effort is set to <word>.` as the whole system header and raises on
    anything else: `medium` and `max` are errors, and `enable_thinking=false` with a level other than `off` (or `enable_thinking=true` with `off`) is an error.
    Flash-Next's map sends `high` to `xhigh` and `medium` to `medium`: both are wrong here (`EFFORT` below is the Qwen4 map).
  * Thinking ON ends the generation prompt with `<think>` (no newline), OFF with `<think></think>`.  History turns are `<think>REASONING</think>CONTENT` with no newlines;
    with `reasoning_effort` off and no reasoning the turn is `<think></think>CONTENT`.
  * `preserve_thinking` (default true) keeps the reasoning of earlier turns; false keeps only the reasoning on and after the last user turn.
  * Tool calls are the Qwen3-coder XML serve's OutputParser already reads (`<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>`);
    a tool result is its own turn `<|im_start|>tool\\n...\\n<|im_end|>`, not a user turn with `<tool_response>`.
  * Stop ids: <|im_end|> 248046 and <|endoftext|> 248044.  Sampling defaults: thinking temperature 1.0 / top_p 0.95 / top_k 20; non-thinking 0.7 / 0.8 / 20 with presence penalty 1.5.
"""
from __future__ import annotations

import re

SIGNATURE = "Reasoning effort is set to"            # the system header every Qwen4 prompt starts with (template source)
EFFORTS = ("xhigh", "high", "low", "off")
EOS_IDS = (248046, 248044)                          # <|im_end|>, <|endoftext|>
THINK_ID, THINK_END_ID = 248068, 248069
TOOL_CALL_ID, TOOL_CALL_END_ID = 248058, 248059
SAMPLING_THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
SAMPLING_NON_THINKING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0}
#: what closes the thinking when its budget is spent (server.Service.wrap_up_text).  The template writes `<think>` + the reasoning (trimmed) +
#: `</think>` + the answer (trimmed), with no line break around the tag.  The Qwen form's wrap-up (`...answer.\n</think>\n\n`) leaves
#: the engine holding tokens that the next turn's history never renders, so that turn reads its whole prompt again.
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.</think>"

#: a client's word -> the template's `reasoning_effort` (None: thinking off)
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


# The app already writes effort_position=end. Moving the trained header needs a
# separate opt-in, and only pays for long prompts. The limit is in rendered characters.
TAIL_MIN_CHARS = 8192
_SYSTEM = "<|im_start|>system\n"
_END = "<|im_end|>\n"
_ASSISTANT = "<|im_start|>assistant\n<think>"
# Keep off in the trained position, including on pinned prefixes. Closing
# <think> alone is not equivalent to the model's explicit off instruction.
_LEVEL = re.compile(r"^<\|im_start\|>system\n(Reasoning effort is set to (?:xhigh|high|low)\.)(\n\n|<\|im_end\|>\n)")


def tail_effort(text: str, *, starts_with=None) -> str:
    """Move just the level, never the tools. A pinned head follows the full prompt's choice."""
    if starts_with is None and (len(text) < TAIL_MIN_CHARS or "<|vision_start|>" in text):
        return text
    head = _LEVEL.match(text)
    if not head:
        return text
    start = _SYSTEM if head[2] == "\n\n" else ""
    if starts_with is not None:
        # The head can itself be short even when the full prompt moved its level.
        return text if starts_with(head[0]) else start + text[head.end():]
    if len(text) - head.end() - len(_ASSISTANT) < TAIL_MIN_CHARS or not text.endswith(_ASSISTANT):
        return text
    return "".join((start, text[head.end():-len(_ASSISTANT)], _SYSTEM, head[1], _END, _ASSISTANT))


def is_qwen4_template(source: str) -> bool:
    """True for the Qwen4 template: the effort header and the Qwen3-coder tool-call form together."""
    return SIGNATURE in source and "<function={function-name}>" in source


def effort_kwargs(value) -> dict:
    """A client's reasoning effort -> the template kwargs.  Off is `enable_thinking=False` (the template maps it to `off`)."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use off, low, high or xhigh")
    level = EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def template_kwargs(kwargs: dict) -> dict:
    """Request kwargs (possibly raw `chat_template_kwargs`) made safe for the template: an unknown or conflicting pair would make it raise.
    `reasoning_effort: off` becomes `enable_thinking: False`; `enable_thinking: False` wins over a level; `medium` / `max` are mapped like a client word."""
    out = dict(kwargs or {})
    eff = out.get("reasoning_effort")
    if eff is not None:
        key = str(eff).strip().lower()
        level = EFFORT.get(key, "high")
        if level is None:
            out.pop("reasoning_effort")
            out["enable_thinking"] = False
        else:
            out["reasoning_effort"] = level
    if out.get("enable_thinking") is False:
        out.pop("reasoning_effort", None)
    elif out.get("enable_thinking") is True and out.get("reasoning_effort") == "off":
        out.pop("reasoning_effort")
    return out


def thinking_enabled(kwargs: dict) -> bool:
    """Does the rendered generation prompt end inside `<think>` (the parser then starts in reasoning)?  Off is `enable_thinking=False` or `reasoning_effort='off'`."""
    kw = kwargs or {}
    return kw.get("enable_thinking") is not False and str(kw.get("reasoning_effort")).lower() != "off"
