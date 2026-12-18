"""NemoChonk-Nano-95B-A7B's chat protocol, as serve needs it.

The template is the model's own (`tokenizer.chat_template` in the GGUF, mirrored at
tests/data/nemochonk/chat_template.jinja from AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF):

    <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]
    [INST]user[/INST]assistant</s>[INST]next[/INST]

What serve has to know about it:

  * The system turn goes inside [SYSTEM_PROMPT]...[/SYSTEM_PROMPT] and only as the first message; there is no
    tool role and no tools section (the template raises on any other role).
  * [MODEL_SETTINGS] carries `reasoning_effort`, one of `low`, `high`, `max`; anything else renders as `low`.
    There is no "thinking off": `off` / `none` map to `low`, the smallest the template knows.
  * Assistant turns are plain content followed by `</s>`; the template writes no reasoning markers, so the
    output parser starts in text, not in a ` thinking` block.
"""
from __future__ import annotations

SIGNATURE = "[MODEL_SETTINGS]"                      # the settings header every NemoChonk prompt carries
INST_OPEN, INST_CLOSE = "[INST]", "[/INST]"
SYSTEM_OPEN, SYSTEM_CLOSE = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
BOS_TOKEN, EOS_TOKEN = "<s>", "</s>"
EFFORTS = ("low", "high", "max")

#: a client's word -> the template's `reasoning_effort` (the template has no off: low is the floor)
EFFORT = {"none": "low", "off": "low", "minimal": "low", "disabled": "low", "false": "low",
          "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max", "maximum": "max"}


def is_nemochonk_template(source: str) -> bool:
    """True for NemoChonk's template: the settings header, the [INST] turns and the effort variable together."""
    return SIGNATURE in source and INST_OPEN in source and "reasoning_effort" in source


def effort_kwargs(value) -> dict:
    """A client's reasoning effort -> the template kwargs.  Unknown words are a ValueError (a 400, not a crash)."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"reasoning_effort": "low"}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use low, high or max")
    return {"reasoning_effort": EFFORT[key]}


def template_kwargs(kwargs: dict) -> dict:
    """Request kwargs made safe for the template: the effort is one of its three words (else `low`), and the
    bos / eos strings it renders are supplied."""
    out = dict(kwargs or {})
    out.setdefault("bos_token", BOS_TOKEN)
    out.setdefault("eos_token", EOS_TOKEN)
    effort = out.get("reasoning_effort")
    if effort is None:
        if out.get("enable_thinking") is False:
            out["reasoning_effort"] = "low"
    else:
        out["reasoning_effort"] = EFFORT.get(str(effort).strip().lower(), "low")
    return out
