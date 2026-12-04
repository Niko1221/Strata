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

#: a client's word -> the template's `reasoning_effort` (None: thinking off)
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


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


_FUNCTION = re.compile(r"(<function=[^>]*>)(.*?)(</function>)", re.S)
_PARAMETER = re.compile(r"<parameter=[^>]*>.*?</parameter>", re.S)


def _canonical_answer(text: str) -> str:
    """A reply's answer for comparing the engine's with a client's copy: no whitespace, and each call's parameters in one order (a client's JSON arguments may
    come back in another key order than the model wrote them)."""
    flat = "".join(str(text).split())
    return _FUNCTION.sub(lambda m: m.group(1) + _PARAMETER.sub("", m.group(2)) + "".join(sorted(_PARAMETER.findall(m.group(2)))) + m.group(3), flat)


def splice_resident(prompt: list, resident: list, *, im_start: int, im_end: int, think_end: int, assistant: list, decode) -> list:
    """The prompt with the engine's own tokens put back in the assistant turns a client sent back without their reasoning, so that it extends what the engine holds.

    strata-q4-lite keeps the KV caches and the GDN state of the last request (`resident`: its prompt and what it generated) and reuses them only when the next prompt EXTENDS them
    exactly: the recurrent state cannot be rewound.  Agent clients (DevMind, most OpenAI clients) do not send `reasoning_content` back, so the template renders the previous reply
    as `<think></think>CONTENT` while the engine holds `<think>REASONING</think>CONTENT`: the prompts part right after `<think>` and every turn read the whole conversation again.
    Where the new prompt leaves `resident` inside an assistant turn whose answer (the text after its `</think>`, whitespace aside) is the one the engine generated, that turn is
    taken from `resident` (the reasoning in it, as the template writes it for a client that sends it back: preserve_thinking).  The result is returned only when all of `resident`
    (but its last token, which the engine never fed) is a prefix of it; anything else (an edited reply, another system prompt, a different level) returns `prompt` unchanged."""
    if not resident or not prompt:
        return prompt
    i = j = run = 0                            # run: where the stretch the two share since the last turn put back starts (in `prompt`)
    spliced = False
    n_p, n_r, head = len(prompt), len(resident), len(assistant)

    def answer(body):
        k = len(body) - 1 - body[::-1].index(think_end) if think_end in body else -1
        return None if k < 0 else _canonical_answer(decode(body[k + 1:]))

    while True:
        while i < n_p and j < n_r and prompt[i] == resident[j]:
            i += 1
            j += 1
        if j >= n_r - 1:
            return resident[:j] + prompt[i:] if spliced else prompt
        if i >= n_p:
            return prompt
        s_p = i - 1                            # the turn the two part in: its start must be in the stretch they share
        while s_p >= run and prompt[s_p] != im_start:
            s_p -= 1
        if s_p < run:
            return prompt
        s_r = j - (i - s_p)
        if prompt[s_p + 1:s_p + 1 + head] != list(assistant) or resident[s_r + 1:s_r + 1 + head] != list(assistant):
            return prompt
        try:
            e_p = prompt.index(im_end, i)
        except ValueError:                     # a reply the client prefills: nothing to put back
            return prompt
        e_r = resident.index(im_end, j) if im_end in resident[j:] else n_r
        mine, theirs = answer(resident[s_r:e_r]), answer(prompt[s_p:e_p])
        if mine is None or mine != theirs:
            return prompt
        if e_r == n_r:                         # the engine's reply ended without <|im_end|> (stopped, cut): it is all a prefix, the prompt's end of turn follows
            return resident + prompt[e_p:]
        i, j, run, spliced = e_p + 1, e_r + 1, e_p + 1, True


def thinking_enabled(kwargs: dict) -> bool:
    """Does the rendered generation prompt end inside `<think>` (the parser then starts in reasoning)?  Off is `enable_thinking=False` or `reasoning_effort='off'`."""
    kw = kwargs or {}
    return kw.get("enable_thinking") is not False and str(kw.get("reasoning_effort")).lower() != "off"
