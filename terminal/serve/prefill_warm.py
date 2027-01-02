"""STRATA_PREFILL_TYPING=1 (off by default): the web page sends the draft being typed, and the engine reads it ahead.

Idea from Strata-HotRod (commits d0aa072f6 and 7b392a7a5, MIT), which took it from Stream2LLM (MLSys 2026).  The switch is not
named STRATA_PREFILL_WARM: the engine already reads that name (the prompt path's warm-up).

TEXT LEAVES THE PAGE BEFORE "SEND" IS PRESSED, and the page says so while this is on.  A draft goes only to this server's
`POST /v1/prefill` (the body of a chat completion), under the same API key and origin rules as a chat; it is not kept in the
API request monitor.  The server then:

  1. renders the draft and a probe-extended draft (the last user message plus PROBE) and keeps the tokens they share, minus
     one (a recurrent state cannot rewind, and the tokenizer may merge across the boundary): the STABLE prefix.  A stable
     prefix under STRATA_PREFILL_TYPING_MIN tokens (default 512) is not read.
  2. runs it as a max_tokens 1 request with `strata_prefix: {"tokens": N}`: the engine reads it and keeps the checkpoint there
     (needs --prompt-cache 3 or more), so the request that follows reads only what lies past it.  The answer is not used.
  3. a newer draft, or a real request, cancels a draft read that is still queued (one that has begun reading ends, one token
     past the prompt).

The answers are unchanged: the engine reads the same tokens, only earlier.  The gain is time to the first token of a long
message typed or pasted in the web page; nothing for API and agent clients, none for decode.
"""
from __future__ import annotations

import copy
import threading

PROBE = " · and then"       # appended to the last user message to find where the draft's tokens stop being stable
DEFAULT_MIN_TOKENS = 512

ON = False                          # set once at start-up by configure()
MIN_TOKENS = DEFAULT_MIN_TOKENS


def configure(env, say=print) -> bool:
    global ON, MIN_TOKENS
    value = (env.get("STRATA_PREFILL_TYPING") or "").strip()
    ON = value == "1"
    try:
        n = int((env.get("STRATA_PREFILL_TYPING_MIN") or "").strip())
    except ValueError:
        n = 0
    MIN_TOKENS = n if n > 0 else DEFAULT_MIN_TOKENS
    if ON:
        say(f"[strata] STRATA_PREFILL_TYPING={value}: on: the web page sends the text being typed to /v1/prefill BEFORE Send "
            f"is pressed, and it is read ahead when at least {MIN_TOKENS} tokens of it are stable")
    return ON


def common_prefix(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def stable_prefix(draft_ids, probe_ids) -> int:
    """Tokens the draft and its probe-extended twin share, minus one (0 when nothing is left)."""
    return max(0, common_prefix(draft_ids, probe_ids) - 1)


def probe_messages(messages):
    """`messages` (template messages) with PROBE added to the end of the last one's text, or None when it is not a user turn of
    plain text."""
    if not messages or messages[-1].get("role") != "user":
        return None
    content = messages[-1].get("content")
    out = list(messages[:-1]) + [copy.deepcopy(messages[-1])]
    if isinstance(content, str):
        out[-1]["content"] = content + PROBE
        return out
    if isinstance(content, list) and content and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        out[-1]["content"][-1]["text"] = str(content[-1].get("text", "")) + PROBE
        return out
    return None


class Plan:
    """What to do with a draft: `skip` is the reason it is not read (or None), `tokens` the stable prefix."""

    def __init__(self, skip=None, tokens=0, prompt_tokens=0):
        self.skip, self.tokens, self.prompt_tokens = skip, tokens, prompt_tokens

    def body(self) -> dict:
        """The answer for a draft that is not read."""
        return {"object": "prefill", "warmed": False, "reason": self.skip, "prompt_tokens": self.prompt_tokens}


def plan(messages, tools, kwargs, encode) -> Plan:
    """`encode(messages, tools, kwargs) -> ids` renders and tokenizes like a real request (Service.encode_prompt, store=False)."""
    probe = probe_messages(messages)
    if probe is None:
        return Plan("the last message is not a plain-text user turn")
    draft_ids = encode(messages, tools, kwargs)
    n = stable_prefix(draft_ids, encode(probe, tools, kwargs))
    if n < MIN_TOKENS:
        return Plan(f"the stable prefix is {n} tokens, under the {MIN_TOKENS} that are worth reading ahead", n, len(draft_ids))
    if n >= len(draft_ids) - 1:                     # the same bound Service.resolve_prefix applies
        return Plan("no usable prefix", n, len(draft_ids))
    return Plan(None, n, len(draft_ids))


def apply(req: dict, p: Plan) -> dict:
    """The request that reads the draft: one token, not streamed, the stable prefix pinned."""
    out = {k: v for k, v in req.items() if k not in ("max_completion_tokens", "stream_options")}
    out.update(max_tokens=1, stream=False, strata_prefix={"tokens": p.tokens})
    return out


class Gate:
    """Which draft reads are still queued, so a newer draft or a real request can cancel them.  `probe(cancel)` says whether
    the one owning that cancel event has not begun reading (the server answers it from its request table)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._queued = []                           # cancel events of the draft reads that may still be queued, oldest first
        self.probe = lambda cancel: True
        self.stats = {"warms": 0, "cancelled_by_warm": 0, "cancelled_by_real": 0}

    def _cancel_queued(self, why: str) -> None:
        keep = []
        for c in self._queued:
            if c.is_set():
                continue
            if self.probe(c):
                c.set()
                self.stats[why] += 1
            else:
                keep.append(c)                      # reading already: left to end
        self._queued = keep

    def begin(self, cancel: threading.Event) -> None:
        with self._lock:
            self._cancel_queued("cancelled_by_warm")
            self._queued.append(cancel)
            self.stats["warms"] += 1

    def end(self, cancel: threading.Event) -> None:
        with self._lock:
            self._queued = [c for c in self._queued if c is not cancel]

    def note_real(self) -> None:
        with self._lock:
            self._cancel_queued("cancelled_by_real")


GATE = Gate()
