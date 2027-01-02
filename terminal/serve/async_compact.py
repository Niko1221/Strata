"""STRATA_ASYNC_COMPACT=N (off by default; LOSSY): the summary a client asks for when its context is full is written ahead, in
the idle time after an answer.

The idea is Slipstream's (compaction beside the agent instead of on the request's clock); with one card, "beside" is the time
between two requests.

  * The client's compaction instruction is learned from the first compaction request it sends: a last user message that matches
    STRATA_ASYNC_COMPACT_MARK (a regular expression; the default knows the wording of opencode and of Claude Code).
  * When a later turn ends with a plain answer (no tool call) on a prompt of at least N tokens, a background run reads the
    conversation, that answer and the instruction, and writes the summary (greedy, with the tools the compaction request had).
    Any request that arrives meanwhile cancels it.
  * A compaction request for exactly that conversation (same roles, texts and tool calls; reasoning is not compared) with the
    same instruction is answered with the stored summary: no prompt read, no decode.  Anything else is generated as usual.

Lossy: the stored summary was decoded greedily, without the compaction request's own sampling.  The background run costs engine
time and may move the live conversation into the conversation cache.  At most STRATA_ASYNC_COMPACT_KEEP (4) summaries are kept.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import threading

from serve.frontend import Event

DEFAULT_MARK = (r"provide a detailed prompt for continuing our conversation|create a detailed summary of the "
                r"conversation|summari[sz]e (?:this|the|our) (?:entire )?conversation|compact(?:ion)? (?:the )?"
                r"(?:conversation|context)")

TOKENS = 0                      # set once at start-up by configure(); 0: off
MARK = re.compile(DEFAULT_MARK, re.I)
KEEP = 4

_lock = threading.Lock()
_local = threading.local()      # .request: this thread's (ids, messages); .background: this thread writes a summary
cache: "collections.OrderedDict[str, str]" = collections.OrderedDict()
state = {"instruction": None, "tools": None, "job": None}
stats = {"written": 0, "served": 0, "cancelled": 0}


def _count(env, name: str, default: int) -> int:
    try:
        return max(0, int((env.get(name) or "").strip() or default))
    except ValueError:
        return default


def configure(env, say=print) -> bool:
    global TOKENS, MARK, KEEP
    TOKENS = _count(env, "STRATA_ASYNC_COMPACT", 0)
    KEEP = max(1, _count(env, "STRATA_ASYNC_COMPACT_KEEP", 4))
    MARK = re.compile(DEFAULT_MARK, re.I)
    own = (env.get("STRATA_ASYNC_COMPACT_MARK") or "").strip()
    if own and TOKENS:
        try:
            MARK = re.compile(own, re.I)
        except re.error:
            say("[strata] STRATA_ASYNC_COMPACT_MARK is not a regular expression; the default is used")
    with _lock:
        cache.clear()
    state.update(instruction=None, tools=None, job=None)
    if TOKENS:
        say(f"[strata] STRATA_ASYNC_COMPACT={TOKENS}: on, LOSSY: after an answer on a prompt of {TOKENS} tokens or more the "
            "client's compaction summary is written ahead and served when that compaction is asked for")
    return TOKENS > 0


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or (p.get("source") if p.get("type") == "image" else "") or "")
                         for p in content if isinstance(p, dict))
    return ""


def conversation_key(messages) -> str:
    """The conversation as the client resends it: role, text, pictures, tool calls; no reasoning, white space folded."""
    rows = []
    for m in messages:
        calls = [[(c.get("function") or c).get("name"), (c.get("function") or c).get("arguments")]
                 for c in (m.get("tool_calls") or []) if isinstance(c, dict)]
        rows.append([m.get("role"), " ".join(_text(m.get("content")).split()), calls])
    text = json.dumps(rows, ensure_ascii=False, default=str)
    return hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=16).hexdigest()


def instruction_of(messages) -> str | None:
    """The instruction, when the last message is a user turn that asks for a compaction summary."""
    if not messages or messages[-1].get("role") != "user":
        return None
    text = _text(messages[-1].get("content"))
    return text if text and MARK.search(text) else None


def note(messages, tools, kwargs, ids) -> None:
    """Service.prepare: remember what this thread's prompt was made of; learn the client's instruction."""
    if getattr(_local, "background", False):
        return
    messages = list(messages)
    _local.request = (ids, messages, dict(kwargs or {}))
    if instruction_of(messages) is not None:
        state["instruction"], state["tools"] = instruction_of(messages), tools


def _noted(ids):
    r = getattr(_local, "request", None)
    return r if r is not None and r[0] is ids else None          # (the same list object: the prompt that was noted)


def take(svc, ids, max_new):
    """Service.run: the events of a stored summary for this prompt, or None."""
    r = _noted(ids)
    instruction = instruction_of(r[1]) if r else None
    if instruction is None:
        return None
    with _lock:
        text = cache.get(conversation_key(r[1][:-1]) + "\x00" + instruction)
    if text is None:
        return None
    n = len(svc.tok.encode(text))
    if max_new and max_new > 0 and n > max_new:                  # longer than this request may be answered with
        return None
    stats["served"] += 1
    print(f"[strata] STRATA_ASYNC_COMPACT: the summary written ahead is served ({n} tokens)", flush=True)
    return iter((("event", Event("content", text)),
                 ("done", {"finish": "stop", "completion_tokens": n, "reused": len(ids), "timings": None,
                           "reasoning_tokens": 0, "reasoning_recoveries": 0, "prompt_tokens": len(ids)})))


def on_request() -> None:
    """A request arrived: a summary being written gives way."""
    job = state["job"]
    if job is not None and not job.is_set():
        job.set()


def turn_end(svc, ids, content: str, calls, finish) -> None:
    """Service.run: a turn of the client ended.  Starts the background run when the rules above say so."""
    r = _noted(ids)
    instruction, tools = state["instruction"], state["tools"]
    if (getattr(_local, "background", False) or r is None or instruction is None or calls or finish != "stop"
            or len(ids) < TOKENS or instruction_of(r[1]) is not None):
        return
    conversation = r[1] + [{"role": "assistant", "content": content}]
    key = conversation_key(conversation) + "\x00" + instruction
    with _lock:
        if key in cache:
            return
    on_request()                                                  # one at a time: an older one gives way
    cancel = state["job"] = threading.Event()
    threading.Thread(target=_write, daemon=True, name="strata-async-compact",
                     args=(svc, key, conversation + [{"role": "user", "content": instruction}], tools, r[2], cancel)).start()


def _write(svc, key, messages, tools, kwargs, cancel) -> None:
    _local.background = True
    try:
        if cancel.is_set():
            return
        ids, thinking, max_new = svc.prepare(messages, tools, kwargs, cancel=cancel)
        out, finish, called = [], None, False
        for kind, x in svc.run(ids, thinking, tools, max_new, {"temperature": 0.0}, cancel):
            if kind == "event" and x.kind == "content":
                out.append(x.text or "")
            elif kind == "event" and x.kind == "tool_call":
                called = True
            elif kind == "done":
                finish = x.get("finish")
        text = "".join(out)
        if cancel.is_set() or finish != "stop" or called or not text.strip():
            stats["cancelled"] += 1
            return
        with _lock:
            cache[key] = text
            while len(cache) > KEEP:
                cache.popitem(last=False)
        stats["written"] += 1
        print(f"[strata] STRATA_ASYNC_COMPACT: a summary is ready ({len(ids)}-token prompt)", flush=True)
    except Exception as e:                  # noqa: BLE001 - background work must never take the server down
        stats["cancelled"] += 1
        if not cancel.is_set():
            print(f"[strata] STRATA_ASYNC_COMPACT: not written ({type(e).__name__}: {e})", flush=True)
