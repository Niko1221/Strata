"""serve/tool_turns.py - give a merged tool turn back the steps it was written in (STRATA_TOOL_TURN_RESTORE=1, off by default).

A tool session runs as: reply 1 (call A), result A, reply 2 (call B), result B, ...  Some clients send it back later as ONE
assistant message with the calls A, B, ... and then their results.  That prompt leaves the conversation cache at the first
reply, although nothing in it is new.

The server remembers of each reply with calls which conversation it followed (the digest of every message before it, the
results included) and what it was, as digests and sizes.  A merged turn is replayed against that: starting from the history
before it, each step must be a reply this server wrote after exactly that history.  Only when all its calls, text and
thinking are used up that way, and in one way only, does the turn become those steps.  Anything else is rendered as sent:
a parallel answer, a changed call, text or earlier result, results that do not pair with the calls by id, a restart.

The table holds no message text.  Every character of the prompt comes from the request itself."""
from __future__ import annotations

import collections
import hashlib
import os
import threading
from typing import NamedTuple

PAIRED = "_paired"      # on an assistant message: its calls and the results after it pair one to one by id
_FIELDS = {"role", "content", "tool_calls", "reasoning_content"}        # a turn with any other field is left alone


_ON: bool | None = None                 # set by configure(); None: the process's own environment decides


def enabled() -> bool:
    return os.environ.get("STRATA_TOOL_TURN_RESTORE") == "1" if _ON is None else _ON


def configure(svc, environ, say=print) -> None:
    """At start-up: `environ` is the server's switches, the run config's "env" included."""
    global _ON
    _ON = environ.get("STRATA_TOOL_TURN_RESTORE") == "1"
    svc.tool_turns = ToolTurns(svc._digest_message, svc._answer_key) if _ON else None
    if _ON:
        say("[strata] tool turn restore on (STRATA_TOOL_TURN_RESTORE=1): a history's merged tool calls are rendered as the "
            "steps this server wrote, when it can prove them")


def mark_paired(turn: dict, results: list[dict]) -> None:
    """Called by the request conversions while the call ids are still there, with the results in call order."""
    calls = turn.get("tool_calls") or []
    if len(calls) < 2 or not enabled():
        return
    ids = [c.get("_call_id") for c in calls]
    if all(isinstance(i, str) and i for i in ids) and len(set(ids)) == len(ids) and ids == [m.get("_call_id") for m in results]:
        turn[PAIRED] = True


def _digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).digest()


class _Text(NamedTuple):
    """A reply's text without the text: its white space at both ends, and the size and digest of what is between."""
    lead: int
    size: int
    trail: int
    digest: bytes

    @classmethod
    def of(cls, text: str) -> "_Text":
        core = text.strip()
        lead = len(text) - len(text.lstrip()) if core else 0
        return cls(lead, len(core), len(text) - lead - len(core) if core else 0, _digest(core))

    def take(self, text: str, at: int) -> tuple[str, int] | None:
        """(this reply's part of the merged `text` from `at`, where it ends), or None when it is not there.  White space
        a client put between two parts is skipped."""
        if not self.size:
            return "", at
        start = at
        while start < len(text) and text[start].isspace():
            start += 1
        end = start + self.size
        if _digest(text[start:end]) != self.digest:
            return None
        last = end
        while last < len(text) and last - end < self.trail and text[last].isspace():
            last += 1
        return text[max(at, start - self.lead):last], last


class _Reply(NamedTuple):
    calls: int
    text: _Text
    thinking: _Text | None      # None: the same answer was written with different thinking


class ToolTurns:
    """The replies with calls this server wrote, by the digest of the conversation each one followed.

    `extend(hash, message)` adds a message to a conversation's running hash and `key(content, calls)` is an answer's
    identity: the server's own (Service._digest_message, Service._answer_key), so these digests are the ones its reasoning
    restore uses, with the same scope (API key, user, conversation id, tools)."""

    MAX = 16384             # conversations' prefixes, least recently used out (under 1 KB each)
    MAX_REPLIES = 16        # different replies after one prefix; with more, the prefix is not used

    def __init__(self, extend, key):
        self._extend, self._key = extend, key
        self._after: collections.OrderedDict[bytes, dict[bytes, _Reply] | None] = collections.OrderedDict()
        self._lock = threading.Lock()

    def remember(self, before: bytes, content: str, calls: list, thinking: str) -> None:
        if not isinstance(before, bytes) or not calls:
            return
        answer, reply = _digest(self._key(content, calls)), _Reply(len(calls), _Text.of(content), _Text.of(thinking))
        with self._lock:
            replies = self._after.setdefault(before, {})
            self._after.move_to_end(before)
            if replies is not None:
                old = replies.get(answer)
                if old is not None and (old.thinking is None or old.thinking.digest != reply.thinking.digest):
                    reply = reply._replace(thinking=None)
                replies[answer] = reply
                if len(replies) > self.MAX_REPLIES:
                    self._after[before] = None
            while len(self._after) > self.MAX:
                self._after.popitem(last=False)

    def _replies(self, before: bytes) -> list[tuple[bytes, _Reply]]:
        with self._lock:
            replies = self._after.get(before)
            if replies is None:
                return []
            self._after.move_to_end(before)
            return list(replies.items())

    def _steps(self, turn: dict, results: list[dict], h) -> list[dict] | None:
        """The messages `turn` and its `results` were before they were merged, or None: not known, or not for certain."""
        calls, text, thinking = turn["tool_calls"], turn.get("content"), turn.get("reasoning_content") or ""
        if not (isinstance(text, str) and isinstance(thinking, str) and set(turn) <= _FIELDS and len(results) == len(calls)
                and all(m.get("role") == "tool" for m in results)):
            return None
        whole, found = bool(thinking.strip()), None
        todo = [(0, 0, 0, h, [])]           # calls, text and thinking used up; the history so far; the messages made
        while todo:
            n, at, thought, h, made = todo.pop()
            if n == len(calls):
                if not text[at:].strip() and not thinking[thought:].strip():
                    if found is not None:
                        return None         # two ways to read it: a regenerated reply, no way to tell which one this is
                    found = made
                continue
            for answer, reply in self._replies(h.digest()):
                own, part = calls[n:n + reply.calls], reply.text.take(text, at)
                if part is None or _digest(self._key(part[0], own)) != answer:
                    continue
                step, plan = {"role": turn["role"], "content": part[0], "tool_calls": own}, ("", thought)
                if whole:
                    plan = reply.thinking.take(thinking, thought) if reply.thinking else None
                    if plan is None:
                        continue
                    if plan[0]:
                        step["reasoning_content"] = plan[0]
                messages = [step, *results[n:n + reply.calls]]
                after = h.copy()
                for m in messages:
                    self._extend(after, m)
                todo.append((n + reply.calls, part[1], plan[1], after, made + messages))
        return found if found and len(found) > len(calls) + 1 else None       # one step: a parallel answer, as it was sent

    def restore(self, messages: list[dict], h) -> tuple[int, int]:
        """Split the merged turns of `messages` in place; `h`: the running hash before the first message.
        -> (turns split, the steps they became)."""
        turns = steps = i = 0
        last = max((k for k, m in enumerate(messages) if PAIRED in m), default=-1)
        while i <= last:
            m, made = messages[i], None
            if m.pop(PAIRED, False):
                end = i + 1 + len(m["tool_calls"])
                made = self._steps(m, messages[i + 1:end], h)
                if made:
                    messages[i:end] = made
                    turns, steps = turns + 1, steps + len(made) - len(m["tool_calls"])
                    last += len(made) - (end - i)
            for m in messages[i:i + len(made or [m])]:
                self._extend(h, m)
                i += 1
        return turns, steps
