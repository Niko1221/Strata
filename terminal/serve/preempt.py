"""serve/preempt.py - opt-in request priority and pause/resume for one-at-a-time serving (no "parallel").

Two settings, both off by default.  Off, the server keeps its plain `threading.Lock` turn and nothing here runs.

STRATA_REQUEST_PRIORITY=1: the single request turn (Service.fifo) becomes a PriorityTurn.  A request's priority is the
    integer in its `X-Strata-Priority` header (higher first, default 0, kept within -1000..1000).  Requests of equal
    priority take the turn strictly in arrival order (the plain lock wakes waiters in no set order).
STRATA_PREEMPT=1 (needs the one above): while a request decodes, a waiting request of strictly higher priority makes it
    stop at its next token (STOP), give the turn to that request, and go on afterwards from its prompt plus the tokens
    it already produced (GEN on ids + out, with the rest of its max_tokens).  The paused request waits at the head of
    its own priority level and keeps its HTTP response: a stream stays open with keep-alive comments, a non-streamed
    answer carries every token.  STRATA_PREEMPT_MAX_PAUSES (default 3) is how often one request can be paused.

The server's text processing (detokenizer, reasoning/answer split, tool-call parser, stop strings, usage counts) reads
one continuous token stream: the pause happens below it, in `resumable()`, so none of that state is cut.
"""
from __future__ import annotations

import itertools
import os
import threading
import time

from serve.server_parts.core import top_logprobs

PRIORITY_HEADER = "X-Strata-Priority"
PRIORITY_MIN, PRIORITY_MAX = -1000, 1000
DEFAULT_MAX_PAUSES = 3

_local = threading.local()


def flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def max_pauses() -> int:
    try:
        return max(0, int(os.environ.get("STRATA_PREEMPT_MAX_PAUSES", "") or DEFAULT_MAX_PAUSES))
    except ValueError:
        return DEFAULT_MAX_PAUSES


def parse_priority(value) -> int:
    """The header's value: an integer, kept within PRIORITY_MIN..PRIORITY_MAX.  Missing or not an integer: 0."""
    if value is None:
        return 0
    try:
        p = int(str(value).strip())
    except ValueError:
        return 0
    return max(PRIORITY_MIN, min(PRIORITY_MAX, p))


def set_thread_priority(p: int) -> None:
    """The priority of the request this HTTP thread serves: the turn's other users on this thread (an image encode)
    queue with it too."""
    _local.priority = int(p)


def thread_priority() -> int:
    return getattr(_local, "priority", 0)


class Ticket:
    __slots__ = ("priority", "key")

    def __init__(self, priority: int, key: tuple):
        self.priority, self.key = priority, key


class PriorityTurn:
    """A drop-in for the request turn's `threading.Lock` (acquire / release / locked / with) that hands the turn to the
    waiting request with the highest priority, and within one priority to the one that came first.  A request that was
    paused (`resume=True`) waits ahead of the new ones of its own priority.

    Waiting that must survive keep-alive beats keeps one Ticket: enqueue() once, wait(ticket, timeout) as often as
    needed, withdraw(ticket) when it gives up.  A plain acquire(timeout=...) that times out loses its place."""

    def __init__(self):
        self._cv = threading.Condition(threading.Lock())
        self._held = False
        self._waiting: list[Ticket] = []
        self._seq = itertools.count()
        self.holder_priority: int | None = None
        self.top_waiting: int | None = None        # read without the lock (one attribute read per decoded token)

    # -- tickets
    def enqueue(self, priority: int = 0, resume: bool = False) -> Ticket:
        t = Ticket(int(priority), (-int(priority), 0 if resume else 1, next(self._seq)))
        with self._cv:
            self._waiting.append(t)
            self._update_top()
        return t

    def wait(self, ticket: Ticket, timeout: float | None = None) -> bool:
        """True once the turn is this ticket's (it then holds it); False after `timeout` (the ticket keeps its place)."""
        end = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._cv:
            while True:
                if ticket not in self._waiting:
                    raise RuntimeError("the ticket was withdrawn")
                if not self._held and min(self._waiting, key=lambda x: x.key) is ticket:
                    self._waiting.remove(ticket)
                    self._held, self.holder_priority = True, ticket.priority
                    self._update_top()
                    return True
                if end is None:
                    self._cv.wait()
                    continue
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._cv.wait(left)

    def withdraw(self, ticket: Ticket) -> None:
        with self._cv:
            if ticket in self._waiting:
                self._waiting.remove(ticket)
                self._update_top()
                self._cv.notify_all()               # the next one may be first now

    def _update_top(self) -> None:
        self.top_waiting = max((t.priority for t in self._waiting), default=None)

    # -- the threading.Lock surface the server already uses
    def acquire(self, blocking: bool = True, timeout: float = -1, priority: int | None = None) -> bool:
        t = self.enqueue(thread_priority() if priority is None else priority)
        wait = None if blocking and (timeout is None or timeout < 0) else (timeout if blocking else 0.0)
        try:
            ok = self.wait(t, wait)
        except BaseException:
            self.withdraw(t)
            raise
        if not ok:
            self.withdraw(t)
        return ok

    def release(self) -> None:
        with self._cv:
            if not self._held:
                raise RuntimeError("release unlocked lock")
            self._held, self.holder_priority = False, None
            self._cv.notify_all()

    def locked(self) -> bool:
        return self._held

    def waiting(self) -> int:
        return len(self._waiting)

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False


def admit(turn: PriorityTurn, cancel, deadline: float | None, beat_s: float, cancelled_exc, expired_exc):
    """Service.run()'s wait for the turn under STRATA_REQUEST_PRIORITY: the same keep-alive beat and the same
    give-up rules as the plain lock's loop (#1619), with one place in the queue kept across the beats.  Yields
    ("ping", None) per beat; returns once the caller holds the turn."""
    ticket = turn.enqueue(getattr(cancel, "_strata_priority", 0))
    got = False
    try:
        while not got:
            if cancel.is_set():
                raise cancelled_exc("the client disconnected while waiting for the engine")
            left = deadline - time.monotonic() if deadline is not None else beat_s
            if left <= 0:
                raise expired_exc("the inference queue wait deadline expired; retry later")
            got = turn.wait(ticket, min(beat_s, left))
            if got:
                if cancel.is_set():
                    turn.release()
                    raise cancelled_exc("the client disconnected while waiting for the engine")
                if deadline is not None and time.monotonic() >= deadline:
                    turn.release()
                    raise expired_exc("the inference queue wait deadline expired; retry later")
            else:
                yield "ping", None
    finally:
        if not got:
            turn.withdraw(ticket)


def eligible(svc, sampling, embeddings) -> bool:
    """Whether this pass may be paused.  Not: an engine that cannot (parallel slots, the split engine, Hy4, Inkling,
    an engine without STOP, a test engine without `can_preempt`); a request with pictures (GENI's embeddings would
    have to be sent again); a request with logprobs (their lines are per engine call)."""
    if not getattr(svc, "preempt", False) or embeddings or not isinstance(getattr(svc, "fifo", None), PriorityTurn):
        return False
    if getattr(svc.engine, "can_preempt", False) is not True:
        return False
    s = sampling or {}
    if top_logprobs(s) is not None or s.get("_hy4_flash_raw") is not None:
        return False
    if s.get("strata_img_keys") or s.get("strata_hy4_images") or s.get("strata_inkling_images"):
        return False
    return True


def leg_sampling(sampling, out: list[int], leg: int, hold_key: str):
    """The sampler settings of a leg that continues a paused pass.  The thinking budget's hold counts what is left
    (as generate_batched's leg_keys); once </think> is in `out` it is over.  A request's own `seed` is moved on per
    leg (seed + leg, kept positive): the same run of numbers is not drawn again from the leg's start, and the same
    request paused at the same token resumes the same way.  Without a seed every leg draws its own."""
    s = dict(sampling or {})
    hold = s.get(hold_key)
    if isinstance(hold, tuple) and len(hold) == 2:
        if hold[1] in out:
            s.pop(hold_key, None)
        else:
            s[hold_key] = (max(1, int(hold[0]) - len(out)), hold[1])
    seed = s.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
        s["seed"] = (seed + leg - 1) % 0x7FFFFFFF + 1
    return s


def resumable(svc, prompt, budget: int, sampling, cancel, segments: list, hold_key: str, beat_s: float):
    """One pass of Service.run() as a single stream of token ids (and None heartbeats) that may be paused.

    The engine's leg is stopped at a token when a request of higher priority waits (stop_when), read to its DONE
    (the tokens it made after the STOP are kept), and its DONE goes into `segments`.  The turn is then given up and
    taken back at the head of this request's priority level; the next leg is GEN on prompt + every token so far, for
    what is left of `budget`.  On every way out the caller holds the turn again, as it did when this began."""
    turn: PriorityTurn = svc.fifo
    prio = getattr(cancel, "_strata_priority", 0)
    cap = getattr(svc, "preempt_max_pauses", DEFAULT_MAX_PAUSES)
    before = getattr(svc.engine, "last", None)       # (the caller's segment_before: see the restore below)
    base = list(prompt)
    out: list[int] = []
    leg, leg_prompt, leg_s = 0, base, sampling
    while True:
        stopped = [False]

        def stop_when():
            if stopped[0] or cancel.is_set() or getattr(cancel, "_strata_pauses", 0) >= cap:
                return False
            top = turn.top_waiting
            if top is None or top <= prio or len(out) + 1 >= budget:
                return False
            stopped[0] = True
            return True
        engine = svc.engine
        kw = {"stop_when": stop_when}
        if leg:
            kw["pen_from"] = len(base)
        inner = engine.generate(leg_prompt, budget - len(out), leg_s, cancel, **kw)
        try:
            for t in inner:
                if t is not None:
                    out.append(t)
                yield t
        finally:
            inner.close()
        last = getattr(engine, "last", None)
        finish = last.get("finish") if isinstance(last, dict) else None
        if not stopped[0] or finish != "cancel" or cancel.is_set() or len(out) >= budget:
            return
        # paused: this leg's figures are kept (request_stats adds the legs up); the next leg's DONE is the caller's
        segments.append(dict(last))
        cancel._strata_pauses = getattr(cancel, "_strata_pauses", 0) + 1
        leg += 1
        print(f"[strata] paused a priority {prio} request after {len(out)} tokens for a priority {turn.top_waiting} "
              f"request (pause {cancel._strata_pauses} of {cap})", flush=True)
        yield from _give_way(svc, turn, prio, cancel, beat_s, engine, before)
        if cancel.is_set():
            return
        svc.ensure_loaded()                          # (the other request may have restarted or unloaded it)
        leg_prompt = base + out
        leg_s = leg_sampling(sampling, out, leg, hold_key)
        print(f"[strata] resuming the paused request at {len(out)} of {budget} tokens", flush=True)


def _give_way(svc, turn: PriorityTurn, prio: int, cancel, beat_s: float, engine, before):
    """Give the turn up, wait for it at the head of this priority level (keep-alives every beat), take it back.  The
    status the monitor shows is this request's again afterwards, and the engine's `last` is what it was when the pass
    began (`before`): the run records a DONE as this request's only when it differs from that one, so the other
    request's DONE is never taken for this one's.  A client that leaves meanwhile still waits for the turn (without
    keep-alives): the request then settles its figures under it, as every request does."""
    with svc.status_lock:
        snap = {k: v for k, v in svc.status.items() if k != "queued"}
        svc.status["queued"] += 1
    ticket = turn.enqueue(prio, resume=True)        # in line before the turn is free: nobody new gets ahead
    turn.release()
    got = False
    try:
        while not got:
            if cancel.is_set():
                break
            got = turn.wait(ticket, beat_s)
            if not got:
                yield None
    finally:
        if not got:
            turn.wait(ticket, None)
        with svc.status_lock:
            svc.status["queued"] -= 1
            for k in [k for k in svc.status if k != "queued" and k not in snap]:
                svc.status.pop(k, None)
            svc.status.update(snap)
        if before is not None:
            engine.last = before
