"""The engine's single turn, first come, first served.

threading.Lock promises no order, and no lock can keep one for a caller whose acquire(timeout=...) runs out: its next try is a
new arrival.  A queued request does that every QUEUE_BEAT_S to send a keep-alive (#1619) and a picture every 0.25 s, so requests
that came later went first (#4271, #9922).
"""
from __future__ import annotations

import itertools
import threading
import time


class FifoLock:
    """threading.Lock's methods, but the turn goes to the caller that has waited longest.  `since` (time.perf_counter()) is when
    it began to wait: one that asks again after a timeout passes the same value and so keeps its place.  Only callers inside
    acquire() count, so one that is away sending its keep-alive, or gone for good, holds nobody up."""

    def __init__(self):
        self._changed = threading.Condition()
        self._held = False
        self._waiting: list[tuple[float, int]] = []     # (since, number) of every caller inside acquire()
        self._numbers = itertools.count()               # decides between equal times

    def acquire(self, blocking: bool = True, timeout: float = -1, since: float | None = None) -> bool:
        if not blocking:
            timeout = 0                                 # taken only when it is free and nobody waits for it
        with self._changed:
            me = (time.perf_counter() if since is None else since, next(self._numbers))
            self._waiting.append(me)
            try:
                got = self._changed.wait_for(lambda: not self._held and min(self._waiting) == me,
                                             None if timeout < 0 else timeout)
            finally:
                self._waiting.remove(me)
            if got:
                self._held = True
            return got

    def release(self) -> None:
        with self._changed:
            if not self._held:
                raise RuntimeError("release of a turn that nobody holds")
            self._held = False
            self._changed.notify_all()

    def locked(self) -> bool:
        return self._held

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()
