"""serve/gen_line.py - STRATA_GEN_LINE_CACHE=1 (default off): the comma-joined token ids of a request's GEN line, built from the joined text of an
earlier prompt that this one extends.

An agent client resends the whole conversation every turn, so turn n+1's ids start with turn n's.  Joining 17,000 ids into text costs about 4 ms of the
request's critical path (tools/pancake/req_host_bench.py: 5 ms for 21,000 ids); only the new tail needs joining.  The text produced is the same string
a full join makes - the cached prefix text IS the full join of an equal id list - so the engine receives the same bytes.

A few recent prompts are kept (one per conversation: a prompt replaces the entry it extends), so a side request in between does not evict the agent.
"""
from __future__ import annotations

import os
import threading

ENABLED = os.environ.get("STRATA_GEN_LINE_CACHE") == "1"


def join_ids(ids) -> str:
    """The reference join: what the GEN line carries after its head."""
    return ",".join(str(int(t)) for t in ids)


class GenLineCache:
    def __init__(self, keep: int = 4):
        self.keep = keep
        self.entries: list[tuple[list[int], str]] = []     # replaced as a list, never changed in place
        self.lock = threading.Lock()
        self.last_reused = 0                               # ids taken from a cached prefix by the last join (tests, the proof line)

    def join(self, ids) -> str:
        ids = ids if isinstance(ids, list) else list(ids)
        with self.lock:
            entries = self.entries
        n = len(ids)
        best = None
        for prev, text in entries:
            k = len(prev)
            if 0 < k <= n and prev[0] == ids[0] and prev[-1] == ids[k - 1] and ids[:k] == prev and (best is None or k > len(best[0])):
                best = (prev, text)
        if best is None:
            text = join_ids(ids)
            self.last_reused = 0
        else:
            prev, ptext = best
            k = len(prev)
            text = ptext if k == n else ptext + "," + join_ids(ids[k:])
            self.last_reused = k
        with self.lock:
            # an entry this prompt extends is replaced (it is the same conversation a turn back); the rest keep their order
            kept = [e for e in self.entries if best is None or e[0] is not best[0]]
            self.entries = ([(list(ids), text)] + kept)[:self.keep]
        return text
